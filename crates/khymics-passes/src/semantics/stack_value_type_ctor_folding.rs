//! Port of `Khymics.Decompiler/Semantics/StackValueTypeCtorFolding.cs` (2447 lines).
//!
//! 把栈上值类型的 `.ctor` 收成 `new T(args)`。
//!
//! 引用类型走 `AllocationCtorFolding`（`object_new` + 构造）。
//! 值类型没有那次分配：地址是 `sp+N`，随后
//! `call.unknown(&slot, args, metadata.method:T::.ctor)`，再
//! `load.compound(sp, N)` 读回来。源码就是一次构造。
//!
//! 共享泛型常把 this 写成 0，结果落在返回寄存器：
//! `x0 = call.unknown(0, runtime.methodinfo, args)` 再
//! `this.field = x0`。T 从字段的值类型上收回来，不能靠 Unknown 的临时局部。
//!
//! NOTE(port): `FactDbVirtualDispatchResolver.TryParseUsageName/TypeKeyFromFullName`
//! 在 Rust 侧为本地镜像（`try_parse_usage_name` 本文件内 + `allocation_ctor_folding::type_key_from_full_name`）。
//! `HfaValuePacking.PeelLeadingHomogeneousArgument` 的 `lookup as IValueTypePartLookup`
//! 下转型不可用，parts 传 None（layout 分支在 HfaValuePacking 内自带）。
//! `FrameByteIntervals.ConservativeStoreWidth` 传 lookup + 声明类型上下文（Rust 签名所需）。
//! `AddressEscapes` 的 C# `ReferenceEquals(statement, ctor)` 改为 (块号, 语句下标) 身份核对。
//! `PromoteDeadOverwriteStackPhis` 里 `AllUsesOfLocalAreSafeValueReads` 的
//! ReferenceEqualityComparer 集合改写为父级标记遍历（Rust 侧 slice 实参是值、跨次 walk 的 Arc 不是同一分配）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::allocation_ctor_folding::type_key_from_full_name;
use super::evaluation_effects::EvaluationEffects;
use super::frame_addresses::FrameAddresses;
use super::frame_byte_intervals::FrameByteIntervals;
use super::hfa_value_packing::HfaValuePacking;
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::semantic_cfg::SemanticCfg;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::unknown_store_folding::UnknownStoreFolding;

/// C# `record StackValueTypeCtorFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct StackValueTypeCtorFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct StackValueTypeCtorFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;
type Slot = (i32, i64);

/// 一格里构造出来的值：体积，以及开头哪几种读宽正好落在一个字段里（第 k 位 = 读 k 个字节）。
#[derive(Clone, Copy, Default)]
struct SlotLayout {
    size: i32,
    one_field_widths: i64,
    written_back: bool,
}

impl SlotLayout {
    fn reads_one_field(&self, width: i32) -> bool {
        width > 0 && width < 64 && (self.one_field_widths & (1i64 << width)) != 0
    }
}

fn make_local(id: i32, ty: TypeConstraint, evidence: EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id,
            preferred_name: None,
            ssa_identity: 0,
        },
        ty,
        evidence,
    }
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn make_constant_i64(value: i64, ty: TypeConstraint, evidence: EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::I64(value),
            written_to_register: false,
        },
        ty,
        evidence,
    }
}

fn integer64(evidence: EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width: 64,
        signedness: Signedness::Signed,
        evidence,
        is_character: false,
        is_zero_literal: false,
    }
}

fn make_new_object(
    constructed: TypeKey,
    arguments: Arc<[SemanticExpression]>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
    parameter_types: Arc<[TypeConstraint]>,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: constructed,
            arguments,
            parameter_types,
            members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
            collection_items: Arc::from(Vec::<khymics_core::ir::CollectionInitializerItem>::new()),
        },
        ty,
        evidence,
    })
}

fn make_default_intrinsic(ty: TypeConstraint, evidence: EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("Default"),
            arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
    }
}

fn make_store_compound(
    typed: &SemanticExpression,
    frame_base: &SemanticExpression,
    offset: i64,
    statement_evidence: &EvidenceSet,
    access_width: i32,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::StoreIntrinsic {
            name: Arc::from("store.compound"),
            arguments: Arc::from(vec![
                typed.clone(),
                frame_base.clone(),
                make_constant_i64(
                    offset,
                    integer64(statement_evidence.clone()),
                    statement_evidence.clone(),
                ),
            ]),
            access_width,
            value_count: 1,
            zero_from: 0,
        },
        evidence: statement_evidence.clone(),
    }
}

fn statement_value(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Expression { value } => Some(value.clone()),
        SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
        SemanticStatementKind::Return { value: Some(v), .. } => Some(v.clone()),
        _ => None,
    }
}

fn wrap(argument: &SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(argument.clone())
}

fn map_arc_list<F>(items: &Arc<[SemanticExpression]>, f: &F) -> Arc<[SemanticExpression]>
where
    F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
{
    if items.is_empty() {
        return items.clone();
    }
    let mut builder: Option<Vec<SemanticExpression>> = None;
    for (index, item) in items.iter().enumerate() {
        let item_arc = wrap(item);
        let next = f(item_arc.clone());
        if !Arc::ptr_eq(&next, &item_arc) {
            let builder = builder.get_or_insert_with(|| items.to_vec());
            builder[index] = (*next).clone();
        }
    }
    builder.map(Arc::from).unwrap_or_else(|| items.clone())
}

fn call_with(
    expression: &SemanticExpression,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Arc<[SemanticExpression]>,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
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
    } = &expression.kind
    else {
        return Arc::new(expression.clone());
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: method.clone(),
            display_name: display_name.clone(),
            receiver,
            arguments,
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

fn intrinsic_with(
    expression: &SemanticExpression,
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
        return Arc::new(expression.clone());
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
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
        ty: expression.ty.clone(),
        evidence: expression.evidence.clone(),
    })
}

fn new_object_with(
    expression: &SemanticExpression,
    arguments: Arc<[SemanticExpression]>,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::NewObject {
        object_type,
        parameter_types,
        members,
        collection_items,
        ..
    } = &expression.kind
    else {
        return Arc::new(expression.clone());
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: object_type.clone(),
            arguments,
            parameter_types: parameter_types.clone(),
            members: members.clone(),
            collection_items: collection_items.clone(),
        },
        ty: expression.ty.clone(),
        evidence: expression.evidence.clone(),
    })
}

fn field_with(
    expression: &SemanticExpression,
    receiver: Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Field { key, is_static, .. } = &expression.kind else {
        return Arc::new(expression.clone());
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: key.clone(),
            receiver: Some(receiver),
            is_static: *is_static,
        },
        ty: expression.ty.clone(),
        evidence: expression.evidence.clone(),
    })
}

fn option_arc_ptr_eq(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

impl StackValueTypeCtorFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StackValueTypeCtorFoldingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let assigned_times = Self::assignment_counts(&method);
        let (use_counts, target_or_address_locals) = Self::local_use_summary(&method);
        let cfg = SemanticCfg::build(&method, None);
        let blocks_by_id: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let shared_slots = Self::shared_slots(&method, &definitions, lookup);
        let mut slots: IndexMap<Slot, SemanticExpression> = IndexMap::new();
        // 构造之后整颗写回了帧格的槽（地址交出去了）：帧上那格从此有这颗值，比它窄的读留给帧变量恢复按字节认（见 ReplaceSlotUses）。
        let mut written_back: HashSet<Slot> = HashSet::new();
        let mut replacements: IndexMap<i32, SemanticExpression> = IndexMap::new();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut next_local = Self::next_local_id(&method);
        let mut folded = 0i32;
        for block in method.blocks.clone() {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for stmt_index in 0..block.statements.len() {
                let statement = block.statements[stmt_index].clone();
                if let Some((local, slot)) =
                    Self::try_fold_ctor(&statement, &method, &definitions, &mut next_local)
                {
                    let raw_arguments = Self::ctor_arguments(&statement, &definitions);
                    let arguments = Self::peel_leading_aggregate(&raw_arguments, lookup);
                    let base_ty = match &local.ty {
                        TypeConstraint::ManagedValue { ty: key, .. } => key.clone(),
                        _ => TypeKey::new("", "", "ValueType"),
                    };
                    let constructed = Self::with_arguments(&base_ty, &arguments);
                    let typed_ty = TypeConstraint::ManagedValue {
                        ty: constructed.clone(),
                        evidence: statement.evidence.clone(),
                    };
                    let mut typed = local.clone();
                    typed.ty = typed_ty.clone();
                    let created = make_new_object(
                        constructed.clone(),
                        arguments.clone(),
                        typed_ty,
                        statement.evidence.clone(),
                        Self::ctor_parameter_types(&statement, arguments.len()),
                    );
                    let assign_local: Option<(i32, Arc<SemanticExpression>)> = match &statement.kind
                    {
                        SemanticStatementKind::Assign { target, value }
                            if local_id_of(target).is_some() =>
                        {
                            Some((local_id_of(target).unwrap(), value.clone()))
                        }
                        _ => None,
                    };
                    if let Some((existing_id, _)) = assign_local {
                        // 整方法替换只在唯一一次定义、至多一处只读使用、且在构造点与使用点之间参数稳定时成立；
                        // 否则保留 `existing = new T(...)` 赋值，避免复制带副作用实参、改写赋值目标或跨修改点移动求值。
                        if Self::can_inline_single_use_local(
                            &block,
                            stmt_index,
                            existing_id,
                            &created,
                            &assigned_times,
                            &use_counts,
                            &target_or_address_locals,
                            &cfg,
                            &blocks_by_id,
                        ) {
                            replacements.insert(existing_id, (*created).clone());
                        } else if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        {
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: created.clone(),
                                },
                                evidence: statement.evidence.clone(),
                            });
                        }
                    } else if matches!(&statement.kind, SemanticStatementKind::Return { .. }) {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: Some(created.clone()),
                            },
                            evidence: statement.evidence.clone(),
                        });
                    } else if slot.0 < 0
                        && matches!(&statement.kind, SemanticStatementKind::Assign { .. })
                    {
                        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: created.clone(),
                                },
                                evidence: statement.evidence.clone(),
                            });
                        }
                    } else if shared_slots.contains(&slot)
                        && Self::try_ctor_call(&statement, &method).is_some_and(|(tp, _, _)| {
                            Self::frame_base(&tp, slot.0, &definitions).is_some()
                        })
                    {
                        // 同一个栈槽被构造了不止一次（两条分支各 new 一次栈临时）：不做「槽 → 一个局部」的整方法替换——那张表
                        // 只能记一个局部，这个槽上的每次读都会换成最后那次构造（AdnTokenAdsInfo 的 fs 分支 Cpm 读成了 rv 的金额）。
                        // 这次构造写成局部，再原样写回槽里，读由栈槽前递按到达的那次写接上。
                        let (this_pointer, _, _) =
                            Self::try_ctor_call(&statement, &method).unwrap();
                        let frame_base =
                            Self::frame_base(&this_pointer, slot.0, &definitions).unwrap();
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(typed.clone()),
                                value: created.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        let width = lookup
                            .and_then(|l| {
                                l.unboxed_instance_size(
                                    &constructed,
                                    Some(&method.method.declaring_type),
                                )
                            })
                            .unwrap_or(0);
                        statements.push(make_store_compound(
                            &typed,
                            &frame_base,
                            slot.1,
                            &statement.evidence,
                            width,
                        ));
                    } else {
                        slots.insert(slot, typed.clone());
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(typed.clone()),
                                value: created.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        // 构造写的是那格栈：按槽读的随后换成这颗局部（ReplaceSlotUses），别的读法（memcpy 的源、取址交出去）读的仍是
                        // 那格，不写回就读到构造之前的内容（g3 SplineParser.CreateClosingPoint：`points.Add(new SplinePoint(points[0]))`，
                        // 拷贝构造的结果没人读、被删，Add 进去的是清零的那格）。那时与共享槽那条路一样整颗写回，交给栈槽前递按到达的写接上。
                        // 地址没交出去时不写：多出来的整颗写会和同一段帧区先后装的别种临时量冲突（g2 GlbBuilder.Build 的 sp+240）。
                        if Self::try_ctor_call(&statement, &method).is_some_and(|(tp, _, _)| {
                            Self::address_escapes(&method, block.id, stmt_index, slot, &definitions)
                                && Self::frame_base(&tp, slot.0, &definitions).is_some()
                        }) {
                            let (own_pointer, _, _) =
                                Self::try_ctor_call(&statement, &method).unwrap();
                            let own_base =
                                Self::frame_base(&own_pointer, slot.0, &definitions).unwrap();
                            let width = lookup
                                .and_then(|l| {
                                    l.unboxed_instance_size(
                                        &constructed,
                                        Some(&method.method.declaring_type),
                                    )
                                })
                                .unwrap_or(0);
                            statements.push(make_store_compound(
                                &typed,
                                &own_base,
                                slot.1,
                                &statement.evidence,
                                width,
                            ));
                            written_back.insert(slot);
                        }
                    }

                    folded += 1;
                    changed = true;
                    continue;
                }

                statements.push(statement);
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let current: SemanticMethod;
        let mut uses = 0i32;
        if folded == 0 {
            current = method;
        } else {
            let mut with_ctors = if rewritten.is_empty() {
                method.clone()
            } else {
                SemanticReachability::keep_reachable(&method, &rewritten)
            };
            if !replacements.is_empty() {
                with_ctors = Self::replace_local_uses(&with_ctors, &replacements);
            }

            let slot_replaced =
                Self::replace_slot_uses(&with_ctors, &slots, &written_back, &definitions, lookup);
            uses = slot_replaced.1;
            current = Self::replace_slot_tails(
                &slot_replaced.0,
                &slots,
                &written_back,
                &definitions,
                lookup,
            );
        }

        let (peeled, peeled_count) = Self::peel_constructed_arguments(&current, lookup);
        StackValueTypeCtorFoldingResult {
            method: peeled,
            folded: folded + uses + peeled_count,
        }
    }

    /// <summary>
    /// 经 <see cref="TrySlot"/> 认出的、不能整方法换成一个局部的栈槽：被构造了不止一次，或构造之外还有非零的写落进这一格
    /// （g2 Extensions.ToBigInteger：<c>sp+16</c> 上构造 <c>new BigInteger(0)</c>，循环里 <c>stp x0, x1, [sp, #16]</c> 把累加结果写回同一格，
    /// 下一轮再读）。这一格上的每次读都换成那次构造，循环就不累加了。
    /// </summary>
    fn shared_slots(
        method: &SemanticMethod,
        definitions: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HashSet<Slot> {
        let mut counts: IndexMap<Slot, i32> = IndexMap::new();
        let mut sizes: IndexMap<Slot, i64> = IndexMap::new();
        let mut ctor_site: IndexMap<Slot, (i32, usize)> = IndexMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some((this_pointer, ty, _)) = Self::try_ctor_call(statement, method)
                    && !(Self::try_bare_value_slot(&this_pointer, definitions).is_some()
                        && matches!(
                            SemanticDefinitions::deref(&this_pointer, definitions).kind,
                            SemanticExpressionKind::Local { .. }
                        ))
                    && let Some(slot) = Self::try_slot(&this_pointer, definitions)
                {
                    *counts.entry(slot).or_insert(0) += 1;
                    let size = lookup
                        .and_then(|l| {
                            l.unboxed_instance_size(&ty, Some(&method.method.declaring_type))
                        })
                        .unwrap_or(1) as i64;
                    let entry = sizes.entry(slot).or_insert(0);
                    *entry = (*entry).max(size);
                    ctor_site.insert(slot, (block.id, index));
                }
            }
        }
        let _ = ctor_site;

        let mut shared: HashSet<Slot> = counts
            .iter()
            .filter(|(_, v)| **v > 1)
            .map(|(k, _)| *k)
            .collect();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                    && arguments.len() >= 2
                {
                    let has_disp = arguments.len() >= 3
                        && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some();
                    let displacement = if has_disp {
                        SemanticConstants::try_int64(&arguments[arguments.len() - 1]).unwrap_or(0)
                    } else {
                        0
                    };
                    let addr_arg: &SemanticExpression = if has_disp {
                        &arguments[arguments.len() - 2]
                    } else {
                        &arguments[arguments.len() - 1]
                    };
                    let value_args: &[SemanticExpression] = if has_disp {
                        &arguments[..arguments.len() - 2]
                    } else {
                        &arguments[..arguments.len() - 1]
                    };
                    let start: Option<Slot> =
                        if let Some(addressed) = Self::try_slot(&wrap(addr_arg), definitions) {
                            Some((addressed.0, addressed.1 + displacement))
                        } else if let Some(written) = local_id_of(addr_arg) {
                            Some((written, displacement))
                        } else {
                            None
                        };
                    if let Some(store_start) = start {
                        let store_width = FrameByteIntervals::conservative_store_width(
                            statement,
                            lookup,
                            Some(&method.method.declaring_type),
                        ) as i64;
                        let is_zero_init =
                            !value_args.is_empty() && value_args.iter().all(|a| Self::is_zero(a));
                        for slot in sizes.keys().copied().collect::<Vec<_>>() {
                            if slot.0 != store_start.0 {
                                continue;
                            }
                            let overlaps = store_start.1 < slot.1 + sizes[&slot]
                                && store_start.1.wrapping_add(store_width) > slot.1;
                            if !overlaps {
                                continue;
                            }
                            // 全零写由 ReplaceSlotUses / ReplaceSlotTails 按程序顺序统一改写为 `local = default(T)` 或槽内零写；
                            // 仅当零写从槽起点之前跨入并只部分覆盖该槽（或无布局元数据无法验证整槽覆盖）时才算共享冲突。
                            if is_zero_init && store_start.1 >= slot.1 {
                                continue;
                            }
                            shared.insert(slot);
                        }
                    }
                }

                // 地址当实参或接收者交给了别的调用（`if (!DateTime.TryParse(s, …, out r)) r = new DateTime(0); return r;` 或 `s.Mutate()`）：
                // 调用也写这一格，读不能都换成那次构造。构造调用自己不算。
                if Self::try_ctor_call(statement, method).is_some() {
                    continue;
                }

                for node in SemanticExpressionWalk::all_statement(statement) {
                    let handed: Vec<SemanticExpression> = match &node.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "call.memcpy" && !arguments.is_empty() => {
                            vec![arguments[0].clone()]
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref().starts_with("call.") => arguments.to_vec(),
                        SemanticExpressionKind::Call {
                            method: Some(call_method),
                            arguments,
                            receiver,
                            structure_return,
                            ..
                        } if call_method.name.as_ref() != ".ctor" => {
                            let mut v = arguments.to_vec();
                            if let Some(r) = receiver {
                                v.push((**r).clone());
                            }
                            if let Some(b) = structure_return {
                                v.push((**b).clone());
                            }
                            v
                        }
                        SemanticExpressionKind::NewObject { arguments, .. } => arguments.to_vec(),
                        SemanticExpressionKind::AddressOf { target } => {
                            vec![(**target).clone()]
                        }
                        _ => Vec::new(),
                    };
                    for argument in &handed {
                        if let Some(handed_slot) =
                            Self::try_slot_address(&wrap(argument), definitions)
                            && counts.contains_key(&handed_slot)
                        {
                            shared.insert(handed_slot);
                        }
                    }
                }
            }
        }

        shared
    }

    /// <summary>
    /// 仅匹配栈槽**地址**表达式（<c>sp + offset</c>、<c>ptr.add(sp, offset)</c> 等），不把按值加载的 <c>load.compound(sp, offset)</c> 误判成传地址。
    /// </summary>
    fn try_slot_address(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Slot> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
        {
            if let Some(right_off) = SemanticConstants::try_int64(right)
                && let Some(left_local) = local_id_of(left)
            {
                let off = if matches!(operator.as_ref(), "-" | "sub") {
                    -right_off
                } else {
                    right_off
                };
                return Some((left_local, off));
            }
            if matches!(operator.as_ref(), "+" | "add")
                && let Some(left_off) = SemanticConstants::try_int64(left)
                && let Some(right_local) = local_id_of(right)
            {
                return Some((right_local, left_off));
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
            )
            && arguments.len() == 2
        {
            let negate = matches!(name.as_ref(), "ptr.subtract" | "arm64.sub");
            if let Some(off_b) = SemanticConstants::try_int64(&arguments[1])
                && let Some(loc_a) = local_id_of(&arguments[0])
            {
                return Some((loc_a, if negate { -off_b } else { off_b }));
            }
            if !negate
                && let Some(off_a) = SemanticConstants::try_int64(&arguments[0])
                && let Some(loc_b) = local_id_of(&arguments[1])
            {
                return Some((loc_b, off_a));
            }
        }

        None
    }

    /// <summary>
    /// 构造之外，这一格的地址还被交给调用（<c>call.memcpy</c> 的源、普通调用的实参）：那是按槽读（load）以外的读法，
    /// <see cref="ReplaceSlotUses"/> 换不到。
    /// NOTE(port): C# 的 `ReferenceEquals(statement, ctor)` 按 (block_id, stmt_index) 核对。
    /// </summary>
    fn address_escapes(
        method: &SemanticMethod,
        ctor_block: i32,
        ctor_index: usize,
        slot: Slot,
        definitions: &Definitions,
    ) -> bool {
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if block.id == ctor_block && index == ctor_index {
                    continue;
                }

                for node in SemanticExpressionWalk::all_statement(statement) {
                    let mut handed: Vec<SemanticExpression> = match &node.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref().starts_with("call.") => arguments.to_vec(),
                        SemanticExpressionKind::Call {
                            arguments,
                            receiver,
                            ..
                        } => {
                            let mut v = arguments.to_vec();
                            if let Some(r) = receiver {
                                v.push((**r).clone());
                            }
                            v
                        }
                        SemanticExpressionKind::NewObject { arguments, .. } => arguments.to_vec(),
                        SemanticExpressionKind::AddressOf { target } => {
                            vec![(**target).clone()]
                        }
                        _ => Vec::new(),
                    };
                    if handed.iter().any(|argument| {
                        Self::try_slot_address(&wrap(argument), definitions) == Some(slot)
                    }) {
                        return true;
                    }
                    let _ = &mut handed;
                }
            }
        }

        false
    }

    fn local_use_summary(method: &SemanticMethod) -> (IndexMap<i32, i32>, HashSet<i32>) {
        fn mark_target(target: &Arc<SemanticExpression>, set: &mut HashSet<i32>) {
            let mut cur = target.clone();
            loop {
                match &cur.kind {
                    SemanticExpressionKind::Field {
                        receiver: Some(r), ..
                    } => {
                        cur = r.clone();
                    }
                    _ => break,
                }
            }
            if let Some(id) = local_id_of(&cur) {
                set.insert(id);
            }
        }

        fn count_reads(
            root: &Arc<SemanticExpression>,
            counts: &mut IndexMap<i32, i32>,
            addr_set: &mut HashSet<i32>,
        ) {
            for node in SemanticExpressionWalk::all(Some(root)) {
                match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        *counts.entry(*id).or_insert(0) += 1;
                    }
                    SemanticExpressionKind::AddressOf { target } => {
                        mark_target(target, addr_set);
                    }
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        if let Some(recv) = receiver
                            && matches!(
                                recv.ty,
                                TypeConstraint::ManagedValue { .. }
                                    | TypeConstraint::ManagedByRef { .. }
                            )
                        {
                            mark_target(recv, addr_set);
                        }
                        if !parameter_types.is_empty() {
                            for i in 0..arguments.len().min(parameter_types.len()) {
                                if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                                {
                                    mark_target(&wrap(&arguments[i]), addr_set);
                                }
                            }
                        }
                    }
                    SemanticExpressionKind::NewObject {
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        if !parameter_types.is_empty() {
                            for i in 0..arguments.len().min(parameter_types.len()) {
                                if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                                {
                                    mark_target(&wrap(&arguments[i]), addr_set);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        let mut target_or_address: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if local_id_of(target).is_some() =>
                    {
                        count_reads(value, &mut uses, &mut target_or_address);
                    }
                    SemanticStatementKind::Assign { target, value } => {
                        mark_target(target, &mut target_or_address);
                        count_reads(target, &mut uses, &mut target_or_address);
                        count_reads(value, &mut uses, &mut target_or_address);
                    }
                    _ => {
                        for root in SemanticExpressionWalk::roots(statement) {
                            count_reads(&root, &mut uses, &mut target_or_address);
                        }
                    }
                }
            }
        }

        (uses, target_or_address)
    }

    #[allow(clippy::too_many_arguments)]
    fn can_inline_single_use_local(
        block: &SemanticBlock,
        def_index: usize,
        local_id: i32,
        created: &Arc<SemanticExpression>,
        assigned_times: &IndexMap<i32, i32>,
        use_counts: &IndexMap<i32, i32>,
        target_or_address_locals: &HashSet<i32>,
        cfg: &SemanticCfg,
        blocks_by_id: &IndexMap<i32, SemanticBlock>,
    ) -> bool {
        if assigned_times.get(&local_id).copied().unwrap_or(0) != 1
            || use_counts.get(&local_id).copied().unwrap_or(0) != 1
            || target_or_address_locals.contains(&local_id)
        {
            return false;
        }

        let mut dep_locals: HashSet<i32> = HashSet::new();
        let mut dep_params: HashSet<i32> = HashSet::new();
        for node in SemanticExpressionWalk::all(Some(created)) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    dep_locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    dep_params.insert(*index);
                }
                _ => {}
            }
        }
        let reads_memory = SemanticExpressionWalk::all(Some(created)).iter().any(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::Dereference { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("load."))
        });
        let ctor_observable = EvaluationEffects::any_observable(created);

        let mut current = block.clone();
        let mut start_index = def_index + 1;
        let mut visited: HashSet<i32> = HashSet::new();
        visited.insert(block.id);
        for _hops in 0..4 {
            let mut next_hop = false;
            for i in start_index..current.statements.len() {
                let stmt = &current.statements[i];
                if SemanticExpressionWalk::all_statement(stmt).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                }) {
                    return true;
                }

                if let SemanticStatementKind::Branch { target_block } = &stmt.kind {
                    if let Some(next_block) = blocks_by_id.get(target_block)
                        && visited.insert(next_block.id)
                        && current.exception_successors[..] == next_block.exception_successors[..]
                        && cfg.predecessors_of(next_block.id, true).len() == 1
                    {
                        current = next_block.clone();
                        start_index = 0;
                        next_hop = true;
                        break;
                    }
                    return false;
                }

                let stmt_writes_memory = matches!(
                    stmt.kind,
                    SemanticStatementKind::MemoryFence { .. }
                        | SemanticStatementKind::StoreIntrinsic { .. }
                ) || matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. } if !matches!(target.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }))
                    || matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. } if matches!(target.ty, TypeConstraint::ManagedByRef { .. }) && matches!(target.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }))
                    || SemanticExpressionWalk::roots(stmt)
                        .iter()
                        .any(|root| EvaluationEffects::writes_memory(root));
                let stmt_observable = stmt_writes_memory
                    || SemanticExpressionWalk::roots(stmt)
                        .iter()
                        .any(|root| EvaluationEffects::any_observable(root));

                if ctor_observable && stmt_observable {
                    return false;
                }

                if reads_memory && stmt_writes_memory {
                    return false;
                }

                if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                    && let SemanticExpressionKind::Local { id: wl, .. } = &target.kind
                    && dep_locals.contains(wl)
                {
                    return false;
                }

                if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                    && let SemanticExpressionKind::Parameter { index: wp, .. } = &target.kind
                    && dep_params.contains(wp)
                {
                    return false;
                }
            }

            if !next_hop {
                return false;
            }
        }

        false
    }

    /// <summary>this 指针表达式里的那个帧基址局部（槽的基址）。</summary>
    fn frame_base(
        this_pointer: &Arc<SemanticExpression>,
        base_local: i32,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        let derefed = SemanticDefinitions::deref(this_pointer, definitions);
        SemanticExpressionWalk::all(Some(&derefed))
            .into_iter()
            .find(|node| local_id_of(node) == Some(base_local))
            .map(|node| (*node).clone())
    }

    /// <summary>每个局部在方法里被赋值了几次。</summary>
    fn assignment_counts(method: &SemanticMethod) -> IndexMap<i32, i32> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some(id) = local_id_of(target)
                {
                    *counts.entry(id).or_insert(0) += 1;
                }
            }
        }
        counts
    }

    fn try_fold_ctor(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        definitions: &Definitions,
        next_local: &mut i32,
    ) -> Option<(SemanticExpression, Slot)> {
        let (this_pointer, ty, evidence) = Self::try_ctor_call(statement, method)?;

        if let Some(slot) = Self::try_bare_value_slot(&this_pointer, definitions) {
            let derefed = SemanticDefinitions::deref(&this_pointer, definitions);
            if matches!(derefed.kind, SemanticExpressionKind::Local { .. }) {
                let mut local = (*derefed).clone();
                local.ty = TypeConstraint::ManagedValue {
                    ty: ty.clone(),
                    evidence: evidence.clone(),
                };
                return Some((local, slot));
            }
        }

        if let Some(slot) = Self::try_slot(&this_pointer, definitions) {
            let local = make_local(
                *next_local,
                TypeConstraint::ManagedValue {
                    ty: ty.clone(),
                    evidence: evidence.clone(),
                },
                evidence.clone(),
            );
            *next_local += 1;
            return Some((local, slot));
        }

        // 共享泛型 / 值类型返回：this 是空指针或 default(T)，构造结果在返回寄存器里。
        // libil2cpp 的 valuetype .ctor 第一个参数仍是 T*，codegen 常写成 0。
        if !Self::is_default_like(&this_pointer) {
            return None;
        }

        let slot = (-1, 0);
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
        {
            let mut local = (**target).clone();
            local.ty = TypeConstraint::ManagedValue {
                ty: ty.clone(),
                evidence: evidence.clone(),
            };
            return Some((local, slot));
        }

        let local = make_local(
            *next_local,
            TypeConstraint::ManagedValue {
                ty: ty.clone(),
                evidence: evidence.clone(),
            },
            evidence.clone(),
        );
        *next_local += 1;
        Some((local, slot))
    }

    fn try_ctor_call(
        statement: &SemanticStatement,
        method: &SemanticMethod,
    ) -> Option<(Arc<SemanticExpression>, TypeKey, EvidenceSet)> {
        let value = statement_value(statement)?;
        if let SemanticExpressionKind::Call {
            method: call_method,
            display_name,
            receiver,
            arguments,
            usage_instance,
            ..
        } = &value.kind
        {
            let ctor_name: Option<&str> = if !display_name.is_empty() {
                Some(display_name.as_ref())
            } else {
                call_method.as_ref().map(|m| m.name.as_ref())
            };
            if !Self::is_ctor_name(ctor_name) {
                return None;
            }
            // 发射层的 CallUnknown(".ctor", slot, arg) 没有 Receiver，this 是第一个实参。
            // Nullable<T>(T) / 值类型槽上的 .ctor 都是这个形。
            let receiver_arc: Arc<SemanticExpression> = match receiver {
                Some(r) => r.clone(),
                None => {
                    if arguments.is_empty() {
                        return None;
                    }
                    wrap(&arguments[0])
                }
            };
            let declared: Option<TypeKey> = call_method
                .as_ref()
                .filter(|m| !m.declaring_type.name.is_empty())
                .map(|m| m.declaring_type.clone());
            // usage 写明了是哪个实例的构造（MethodSpec：`UniTask<T[]>..ctor`）：造的就是那个实例，方法键上只有定义。
            let instance: Option<TypeKey> = usage_instance
                .as_ref()
                .filter(|u| {
                    u.declaring_type.is_constructed()
                        && declared
                            .as_ref()
                            .is_some_and(|d| TypeKey::same_definition(&u.declaring_type, d))
                })
                .map(|u| u.declaring_type.clone());
            // script.json 那侧的方法键把实参写在名字里（`Nullable<DateTimeOffset>`）：拆成带实参的键，体积按实例布局算（24 字节），
            // 不然按定义算成 16，写回帧格的那条整颗写只写了一半，帧变量恢复不认这格（Newtonsoft JsonWriter.WriteValue 的 Nullable 各臂）。
            let mut ty = instance
                .or_else(|| Self::type_key_of(&receiver_arc.ty))
                .or_else(|| declared.clone())
                .or_else(|| Self::type_key_of(&value.ty))
                .or_else(|| Self::value_type_of_ctor_result(statement, method))
                .unwrap_or_default();
            if !ty.name.is_empty() {
                ty = PrintedGenericTypeKeys::normalize(ty);
            }
            if ty.name.is_empty() {
                return None;
            }
            let evidence = value.evidence.clone();
            if Self::is_ctor_usage(&receiver_arc).is_some()
                || Self::is_hidden_method_info(&receiver_arc)
            {
                return None;
            }
            return Some((receiver_arc, ty, evidence));
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect") || arguments.len() < 2 {
            return None;
        }

        let mut found_ty: Option<TypeKey> = None;
        for argument in arguments.iter() {
            if let Some(t) = Self::is_ctor_usage(&wrap(argument)) {
                found_ty = Some(t);
                break;
            }
        }
        let ty = match found_ty {
            Some(t) => t,
            None => {
                if !Self::is_default_like(&wrap(&arguments[0]))
                    || !arguments.iter().any(|a| Self::is_hidden_method_info(a))
                {
                    return None;
                }
                Self::value_type_of_ctor_result(statement, method)?
            }
        };

        let this_pointer = wrap(&arguments[0]);
        let evidence = value.evidence.clone();
        if Self::is_ctor_usage(&this_pointer).is_some()
            || Self::is_hidden_method_info(&this_pointer)
        {
            return None;
        }
        Some((this_pointer, ty, evidence))
    }

    /// <summary>
    /// 没有 <c>metadata.method:T::.ctor</c> 时，T 只能从这次构造写进的值类型上收回来：
    /// 直接赋给字段，或先落到临时局部再赋给字段。
    /// </summary>
    fn value_type_of_ctor_result(
        statement: &SemanticStatement,
        method: &SemanticMethod,
    ) -> Option<TypeKey> {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let TypeConstraint::ManagedValue { ty, .. } = &target.ty
            && !ty.name.is_empty()
        {
            return Some(ty.clone());
        }

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let Some(id) = local_id_of(target)
        {
            return Self::value_type_from_uses(method, id);
        }

        None
    }

    fn value_type_from_uses(method: &SemanticMethod, local_id: i32) -> Option<TypeKey> {
        let mut found: Option<TypeKey> = None;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && local_id_of(target) == Some(local_id)
                {
                    continue;
                }

                let Some(used) = Self::use_type(statement, local_id) else {
                    continue;
                };
                if used.name.is_empty() {
                    continue;
                }

                if let Some(previous) = &found
                    && !TypeKey::same_definition(previous, &used)
                {
                    return None;
                }
                found = Some(used);
            }
        }
        found
    }

    fn use_type(statement: &SemanticStatement, local_id: i32) -> Option<TypeKey> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(&target.ty, TypeConstraint::ManagedValue { .. })
                    && Self::refers_to_local(value, local_id) =>
            {
                match &target.ty {
                    TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                    _ => None,
                }
            }
            SemanticStatementKind::Return { value: Some(v) }
                if matches!(&v.ty, TypeConstraint::ManagedValue { .. })
                    && Self::refers_to_local(v, local_id) =>
            {
                match &v.ty {
                    TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn refers_to_local(expression: &SemanticExpression, local_id: i32) -> bool {
        local_id_of(expression) == Some(local_id)
    }

    fn ctor_arguments(
        statement: &SemanticStatement,
        definitions: &Definitions,
    ) -> Arc<[SemanticExpression]> {
        let Some(value) = statement_value(statement) else {
            return Arc::from(Vec::<SemanticExpression>::new());
        };
        if let SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } = &value.kind
        {
            let start = if receiver.is_none() && !arguments.is_empty() {
                1
            } else {
                0
            };
            return Self::filter_ctor_arguments(arguments, start, definitions, false);
        }
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
            return Arc::from(Vec::<SemanticExpression>::new());
        };
        Self::filter_ctor_arguments(arguments, 1, definitions, true)
    }

    /// <summary>
    /// 构造调用声明的形参类型：实参还与形参一一对上（过滤、合并之后个数相同）时带到 <c>new T(…)</c> 上。
    /// 发射端按它写实参——<c>new AnimId(AnimGroup.WalkCycle, AnimIndex.Idle)</c>，不是编不过的 <c>new AnimId(1, 3)</c>
    /// （AnimId 另有 (string, string) 的重载，裸整数两个都配不上）。对不上就不带，照旧按实参自己的类型写。
    /// </summary>
    fn ctor_parameter_types(
        statement: &SemanticStatement,
        arguments_len: usize,
    ) -> Arc<[TypeConstraint]> {
        let empty: Arc<[TypeConstraint]> = Arc::from(Vec::<TypeConstraint>::new());
        let Some(value) = statement_value(statement) else {
            return empty;
        };
        let SemanticExpressionKind::Call {
            parameter_types, ..
        } = &value.kind
        else {
            return empty;
        };
        if !parameter_types.is_empty() && parameter_types.len() == arguments_len {
            parameter_types.clone()
        } else {
            empty
        }
    }

    fn filter_ctor_arguments(
        arguments: &[SemanticExpression],
        start: usize,
        definitions: &Definitions,
        drop_unknowns: bool,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() || start >= arguments.len() {
            return Arc::from(Vec::<SemanticExpression>::new());
        }

        let mut builder: Vec<SemanticExpression> = Vec::new();
        for argument in &arguments[start..] {
            let arc = wrap(argument);
            if Self::is_ctor_usage(&arc).is_some()
                || Self::is_metadata_usage(argument)
                || Self::is_hidden_method_info(argument)
            {
                continue;
            }
            builder.push(argument.clone());
        }

        // 未解析的 call.unknown 尾部可能残留未使用的 ABI 寄存器占位（Unknown）；仅剥离尾部占位，
        // 绝不从已具名 Call 的实参列表中间删掉 Unknown（否则会令后续实参错位到错误形参）。
        if drop_unknowns {
            while matches!(
                builder
                    .last()
                    .map(|last| SemanticDefinitions::deref(&wrap(last), definitions)),
                Some(d) if matches!(d.kind, SemanticExpressionKind::Unknown { .. })
            ) {
                builder.pop();
            }
        }

        Arc::from(builder)
    }

    /// <summary>
    /// 已经收成 <c>new T(aggregate, aggregate.y, …)</c> 的，字段名可能是后一趟
    /// load 才折出来的。构造折叠自己那趟没剥到，这里再走一遍。
    /// </summary>
    fn peel_constructed_arguments(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        let mut peeled = 0i32;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut changed = false;
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let next = Self::peel_in_statement(statement, lookup, &mut peeled);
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
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            (method.clone(), peeled)
        } else {
            (
                SemanticReachability::keep_reachable(method, &rewritten),
                peeled,
            )
        }
    }

    fn peel_in_statement(
        statement: &SemanticStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
        peeled: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::peel_in_expression(target.clone(), lookup, peeled),
                    value: Self::peel_in_expression(value.clone(), lookup, peeled),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::peel_in_expression(value.clone(), lookup, peeled),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::peel_in_expression(value.clone(), lookup, peeled)),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn peel_in_expression(
        expression: Arc<SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        peeled: &mut i32,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let peeled_all = Self::peel_all(arguments, lookup, peeled);
                let peeled_args = Self::peel_leading_aggregate(&peeled_all, lookup);
                if peeled_args[..] != arguments[..] {
                    *peeled += 1;
                    return new_object_with(&expression, peeled_args);
                }
                expression.clone()
            }
            SemanticExpressionKind::Call {
                arguments,
                receiver,
                ..
            } => {
                let call_args = Self::peel_all(arguments, lookup, peeled);
                let receiver_next: Option<Arc<SemanticExpression>> = receiver
                    .as_ref()
                    .map(|r| Self::peel_in_expression(r.clone(), lookup, peeled));
                if call_args[..] == arguments[..] && option_arc_ptr_eq(&receiver_next, receiver) {
                    return expression.clone();
                }
                call_with(&expression, receiver_next, call_args)
            }
            SemanticExpressionKind::Field {
                receiver: Some(field_receiver),
                ..
            } => {
                let next_receiver =
                    Self::peel_in_expression(field_receiver.clone(), lookup, peeled);
                if Arc::ptr_eq(&next_receiver, field_receiver) {
                    return expression.clone();
                }
                field_with(&expression, next_receiver)
            }
            _ => expression.clone(),
        }
    }

    fn peel_all(
        arguments: &Arc<[SemanticExpression]>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        peeled: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let mut builder: Vec<SemanticExpression> = arguments.to_vec();
        let mut changed = false;
        for index in 0..builder.len() {
            let item_arc = wrap(&builder[index].clone());
            let next = Self::peel_in_expression(item_arc.clone(), lookup, peeled);
            if Arc::ptr_eq(&next, &item_arc) {
                continue;
            }
            builder[index] = (*next).clone();
            changed = true;
        }
        if changed {
            Arc::from(builder)
        } else {
            arguments.clone()
        }
    }

    fn peel_leading_aggregate(
        arguments: &[SemanticExpression],
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Arc<[SemanticExpression]> {
        // NOTE(port): C# `lookup as IValueTypePartLookup` 下转型不可用，parts 传 None。
        HfaValuePacking::peel_leading_homogeneous_argument(arguments, lookup, None)
    }

    fn replace_local_uses(
        method: &SemanticMethod,
        replacements: &IndexMap<i32, SemanticExpression>,
    ) -> SemanticMethod {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some(id) = local_id_of(target)
                    && replacements.contains_key(&id)
                {
                    changed = true;
                    continue;
                }
                let next = Self::replace_in_statement(statement, replacements);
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
                        statements,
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

    fn replace_in_statement(
        statement: &SemanticStatement,
        replacements: &IndexMap<i32, SemanticExpression>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::replace_in_expression(target.clone(), replacements),
                    value: Self::replace_in_expression(value.clone(), replacements),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::replace_in_expression(value.clone(), replacements),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::replace_in_expression(value.clone(), replacements)),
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
                    arguments: map_arc_list(arguments, &|item| {
                        Self::replace_in_expression(item, replacements)
                    }),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::replace_in_expression(condition.clone(), replacements),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn replace_in_expression(
        expression: Arc<SemanticExpression>,
        replacements: &IndexMap<i32, SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if let Some(id) = local_id_of(&expression)
            && let Some(replacement) = replacements.get(&id)
        {
            return Arc::new(replacement.clone());
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let receiver_next = receiver
                    .as_ref()
                    .map(|r| Self::replace_in_expression(r.clone(), replacements));
                let arguments_next = map_arc_list(arguments, &|item| {
                    Self::replace_in_expression(item, replacements)
                });
                if option_arc_ptr_eq(&receiver_next, receiver)
                    && Arc::ptr_eq(&arguments_next, arguments)
                {
                    return expression.clone();
                }
                call_with(&expression, receiver_next, arguments_next)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let arguments_next = map_arc_list(arguments, &|item| {
                    Self::replace_in_expression(item, replacements)
                });
                if Arc::ptr_eq(&arguments_next, arguments) {
                    return expression.clone();
                }
                intrinsic_with(&expression, arguments_next)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let arguments_next = map_arc_list(arguments, &|item| {
                    Self::replace_in_expression(item, replacements)
                });
                if Arc::ptr_eq(&arguments_next, arguments) {
                    return expression.clone();
                }
                new_object_with(&expression, arguments_next)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::replace_in_expression(left.clone(), replacements);
                let new_right = Self::replace_in_expression(right.clone(), replacements);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    return expression.clone();
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: new_left,
                        right: new_right,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let next_receiver = Self::replace_in_expression(receiver.clone(), replacements);
                if Arc::ptr_eq(&next_receiver, receiver) {
                    return expression.clone();
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: Some(next_receiver),
                        is_static: *is_static,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            _ => expression.clone(),
        }
    }

    fn is_ctor_usage(expression: &Arc<SemanticExpression>) -> Option<TypeKey> {
        let name: String = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.to_string(),
            SemanticExpressionKind::Call { display_name, .. } => display_name.to_string(),
            _ => return None,
        };
        if name.trim().is_empty() {
            return None;
        }
        let (assembly, full_name, method_name) = try_parse_usage_name(&name)?;
        if method_name != ".ctor" && method_name != "_ctor" {
            return None;
        }
        type_key_from_full_name(&assembly, &full_name)
    }

    fn with_arguments(ty: &TypeKey, arguments: &[SemanticExpression]) -> TypeKey {
        if ty.is_constructed() || arguments.is_empty() {
            return ty.clone();
        }
        let Some(tick) = ty.name.rfind('`') else {
            return ty.clone();
        };
        let Ok(arity) = ty.name[tick + 1..].parse::<i32>() else {
            return ty.clone();
        };
        if arity <= 0 {
            return ty.clone();
        }
        let mut generic: Vec<TypeKey> = Vec::new();
        for argument in arguments {
            if let Some(key) = Self::type_key_of(&argument.ty) {
                generic.push(key);
            }
        }
        if generic.len() == arity as usize {
            TypeKey::with_generic_arguments(
                ty.assembly.clone(),
                ty.namespace.clone(),
                ty.name.clone(),
                Arc::from(generic),
            )
        } else {
            ty.clone()
        }
    }

    /// <summary>
    /// 构造出来的值里不在开头的读写：整颗搬运（<c>ldur q0, [sp, #0x18]; ldr x8, [sp, #0x28]</c>）的第二段、后面字段的读写也落在这颗局部上。
    /// 只换开头那段的话，后面那段留成对一格再没人写的栈的读，最后成了 0（g2 MeshWelder：<c>vertexKey.z = 0</c>，字典的键错了）。
    /// 不到一格宽的值同样有后面的字段（<c>int?</c>：<c>ldrb w8, [sp, #0x48]</c> 读 hasValue、<c>ldr w9, [sp, #0x4c]</c> 读 value）。
    /// </summary>
    fn replace_slot_tails(
        method: &SemanticMethod,
        slots: &IndexMap<Slot, SemanticExpression>,
        written_back: &HashSet<Slot>,
        definitions: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let spans: Vec<(i32, i64, SemanticExpression, i32)> = slots
            .iter()
            .map(|(key, value)| {
                let size = match &value.ty {
                    TypeConstraint::ManagedValue { ty, .. } => lookup
                        .and_then(|l| {
                            l.unboxed_instance_size(ty, Some(&method.method.declaring_type))
                        })
                        .unwrap_or(0),
                    _ => 0,
                };
                (key.0, key.1, value.clone(), size)
            })
            .filter(|span| span.3 > 1)
            .collect();
        if spans.is_empty() {
            return method.clone();
        }

        fn within(
            spans: &[(i32, i64, SemanticExpression, i32)],
            written_back: &HashSet<Slot>,
            root: i32,
            at: i64,
            allow_start: bool,
        ) -> Option<(SemanticExpression, i64)> {
            for span in spans {
                if span.0 == root
                    && (if allow_start {
                        at >= span.1
                    } else {
                        at > span.1
                    })
                    && at < span.1 + span.3 as i64
                    && !(at == span.1 && written_back.contains(&(span.0, span.1)))
                {
                    return Some((span.2.clone(), at - span.1));
                }
            }
            None
        }

        // 槽的地址也可能先拷进别的寄存器再加位移（`x21 = sp + 128; ldur q1, [x21, #0x6c]` 读的是 sp+0xe0 那颗 Keyframe 的后 16 字节）：
        // 沿定义剥到同一个根再比，否则那段读成了一格再没人写的栈，构造写进去的 outTangent / 权重成了 0（g3 RFParticles）。
        // 直接以帧基址读/写槽开头（at == span.Offset）已由 ReplaceSlotUses 处理（或因 writtenBack 刻意保留给帧恢复），不再改写。
        fn inside(
            source: &SemanticExpression,
            displacement: &SemanticExpression,
            spans: &[(i32, i64, SemanticExpression, i32)],
            written_back: &HashSet<Slot>,
            definitions: &Definitions,
        ) -> Option<(SemanticExpression, i64)> {
            let root = local_id_of(source)?;
            let at = SemanticConstants::try_int64(displacement)?;
            if let Some(found) = within(spans, written_back, root, at, false) {
                return Some(found);
            }
            let (flattened, shift) = FrameAddresses::try_flatten(source, definitions, None, false);
            let frame = local_id_of(&flattened)?;
            if frame != root {
                within(spans, written_back, frame, at + shift, true)
            } else {
                None
            }
        }

        fn offset(relative: i64, displacement: &SemanticExpression) -> SemanticExpression {
            make_constant_i64(
                relative,
                displacement.ty.clone(),
                displacement.evidence.clone(),
            )
        }

        let mut changed = false;
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            for index in 0..statements.len() {
                let mut next = statements[index].clone();
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    value_count,
                    zero_from,
                } = &next.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                    && arguments.len() >= 2
                {
                    let written = &arguments[arguments.len() - 2];
                    let at = &arguments[arguments.len() - 1];
                    if let Some((target, into)) =
                        inside(written, at, &spans, written_back, definitions)
                    {
                        let target_id = local_id_of(&target);
                        if !arguments[..arguments.len() - 2]
                            .iter()
                            .any(|arg| local_id_of(arg).is_some() && local_id_of(arg) == target_id)
                        {
                            let mut new_arguments = arguments.to_vec();
                            let new_len = new_arguments.len();
                            new_arguments[new_len - 2] = target;
                            new_arguments[new_len - 1] = offset(into, at);
                            next = SemanticStatement {
                                kind: SemanticStatementKind::StoreIntrinsic {
                                    name: name.clone(),
                                    arguments: Arc::from(new_arguments),
                                    access_width: *access_width,
                                    value_count: *value_count,
                                    zero_from: *zero_from,
                                },
                                evidence: next.evidence.clone(),
                            };
                        }
                    }
                }

                let closure = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && matches!(name.as_ref(), "load.unknown" | "load.compound")
                        && arguments.len() == 2
                        && let Some((value, relative)) = inside(
                            &arguments[0],
                            &arguments[1],
                            &spans,
                            written_back,
                            definitions,
                        )
                    {
                        let displacement = arguments[1].clone();
                        return intrinsic_with(
                            &expression,
                            Arc::from(vec![value, offset(relative, &displacement)]),
                        );
                    }
                    expression
                };
                next = SemanticExpressionRewrite::statement(&next, &closure, false);
                if !next.ptr_eq(&statements[index]) {
                    statements[index] = next;
                    changed = true;
                }
            }

            blocks.push(SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }

        if changed {
            AccessPathFolding::with_blocks(method, blocks)
        } else {
            method.clone()
        }
    }

    /// <summary>
    /// 从值类型开头读 w 个字节，读到的正好是一个字段的那些 w：沿首字段一层层往里，每一层嵌套值类型的体积，加上不超过最里面那个叶子的宽度
    /// （读得比叶子窄是这个叶子的低位）。比叶子宽、又不等于哪一层体积的读横跨了好几个字段。
    /// </summary>
    fn leading_field_widths(
        ty: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i64 {
        let mut widths: i64 = 0;
        let mut current = ty.clone();
        for _depth in 0..6 {
            let Some(leading) = lookup.find_instance_field(&current, 0, Some(context)) else {
                return widths;
            };

            if let TypeConstraint::ManagedValue { ty: nested, .. } = &leading.ty {
                if let Some(size) = lookup.unboxed_instance_size(nested, Some(context))
                    && size > 0
                    && size < 64
                {
                    widths |= 1i64 << size;
                }
                current = nested.clone();
                continue;
            }

            let leaf: i32 = match &leading.ty {
                TypeConstraint::ManagedReference { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::ManagedByRef { .. } => 8,
                TypeConstraint::Integer { width: bits, .. } => ((*bits + 7) / 8).max(1),
                TypeConstraint::Float { width: bits, .. } => *bits / 8,
                TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                    TypeConstraint::Integer { width: bits, .. } => ((*bits + 7) / 8).max(1),
                    _ => 0,
                },
                _ => 0,
            };
            let mut width = 1;
            while width <= leaf && width < 64 {
                widths |= 1i64 << width;
                width += 1;
            }
            return widths;
        }

        widths
    }

    fn replace_slot_uses(
        method: &SemanticMethod,
        slots: &IndexMap<Slot, SemanticExpression>,
        written_back: &HashSet<Slot>,
        definitions: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        let mut replaced = 0i32;
        let live: HashSet<Slot> = slots.keys().copied().collect();
        // 每格构造出来的值有多少字节、开头哪几种读宽正好落在一个字段里（量不出的不记）。
        let mut sizes: IndexMap<Slot, SlotLayout> = IndexMap::new();
        for (key, value) in slots.iter() {
            if let TypeConstraint::ManagedValue { ty, .. } = &value.ty
                && let Some(lookup_ref) = lookup
                && let Some(size) =
                    lookup_ref.unboxed_instance_size(ty, Some(&method.method.declaring_type))
                && size > 0
            {
                sizes.insert(
                    *key,
                    SlotLayout {
                        size,
                        one_field_widths: Self::leading_field_widths(
                            ty,
                            lookup_ref,
                            &method.method.declaring_type,
                        ),
                        written_back: written_back.contains(key),
                    },
                );
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            let mut position = 0usize;
            while position < block.statements.len() {
                let statement = block.statements[position].clone();
                if let Some(lookup_ref) = lookup
                    && let Some((zeroed_whole, consumed)) = Self::try_order_independent_zero_run(
                        &block.statements,
                        position,
                        slots,
                        &sizes,
                        lookup_ref,
                        &method.method.declaring_type,
                        definitions,
                    )
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(zeroed_whole.clone()),
                            value: Arc::new(make_default_intrinsic(
                                zeroed_whole.ty.clone(),
                                statement.evidence.clone(),
                            )),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    replaced += consumed;
                    changed = true;
                    position += consumed as usize;
                    continue;
                }

                if let Some(cleared) = Self::is_zero_store(&statement, definitions, slots) {
                    replaced += 1;
                    changed = true;
                    // 整颗清零是 `local = default(T)`（initobj）：紧接着就构造的那条路上它是死写，别的路上它就是这颗值
                    // （GlbBuilder 的 `int? colorAccessor = null; if (colors != null) colorAccessor = new int?(…)`：以前整条删掉，
                    // 没走构造的那条路上 null 丢了，构造被当成唯一的定义代到用处上）。死写留给后面的死局部消除。
                    // 清零常分几条写（20 字节的 Rect?：`stp xzr, xzr` 16 字节 + `str wzr` 4 字节）：紧跟着的几条零写把这颗值的每个字段
                    // 都盖到了，合起来同样是 `local = default(T)`。只删头一条的话没走构造的那条路上这颗值就没有定义
                    // （Mirror ReadRectNullable 的 `reader.ReadBool() ? ReadRect(reader) : default(Rect?)`）。
                    if let SemanticStatementKind::StoreIntrinsic {
                        access_width: width,
                        ..
                    } = &statement.kind
                        && let TypeConstraint::ManagedValue {
                            ty: cleared_type, ..
                        } = &cleared.ty
                        && let Some(lookup_ref) = lookup
                        && let Some(size) = lookup_ref.unboxed_instance_size(
                            cleared_type,
                            Some(&method.method.declaring_type),
                        )
                        && size > 0
                    {
                        let width = *width;
                        let run = if width >= size {
                            0
                        } else {
                            Self::zero_run_covering(
                                &block.statements,
                                position,
                                width,
                                cleared_type,
                                size,
                                lookup_ref,
                                &method.method.declaring_type,
                                definitions,
                            )
                        };
                        if run >= 0 {
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(cleared.clone()),
                                    value: Arc::new(make_default_intrinsic(
                                        cleared.ty.clone(),
                                        statement.evidence.clone(),
                                    )),
                                },
                                evidence: statement.evidence.clone(),
                            });
                            // 一条宽零写（如 16 字节 `stp xzr, xzr` 盖住相邻两个 8 字节 `Nullable<int>` 槽）时，
                            // 其余被整颗覆盖的槽也要同步发出 `local = Default()`，不能只清首槽而把相邻槽的清零静默吃掉。
                            if run == 0
                                && width > size
                                && let Some((zero_frame, zero_offset, zero_width)) =
                                    Self::zero_store_at(&statement, definitions)
                            {
                                let mut ordered: Vec<(&Slot, &SemanticExpression)> =
                                    slots.iter().collect();
                                ordered.sort_by_key(|(k, _)| k.1);
                                for (other_key, other_local) in ordered {
                                    if other_key.0 == zero_frame
                                        && other_key.1 >= zero_offset + size as i64
                                        && sizes
                                            .get(other_key)
                                            .is_some_and(|layout| layout.size > 0)
                                        && other_key.1 + sizes.get(other_key).unwrap().size as i64
                                            <= zero_offset + zero_width as i64
                                    {
                                        statements.push(SemanticStatement {
                                            kind: SemanticStatementKind::Assign {
                                                target: Arc::new((*other_local).clone()),
                                                value: Arc::new(make_default_intrinsic(
                                                    other_local.ty.clone(),
                                                    statement.evidence.clone(),
                                                )),
                                            },
                                            evidence: statement.evidence.clone(),
                                        });
                                    }
                                }
                            }
                            replaced += run;
                            position += run as usize;
                        } else if width > 0 {
                            // 只清了开头一段、后面也没接着清完：那是对这颗值开头几个字节的一次写（`t.a = null`），不是 initobj。
                            // 留着，写成对这颗局部的写（和落在它后面的写同一种写法），哪几个字段由后面按位移、宽度去认。
                            // 注意无位移的 2 参写 `store.compound(0, slot)` 只有 1 个值实参，不能用 `..^2` 把值 0 切掉。
                            if let SemanticStatementKind::StoreIntrinsic {
                                name,
                                arguments,
                                access_width,
                                value_count,
                                zero_from,
                            } = &statement.kind
                            {
                                let has_displacement = arguments.len() >= 3
                                    && SemanticConstants::try_int64(
                                        &arguments[arguments.len() - 1],
                                    )
                                    .is_some();
                                let value_count_args = if has_displacement {
                                    arguments.len() - 2
                                } else {
                                    arguments.len() - 1
                                };
                                let (offset_type, offset_evidence) = if has_displacement {
                                    (
                                        arguments[arguments.len() - 1].ty.clone(),
                                        arguments[arguments.len() - 1].evidence.clone(),
                                    )
                                } else {
                                    (
                                        integer64(statement.evidence.clone()),
                                        statement.evidence.clone(),
                                    )
                                };
                                let mut new_arguments: Vec<SemanticExpression> =
                                    arguments[..value_count_args].to_vec();
                                new_arguments.push(cleared.clone());
                                new_arguments.push(make_constant_i64(
                                    0,
                                    offset_type,
                                    offset_evidence,
                                ));
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::StoreIntrinsic {
                                        name: name.clone(),
                                        arguments: Arc::from(new_arguments),
                                        access_width: *access_width,
                                        value_count: *value_count,
                                        zero_from: *zero_from,
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                            }
                        }
                    }

                    position += 1;
                    continue;
                }

                let next = Self::rewrite_statement(
                    &statement,
                    slots,
                    definitions,
                    &live,
                    &mut replaced,
                    Some(&sizes),
                );
                if next != statement {
                    changed = true;
                }
                statements.push(next);
                position += 1;
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            (method.clone(), replaced)
        } else {
            (
                SemanticReachability::keep_reachable(method, &rewritten),
                replaced,
            )
        }
    }

    /// <summary>
    /// 一格开头那条零写只盖了 <paramref name="covered"/> 个字节（比这颗值窄）：紧跟在后面、写同一个帧基址的零写一条接一条往后盖，
    /// 盖到这颗值的每个字段为止（中间、末尾没盖到的只能是布局里的填充）。给出用掉的后续语句条数；盖不满为 -1。
    /// </summary>
    #[allow(clippy::too_many_arguments)]
    fn zero_run_covering(
        statements: &Arc<[SemanticStatement]>,
        head: usize,
        covered: i32,
        ty: &TypeKey,
        size: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &Definitions,
    ) -> i32 {
        let Some((frame, start, _)) = Self::zero_store_at(&statements[head], definitions) else {
            return -1;
        };

        let mut end = covered as i64;
        let mut used = 0i32;
        loop {
            if end >= size as i64 || head + used as usize + 1 >= statements.len() {
                break;
            }
            let Some((next_frame, next_start, next_width)) =
                Self::zero_store_at(&statements[head + used as usize + 1], definitions)
            else {
                break;
            };
            let at = next_start - start;
            if next_frame != frame || at > end || (at != end && at + next_width as i64 <= end) {
                break;
            }
            end = end.max(at + next_width as i64);
            used += 1;
        }
        if end >= size as i64
            || UnknownStoreFolding::is_padding_range(ty, end, size as i64, lookup, context)
        {
            used
        } else {
            -1
        }
    }

    /// <summary>
    /// 连续的若干条帧上零写（不要求偏移单调递增：LLVM 常按降序如 +48、+16、+0 发 memset）按区间并集恰好覆盖某个已识别值类型槽的
    /// 全部非填充字节时，整体折叠为一条 <c>slot = Default()</c>（initobj）。
    /// </summary>
    fn try_order_independent_zero_run(
        statements: &Arc<[SemanticStatement]>,
        start: usize,
        slots: &IndexMap<Slot, SemanticExpression>,
        sizes: &IndexMap<Slot, SlotLayout>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &Definitions,
    ) -> Option<(SemanticExpression, i32)> {
        let (frame, first_offset, first_width) =
            Self::zero_store_at(&statements[start], definitions)?;

        // 找到包含 firstOffset 的那个值类型槽（每个帧基址下各槽互不相交）。
        let mut slot_key: Slot = (0, 0);
        let mut layout = SlotLayout::default();
        let mut matched: Option<SemanticExpression> = None;
        for (key, local) in slots.iter() {
            if key.0 == frame
                && let Some(candidate_layout) = sizes.get(key)
                && first_offset >= key.1
                && first_offset + first_width as i64 <= key.1 + candidate_layout.size as i64
            {
                slot_key = *key;
                layout = *candidate_layout;
                matched = Some(local.clone());
                break;
            }
        }

        let matched = matched?;
        let TypeConstraint::ManagedValue {
            ty: cleared_type, ..
        } = &matched.ty
        else {
            return None;
        };
        let cleared_type = cleared_type.clone();

        let mut intervals: Vec<(i64, i64)> = vec![(
            first_offset - slot_key.1,
            first_offset - slot_key.1 + first_width as i64,
        )];
        let mut cursor = start + 1;
        loop {
            if cursor >= statements.len() {
                break;
            }
            let Some((next_frame, next_offset, next_width)) =
                Self::zero_store_at(&statements[cursor], definitions)
            else {
                break;
            };
            if next_frame != frame
                || next_offset < slot_key.1
                || next_offset + next_width as i64 > slot_key.1 + layout.size as i64
            {
                break;
            }
            intervals.push((
                next_offset - slot_key.1,
                next_offset - slot_key.1 + next_width as i64,
            ));
            cursor += 1;
        }

        intervals.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut covered: i64 = 0;
        for (seg_start, seg_end) in &intervals {
            if *seg_start > covered
                && !UnknownStoreFolding::is_padding_range(
                    &cleared_type,
                    covered,
                    *seg_start,
                    lookup,
                    context,
                )
            {
                return None;
            }
            if *seg_end > covered {
                covered = *seg_end;
            }
        }

        if covered < layout.size as i64
            && !UnknownStoreFolding::is_padding_range(
                &cleared_type,
                covered,
                layout.size as i64,
                lookup,
                context,
            )
        {
            return None;
        }

        Some((matched, (cursor - start) as i32))
    }

    /// <summary>一条值全是 0 的帧写：写哪个基址局部、从哪个位移起、多宽。</summary>
    fn zero_store_at(
        statement: &SemanticStatement,
        definitions: &Definitions,
    ) -> Option<(i32, i64, i32)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width: width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if *width <= 0 {
            return None;
        }

        let (values, destination, displacement, has_displacement): (
            Vec<&SemanticExpression>,
            Option<&SemanticExpression>,
            Option<&SemanticExpression>,
            bool,
        ) = match (name.as_ref(), arguments.len()) {
            ("store.unknown" | "store.compound", 3) => (
                vec![&arguments[0]],
                Some(&arguments[1]),
                Some(&arguments[2]),
                true,
            ),
            ("store.unknown" | "store.compound", 2) => {
                (vec![&arguments[0]], Some(&arguments[1]), None, false)
            }
            ("store.compound", 4) => (
                vec![&arguments[0], &arguments[1]],
                Some(&arguments[2]),
                Some(&arguments[3]),
                true,
            ),
            _ => (Vec::new(), None, None, false),
        };
        let destination = destination?;
        let mut relative: i64 = 0;
        if values.is_empty()
            || !values.iter().all(|v| Self::is_zero(v))
            || (has_displacement && SemanticConstants::try_int64(displacement.unwrap()).is_none())
        {
            return None;
        }
        if has_displacement {
            relative = SemanticConstants::try_int64(displacement.unwrap()).unwrap_or(0);
        }

        if let Some(frame) = local_id_of(destination) {
            return Some((frame, relative, *width));
        }

        if let Some(slot) = Self::try_slot(&wrap(destination), definitions)
            && !matches!(
                destination.kind,
                SemanticExpressionKind::RuntimeIntrinsic { .. }
            )
        {
            return Some((slot.0, slot.1 + relative, *width));
        }
        None
    }

    fn is_zero_store(
        statement: &SemanticStatement,
        definitions: &Definitions,
        slots: &IndexMap<Slot, SemanticExpression>,
    ) -> Option<SemanticExpression> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }

        let (value, leftover, destination, offset): (
            &SemanticExpression,
            Option<&SemanticExpression>,
            &SemanticExpression,
            i64,
        ) = if matches!(name.as_ref(), "store.unknown" | "store.compound")
            && arguments.len() == 3
            && SemanticConstants::try_int64(&arguments[2]).is_some()
        {
            (
                &arguments[0],
                None,
                &arguments[1],
                SemanticConstants::try_int64(&arguments[2]).unwrap(),
            )
        } else if matches!(name.as_ref(), "store.unknown" | "store.compound")
            && arguments.len() == 2
        {
            (&arguments[0], None, &arguments[1], 0)
        } else if name.as_ref() == "store.compound"
            && arguments.len() == 4
            && SemanticConstants::try_int64(&arguments[3]).is_some()
        {
            (
                &arguments[0],
                Some(&arguments[1]),
                &arguments[2],
                SemanticConstants::try_int64(&arguments[3]).unwrap(),
            )
        } else {
            return None;
        };

        if !Self::is_zero(value) || leftover.is_some_and(|l| !Self::is_zero(l)) {
            return None;
        }

        if let Some(slot) = Self::try_slot(&wrap(destination), definitions)
            && let Some(slot_local) = slots.get(&(slot.0, slot.1 + offset))
        {
            return Some(slot_local.clone());
        }

        if let Some(local) = local_id_of(destination)
            && let Some(local_slot) = slots.get(&(local, offset))
        {
            return Some(local_slot.clone());
        }

        None
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        slots: &IndexMap<Slot, SemanticExpression>,
        definitions: &Definitions,
        live: &HashSet<Slot>,
        replaced: &mut i32,
        sizes: Option<&IndexMap<Slot, SlotLayout>>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::rewrite(
                        target.clone(),
                        slots,
                        definitions,
                        live,
                        replaced,
                        sizes,
                    ),
                    value: Self::rewrite(value.clone(), slots, definitions, live, replaced, sizes),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite(value.clone(), slots, definitions, live, replaced, sizes),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite(
                        value.clone(),
                        slots,
                        definitions,
                        live,
                        replaced,
                        sizes,
                    )),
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
                    arguments: Self::rewrite_all(
                        arguments,
                        slots,
                        definitions,
                        live,
                        replaced,
                        sizes,
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rewrite(
                        condition.clone(),
                        slots,
                        definitions,
                        live,
                        replaced,
                        sizes,
                    ),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_all(
        arguments: &Arc<[SemanticExpression]>,
        slots: &IndexMap<Slot, SemanticExpression>,
        definitions: &Definitions,
        live: &HashSet<Slot>,
        replaced: &mut i32,
        sizes: Option<&IndexMap<Slot, SlotLayout>>,
    ) -> Arc<[SemanticExpression]> {
        let mut builder: Vec<SemanticExpression> = arguments.to_vec();
        for index in 0..builder.len() {
            let item_arc = wrap(&builder[index].clone());
            builder[index] =
                (*Self::rewrite(item_arc, slots, definitions, live, replaced, sizes)).clone();
        }
        Arc::from(builder)
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite(
        expression: Arc<SemanticExpression>,
        slots: &IndexMap<Slot, SemanticExpression>,
        definitions: &Definitions,
        live: &HashSet<Slot>,
        replaced: &mut i32,
        sizes: Option<&IndexMap<Slot, SlotLayout>>,
    ) -> Arc<SemanticExpression> {
        if let Some(slot) = Self::try_slot(&expression, definitions)
            && live.contains(&slot)
            && let Some(local) = slots.get(&slot).cloned()
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name: read_name,
                access_width: read_width,
                arguments: read_arguments,
                ..
            } = &expression.kind
            && matches!(read_name.as_ref(), "load.unknown" | "load.compound")
        {
            // 一条成对宽读（如 16 字节 `ldp x9, x8, [sp, #0x18]` 同时读相邻两个 8 字节 `Nullable<int>` 槽）
            // 比首槽宽，绝不能整颗折叠成首槽的局部（会把第二槽的值静默替换成首槽的高半字段）；留给下面的
            // `load.compound_part` 按 lane 偏移各自落回对应槽。
            if let Some(sizes_ref) = sizes
                && let Some(overread) = sizes_ref.get(&slot)
                && read_name.as_ref() == "load.compound"
                && *read_width > 0
                && overread.size > 0
                && *read_width > overread.size
            {
                return expression.clone();
            }

            // 构造整颗写回了帧格时，读得比这颗值窄、又不是正好一个字段的读（`ldr q0` 读 24 字节 Nullable<DateTimeOffset> 的头 16 字节，
            // 随后 `ldr x8` 读剩下 8 字节，一起拷去实参区）是那格的一截，不是整颗：留成帧读，交给帧变量恢复按字节接回这颗值
            // （StackSlotForwarding 对只被整颗写过的局部同样不前递，见 WholeStoredLocals）。
            if let Some(sizes_ref) = sizes
                && let Some(written) = sizes_ref.get(&slot)
                && written.written_back
                && *read_width > 0
                && *read_width < written.size
                && !(read_name.as_ref() == "load.unknown" && written.reads_one_field(*read_width))
            {
                return expression.clone();
            }

            *replaced += 1;
            // 读得比这颗值窄（`ldr x9, [sp, #256]` 读 16 字节的 NativeArray<int> 的头 8 个字节）：读的是它开头那一段，不是整颗——
            // 和落在后面的读（ReplaceSlotTails）一样写成对这颗局部的读，哪个字段由后面按位移、宽度去认。
            // 成对读（`ldp s9, s10, [plane]`）不算：它总是一条 lane 一条 lane 用的，「这颗值的第 k 条 lane」就是位移 k·宽处的叶子，
            // 后面各趟认的是这个写法；写成「局部开头的一对」的话，HFA 那趟把这一对当整颗定型、字段读那趟又把它收成首字段，两头对不上。
            // 读宽横跨开头好几个字段的也不算（`ldr x8, [sp, #16]` 读 12 字节 {float, float, float} 的头 8 个字节，随后 `str x8, [this]`
            // 连同下一条 4 字节的一起把整颗搬走；`ldr w8` 读 {short, short, short} 的前两个）：那是整颗值的一截，没有哪个字段是它，
            // 写成对开头的读会被按位移收成首字段，后面那个字段就丢了。
            let narrow_one_field = read_name.as_ref() == "load.unknown"
                && sizes.is_some_and(|s| {
                    s.get(&slot).is_some_and(|layout| {
                        *read_width < layout.size && layout.reads_one_field(*read_width)
                    })
                })
                && read_arguments.len() == 2;
            if narrow_one_field {
                let displacement = &read_arguments[1];
                return intrinsic_with(
                    &expression,
                    Arc::from(vec![
                        local.clone(),
                        make_constant_i64(
                            0,
                            displacement.ty.clone(),
                            displacement.evidence.clone(),
                        ),
                    ]),
                );
            }
            return Arc::new(local);
        }

        // 尾声 `ldp x30, x0, [sp, #0x10]` 或相邻多槽 `ldp x9, x8, [sp, #0x18]` 一次读回两格（ARM ARM LDP：第 k 路读 +k·laneStride）：
        // 无论是内联的 `load.compound` 还是单赋值局部承载的 `load.compound` 令牌，第 k 路落在一个整颗装得下的构造槽上时就是那个局部。
        if let Some(sizes_ref) = sizes
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name: part_name,
                access_width: part_width,
                arguments: part_arguments,
                ..
            } = &expression.kind
            && part_name.as_ref() == "load.compound_part"
            && (*part_width == 0 || *part_width == 8)
            && part_arguments.len() == 2
        {
            let pair_host = wrap(&part_arguments[0]);
            let index_expr = &part_arguments[1];
            let derefed_host = SemanticDefinitions::deref(&pair_host, definitions);
            if matches!(&derefed_host.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
                && let Some(lane) = SemanticConstants::try_int64(index_expr)
                && let Some(pair_slot) = Self::try_slot(&derefed_host, definitions)
            {
                let lane_stride: i64 = if *part_width > 0 {
                    *part_width as i64
                } else {
                    8
                };
                let lane_slot: Slot = (pair_slot.0, pair_slot.1 + lane * lane_stride);
                if let (Some(lane_layout), Some(lane_local)) =
                    (sizes_ref.get(&lane_slot), slots.get(&lane_slot))
                    && lane_layout.size > 0
                    && (lane_layout.size as i64) <= lane_stride
                    && live.contains(&lane_slot)
                {
                    *replaced += 1;
                    return Arc::new(lane_local.clone());
                }
            }
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let receiver_next = receiver
                    .as_ref()
                    .map(|r| Self::rewrite(r.clone(), slots, definitions, live, replaced, sizes));
                let arguments_next =
                    Self::rewrite_all(arguments, slots, definitions, live, replaced, sizes);
                if option_arc_ptr_eq(&receiver_next, receiver)
                    && Arc::ptr_eq(&arguments_next, arguments)
                {
                    return expression.clone();
                }
                call_with(&expression, receiver_next, arguments_next)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let arguments_next =
                    Self::rewrite_all(arguments, slots, definitions, live, replaced, sizes);
                if Arc::ptr_eq(&arguments_next, arguments) {
                    return expression.clone();
                }
                intrinsic_with(&expression, arguments_next)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let arguments_next =
                    Self::rewrite_all(arguments, slots, definitions, live, replaced, sizes);
                if Arc::ptr_eq(&arguments_next, arguments) {
                    return expression.clone();
                }
                new_object_with(&expression, arguments_next)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left =
                    Self::rewrite(left.clone(), slots, definitions, live, replaced, sizes);
                let new_right =
                    Self::rewrite(right.clone(), slots, definitions, live, replaced, sizes);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    return expression.clone();
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: new_left,
                        right: new_right,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let next_operand =
                    Self::rewrite(operand.clone(), slots, definitions, live, replaced, sizes);
                if Arc::ptr_eq(&next_operand, operand) {
                    return expression.clone();
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: next_operand,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let next_receiver =
                    Self::rewrite(receiver.clone(), slots, definitions, live, replaced, sizes);
                if Arc::ptr_eq(&next_receiver, receiver) {
                    return expression.clone();
                }
                field_with(&expression, next_receiver)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array =
                    Self::rewrite(array.clone(), slots, definitions, live, replaced, sizes);
                let new_index =
                    Self::rewrite(index.clone(), slots, definitions, live, replaced, sizes);
                let new_second = second
                    .as_ref()
                    .map(|s| Self::rewrite(s.clone(), slots, definitions, live, replaced, sizes));
                let new_extra =
                    Self::rewrite_list(extra_indices, slots, definitions, live, replaced, sizes);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: new_array,
                        index: new_index,
                        second: new_second,
                        extra_indices: new_extra,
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
                    Self::rewrite(length.clone(), slots, definitions, live, replaced, sizes);
                let new_extra =
                    Self::rewrite_list(extra_lengths, slots, definitions, live, replaced, sizes);
                let new_elements =
                    Self::rewrite_list(elements, slots, definitions, live, replaced, sizes);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewArray {
                        element_type: element_type.clone(),
                        length: new_length,
                        extra_lengths: new_extra,
                        elements: new_elements,
                        raw_byte_elements: raw_byte_elements.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            _ => expression.clone(),
        }
    }

    fn rewrite_list(
        items: &Arc<[SemanticExpression]>,
        slots: &IndexMap<Slot, SemanticExpression>,
        definitions: &Definitions,
        live: &HashSet<Slot>,
        replaced: &mut i32,
        sizes: Option<&IndexMap<Slot, SlotLayout>>,
    ) -> Arc<[SemanticExpression]> {
        if items.is_empty() {
            return items.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for i in 0..items.len() {
            let item_arc = wrap(&items[i]);
            let next = Self::rewrite(item_arc.clone(), slots, definitions, live, replaced, sizes);
            if !Arc::ptr_eq(&next, &item_arc) {
                let builder = builder.get_or_insert_with(|| items.to_vec());
                builder[i] = (*next).clone();
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| items.clone())
    }

    /// <summary>
    /// 值类型槽本身就是局部：<c>CallUnknown(".ctor", vector3_, Vector3.forward)</c>
    /// 的 this 不是 <c>sp+N</c>，是那颗 <c>val Nullable</c>。
    /// </summary>
    fn try_bare_value_slot(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Slot> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        if !matches!(derefed.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }
        if let SemanticExpressionKind::Local { id, .. } = &derefed.kind {
            Some((*id, 0))
        } else {
            None
        }
    }

    fn try_slot(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> Option<Slot> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() == 2
            && let Some(loaded) = local_id_of(&arguments[0])
            && let Some(load_offset) = SemanticConstants::try_int64(&arguments[1])
        {
            return Some((loaded, load_offset));
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "+" | "add")
        {
            if let Some(offset) = SemanticConstants::try_int64(left)
                && let Some(right_id) = local_id_of(right)
            {
                return Some((right_id, offset));
            }
            if let Some(offset) = SemanticConstants::try_int64(right)
                && let Some(left_id) = local_id_of(left)
            {
                return Some((left_id, offset));
            }
        }

        None
    }

    fn is_ctor_name(name: Option<&str>) -> bool {
        let Some(name) = name else {
            return false;
        };
        if name.is_empty() {
            return false;
        }
        name == ".ctor"
            || name == "_ctor"
            || name.ends_with(".ctor")
            || name.ends_with("._ctor")
            || name.ends_with("::_ctor")
    }

    fn is_default_like(expression: &Arc<SemanticExpression>) -> bool {
        Self::is_zero(expression)
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized" | "default"))
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
            || matches!(&expression.kind, SemanticExpressionKind::Constant { value: ConstValue::F32(v), .. } if *v == 0.0)
            || matches!(&expression.kind, SemanticExpressionKind::Constant { value: ConstValue::F64(v), .. } if *v == 0.0)
    }

    fn is_metadata_usage(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("metadata.") || name.as_ref().starts_with("got.") || name.as_ref().starts_with("runtime.methodinfo"))
    }

    fn is_hidden_method_info(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("runtime.methodinfo"))
    }

    fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::Enum { ty: key, .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// <summary>
    /// LLVM 栈槽着色 + 尾合并（stack-slot coloring + tail merging）：两条分支各把不同死栈槽地址赋给同一局部
    /// （如 <c>B51: p = sp + 192; B54: p = sp + 208;</c>），汇合块 <c>B</c> 在读 <c>p</c> 之前先无条件
    /// 覆写它（可选零写 <c>store.compound(0, 0, p)</c> + 值类型构造 <c>p..ctor(args)</c>），此后只按该值类型
    /// 读/调其成员且不逃逸、源栈槽也不再被别名读。此时传入的栈槽地址在汇合点已死，直接把该次构造提升为独立值类型局部
    /// <c>T fresh = new T(args)</c>，让死地址 φ 与前序死栈溢出由 DCE / DeadFrameStoreElimination 自然消掉。
    /// </summary>
    pub fn promote_dead_overwrite_stack_phis(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StackValueTypeCtorFoldingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let mut assignments_by_local: IndexMap<i32, Vec<(i32, usize, Arc<SemanticExpression>)>> =
            IndexMap::new();
        for block in &method.blocks {
            for (i, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let Some(id) = local_id_of(target)
                {
                    assignments_by_local
                        .entry(id)
                        .or_default()
                        .push((block.id, i, value.clone()));
                }
            }
        }

        // 候选局部：多赋值局部（φ），且每一次赋值都是本方法栈帧基址 + 常量偏移。
        let mut stack_phi_slots: IndexMap<i32, Vec<Slot>> = IndexMap::new();
        for (local_id, assigns) in assignments_by_local.iter() {
            if assigns.len() < 2 {
                continue;
            }
            let mut arm_slots: Vec<Slot> = Vec::new();
            let mut all_frame_slots = true;
            for (_, _, rhs) in assigns {
                match Self::try_slot(rhs, &definitions) {
                    Some(slot) if Self::is_stack_frame_pointer(slot.0, &definitions, 0) => {
                        arm_slots.push(slot);
                    }
                    _ => {
                        all_frame_slots = false;
                        break;
                    }
                }
            }
            if all_frame_slots {
                stack_phi_slots.insert(*local_id, arm_slots);
            }
        }

        if stack_phi_slots.is_empty() {
            return StackValueTypeCtorFoldingResult { method, folded: 0 };
        }

        let dominators = SemanticDominators::compute(&method);
        let mut next_local = Self::next_local_id(&method);
        let mut folded = 0i32;
        let mut current = method;

        for (phi_id, arm_slots) in stack_phi_slots.clone() {
            let cur_blocks: IndexMap<i32, SemanticBlock> =
                current.blocks.iter().map(|b| (b.id, b.clone())).collect();
            let mut ctor_block: Option<SemanticBlock> = None;
            let mut ctor_idx: usize = 0;
            let mut ctor_type = TypeKey::default();
            let mut ctor_evidence = EvidenceSet::empty();
            let mut ambiguous = false;

            for block in current.blocks.clone() {
                for i in 0..block.statements.len() {
                    if let Some((this_pointer, ty, ev)) =
                        Self::try_ctor_call(&block.statements[i], &current)
                        && local_id_of(&this_pointer) == Some(phi_id)
                    {
                        if ctor_block.is_some() {
                            ambiguous = true;
                            break;
                        }
                        ctor_block = Some(block.clone());
                        ctor_idx = i;
                        ctor_type = ty;
                        ctor_evidence = ev;
                    }
                }
                if ambiguous {
                    break;
                }
            }

            if ambiguous
                || ctor_block.is_none()
                || (lookup.is_some()
                    && lookup
                        .unwrap()
                        .is_value_type(&ctor_type, Some(&current.method.declaring_type))
                        != Some(true))
            {
                continue;
            }
            let ctor_block = ctor_block.unwrap();

            // 收集 ctorBlock 里紧邻 ctorIdx 之前的纯零初始化写，以及校验全方法内 phiId 的全部非定义出现。
            let mut zero_store_indices: HashSet<usize> = HashSet::new();
            let mut safe = true;
            for i in 0..ctor_idx {
                let stmt = &ctor_block.statements[i];
                if !Self::mentions_local(stmt, phi_id) {
                    continue;
                }
                if Self::is_zero_init_store_to_local(stmt, phi_id) {
                    zero_store_indices.insert(i);
                    continue;
                }
                safe = false;
                break;
            }

            if !safe {
                continue;
            }

            // 确认全方法内所有对 phiId 的读都严格位于 ctorIdx 之后（本块后段或被 ctorBlock 支配且期间无重定义的块），
            // 且只作 ctorType 的安全值接收者/字段访问或整颗 load.compound，绝不以裸指针逃逸。
            for block in current.blocks.clone() {
                for i in 0..block.statements.len() {
                    let stmt = block.statements[i].clone();
                    if block.id == ctor_block.id
                        && (i == ctor_idx || zero_store_indices.contains(&i))
                    {
                        continue;
                    }

                    // phiId 自己的定义语句 `p = sp + off`：右值不应再提到 phiId。
                    if let SemanticStatementKind::Assign {
                        target,
                        value: assigned_val,
                    } = &stmt.kind
                        && local_id_of(target) == Some(phi_id)
                    {
                        if Self::expr_mentions_local(assigned_val, phi_id) {
                            safe = false;
                            break;
                        }
                        // 若在 ctorBlock 支配的块里又重定义了 phiId，保守放弃。
                        if dominators.dominates(ctor_block.id, block.id) {
                            safe = false;
                            break;
                        }
                        continue;
                    }

                    if !Self::mentions_local(&stmt, phi_id) {
                        continue;
                    }

                    let after_ctor = (block.id == ctor_block.id && i > ctor_idx)
                        || (block.id != ctor_block.id
                            && dominators.dominates(ctor_block.id, block.id));
                    if !after_ctor
                        || !Self::all_uses_of_local_are_safe_value_reads(&stmt, phi_id, &ctor_type)
                    {
                        safe = false;
                        break;
                    }
                }
                if !safe {
                    break;
                }
            }

            if !safe {
                continue;
            }

            // 确认从 ctorBlock 的 ctorIdx 之后出发的可达块里没有对源栈槽基址的别名访问。
            let frame_bases: HashSet<i32> = arm_slots.iter().map(|s| s.0).collect();
            if Self::frame_base_mentioned_after(&cur_blocks, &ctor_block, ctor_idx, &frame_bases) {
                continue;
            }

            let ctor_stmt = ctor_block.statements[ctor_idx].clone();
            let raw_arguments = Self::ctor_arguments(&ctor_stmt, &definitions);
            let arguments = Self::peel_leading_aggregate(&raw_arguments, lookup);
            let constructed = Self::with_arguments(&ctor_type, &arguments);
            let fresh = make_local(
                next_local,
                TypeConstraint::ManagedValue {
                    ty: constructed.clone(),
                    evidence: ctor_evidence.clone(),
                },
                ctor_evidence.clone(),
            );
            next_local += 1;
            let created = make_new_object(
                constructed,
                arguments.clone(),
                fresh.ty.clone(),
                ctor_evidence.clone(),
                Self::ctor_parameter_types(&ctor_stmt, arguments.len()),
            );

            let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in current.blocks.clone() {
                let mut builder: Vec<SemanticStatement> = Vec::new();
                let mut block_changed = false;
                for i in 0..block.statements.len() {
                    let stmt = block.statements[i].clone();
                    if block.id == ctor_block.id && zero_store_indices.contains(&i) {
                        block_changed = true;
                        continue;
                    }

                    if block.id == ctor_block.id && i == ctor_idx {
                        builder.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(fresh.clone()),
                                value: created.clone(),
                            },
                            evidence: ctor_evidence.clone(),
                        });
                        block_changed = true;
                        continue;
                    }

                    let after_ctor = (block.id == ctor_block.id && i > ctor_idx)
                        || (block.id != ctor_block.id
                            && dominators.dominates(ctor_block.id, block.id));
                    if after_ctor && Self::mentions_local(&stmt, phi_id) {
                        let fresh_for_map = fresh.clone();
                        let replaced = SemanticExpressionMap::map_statement(
                            &stmt,
                            &|expr: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                                if matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "load.compound" && arguments.len() == 1 && local_id_of(&arguments[0]) == Some(phi_id))
                                {
                                    return Arc::new(fresh_for_map.clone());
                                }
                                if local_id_of(&expr) == Some(phi_id) {
                                    return Arc::new(fresh_for_map.clone());
                                }
                                expr
                            },
                        );
                        builder.push(replaced);
                        block_changed = true;
                        continue;
                    }

                    builder.push(stmt);
                }

                if block_changed {
                    rewritten_blocks.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            builder,
                            block.exception_successors.clone(),
                        ),
                    );
                }
            }

            if !rewritten_blocks.is_empty() {
                current = SemanticReachability::keep_reachable(&current, &rewritten_blocks);
                folded += 1;
            }
        }

        StackValueTypeCtorFoldingResult {
            method: current,
            folded,
        }
    }

    fn is_stack_frame_pointer(local_id: i32, defs: &Definitions, depth: i32) -> bool {
        if depth > 4 {
            return false;
        }
        let Some(def) = defs.get(&local_id) else {
            return false;
        };
        match &def.kind {
            SemanticExpressionKind::Unknown { reason, .. } => reason.as_ref().contains("sp#"),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "+" | "sub" | "add")
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                (matches!(&left.kind, SemanticExpressionKind::Unknown { reason, .. } if reason.as_ref().contains("sp#")))
                    || (matches!(&left.kind, SemanticExpressionKind::Local { .. })
                        && local_id_of(left)
                            .is_some_and(|id| Self::is_stack_frame_pointer(id, defs, depth + 1)))
            }
            SemanticExpressionKind::Local { .. } => {
                local_id_of(def).is_some_and(|id| Self::is_stack_frame_pointer(id, defs, depth + 1))
            }
            _ => false,
        }
    }

    fn is_zero_init_store_to_local(stmt: &SemanticStatement, local_id: i32) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &stmt.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "store.compound" | "store.unknown") || arguments.len() < 2 {
            return false;
        }
        local_id_of(&arguments[arguments.len() - 1]) == Some(local_id)
            && arguments[..arguments.len() - 1]
                .iter()
                .all(|a| Self::is_zero(a))
    }

    fn mentions_local(stmt: &SemanticStatement, local_id: i32) -> bool {
        SemanticExpressionWalk::all_statement(stmt)
            .iter()
            .any(|e| local_id_of(e) == Some(local_id))
    }

    fn expr_mentions_local(expr: &Arc<SemanticExpression>, local_id: i32) -> bool {
        SemanticExpressionWalk::all(Some(expr))
            .iter()
            .any(|e| local_id_of(e) == Some(local_id))
    }

    fn all_uses_of_local_are_safe_value_reads(
        stmt: &SemanticStatement,
        local_id: i32,
        expected_type: &TypeKey,
    ) -> bool {
        // NOTE(port): C# 用本趟 walk 收集 safeUses 的 Arc 身份集合、再走一遍核对；
        // Rust 侧 slice 实参是值，跨次 walk 的包装 Arc 不是同一分配，改为单趟父级标记遍历，
        // 每个 Local(phi) 只有作为安全 Call 接收者 / 非静态 Field 接收者 / load.compound 单实参时才算安全。
        let mut stack: Vec<(Arc<SemanticExpression>, bool)> = SemanticExpressionWalk::roots(stmt)
            .into_iter()
            .map(|r| (r, false))
            .collect();
        while let Some((expr, safe_receiver)) = stack.pop() {
            if local_id_of(&expr) == Some(local_id) && !safe_receiver {
                return false;
            }
            let children = SemanticExpressionWalk::children(&expr);
            let mut flags = vec![false; children.len()];
            match &expr.kind {
                SemanticExpressionKind::Call {
                    method: Some(call_method),
                    receiver: Some(_),
                    ..
                } if TypeKey::same_definition(&call_method.declaring_type, expected_type) => {
                    if !flags.is_empty() {
                        flags[0] = true;
                    }
                }
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(_),
                    ..
                } => {
                    if !flags.is_empty() {
                        flags[0] = true;
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "load.compound" && arguments.len() == 1 => {
                    if !flags.is_empty() {
                        flags[0] = true;
                    }
                }
                _ => {}
            }
            for (child, flag) in children.into_iter().zip(flags).rev() {
                stack.push((child, flag));
            }
        }
        true
    }

    fn frame_base_mentioned_after(
        blocks: &IndexMap<i32, SemanticBlock>,
        start_block: &SemanticBlock,
        after_index: usize,
        frame_bases: &HashSet<i32>,
    ) -> bool {
        for i in (after_index + 1)..start_block.statements.len() {
            if SemanticExpressionWalk::all_statement(&start_block.statements[i])
                .iter()
                .any(|e| local_id_of(e).is_some_and(|id| frame_bases.contains(&id)))
            {
                return true;
            }
        }

        let mut seen: HashSet<i32> = HashSet::new();
        let mut work: Vec<i32> = SemanticReachability::successors(start_block);
        while let Some(bid) = work.pop() {
            if !seen.insert(bid) {
                continue;
            }
            let Some(blk) = blocks.get(&bid) else {
                continue;
            };
            for stmt in blk.statements.iter() {
                if SemanticExpressionWalk::all_statement(stmt)
                    .iter()
                    .any(|e| local_id_of(e).is_some_and(|id| frame_bases.contains(&id)))
                {
                    return true;
                }
            }
            for succ in SemanticReachability::successors(blk) {
                work.push(succ);
            }
        }

        false
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = -1i32;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        max = max.max(*id);
                    }
                }
            }
        }
        max + 1
    }
}

/// NOTE(port): `FactDbVirtualDispatchResolver.TryParseUsageName` 本地镜像（同
/// `array_empty_folding.rs` / `semantic_call_names.rs`）。
fn try_parse_usage_name(name: &str) -> Option<(String, String, String)> {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_usage_name(name)
}
