//! Port of `Khymics.Decompiler/Semantics/LateReceiverTyping.cs` (1,604 lines).
//!
//! 晚一拍的**宿主类型恢复**：`load.unknown/load.compound/store.*` 这些残留访存的接收者
//! 在降层时"没有托管类型"，但语义 IR 完整之后，顺着**到达定义**往回走往往能走到一个有类型的
//! 来源（形参 / 调用结果 / 已解析的字段 / 数组元素），沿途把常量位移累加起来，就能用字段表
//! 把这条访存取成真正的成员访问。与 lane 折叠同一个道理：判据不变，只是放到信息最全的时刻再跑一次。
//! 判据只有"接收者的类型 + 位移 + 字段表"，与脚本、类型名、Unity 版本无关。
//!
//! NOTE(port)：
//! - C# 的镜像级容器登记口 `IContainerElementSink.ObserveContainerElement` 在 Rust
//!   `IInstanceFieldLookup` 只有读面 `container_element_type_of`，没有观察槽：
//!   读方照查，写方登记无处落（跳过，见 `collect_container_element_types`）。
//! - C# `SemanticDefinitions.Reaching(...) ?? Deref(...)` 的 `??` 在 C# 侧实际是死支
//!   （Reaching 无定义时原样返回局部本身），Rust `reaching` 同样原样返回，故只用 reaching。
//! - C# `ReferenceEquals` 判同一节点处（如同一条语句里 load 的定义基址），Rust 的
//!   子节点是值装箱、Walk 新建 Arc，改用结构相等（同语句内等价）。

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::array_addressing::ArrayAddressing;
use super::instance_offset_fields::InstanceOffsetFields;
use super::runtime_structure_queries::RuntimeStructureQueries;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, IStaticFieldLookup};
use super::unknown_store_folding::UnknownStoreFolding;
use super::writeback_folding::{ADDRESS_WRITEBACK, STORE_WRITEBACK};

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

/// 读绝对/相对地址、且第一个实参是基址的族（C# `LoadNames`）。
const LOAD_NAMES: [&str; 3] = ["load.unknown", "load.compound", "load.compound_part"];
/// 第一个实参是**值**、第二个才是基址的族（C# `StoreNames`）。
const STORE_NAMES: [&str; 3] = ["store.unknown", "store.compound", "store.compound_part"];

/// 诊断计数（`IL2CPP_TRACE_RESIDUE=1` 时打印）。C# 是静态字段 + Interlocked。
static S_CANDIDATES: AtomicI32 = AtomicI32::new(0);
static S_TYPED_OWNERS: AtomicI32 = AtomicI32::new(0);
static S_FIELD_MISSES: AtomicI32 = AtomicI32::new(0);
static S_TERMINAL_REPORTED: AtomicI32 = AtomicI32::new(0);
static S_OFFSET_SPACE_HITS: AtomicI32 = AtomicI32::new(0);
static S_CONTAINER_READS: AtomicI32 = AtomicI32::new(0);
static S_CONTAINER_OBSERVES: AtomicI32 = AtomicI32::new(0);

fn trace_residue() -> bool {
    crate::cached_env!("IL2CPP_TRACE_RESIDUE") == Some("1")
}

pub struct LateReceiverTypingResult {
    pub method: SemanticMethod,
    pub typed: i32,
}

/// 晚一拍的宿主类型恢复：残留访存的接收者顺到达定义走到有类型来源后收成字段。
pub struct LateReceiverTyping;

/// C# `ReceiverContext`（141–153）：一处语句改写现场的只读事实包。
struct ReceiverContext<'a> {
    method: &'a SemanticMethod,
    block: &'a SemanticBlock,
    statement_index: usize,
    definitions: &'a Definitions,
    lookup: &'a dyn IInstanceFieldLookup,
    object_header_size: i64,
    element_types: &'a IndexMap<i32, TypeConstraint>,
    static_fields: Option<i64>,
    static_lookup: Option<&'a dyn IStaticFieldLookup>,
    carried: &'a IndexMap<i32, TypeConstraint>,
    memory_bases: &'a HashSet<i32>,
}

impl LateReceiverTyping {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        object_header_size: i64,
        static_fields: Option<i64>,
        static_lookup: Option<&dyn IStaticFieldLookup>,
    ) -> SemanticMethod {
        apply_full(
            method,
            lookup,
            object_header_size,
            static_fields,
            static_lookup,
        )
        .method
    }
}

pub fn apply_result(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
    object_header_size: i64,
) -> LateReceiverTypingResult {
    // NOTE(port)：本 landed 签名没有静态存储面（static_fields/static_lookup），
    // 静态字段读分支只能在 `LateReceiverTyping::apply` 的全签名下生效。
    apply_full(method, lookup, object_header_size, None, None)
}

/// C# `Apply`（114–139）：8 轮不动点；方法引用不变（本趟没有任何块变化）即停。
fn apply_full(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
    object_header_size: i64,
    static_fields: Option<i64>,
    static_lookup: Option<&dyn IStaticFieldLookup>,
) -> LateReceiverTypingResult {
    let Some(lookup) = lookup else {
        return LateReceiverTypingResult { method, typed: 0 };
    };
    let mut current = method;
    let mut total = 0i32;
    // 命名一次就把字段类型交回被加载的值，下一跳才能查自己的字段表。类型只增不减，轮数有上限。
    for _round in 0..8 {
        let (next, typed, changed) = apply_once(
            current.clone(),
            lookup,
            object_header_size,
            static_fields,
            static_lookup,
        );
        total += typed;
        current = next;
        if !changed {
            break;
        }
    }
    LateReceiverTypingResult {
        method: current,
        typed: total,
    }
}

/// C# `ApplyOnce`（46–112）。第三个返回值是"有块被改写"（对应 C# 的方法引用变化）。
fn apply_once(
    method: SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
    object_header_size: i64,
    static_fields: Option<i64>,
    static_lookup: Option<&dyn IStaticFieldLookup>,
) -> (SemanticMethod, i32, bool) {
    let definitions = SemanticDefinitions::collect_seeing_through_copies(&method);
    let element_types = collect_container_element_types(&method, lookup);
    let carried = carry_address_types(&method, Some(lookup));
    let memory_bases = memory_base_locals(&method);
    let mut typed = 0i32;
    if trace_residue() {
        eprintln!(
            "[late-owner] 累计 候选={} 有类型宿主={} 字段未命中={} 容器登记={} 容器定型={}",
            S_CANDIDATES.load(Ordering::SeqCst),
            S_TYPED_OWNERS.load(Ordering::SeqCst),
            S_FIELD_MISSES.load(Ordering::SeqCst),
            S_CONTAINER_OBSERVES.load(Ordering::SeqCst),
            S_CONTAINER_READS.load(Ordering::SeqCst),
        );
    }

    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for index in 0..block.statements.len() {
            let statement = &block.statements[index];
            let context = ReceiverContext {
                method: &method,
                block,
                statement_index: index,
                definitions: &definitions,
                lookup,
                object_header_size,
                element_types: &element_types,
                static_fields,
                static_lookup,
                carried: &carried,
                memory_bases: &memory_bases,
            };
            let next = rewrite_statement(statement, &context, &mut typed);
            changed |= next != *statement;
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

    if rewritten.is_empty() {
        (method, 0, false)
    } else {
        (
            SemanticReachability::keep_reachable(&method, &rewritten),
            typed,
            true,
        )
    }
}

/// C# `CollectContainerElementTypes`（162–252）：
/// 同方法内对同一个容器变量的所有写入的实参类型；只有一个类型时给出它，出现分歧或没有写入就不给（不许猜）。
/// 只有本方法自己分配、又没交给别的调用的容器，里面装的才全是这里写进去的。
fn collect_container_element_types(
    method: &SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
) -> IndexMap<i32, TypeConstraint> {
    let mut written: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                // 下面单独处理 Expression+Call 形（C# 第③支）。
                collect_container_call_write(statement, &mut written);
                continue;
            };
            let SemanticExpressionKind::ArrayElement {
                array: array_target,
                ..
            } = &target.kind
            else {
                continue;
            };
            // ① **数组元素赋值**：写入值的类型就是元素类型的事实。
            if matches!(
                &value.ty,
                TypeConstraint::ManagedReference { ty: Some(_), .. }
            ) {
                // 数组元素写入：对镜像级 sink 登记容器元素类型（C# `ObserveContainerElement`）。
                if let SemanticExpressionKind::Field { key, .. } = &array_target.kind {
                    lookup.observe_container_element(key, &value.ty);
                    S_CONTAINER_OBSERVES.fetch_add(1, Ordering::SeqCst);
                }
                if let SemanticExpressionKind::Local { id, .. } = &array_target.kind {
                    record_element(&mut written, *id, value.ty.clone());
                }
                continue;
            }
            // 同一颗数组里写进过别的东西：元素不全是那一种引用。null 不算。
            if let SemanticExpressionKind::Local { id, .. } = &array_target.kind
                && !is_null_constant(value)
            {
                written.insert(*id, None);
            }
        }
    }

    // 只有本方法自己分配、又没交给别的调用的容器，里面装的才全是这里写进去的：
    // 形参 / 字段 / 调用结果里的容器在别处已经装过东西，不能按这里的写定型。
    let created = created_local_containers(method);
    let mut agreed: IndexMap<i32, TypeConstraint> = IndexMap::new();
    for (id, ty) in written {
        if let Some(ty) = ty
            && created.contains(&id)
        {
            agreed.insert(id, ty);
        }
    }
    agreed
}

/// C# `CollectContainerElementTypes` 第③支：容器成员调用写入（Add / set_Item / Enqueue / Push）。
fn collect_container_call_write(
    statement: &SemanticStatement,
    written: &mut IndexMap<i32, Option<TypeConstraint>>,
) {
    let SemanticStatementKind::Expression { value } = &statement.kind else {
        return;
    };
    let SemanticExpressionKind::Call {
        receiver: Some(receiver),
        display_name,
        arguments,
        ..
    } = &value.kind
    else {
        return;
    };
    let SemanticExpressionKind::Local {
        id: receiver_id, ..
    } = &receiver.kind
    else {
        return;
    };
    if !matches!(
        display_name.as_ref(),
        "Add" | "set_Item" | "Enqueue" | "Push"
    ) || arguments.is_empty()
    {
        return;
    }
    // `set_Item(key, value)` 取最后一个实参；`Add(value)` 取唯一实参。
    // 写进去的不是有类型的引用（装箱的值、整数、null 除外）：这个容器里不只一种元素。
    let last = &arguments[arguments.len() - 1];
    if matches!(
        &last.ty,
        TypeConstraint::ManagedReference { ty: Some(_), .. }
    ) {
        record_element(written, *receiver_id, last.ty.clone());
    } else if !is_null_constant(last) {
        written.insert(*receiver_id, None);
    }
}

/// C# `CreatedLocalContainers`（257–283）：
/// 只赋值一次、定义是本方法里的分配，而且除了读写元素的那几个成员之外没被交给任何调用的局部容器。
fn created_local_containers(method: &SemanticMethod) -> HashSet<i32> {
    let definitions = SemanticDefinitions::collect(method);
    let mut created: HashSet<i32> = definitions
        .iter()
        .filter(|(_, v)| {
            matches!(
                v.kind,
                SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::NewArray { .. }
            )
        })
        .map(|(id, _)| *id)
        .collect();
    const ELEMENT_MEMBERS: [&str; 17] = [
        "Add",
        "set_Item",
        "get_Item",
        "Enqueue",
        "Push",
        "Dequeue",
        "Pop",
        "Peek",
        "Contains",
        "ContainsKey",
        "Remove",
        "get_Count",
        "Clear",
        "TryGetValue",
        "IndexOf",
        "Insert",
        "RemoveAt",
    ];
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for node in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::Call {
                    receiver,
                    display_name,
                    arguments,
                    ..
                } = &node.kind
                else {
                    continue;
                };
                for argument in arguments.iter() {
                    if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                        created.remove(id);
                    }
                }
                // 注：C# 白名单还有 "ToArray"（共 18 个）。
                let is_element_member = ELEMENT_MEMBERS.contains(&display_name.as_ref())
                    || display_name.as_ref() == "ToArray";
                if let Some(receiver) = receiver
                    && let SemanticExpressionKind::Local {
                        id: receiver_id, ..
                    } = &receiver.kind
                    && !is_element_member
                {
                    created.remove(receiver_id);
                }
            }
        }
    }
    created
}

/// C# `IsNullConstant`（286）：空引用：常量 null，或引用类型上的常量 0。
fn is_null_constant(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || (matches!(&expression.ty, TypeConstraint::ManagedReference { .. })
        && matches!(expression.kind, SemanticExpressionKind::Constant { .. })
        && SemanticConstants::try_int64(expression) == Some(0))
}

/// C# `RecordElement`（293）：一致就记，出现第二种类型就作废。
fn record_element(
    written: &mut IndexMap<i32, Option<TypeConstraint>>,
    id: i32,
    stored: TypeConstraint,
) {
    if let Some(existing) = written.get(&id) {
        if existing.is_none() || !same_shape(existing.as_ref().expect("checked above"), &stored) {
            written.insert(id, None);
        }
        return;
    }
    written.insert(id, Some(stored));
}

/// C# `RewriteStatement`（311–363）。
fn rewrite_statement(
    statement: &SemanticStatement,
    context: &ReceiverContext,
    typed: &mut i32,
) -> SemanticStatement {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: rewrite(target.clone(), context, typed),
                value: rewrite(value.clone(), context, typed),
            },
            statement.evidence.clone(),
        ),
        // 写：目标是内存，必须**在语句层**换成赋值（在表达式层换会把这次写弄丢）。
        SemanticStatementKind::Expression { value } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if STORE_NAMES.contains(&name.as_ref())) =>
        {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                unreachable!()
            };
            let store_args: Vec<Arc<SemanticExpression>> =
                arguments.iter().map(|a| Arc::new(a.clone())).collect();
            if let Some((store_base, store_offset, store_value_index)) = try_split(name, value)
                && store_value_index >= 0
                && (store_value_index as usize) < store_args.len()
                && let Some(target) = try_memory_access(
                    &store_base,
                    store_offset,
                    context,
                    access_bytes(value, &store_args[store_value_index as usize]),
                    false,
                    Some(store_args[store_value_index as usize].ty.clone()),
                )
            {
                *typed += 1;
                return SemanticStatement::new(
                    SemanticStatementKind::Assign {
                        target,
                        value: rewrite(
                            store_args[store_value_index as usize].clone(),
                            context,
                            typed,
                        ),
                    },
                    statement.evidence.clone(),
                );
            }
            SemanticStatement::new(
                SemanticStatementKind::Expression {
                    value: rewrite(value.clone(), context, typed),
                },
                statement.evidence.clone(),
            )
        }
        SemanticStatementKind::Expression { value } => SemanticStatement::new(
            SemanticStatementKind::Expression {
                value: rewrite(value.clone(), context, typed),
            },
            statement.evidence.clone(),
        ),
        SemanticStatementKind::Return {
            value: Some(returned),
        } => SemanticStatement::new(
            SemanticStatementKind::Return {
                value: Some(rewrite(returned.clone(), context, typed)),
            },
            statement.evidence.clone(),
        ),
        SemanticStatementKind::Throw {
            value: thrown,
            runtime_raised,
            is_rethrow,
        } => SemanticStatement::new(
            SemanticStatementKind::Throw {
                value: rewrite(thrown.clone(), context, typed),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            statement.evidence.clone(),
        ),
        // 分支条件里的读和别处一样：以前这一种语句不走，循环条件里的残留留到最后。
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => SemanticStatement::new(
            SemanticStatementKind::ConditionalBranch {
                condition: rewrite(condition.clone(), context, typed),
                true_block: *true_block,
                false_block: *false_block,
            },
            statement.evidence.clone(),
        ),
        _ => statement.clone(),
    }
}

/// C# `Rewrite`（365–550）：先把顺地址链补上类型的局部改回地址类型，再逐层重建，
/// 最后处理数组元素读 / 容器元素读 / 残留读收成成员访问。
fn rewrite(
    expression: Arc<SemanticExpression>,
    context: &ReceiverContext,
    typed: &mut i32,
) -> Arc<SemanticExpression> {
    let mut expression = expression;
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && let Some(carried_type) = context.carried.get(id)
        && matches!(
            expression.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
        )
    {
        let mut local = (*expression).clone();
        local.ty = carried_type.clone();
        expression = Arc::new(local);
    }

    let rebuilt: Arc<SemanticExpression> = match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            // 地址运算里加上非零位移的 `klass->static_fields` 是静态存储的地址，不当 0 号静态字段的值收。
            let new_left = if matches!(operator.as_ref(), "+" | "-")
                && try_constant(right).is_some_and(|d| d != 0)
                && reads_static_storage_base(left, context)
            {
                left.clone()
            } else {
                rewrite(left.clone(), context, typed)
            };
            let new_right = if operator.as_ref() == "+"
                && try_constant(left).is_some_and(|d| d != 0)
                && reads_static_storage_base(right, context)
            {
                right.clone()
            } else {
                rewrite(right.clone(), context, typed)
            };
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
            let new_operand = rewrite(operand.clone(), context, typed);
            // 外面已是同型的强转时不再套第二层（容器读的强转）。
            if operator.as_ref() == "cast"
                && let SemanticExpressionKind::Unary {
                    operator: inner_op,
                    operand: wrapped,
                } = &new_operand.kind
                && inner_op.as_ref() == "cast"
                && same_shape(&new_operand.ty, &expression.ty)
            {
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: wrapped.clone(),
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ))
            } else {
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: new_operand,
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ))
            }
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
        } if !arguments.is_empty() => {
            let mut new_args: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
            for (index, argument) in arguments.iter().enumerate() {
                let argument_arc = Arc::new(argument.clone());
                // 读的基址正好是代进来的 `klass->static_fields`：不当 0 号静态字段的值收。
                let other_index = 1usize.saturating_sub(index.min(1));
                let skip_static = (index == 0 && LOAD_NAMES.contains(&name.as_ref())
                    || (name.as_ref() == "ptr.add"
                        && arguments.len() == 2
                        && try_constant(&arguments[other_index]).is_some_and(|d| d != 0)))
                    && reads_static_storage_base(&argument_arc, context);
                new_args.push(if skip_static {
                    argument.clone()
                } else {
                    (*rewrite(argument_arc, context, typed)).clone()
                });
            }
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(new_args),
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
            let new_args: Vec<SemanticExpression> = arguments
                .iter()
                .map(|a| (*rewrite(Arc::new(a.clone()), context, typed)).clone())
                .collect();
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| rewrite(r.clone(), context, typed)),
                    arguments: Arc::from(new_args),
                    dispatch: *dispatch,
                    parameter_types: parameter_types.clone(),
                    structure_return: structure_return
                        .as_ref()
                        .map(|s| rewrite(s.clone(), context, typed)),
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
        SemanticExpressionKind::Field {
            key,
            receiver: Some(field_receiver),
            is_static,
        } => Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: key.clone(),
                receiver: Some(rewrite(field_receiver.clone(), context, typed)),
                is_static: *is_static,
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        )),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => Arc::new(SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array: rewrite(array.clone(), context, typed),
                index: rewrite(index.clone(), context, typed),
                second: second.as_ref().map(|s| rewrite(s.clone(), context, typed)),
                // NOTE(port)：C# ArrayElement 无 extra_indices（3+ 维），Rust 面另有一截；一并重建，避免丢读。
                extra_indices: Arc::from(
                    extra_indices
                        .iter()
                        .map(|e| (*rewrite(Arc::new(e.clone()), context, typed)).clone())
                        .collect::<Vec<_>>(),
                ),
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        )),
        SemanticExpressionKind::NewArray { .. } => {
            let count = std::cell::Cell::new(*typed);
            let mapped = SemanticExpression::map_operands(&expression, &|operand| {
                let mut t = count.get();
                let rewritten = rewrite(operand, context, &mut t);
                count.set(t);
                rewritten
            });
            *typed = count.get();
            mapped
        }
        SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } => {
            let new_args: Vec<SemanticExpression> = arguments
                .iter()
                .map(|a| (*rewrite(Arc::new(a.clone()), context, typed)).clone())
                .collect();
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Arc::from(new_args),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ))
        }
        _ => expression.clone(),
    };

    // 数组元素读：`arr[i]` 的元素类型按同方法的写入点定型（`object[]` 这类容器）。
    if let SemanticExpressionKind::ArrayElement { array, .. } = &rebuilt.kind
        && let SemanticExpressionKind::Local { id, .. } = &array.kind
        && let Some(array_element_type) = context.element_types.get(id)
        && !same_shape(&rebuilt.ty, array_element_type)
    {
        *typed += 1;
        let mut copy = (*rebuilt).clone();
        copy.ty = array_element_type.clone();
        return Arc::new(copy);
    }

    // **容器元素类型（镜像级）**：容器是字段时，用全镜像的写入实参类型定型。
    if let SemanticExpressionKind::Call {
        receiver: Some(receiver),
        display_name,
        ..
    } = &rebuilt.kind
        && display_name.as_ref() == "get_Item"
        && let SemanticExpressionKind::Field { key, .. } = &receiver.kind
        && let Some(field_element_type) = context.lookup.container_element_type_of(key)
        && !same_shape(&rebuilt.ty, &field_element_type)
    {
        *typed += 1;
        S_CONTAINER_READS.fetch_add(1, Ordering::SeqCst);
        let mut copy = (*rebuilt).clone();
        copy.ty = field_element_type;
        return Arc::new(copy);
    }

    // **容器元素类型**：`container[i]`（`get_Item`）的元素类型按同方法的写入点定型。
    if let SemanticExpressionKind::Call {
        receiver: Some(receiver),
        display_name,
        ..
    } = &rebuilt.kind
        && display_name.as_ref() == "get_Item"
        && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
        && let Some(element_type) = context.element_types.get(id).cloned()
        && !same_shape(&rebuilt.ty, &element_type)
    {
        *typed += 1;
        // 声明返回是 object 的容器（Hashtable、ArrayList 的索引器）：类型落在外面一层显式转换上，
        // 不改调用本身——改了，发射端就当 `(BoneInfo)hashtable[key]` 的强转多余删掉，编不过。
        if matches!(&rebuilt.ty, TypeConstraint::ManagedReference { ty: Some(k), .. }
            if k.namespace.as_ref() == "System" && k.name.as_ref() == "Object")
        {
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: rebuilt.clone(),
                },
                element_type,
                rebuilt.evidence.clone(),
            ));
        }
        let mut copy = (*rebuilt).clone();
        copy.ty = element_type;
        return Arc::new(copy);
    }

    // **只处理读**：写的目标是内存，改写它必须发生在语句层。在表达式层把 `store.*` 换成成员表达式会把这次写直接弄丢。
    let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &rebuilt.kind else {
        return rebuilt;
    };
    if !LOAD_NAMES.contains(&name.as_ref()) {
        return rebuilt;
    }
    let Some((base_expression, offset, _)) = try_split(name, &rebuilt) else {
        return rebuilt;
    };

    S_CANDIDATES.fetch_add(1, Ordering::SeqCst);
    let load_width = if name.as_ref() == "load.compound" {
        access_bytes(&rebuilt, &rebuilt).max(16)
    } else {
        access_bytes(&rebuilt, &rebuilt)
    };
    if let Some(access) = try_memory_access(
        &base_expression,
        offset,
        context,
        load_width,
        name.as_ref() == "load.compound",
        Some(rebuilt.ty.clone()),
    ) {
        // 读：直接换成成员访问；写：把值那一侧接上（目标 = 成员）。
        *typed += 1;
        return access;
    }
    rebuilt
}

/// C# `RegisterOffsetAddress`（556）：寄存器位移的地址合成。
fn register_offset_address(
    base_address: &Arc<SemanticExpression>,
    offset: &SemanticExpression,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from("+"),
            left: base_address.clone(),
            right: Arc::new(offset.clone()),
        },
        base_address.ty.clone(),
        evidence.clone(),
    ))
}

/// C# `TrySplit`（562–609）：拆成"基址 + 位移 + 值实参下标"。
/// 位移取不到就按 0 处理；基址取不到就放弃（两个实参都没有明确含义时不许猜）。
fn try_split(
    name: &str,
    intrinsic: &SemanticExpression,
) -> Option<(Arc<SemanticExpression>, i64, i32)> {
    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &intrinsic.kind else {
        return None;
    };
    if LOAD_NAMES.contains(&name) && !arguments.is_empty() {
        let mut base: Arc<SemanticExpression> = Arc::new(arguments[0].clone());
        let mut offset: i64 = 0;
        if arguments.len() >= 2
            && let Some(delta) = try_constant(&arguments[arguments.len() - 1])
        {
            offset = delta;
        } else if arguments.len() == 2 {
            // 寄存器位移（`ldr q1, [x10, x11, lsl #4]`）：地址是两者之和，不是位移 0。
            base = register_offset_address(&base, &arguments[1], &intrinsic.evidence);
        }
        return Some((base, offset, -1));
    }
    if STORE_NAMES.contains(&name) && arguments.len() >= 2 {
        let mut base: Arc<SemanticExpression> = Arc::new(arguments[1].clone());
        let mut offset: i64 = 0;
        if arguments.len() >= 3
            && let Some(delta) = try_constant(&arguments[2])
        {
            offset = delta;
        } else if name == "store.unknown" && arguments.len() == 3 {
            // 只有单值写的第三个实参一定是位移；store.compound 的三实参形也可能是一对值加底座。
            base = register_offset_address(&base, &arguments[2], &intrinsic.evidence);
        }
        return Some((base, offset, 0));
    }
    None
}

/// C# `CarryAddressTypes`（616–728）：
/// 顺到达定义往回走，把常量位移累加，直到撞上一个**有托管类型**的来源；
/// 基址加下标的结果在降层时往往还是 64 位整数，类型补上之后把这个结果收回地址类型。
/// 两侧都是地址时不传。多赋值局部的乐观结果再逐处验证，不一致就撤销到不动点。
fn carry_address_types(
    method: &SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> IndexMap<i32, TypeConstraint> {
    let mut carried: IndexMap<i32, TypeConstraint> = IndexMap::new();
    let mut changed = true;
    let mut round = 0;
    while changed && round < 8 {
        changed = false;
        round += 1;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                if !matches!(
                    target.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                ) {
                    continue;
                }
                let Some(address) = address_carried_by(value, &carried, 0) else {
                    continue;
                };
                if let Some(existing) = carried.get(id)
                    && same_shape(existing, &address)
                {
                    continue;
                }
                carried.insert(*id, address);
                changed = true;
            }
        }
    }

    // 一个局部有好几处赋值时，它的类型是所有赋值的公共类型：乐观先记，这里逐处验证，
    // 有一处带不出、或带出的不是同一个类型就撤销（迭代到不动点）。
    let mut all: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                all.entry(*id).or_default().push(value.clone());
            }
        }
    }
    let multi: HashSet<i32> = all
        .iter()
        .filter(|(_, values)| values.len() > 1)
        .map(|(id, _)| *id)
        .collect();
    let multi_values: IndexMap<i32, Vec<Arc<SemanticExpression>>> = all
        .iter()
        .filter(|(_, values)| values.len() > 1)
        .map(|(id, values)| (*id, values.clone()))
        .collect();
    let context_type = method.method.declaring_type.clone();

    let mut removed = true;
    while removed {
        removed = false;
        for (id, values) in &multi_values {
            let Some(assumed) = carried.get(id).cloned() else {
                continue;
            };
            let inconsistent =
                values
                    .iter()
                    .any(|value| match address_carried_by(value, &carried, 0) {
                        Some(address) => !same_shape(&address, &assumed),
                        None => !reads_a_web_field(
                            value,
                            &assumed,
                            0,
                            lookup,
                            &all,
                            &multi,
                            &carried,
                            &context_type,
                        ),
                    });
            if inconsistent {
                carried.shift_remove(id);
                removed = true;
            }
        }
    }

    carried
}

/// C# `CarryAddressTypes` 内的局部函数 `AddressRoot`（658–681）：
/// 地址式解回「已定型的局部 + 常量位移」。
fn address_root(
    address: &Arc<SemanticExpression>,
    depth: i32,
    all: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    multi: &HashSet<i32>,
    carried: &IndexMap<i32, TypeConstraint>,
) -> Option<(i32, i64)> {
    if depth > 8 {
        return None;
    }
    match &address.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add") => {
            if let Some(right_const) = try_constant(right) {
                return address_root(left, depth + 1, all, multi, carried)
                    .map(|(root, off)| (root, off + right_const));
            }
            if let Some(left_const) = try_constant(left) {
                return address_root(right, depth + 1, all, multi, carried)
                    .map(|(root, off)| (root, off + left_const));
            }
            None
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ptr.add" | "arm64.add" | ADDRESS_WRITEBACK)
            && arguments.len() == 2 =>
        {
            let advanced = try_constant(&arguments[1])?;
            address_root(
                &Arc::new(arguments[0].clone()),
                depth + 1,
                all,
                multi,
                carried,
            )
            .map(|(root, off)| (root, off + advanced))
        }
        SemanticExpressionKind::Local { id, .. }
            if multi.contains(id) && carried.contains_key(id) =>
        {
            Some((*id, 0))
        }
        SemanticExpressionKind::Local { id, .. } => match all.get(id) {
            Some(single) if single.len() == 1 => {
                address_root(&single[0], depth + 1, all, multi, carried)
            }
            _ => None,
        },
        _ => None,
    }
}

/// C# `CarryAddressTypes` 内的局部函数 `ReadsAWebField`（683–709）：
/// 带不出类型的那处若是从假设已定型的局部按常量位移读出来的引用字段，也算一致。
#[allow(clippy::too_many_arguments)]
fn reads_a_web_field(
    value: &Arc<SemanticExpression>,
    assumed: &TypeConstraint,
    depth: i32,
    lookup: Option<&dyn IInstanceFieldLookup>,
    all: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    multi: &HashSet<i32>,
    carried: &IndexMap<i32, TypeConstraint>,
    context_type: &TypeKey,
) -> bool {
    if depth > 4 {
        return false;
    }
    let Some(lookup) = lookup else {
        return false;
    };
    // 同 C# `OwnerType(new Unknown("", null, assumed, evidence))`
    let Some(wanted) = owner_type_of_constraint(assumed) else {
        return false;
    };
    match &value.kind {
        SemanticExpressionKind::Local { id, .. } => match all.get(id) {
            Some(single) if single.len() == 1 => reads_a_web_field(
                &single[0],
                assumed,
                depth + 1,
                Some(lookup),
                all,
                multi,
                carried,
                context_type,
            ),
            _ => false,
        },
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.unknown" => {
            let root = if arguments.len() == 1 {
                address_root(&Arc::new(arguments[0].clone()), 0, all, multi, carried)
            } else if arguments.len() == 2
                && let Some(at) = try_constant(&arguments[1])
            {
                address_root(&Arc::new(arguments[0].clone()), 0, all, multi, carried)
                    .map(|(r, o)| (r, o + at))
            } else {
                None
            };
            let Some((root_id, offset)) = root else {
                return false;
            };
            let Some(root_type) = carried.get(&root_id) else {
                return false;
            };
            let Some(owner) = owner_type_of_constraint(root_type) else {
                return false;
            };
            let Some(binding) = lookup.find_instance_field(&owner, offset, Some(context_type))
            else {
                return false;
            };
            matches!(&binding.ty, TypeConstraint::ManagedReference { ty: Some(field_type), .. }
                if TypeKey::same_definition(field_type, &wanted)
                    || lookup.is_assignable_to(field_type, &wanted, Some(context_type)) == Some(true))
        }
        _ => false,
    }
}

/// C# `AddressCarriedBy`（730–774）。
fn address_carried_by(
    expression: &Arc<SemanticExpression>,
    carried: &IndexMap<i32, TypeConstraint>,
    depth: i32,
) -> Option<TypeConstraint> {
    if depth > 8 {
        return None;
    }
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => {
            if let Some(known) = carried.get(id) {
                return Some(known.clone());
            }
            _carried_typed(expression)
        }
        SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Field { .. }
        | SemanticExpressionKind::ArrayElement { .. } => _carried_typed(expression),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add") => {
            carry_additive(left, right, carried, depth + 1)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "-" | "sub") => {
            let minuend = address_carried_by(left, carried, depth + 1)?;
            if address_carried_by(right, carried, depth + 1).is_some() {
                None
            } else {
                carry_with_offset(minuend, right)
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
            carry_additive(
                &Arc::new(arguments[0].clone()),
                &Arc::new(arguments[1].clone()),
                carried,
                depth + 1,
            )
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ptr.subtract" | "arm64.sub") && arguments.len() == 2 => {
            let base = Arc::new(arguments[0].clone());
            let displacement = Arc::new(arguments[1].clone());
            let address = address_carried_by(&base, carried, depth + 1)?;
            if address_carried_by(&displacement, carried, depth + 1).is_some() {
                None
            } else {
                carry_with_offset(address, &displacement)
            }
        }
        _ => None,
    }
}

/// `AddressCarriedBy` 的第②支：Local/Parameter/Field/ArrayElement 且类型是有键的托管引用/byref。
fn _carried_typed(expression: &Arc<SemanticExpression>) -> Option<TypeConstraint> {
    match &expression.ty {
        TypeConstraint::ManagedReference { ty: Some(_), .. }
        | TypeConstraint::ManagedByRef { ty: Some(_), .. } => Some(expression.ty.clone()),
        _ => None,
    }
}

/// C# `CarryAdditive`（776–795）。
fn carry_additive(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    carried: &IndexMap<i32, TypeConstraint>,
    depth: i32,
) -> Option<TypeConstraint> {
    let left_addr = address_carried_by(left, carried, depth);
    let right_addr = address_carried_by(right, carried, depth);
    if left_addr.is_some() && right_addr.is_none() {
        return carry_with_offset(left_addr.expect("checked above"), right);
    }
    if right_addr.is_some() && left_addr.is_none() {
        return carry_with_offset(right_addr.expect("checked above"), left);
    }
    None
}

/// C# `CarryWithOffset`（803–816）：
/// 给托管引用加上非零或变量字节偏移得到的是对象内部指针，绝不是位移 0 的托管引用；只有零偏移才允许保留。
fn carry_with_offset(
    address: TypeConstraint,
    offset: &SemanticExpression,
) -> Option<TypeConstraint> {
    if try_constant(offset) == Some(0) {
        return Some(address);
    }
    if matches!(address, TypeConstraint::ManagedReference { .. }) {
        return None;
    }
    Some(address)
}

/// C# `TryMemoryAccess`（822–899）：
/// 字段表认的是对象起点加常量位移；数组元素槽（字段表走不到）在类型补齐之后再认一次。
fn try_memory_access(
    address: &Arc<SemanticExpression>,
    offset: i64,
    context: &ReceiverContext,
    width: i32,
    reject_narrow_scalar: bool,
    access_type: Option<TypeConstraint>,
) -> Option<Arc<SemanticExpression>> {
    if let Some(owner) = try_resolve_owner(address, offset, context, width, reject_narrow_scalar) {
        return Some(owner);
    }

    let declaring = context.method.method.declaring_type.clone();
    let (array, index, field_offset, element_type) = ArrayAddressing::try_slot(
        address,
        offset,
        context.definitions,
        Some(context.lookup),
        Some(&declaring),
        None,
    )?;

    let slot = Arc::new(SemanticExpression::new(
        SemanticExpressionKind::ArrayElement {
            array: Arc::new(array.clone()),
            index: Arc::new(index),
            second: None,
            extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
        },
        element_type.clone(),
        address.evidence.clone(),
    ));
    if field_offset == 0 {
        if reject_narrow_scalar
            && width > 0
            && let Some(elem_bytes) =
                RuntimeStructureQueries::value_byte_size(&element_type, context.lookup, &declaring)
            && elem_bytes > 0
            && elem_bytes < width
        {
            return None;
        }
        if matches!(&array.ty, TypeConstraint::NativePointer { .. })
            && !pointer_scalar_category_agrees(&element_type, access_type.as_ref())
        {
            return None;
        }
        return Some(slot);
    }

    if let Some(element_key) = ArrayAddressing::element_key(&element_type)
        && let Some(field) = InstanceOffsetFields::resolve(
            &element_key,
            field_offset,
            &slot,
            context.lookup,
            Some(&declaring),
            &address.evidence,
            None,
        )
    {
        if reject_narrow_scalar
            && width > 0
            && let Some(field_bytes) =
                RuntimeStructureQueries::value_byte_size(&field.ty, context.lookup, &declaring)
            && field_bytes > 0
            && field_bytes < width
        {
            return None;
        }
        if matches!(&array.ty, TypeConstraint::NativePointer { .. })
            && !pointer_scalar_category_agrees(&field.ty, access_type.as_ref())
        {
            return None;
        }
        return Some(Arc::new(field));
    }
    None
}

/// C# `PointerScalarCategoryAgrees`（901–908）。
fn pointer_scalar_category_agrees(
    element_type: &TypeConstraint,
    access_type: Option<&TypeConstraint>,
) -> bool {
    match (element_type, access_type) {
        (
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. },
            Some(TypeConstraint::Float { .. }),
        ) => false,
        (
            TypeConstraint::Float { .. },
            Some(TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }),
        ) => false,
        (
            TypeConstraint::Integer { .. }
            | TypeConstraint::Enum { .. }
            | TypeConstraint::Float { .. },
            Some(TypeConstraint::ManagedValue { .. }),
        ) => false,
        _ => true,
    }
}

/// C# `TryResolveOwner`（913–1167）：
/// 顺到达定义累加位移走到有类型的来源（形参 / 调用 / 已解析字段 / 数组元素 / 值类型局部），
/// 再按字段表把访存取成成员访问；静态字段读走 metadata.type 基址那条。
fn try_resolve_owner(
    expression: &Arc<SemanticExpression>,
    offset: i64,
    context: &ReceiverContext,
    width: i32,
    reject_narrow_scalar: bool,
) -> Option<Arc<SemanticExpression>> {
    let mut current: Arc<SemanticExpression> = expression.clone();
    let mut total: i64 = offset;
    let mut visited: HashSet<i32> = HashSet::new();
    let mut holder: Option<Arc<SemanticExpression>> = None;
    let mut holds_current: Option<Arc<SemanticExpression>> = None;

    for _depth in 0..6 {
        // 位移：`base + const` / `ptr.add(base, const)`
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "+" | "add")
            && let Some(delta) = try_constant(right)
        {
            total += delta;
            current = left.clone();
            continue;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "ptr.add" | "arm64.add")
            && arguments.len() >= 2
            && let Some(added) = try_constant(&arguments[1])
        {
            total += added;
            current = Arc::new(arguments[0].clone());
            continue;
        }
        // 减法 / 换边的 ptr.add / 写回形态：同样把位移累加进来
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "-" | "sub")
            && let Some(minus) = try_constant(right)
        {
            total -= minus;
            current = left.clone();
            continue;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "ptr.add" | "arm64.add")
            && arguments.len() >= 2
            && let Some(swapped_delta) = try_constant(&arguments[0])
        {
            total += swapped_delta;
            current = Arc::new(arguments[1].clone());
            continue;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), STORE_WRITEBACK | ADDRESS_WRITEBACK)
            && arguments.len() >= 2
            && let Some(writeback_delta) = try_constant(&arguments[1])
        {
            total += writeback_delta;
            current = Arc::new(arguments[0].clone());
            continue;
        }

        let SemanticExpressionKind::Local { id: local_id, .. } = &current.kind else {
            break;
        };
        let local_id = *local_id;
        if !visited.insert(local_id) {
            break;
        }
        let local_arc = current.clone();
        let reaching = SemanticDefinitions::reaching(
            &local_arc,
            context.method,
            context.block,
            context.statement_index,
            None,
        );
        if Arc::ptr_eq(&reaching, &local_arc) {
            // 汇合局部仅提取公共宿主类型用于解析字段，绝不能把接收者替换成第一条分支的 RHS（否则静默丢弃 else 分支）。
            if let Some(phi_owner) = uniform_phi_owner(context, &local_arc) {
                holder = Some(local_arc.clone());
                let holds = local_with_ref_type(&local_arc, phi_owner);
                holds_current = Some(holds.clone());
                current = holds;
                break;
            }
            let web_owner = pointer_web_owner(context, local_id);
            if trace_residue() {
                eprintln!(
                    "[late-owner] 指针网 #{local_id} → {} off={total}",
                    web_owner
                        .as_ref()
                        .map(|k| k.name.to_string())
                        .unwrap_or_else(|| "无".to_string())
                );
            }
            if let Some(found) = web_owner {
                holder = Some(local_arc.clone());
                let holds = local_with_ref_type(&local_arc, found);
                holds_current = Some(holds.clone());
                current = holds;
            }
            break;
        }

        holder = Some(local_arc.clone());
        holds_current = Some(reaching.clone());
        current = reaching;
        // 两臂同型的选择（`e = flag ? a.NextInAEL : a.PrevInAEL`）：宿主是两臂的公共类型。
        if matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ssa.select")
            && owner_type(&current).is_none()
            && let Some(selected) = select_owner(&current, context)
        {
            let holds = local_with_ref_type(&local_arc, selected);
            holds_current = Some(holds.clone());
            current = holds;
            break;
        }
    }

    // **静态字段读**：`adrp/add` 拿到 TypeInfo 之后按 `static_fields + k` 读，
    // 基址是 usage 解析出来的类型（`metadata.type:T`）+ 偏移 ≥ static_fields。
    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
        && name.starts_with("metadata.type:")
        && let Some(static_owner) =
            RuntimeStructureQueries::type_info_owner(&current, context.definitions)
        && let Some(static_fields) = context.static_fields
    {
        let static_offset = total - static_fields;
        if static_offset >= 0
            && !(static_offset == 0 && defines_a_memory_base(expression, offset, context))
            && let Some(static_lookup) = context.static_lookup
            && let Some(static_binding) =
                static_lookup.find_static_field(&static_owner, static_offset)
        {
            return Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: static_binding.key,
                    receiver: None,
                    is_static: true,
                },
                static_binding.ty,
                expression.evidence.clone(),
            )));
        }
    }

    // 走到一个有类型的来源才有意义：形参 / 调用 / 已解析字段 / 数组元素 / 值类型局部。
    let owner = owner_type(&current).or_else(|| call_return_owner(&current, context));
    let Some(owner_key) = owner else {
        if trace_residue() && S_TERMINAL_REPORTED.fetch_add(1, Ordering::SeqCst) < 24 {
            let kind = match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.to_string(),
                SemanticExpressionKind::Call {
                    method,
                    display_name,
                    ..
                } => format!(
                    "Call:{}.{}",
                    method
                        .as_ref()
                        .map(|m| m.declaring_type.name.to_string())
                        .unwrap_or_else(|| "?".to_string()),
                    display_name
                ),
                SemanticExpressionKind::Local { .. } => "Local".to_string(),
                SemanticExpressionKind::Parameter { .. } => "Parameter".to_string(),
                SemanticExpressionKind::Field { .. } => "Field".to_string(),
                SemanticExpressionKind::ArrayElement { .. } => "ArrayElement".to_string(),
                SemanticExpressionKind::Binary { .. } => "Binary".to_string(),
                SemanticExpressionKind::Unary { .. } => "Unary".to_string(),
                SemanticExpressionKind::Constant { .. } => "Constant".to_string(),
                SemanticExpressionKind::NewObject { .. } => "NewObject".to_string(),
                SemanticExpressionKind::NewArray { .. } => "NewArray".to_string(),
                SemanticExpressionKind::Unknown { .. } => "Unknown".to_string(),
                _ => "Other".to_string(),
            };
            eprintln!(
                "[late-owner] 链停在 {kind} type={}",
                current.ty.variant_name()
            );
        }
        return None;
    };

    S_TYPED_OWNERS.fetch_add(1, Ordering::SeqCst);
    let context_type = context.method.method.declaring_type.clone();
    // 来源是一次调用（`x = e.Current; x.f`）：接收者是接住它的局部。没有接收者的实例字段写出来就成了 this 的字段。
    let receiver = extract_receiver(&current)
        .or_else(|| {
            if holds_current
                .as_ref()
                .is_some_and(|h| Arc::ptr_eq(h, &current))
            {
                holder.clone()
            } else {
                None
            }
        })
        .or_else(|| {
            if Arc::ptr_eq(&current, expression) {
                Some(current.clone())
            } else {
                None
            }
        });

    // 落在值类型字段里面（如 Clipper TEdge.Curr 是 IntPoint，`[e, #0x28]` 是 Curr.Y）：按同一套实例布局往里钻。
    if let Some(receiver_arc) = &receiver
        && context
            .lookup
            .find_instance_field(&owner_key, total, Some(&context_type))
            .is_none()
        && let Some(nested_field) = InstanceOffsetFields::resolve(
            &owner_key,
            total,
            receiver_arc,
            context.lookup,
            Some(&context_type),
            &expression.evidence,
            None,
        )
    {
        return Some(narrow_to_access(
            Arc::new(nested_field),
            width,
            context,
            &expression.evidence,
        ));
    }

    let mut field = context
        .lookup
        .find_instance_field(&owner_key, total, Some(&context_type));
    if field.is_none() {
        // **偏移口径**：直接查不到时按对象头宽度试一次；只有未知/原生指针/byref 才允许按 +header 试探，
        // 托管引用始终指向 Il2CppObject 对象头，绝非 `&obj.fields[0]` 内部指针。
        let header = context.object_header_size;
        let shifted = if header > 0
            && total >= header
            && !matches!(&current.ty, TypeConstraint::ManagedReference { .. })
        {
            context
                .lookup
                .find_instance_field(&owner_key, total + header, Some(&context_type))
        } else {
            None
        };
        if let Some(shifted_field) = shifted {
            S_OFFSET_SPACE_HITS.fetch_add(1, Ordering::SeqCst);
            field = Some(shifted_field);
        } else {
            S_FIELD_MISSES.fetch_add(1, Ordering::SeqCst);
            if trace_residue() {
                for shift in [16i64, -16] {
                    if total + shift >= 0
                        && let Some(probe) = context.lookup.find_instance_field(
                            &owner_key,
                            total + shift,
                            Some(&context_type),
                        )
                    {
                        eprintln!(
                            "[late-owner] 偏移口径命中 owner={} off={total} ⇒ {}（{shift:+}）字段={}",
                            owner_key.name,
                            total + shift,
                            probe.key.name
                        );
                        break;
                    }
                }
                eprintln!(
                    "[late-owner] 字段表未命中 owner={} off={total}",
                    owner_key.name
                );
            }
            return None;
        }
    }
    let field = field.expect("checked above");

    let Some(receiver) = receiver else {
        return None;
    };

    // 宽 SIMD 复合读（load.compound，16/32 字节）不得被降格成更窄的标量字段，否则静默丢弃高位字节。
    if reject_narrow_scalar
        && width > 0
        && scalar_field_bytes(&field.ty) > 0
        && scalar_field_bytes(&field.ty) < width
    {
        return None;
    }

    Some(narrow_to_access(
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: field.key,
                receiver: Some(receiver),
                is_static: false,
            },
            field.ty,
            expression.evidence.clone(),
        )),
        width,
        context,
        &expression.evidence,
    ))
}

/// C# `ScalarFieldBytes`（1169–1176）。
fn scalar_field_bytes(ty: &TypeConstraint) -> i32 {
    match ty {
        TypeConstraint::Integer { width: bits, .. } => (bits / 8).max(1),
        TypeConstraint::Float { width: bits, .. } => bits / 8,
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer { width: bits, .. } => (bits / 8).max(1),
            _ => 0,
        },
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
        _ => 0,
    }
}

/// C# `NarrowToAccess`（1182–1202）：
/// 读写的宽度比解出来的值类型字段窄时，读写的是它位移 0、同宽的那个叶子字段（逐层往下钻）。
fn narrow_to_access(
    field: Arc<SemanticExpression>,
    width: i32,
    context: &ReceiverContext,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    let mut current = field;
    let context_type = context.method.method.declaring_type.clone();
    for _depth in 0..6 {
        if width <= 0 {
            break;
        }
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &current.ty else {
            break;
        };
        if context
            .lookup
            .is_value_type(value_type, Some(&context_type))
            != Some(true)
        {
            break;
        }
        let Some(size) = context
            .lookup
            .unboxed_instance_size(value_type, Some(&context_type))
        else {
            break;
        };
        if size <= width {
            break;
        }
        let Some(leaf) = InstanceOffsetFields::resolve(
            value_type,
            0,
            &current,
            context.lookup,
            Some(&context_type),
            evidence,
            None,
        ) else {
            break;
        };
        let is_value_leaf = matches!(&leaf.kind, SemanticExpressionKind::Field { key, .. }
            if key.name.as_ref() == "value__");
        if is_value_leaf || !matches!(&leaf.kind, SemanticExpressionKind::Field { .. }) {
            break;
        }
        current = Arc::new(leaf);
    }
    current
}

/// C# `AccessBytes`（1205–1214）：
/// 一次读写的字节数：指令记下的访问宽度，否则按值的类型；说不清为 0。
fn access_bytes(access: &SemanticExpression, value: &SemanticExpression) -> i32 {
    if let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &access.kind
        && *access_width > 0
    {
        return *access_width;
    }
    match &value.ty {
        TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => width / 8,
        TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => width / 8,
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
        _ => 0,
    }
}

/// C# `IsInteriorAddress`（1217–1221）：对象内部某个非零偏移的地址。
fn is_interior_address(expression: &Arc<SemanticExpression>) -> bool {
    let binary_interior = matches!(&expression.kind, SemanticExpressionKind::Binary { operator, left, right }
        if matches!(operator.as_ref(), "+" | "-")
            && ((try_constant(left).is_some_and(|v| v != 0))
                || try_constant(right).is_some_and(|v| v != 0)));
    let intrinsic_interior = matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if matches!(name.as_ref(), "ptr.add" | "ptr.sub" | ADDRESS_WRITEBACK)
            && arguments.iter().any(|a| try_constant(a).is_some_and(|v| v != 0)));
    binary_interior || intrinsic_interior
}

/// C# `UniformPhiOwner`（1227–1291）：
/// 汇合的各前驱宿主类型相同，或沿继承收成同一个更基的类型。
/// 仅返回公共 TypeKey，绝不返回某一条前驱的表达式样本（避免静默丢弃其他分支）。
fn uniform_phi_owner(
    context: &ReceiverContext,
    local: &Arc<SemanticExpression>,
) -> Option<TypeKey> {
    let SemanticExpressionKind::Local { id: local_id, .. } = &local.kind else {
        return None;
    };
    let local_id = *local_id;
    let context_type = context.method.method.declaring_type.clone();
    let mut sample: Option<Arc<SemanticExpression>> = None;
    let mut joined: Option<TypeKey> = None;
    let mut saw = false;
    for block in &context.method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if *id != local_id {
                continue;
            }
            let derefed_value = SemanticDefinitions::deref(value, context.definitions);
            let owner =
                owner_type(&derefed_value).or_else(|| call_return_owner(&derefed_value, context));
            let Some(owner) = owner else {
                return None;
            };
            // 各路是同一对象里不同偏移的地址（&this.a / &this.b 汇进一个寄存器）：只有各路地址完全相同才合并。
            if let Some(sample_value) = &sample
                && (is_interior_address(&derefed_value)
                    || is_interior_address(&SemanticDefinitions::deref(
                        sample_value,
                        context.definitions,
                    )))
                && !SemanticDefinitions::structurally_equal(
                    &derefed_value,
                    &SemanticDefinitions::deref(sample_value, context.definitions),
                )
            {
                return None;
            }
            saw = true;
            let Some(so_far) = &joined else {
                joined = Some(owner.clone());
                sample = Some(value.clone());
                continue;
            };
            if *so_far == owner {
                continue;
            }
            if context
                .lookup
                .is_assignable_to(&owner, so_far, Some(&context_type))
                == Some(true)
            {
                continue;
            }
            if context
                .lookup
                .is_assignable_to(so_far, &owner, Some(&context_type))
                == Some(true)
            {
                joined = Some(owner);
                sample = Some(value.clone());
                continue;
            }
            return None;
        }
    }
    if saw { joined } else { None }
}

/// C# `SelectOwner`（1294–1319）：选择的两臂都有宿主类型且可以收成同一个时那就是选择的宿主。
fn select_owner(select: &Arc<SemanticExpression>, context: &ReceiverContext) -> Option<TypeKey> {
    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &select.kind else {
        return None;
    };
    if arguments.len() != 3 {
        return None;
    }
    let arm_owner = |arm: &SemanticExpression| -> Option<TypeKey> {
        let arm_arc = Arc::new(arm.clone());
        let source = SemanticDefinitions::deref(&arm_arc, context.definitions);
        owner_type(&source)
            .or_else(|| call_return_owner(&source, context))
            .or_else(|| {
                if let SemanticExpressionKind::Local { id, .. } = &arm.kind {
                    pointer_web_owner(context, *id)
                } else {
                    None
                }
            })
    };
    let left = arm_owner(&arguments[1])?;
    let right = arm_owner(&arguments[2])?;
    if TypeKey::same_definition(&left, &right)
        || context.lookup.is_assignable_to(
            &right,
            &left,
            Some(&context.method.method.declaring_type),
        ) == Some(true)
    {
        Some(left)
    } else if context.lookup.is_assignable_to(
        &left,
        &right,
        Some(&context.method.method.declaring_type),
    ) == Some(true)
    {
        Some(right)
    } else {
        None
    }
}

/// C# `PointerWebOwner`（1328–1457）：
/// 循环里的指针追逐乐观解：网外来的路求公共宿主 T，再验证网里每一次读在 T 上都正好是一个引用字段。
fn pointer_web_owner(context: &ReceiverContext, root: i32) -> Option<TypeKey> {
    let mut assignments: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &context.method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assignments.entry(*id).or_default().push(value.clone());
            }
        }
    }

    let mut web: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = VecDeque::from([root]).into_iter().collect();
    // 用栈深度优先（同 C# Stack）；Vec 作栈尾部进出。
    let mut external: Vec<TypeKey> = Vec::new();
    let mut self_loads: Vec<i64> = Vec::new();
    while let Some(id) = pending.pop() {
        if !web.insert(id) {
            continue;
        }
        if web.len() > 16 {
            return None;
        }
        let Some(values) = assignments.get(&id) else {
            return None;
        };
        for value in values.clone() {
            if !classify_web_value(
                &value,
                0,
                &assignments,
                context,
                &mut pending,
                &mut external,
                &mut self_loads,
            ) {
                return None;
            }
        }
    }

    if external.is_empty() {
        return None;
    }
    let mut joined = external[0].clone();
    for owner in external.iter().skip(1) {
        if TypeKey::same_definition(&joined, owner)
            || context.lookup.is_assignable_to(
                owner,
                &joined,
                Some(&context.method.method.declaring_type),
            ) == Some(true)
        {
            continue;
        }
        if context.lookup.is_assignable_to(
            &joined,
            owner,
            Some(&context.method.method.declaring_type),
        ) == Some(true)
        {
            joined = owner.clone();
            continue;
        }
        return None;
    }

    let context_type = context.method.method.declaring_type.clone();
    for offset in &self_loads {
        let Some(binding) =
            context
                .lookup
                .find_instance_field(&joined, *offset, Some(&context_type))
        else {
            return None;
        };
        let TypeConstraint::ManagedReference {
            ty: Some(field_type),
            ..
        } = &binding.ty
        else {
            return None;
        };
        if !TypeKey::same_definition(field_type, &joined)
            && context
                .lookup
                .is_assignable_to(field_type, &joined, Some(&context_type))
                != Some(true)
        {
            return None;
        }
    }
    Some(joined)
}

/// C# `PointerWebOwner.Classify`（1371–1402）。
fn classify_web_value(
    value: &Arc<SemanticExpression>,
    depth: i32,
    assignments: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    context: &ReceiverContext,
    pending: &mut Vec<i32>,
    external: &mut Vec<TypeKey>,
    self_loads: &mut Vec<i64>,
) -> bool {
    if depth > 4 {
        return false;
    }
    match &value.kind {
        SemanticExpressionKind::Local { id, .. }
            if assignments.contains_key(id) && owner_type(value).is_none() =>
        {
            pending.push(*id);
            return true;
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
            let when_true = Arc::new(arguments[1].clone());
            let when_false = Arc::new(arguments[2].clone());
            return classify_web_value(
                &when_true,
                depth + 1,
                assignments,
                context,
                pending,
                external,
                self_loads,
            ) && classify_web_value(
                &when_false,
                depth + 1,
                assignments,
                context,
                pending,
                external,
                self_loads,
            );
        }
        _ => {}
    }
    if let Some((basis, at)) = web_load(value, assignments) {
        pending.push(basis);
        self_loads.push(at);
        return true;
    }
    let source = SemanticDefinitions::deref(value, context.definitions);
    let Some(owner) = owner_type(&source).or_else(|| call_return_owner(&source, context)) else {
        return false;
    };
    external.push(owner);
    true
}

/// C# `PointerWebOwner.WebLoad`（1405–1422）：
/// 读的基址是一个没有类型的局部（打开的网内局部）按常量位移 `load.unknown`。
fn web_load(
    value: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> Option<(i32, i64)> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return None;
    };
    if name.as_ref() != "load.unknown" {
        return None;
    }
    if arguments.len() == 2
        && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
        && owner_type(&arguments[0]).is_none()
        && assignments.contains_key(id)
        && let Some(offset) = try_constant(&arguments[1])
    {
        return Some((*id, offset));
    }
    if arguments.len() == 1
        && let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &arguments[0].kind
        && operator.as_ref() == "+"
    {
        if let SemanticExpressionKind::Local { id, .. } = &left.kind
            && owner_type(left).is_none()
            && assignments.contains_key(id)
            && let Some(offset) = try_constant(right)
        {
            return Some((*id, offset));
        }
        if let SemanticExpressionKind::Local { id, .. } = &right.kind
            && owner_type(right).is_none()
            && assignments.contains_key(id)
            && let Some(offset) = try_constant(left)
        {
            return Some((*id, offset));
        }
    }
    None
}

/// C# `CallReturnOwner`（1459–1469）：
/// 调用结果的宿主类型（经 IMethodReturnTypeLookup 的返回类型；Rust 面 IInstanceFieldLookup 即含此超层）。
fn call_return_owner(
    expression: &Arc<SemanticExpression>,
    context: &ReceiverContext,
) -> Option<TypeKey> {
    let SemanticExpressionKind::Call {
        method: Some(method),
        ..
    } = &expression.kind
    else {
        return None;
    };
    match context.lookup.method_return_type(method) {
        Some(TypeConstraint::ManagedReference { ty: Some(key), .. }) => Some(key),
        _ => None,
    }
}

/// C# `SameBase`（1471–1476）。
#[allow(dead_code)]
fn same_base(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        _ => false,
    }
}

/// C# `ExtractReceiver`（1479–1487）：只有"携带对象"的表达式才能当成员访问的接收者。
fn extract_receiver(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Field { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::ArrayElement { .. } => Some(expression.clone()),
        _ => None,
    }
}

/// C# `DefinesAMemoryBase`（1491–1500）：
/// 这次读就是当前语句给某个局部的定义，而那个局部当过别的访存的基址。
fn defines_a_memory_base(
    address: &Arc<SemanticExpression>,
    offset: i64,
    context: &ReceiverContext,
) -> bool {
    let Some(statement) = context.block.statements.get(context.statement_index) else {
        return false;
    };
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return false;
    };
    let SemanticExpressionKind::Local { id: pointer_id, .. } = &target.kind else {
        return false;
    };
    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
        return false;
    };
    arguments.len() >= 2
        && context.memory_bases.contains(pointer_id)
        // NOTE(port)：C# ReferenceEquals 同一节点；Rust 子节点值装箱改结构相等。
        && *address == arguments[0].clone().into()
        && try_constant(&arguments[1]) == Some(offset)
}

/// C# `ReadsStaticStorageBase`（1503–1507）：
/// 读的是 `klass->static_fields`：基址是类型 usage（或只装着它的局部），位移正好是 static_fields。
fn reads_static_storage_base(
    expression: &Arc<SemanticExpression>,
    context: &ReceiverContext,
) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return false;
    };
    if name.as_ref() != "load.unknown" || arguments.len() != 2 {
        return false;
    }
    let Some(displacement) = try_constant(&arguments[1]) else {
        return false;
    };
    if Some(displacement) != context.static_fields {
        return false;
    }
    let klass = Arc::new(arguments[0].clone());
    let derefed = SemanticDefinitions::deref(&klass, context.definitions);
    RuntimeStructureQueries::type_info_owner(&derefed, context.definitions).is_some()
}

/// C# `MemoryBaseLocals`（1510–1570）：当过某次读 / 写的基址的局部。
fn memory_base_locals(method: &SemanticMethod) -> HashSet<i32> {
    let mut bases: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && let Some((_, _, destination, _)) =
                    UnknownStoreFolding::try_parse_store(statement)
                && let SemanticExpressionKind::Local { id, .. } = &destination.kind
            {
                bases.insert(*id);
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &expression.kind
                    && matches!(operator.as_ref(), "+" | "-")
                {
                    if let SemanticExpressionKind::Local { id, .. } = &left.kind
                        && try_constant(right).is_some_and(|off| off != 0)
                    {
                        bases.insert(*id);
                    } else if let SemanticExpressionKind::Local { id, .. } = &right.kind
                        && try_constant(left).is_some_and(|off| off != 0)
                    {
                        bases.insert(*id);
                    }
                    continue;
                }
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                else {
                    continue;
                };
                if name.starts_with("load.")
                    && let Some(SemanticExpressionKind::Local { id, .. }) =
                        arguments.first().map(|a| &a.kind)
                {
                    bases.insert(*id);
                } else if STORE_NAMES.contains(&name.as_ref())
                    && let Some((written, _, _)) = try_split(name, &expression)
                    && let SemanticExpressionKind::Local { id, .. } = &written.kind
                {
                    bases.insert(*id);
                } else if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | STORE_WRITEBACK | ADDRESS_WRITEBACK
                ) && arguments.len() >= 2
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                    && try_constant(&arguments[1]).is_some_and(|off| off != 0)
                {
                    bases.insert(*id);
                } else if matches!(name.as_ref(), "ptr.add" | "arm64.add")
                    && arguments.len() >= 2
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[1].kind
                    && try_constant(&arguments[0]).is_some_and(|off| off != 0)
                {
                    bases.insert(*id);
                }
            }
        }
    }
    bases
}

/// C# `OwnerType`（1572–1578）：表达式本身携带的托管类型（只看事实级来源，不猜）。
fn owner_type(expression: &SemanticExpression) -> Option<TypeKey> {
    match &expression.ty {
        TypeConstraint::ManagedReference {
            ty: Some(reference),
            ..
        } => Some(reference.clone()),
        TypeConstraint::ManagedByRef {
            ty: Some(by_ref), ..
        } => Some(by_ref.clone()),
        _ => None,
    }
}

/// 同 `OwnerType` 的约束版（C# 拿临时 Unknown 节点走同一支）。
fn owner_type_of_constraint(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(k), .. } => Some(k.clone()),
        TypeConstraint::ManagedByRef { ty: Some(k), .. } => Some(k.clone()),
        _ => None,
    }
}

/// C# `TryConstant`（1580–1603）：整型常量。Rust 落地面 `SemanticConstants::try_int64` 同口径。
fn try_constant(expression: &SemanticExpression) -> Option<i64> {
    SemanticConstants::try_int64(expression)
}

/// 把局部换成托管引用类型（汇合点/指针网定型时只换类型、不换表达式身份）。
fn local_with_ref_type(local: &Arc<SemanticExpression>, owner: TypeKey) -> Arc<SemanticExpression> {
    let mut copy = (**local).clone();
    copy.ty = TypeConstraint::ManagedReference {
        ty: Some(owner),
        evidence: local.evidence.clone(),
    };
    Arc::new(copy)
}

/// `TypeConstraintShape.Same`（TypeConstraints.cs:115–151）：只比较类型结构，忽略证据。
fn same_shape(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    match (left, right) {
        (TypeConstraint::Unknown { .. }, TypeConstraint::Unknown { .. }) => true,
        (
            TypeConstraint::Integer {
                width: wa,
                signedness: sa,
                is_character: ca,
                is_zero_literal: za,
                ..
            },
            TypeConstraint::Integer {
                width: wb,
                signedness: sb,
                is_character: cb,
                is_zero_literal: zb,
                ..
            },
        ) => wa == wb && sa == sb && ca == cb && za == zb,
        (TypeConstraint::Float { width: wa, .. }, TypeConstraint::Float { width: wb, .. }) => {
            wa == wb
        }
        (
            TypeConstraint::NativePointer {
                pointee: pa,
                address_space: aa,
                ..
            },
            TypeConstraint::NativePointer {
                pointee: pb,
                address_space: ab,
                ..
            },
        ) => {
            aa == ab
                && match (pa, pb) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_shape(a, b),
                    _ => false,
                }
        }
        (
            TypeConstraint::ManagedReference { ty: ta, .. },
            TypeConstraint::ManagedReference { ty: tb, .. },
        ) => ta == tb,
        (
            TypeConstraint::ManagedByRef {
                ty: ta,
                direction: da,
                erased_reference: ea,
                ..
            },
            TypeConstraint::ManagedByRef {
                ty: tb,
                direction: db,
                erased_reference: eb,
                ..
            },
        ) => ta == tb && da == db && ea == eb,
        (
            TypeConstraint::ManagedValue { ty: ta, .. },
            TypeConstraint::ManagedValue { ty: tb, .. },
        ) => ta == tb,
        (
            TypeConstraint::Enum {
                ty: ta,
                underlying: ua,
                ..
            },
            TypeConstraint::Enum {
                ty: tb,
                underlying: ub,
                ..
            },
        ) => ta == tb && same_shape(ua, ub),
        (
            TypeConstraint::FunctionPointer {
                return_type: ra,
                parameter_types: pa,
                calling_convention: ca,
                is_unmanaged: ua,
                ..
            },
            TypeConstraint::FunctionPointer {
                return_type: rb,
                parameter_types: pb,
                calling_convention: cb,
                is_unmanaged: ub,
                ..
            },
        ) => {
            ua == ub
                && ca == cb
                && same_shape(ra, rb)
                && pa.len() == pb.len()
                && pa.iter().zip(pb.iter()).all(|(a, b)| same_shape(a, b))
        }
        (
            TypeConstraint::Conflict {
                left: la,
                right: ra,
                ..
            },
            TypeConstraint::Conflict {
                left: lb,
                right: rb,
                ..
            },
        ) => same_shape(la, lb) && same_shape(ra, rb),
        _ => false,
    }
}

// `FieldKey` 仅经 lookup 穿过；保留导入面与 C# 一致（容器字段键）。
#[allow(dead_code)]
fn _field_key_marker(_key: &FieldKey) {}
