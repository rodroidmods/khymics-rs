//! Port of `Khymics.Decompiler/Semantics/Arm64IeeeFloatFolding.cs`.
//!
//! 把 ARM64 的 IEEE 标量 / SIMD 浮点指令收成 `MathF` / `Mathf`：`fmaxnm`/`fmax`
//! 是 Max，`fabs` 是 Abs，`fabd` 是 `Abs(a - b)`，`fnmul` 是 `-(a * b)`；
//! 向量上的 Min/Max/Clamp（fcmgt + bif/bit/bsl）收成调用，标量选择收成
//! `cselect` 三元式，掩码位测收成比较的真值。`fsqrt` 仍由
//! Vector3MagnitudeFolding 先看。
//!
//! FLOAT ORDER: 只做形状匹配与类型收写，不做浮点运算；Min/Max 的实参顺序按 C#
//! 的真臂在前规则（NaN 时与选择逐位相同），整数 Min/Max 按比较操作数序。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::float_to_int_sentinel::FloatToIntSentinel;
use super::float_to_int_sentinel_fold::FloatToIntSentinelFold;
use super::hfa_value_packing::HfaValuePacking;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_value_stability::SemanticValueStability;

#[derive(Debug)]
pub struct Arm64IeeeFloatFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct Arm64IeeeFloatFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

/// 只为这条语句能读到的局部（沿定义传递闭包）建稳定定义快照，避免每条语句重建整张定义表。
fn stable_snapshot_for(
    statement: &SemanticStatement,
    visible: &Definitions,
    stability: &SemanticValueStability,
    block: i32,
    index: i32,
) -> Definitions {
    let stable = stability.definitions_at(visible, block, index);
    let mut snapshot: Definitions = IndexMap::new();
    let mut seen: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = Vec::new();
    for node in SemanticExpressionWalk::all_statement(statement) {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind
            && seen.insert(*id)
        {
            pending.push(*id);
        }
    }
    while let Some(id) = pending.pop() {
        if !visible.contains_key(&id) {
            continue;
        }
        let Some(value) = stable.try_get(id) else {
            continue;
        };
        snapshot.insert(id, value.clone());
        for node in SemanticExpressionWalk::all(Some(&value)) {
            if let SemanticExpressionKind::Local { id: nested, .. } = &node.kind
                && seen.insert(*nested)
            {
                pending.push(*nested);
            }
        }
    }
    snapshot
}

fn mathf_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "MathF")
}

fn math_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Math")
}

fn mathf_unity_type() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Mathf")
}

impl Arm64IeeeFloatFolding {
    pub fn apply(method: SemanticMethod) -> Arm64IeeeFloatFoldingResult {
        let mut definitions = SemanticDefinitions::collect_seeing_through_copies(&method);
        let components = Self::collect_component_locals(&method);
        let stability = SemanticValueStability::new(&method);
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            // 同一 SSA 名后面还会再赋一次时，全局定义表会把它丢掉；块内先写后用的那次赋值
            // 仍然是这条比较的到达定义。
            let mut visible: Definitions = definitions.clone();
            let mut changed = false;
            for index in 0..statements.len() {
                let snapshot = stable_snapshot_for(
                    &statements[index],
                    &visible,
                    &stability,
                    block.id,
                    index as i32,
                );
                let next =
                    Self::rewrite_statement(&statements[index], &snapshot, &components, &folded);
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    // 只赋值一次的局部：改写之后的样子别的块也要看见。
                    if definitions.contains_key(id) && !Self::mentions_local(value, *id) {
                        definitions.insert(*id, value.clone());
                    }
                    // `i = i + 1` 不能记成定义，否则后面的使用会把递推再展开一层。
                    if Self::mentions_local(value, *id) {
                        visible.shift_remove(id);
                    } else {
                        visible.insert(*id, value.clone());
                    }
                }
                if next == statements[index] {
                    continue;
                }
                statements[index] = next;
                changed = true;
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
            Arm64IeeeFloatFoldingResult { method, folded: 0 }
        } else {
            Arm64IeeeFloatFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    pub fn compare_operator(name: &str) -> Option<&'static str> {
        match name {
            "arm64.fcmgt" | "arm64.cmgt" | "arm64.cmhi" => Some(">"),
            "arm64.fcmge" | "arm64.cmge" | "arm64.cmhs" => Some(">="),
            "arm64.fcmlt" | "arm64.cmlt" => Some("<"),
            "arm64.fcmle" | "arm64.cmle" => Some("<="),
            "arm64.fcmeq" | "arm64.cmeq" => Some("=="),
            _ => None,
        }
    }

    /// 按 lane 拆开后残余的跨循环掩码选择（`m = fcmgt(a, b); … r = bif/bit/bsl(x, y, m)`）：
    /// 掩码局部只赋值一次且只被选择读取时，写成布尔局部和 `ssa.select`。
    pub fn fold_leftover_mask_selects(method: SemanticMethod) -> SemanticMethod {
        // 掩码赋值：目标局部 -> 赋值语句（后写覆盖先写，与 C# 字典同）。
        let mut masks: HashMap<i32, SemanticStatement> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                && !arguments.is_empty()
                && Self::compare_operator(name).is_some()
            {
                masks.insert(*id, statement.clone());
            }
        }
        if masks.is_empty() {
            return method;
        }

        // 被选择当掩码读的局部（C# 按节点身份；Rust 里按局部编号等价）。
        let mut select_mask_locals: HashSet<i32> = HashSet::new();
        for expression in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && arguments.len() >= 3
            {
                let mask_arg = match name.as_ref() {
                    "arm64.bif" | "arm64.bit" => Some(&arguments[arguments.len() - 1]),
                    "arm64.bsl" => Some(&arguments[0]),
                    _ => None,
                };
                if let Some(mask_arg) = mask_arg
                    && let SemanticExpressionKind::Local { id, .. } = &mask_arg.kind
                {
                    select_mask_locals.insert(*id);
                }
            }
        }

        // 除选择外的其他读法使掩码出局（赋值目标本身不是读）。
        let mut definition_counts: HashMap<i32, i32> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *definition_counts.entry(*id).or_insert(0) += 1;
            }
        }
        let mut out_masks: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    SemanticExpressionWalk::all(Some(value))
                }
                _ => SemanticExpressionWalk::all_statement(statement),
            };
            for read in &roots {
                if let SemanticExpressionKind::Local { id, .. } = &read.kind
                    && masks.contains_key(id)
                    && !select_mask_locals.contains(id)
                {
                    out_masks.insert(*id);
                }
            }
        }
        let chosen: HashSet<i32> = masks
            .keys()
            .filter(|id| {
                definition_counts.get(id).copied().unwrap_or(0) == 1 && !out_masks.contains(id)
            })
            .copied()
            .collect();
        // 选择掩码必须是 chosen 之一的局部。
        let any_chosen_select_mask = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if matches!(name.as_ref(), "arm64.bif" | "arm64.bit" | "arm64.bsl")
                        && arguments.iter().any(|argument| matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if chosen.contains(id))))
            });
        if chosen.is_empty() || !any_chosen_select_mask {
            return method;
        }

        let boolean = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: method.return_type.evidence().clone(),
            is_character: false,
            is_zero_literal: false,
        };
        // 掩码赋值改写成布尔比较式。
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && chosen.contains(id)
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &value.kind
                    && !arguments.is_empty()
                    && let Some(op) = Self::compare_operator(name)
                {
                    let right = if arguments.len() >= 2 {
                        Arc::new(arguments[1].clone())
                    } else {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::F32(0.0),
                                written_to_register: false,
                            },
                            ty: TypeConstraint::Float {
                                width: 32,
                                evidence: value.evidence.clone(),
                            },
                            evidence: value.evidence.clone(),
                        })
                    };
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from(op),
                                    left: Arc::new(arguments[0].clone()),
                                    right,
                                },
                                ty: boolean.clone(),
                                evidence: value.evidence.clone(),
                            }),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                } else {
                    statements.push(statement.clone());
                }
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
        let intermediate = if rewritten.is_empty() {
            method.clone()
        } else {
            let all_blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            super::access_path_folding::AccessPathFolding::with_blocks(&method, all_blocks)
        };
        SemanticExpressionMap::map_method(&intermediate, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && chosen.contains(id)
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: boolean.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && arguments.len() == 3
            {
                let bool_local =
                    |expr: &Arc<SemanticExpression>| -> Option<Arc<SemanticExpression>> {
                        match &expr.kind {
                            SemanticExpressionKind::Local { id, .. } if chosen.contains(id) => {
                                Some(Arc::new(SemanticExpression {
                                    kind: expr.kind.clone(),
                                    ty: boolean.clone(),
                                    evidence: expr.evidence.clone(),
                                }))
                            }
                            _ => None,
                        }
                    };
                let rewrap = |expr: &Arc<SemanticExpression>, args: Vec<SemanticExpression>| {
                    let mut kind = expr.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name: out_name,
                        arguments: out_args,
                        ..
                    } = &mut kind
                    {
                        *out_name = Arc::from("ssa.select");
                        *out_args = Arc::from(args);
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: expr.ty.clone(),
                        evidence: expr.evidence.clone(),
                    })
                };
                match name.as_ref() {
                    "arm64.bif" => {
                        if let Some(mask) = bool_local(&Arc::new(arguments[2].clone())) {
                            return rewrap(
                                &expression,
                                vec![(*mask).clone(), arguments[0].clone(), arguments[1].clone()],
                            );
                        }
                    }
                    "arm64.bit" => {
                        if let Some(mask) = bool_local(&Arc::new(arguments[2].clone())) {
                            return rewrap(
                                &expression,
                                vec![(*mask).clone(), arguments[1].clone(), arguments[0].clone()],
                            );
                        }
                    }
                    "arm64.bsl" => {
                        if let Some(mask) = bool_local(&Arc::new(arguments[0].clone())) {
                            return rewrap(
                                &expression,
                                vec![(*mask).clone(), arguments[1].clone(), arguments[2].clone()],
                            );
                        }
                    }
                    _ => {}
                }
            }
            expression.clone()
        })
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        definitions: &Definitions,
        components: &HashMap<i32, TypeKey>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let next_value = Self::rewrite(value, definitions, components, folded);
                if Arc::ptr_eq(&next_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: next_value,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                let next_value = Self::rewrite(value, definitions, components, folded);
                if Arc::ptr_eq(&next_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: next_value },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let next_value = Self::rewrite(value, definitions, components, folded);
                if Arc::ptr_eq(&next_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(next_value),
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let next_value = Self::rewrite(value, definitions, components, folded);
                if Arc::ptr_eq(&next_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: next_value,
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let next_condition = Self::rewrite(condition, definitions, components, folded);
                if Arc::ptr_eq(&next_condition, condition) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: next_condition,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let next_arguments = Self::rewrite_all(arguments, definitions, components, folded);
                if next_arguments == *arguments {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: next_arguments,
                            access_width: *access_width,
                            value_count: *value_count,
                            zero_from: *zero_from,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    fn rewrite_all(
        expressions: &Arc<[SemanticExpression]>,
        definitions: &Definitions,
        components: &HashMap<i32, TypeKey>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, expression) in expressions.iter().enumerate() {
            let next = Self::rewrite(
                &Arc::new(expression.clone()),
                definitions,
                components,
                folded,
            );
            if *next != *expression {
                let builder = builder.get_or_insert_with(|| expressions.to_vec());
                builder[index] = (*next).clone();
            }
        }
        builder
            .map(Arc::from)
            .unwrap_or_else(|| expressions.clone())
    }

    fn rewrite(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        components: &HashMap<i32, TypeKey>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let rewritten = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::rewrite(left, definitions, components, folded);
                let new_right = Self::rewrite(right, definitions, components, folded);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    expression.clone()
                } else {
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
                let new_receiver = receiver
                    .as_ref()
                    .map(|value| Self::rewrite(value, definitions, components, folded));
                let new_arguments = Self::rewrite_all(arguments, definitions, components, folded);
                let receiver_same = match (&new_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if receiver_same && new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Call {
                            method: method.clone(),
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
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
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
            } => {
                let new_arguments = Self::rewrite_all(arguments, definitions, components, folded);
                if new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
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
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = Self::rewrite(operand, definitions, components, folded);
                if Arc::ptr_eq(&new_operand, operand) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: new_operand,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = receiver
                    .as_ref()
                    .map(|value| Self::rewrite(value, definitions, components, folded));
                let receiver_same = match (&new_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if receiver_same {
                    expression.clone()
                } else {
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
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = Self::rewrite(array, definitions, components, folded);
                let new_index = Self::rewrite(index, definitions, components, folded);
                let new_second = second
                    .as_ref()
                    .map(|value| Self::rewrite(value, definitions, components, folded));
                let second_same = match (&new_second, second) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if Arc::ptr_eq(&new_array, array) && Arc::ptr_eq(&new_index, index) && second_same {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: new_array,
                            index: new_index,
                            second: new_second,
                            extra_indices: extra_indices.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments = Self::rewrite_all(arguments, definitions, components, folded);
                if new_arguments == *arguments {
                    expression.clone()
                } else {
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
            }
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                raw_byte_elements,
            } => {
                let new_length = Self::rewrite(length, definitions, components, folded);
                let new_extra = if extra_lengths.is_empty() {
                    extra_lengths.clone()
                } else {
                    Self::rewrite_all(extra_lengths, definitions, components, folded)
                };
                let new_elements = if elements.is_empty() {
                    elements.clone()
                } else {
                    Self::rewrite_all(elements, definitions, components, folded)
                };
                if Arc::ptr_eq(&new_length, length)
                    && new_extra == *extra_lengths
                    && new_elements == *elements
                {
                    expression.clone()
                } else {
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
            }
            _ => expression.clone(),
        };

        // 读一个局部不是这些形状发生的地方：不在使用点抄写定义。
        if matches!(&rewritten.kind, SemanticExpressionKind::Local { .. }) {
            return rewritten;
        }
        match Self::try_ieee(&rewritten, definitions, components) {
            Some(mapped) => {
                folded.set(folded.get() + 1);
                mapped
            }
            None => rewritten,
        }
    }

    fn try_ieee(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        components: &HashMap<i32, TypeKey>,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(halved) = Self::try_half_sum(expression, definitions) {
            return Some(halved);
        }
        if let Some(pair) = Self::try_pair_lane_non_positive(expression, definitions, components) {
            return Some(pair);
        }
        if let Some(truth) = Self::try_mask_bit_test(expression, definitions) {
            return Some(truth);
        }
        if let Some(converted) = Self::try_float_to_int_sentinel(expression, definitions) {
            return Some(converted);
        }
        if let Some(bound) = Self::try_simd_bound(expression, definitions) {
            return Some(bound);
        }
        if let Some(masked) = Self::try_masked_value(expression, definitions) {
            return Some(masked);
        }
        if let Some(flushed) = Self::try_inf_flush(expression, definitions) {
            return Some(flushed);
        }
        if let Some(selected) = Self::try_scalar_select(expression, definitions) {
            return Some(selected);
        }
        if let SemanticExpressionKind::Call {
            display_name,
            arguments,
            method,
            ..
        } = &expression.kind
            && !arguments.is_empty()
            && Self::is_exp2(display_name)
            && Self::is_libm_owner(method.as_ref())
        {
            return Some(Self::pow2(
                display_name,
                &Arc::new(arguments[0].clone()),
                Some(&expression.ty),
                &expression.evidence,
            ));
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if Self::is_exp2(name) && !arguments.is_empty() {
            return Some(Self::pow2(
                name,
                &Arc::new(arguments[0].clone()),
                Some(&expression.ty),
                &expression.evidence,
            ));
        }
        if name.as_ref() == "arm64.fabd" && arguments.len() >= 2 {
            let width = Self::float_type_of(expression, &[]);
            let difference = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("-f"),
                    left: Arc::new(arguments[0].clone()),
                    right: Arc::new(arguments[1].clone()),
                },
                ty: width.clone(),
                evidence: expression.evidence.clone(),
            });
            return Some(Self::abs_call(
                difference,
                expression,
                &arguments
                    .iter()
                    .map(|a| Arc::new(a.clone()))
                    .collect::<Vec<_>>(),
            ));
        }
        if name.as_ref() == "arm64.fnmul" && arguments.len() >= 2 {
            let width = Self::float_type_of(expression, &[]);
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("-"),
                    operand: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("*f"),
                            left: Arc::new(arguments[0].clone()),
                            right: Arc::new(arguments[1].clone()),
                        },
                        ty: width.clone(),
                        evidence: expression.evidence.clone(),
                    }),
                },
                ty: width,
                evidence: expression.evidence.clone(),
            }));
        }
        if let Some(integer_bound) = Self::try_integer_min_max(expression) {
            return Some(integer_bound);
        }
        let (method_name, arity) = Self::try_math_name(name)?;
        if arguments.len() < arity {
            return None;
        }
        let operands: Vec<Arc<SemanticExpression>> = arguments
            .iter()
            .take(arity)
            .map(|a| Arc::new(a.clone()))
            .collect();
        let width = Self::float_type_of(expression, &operands);
        let owner = Self::math_of(&width, &operands);
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner, method_name)),
                display_name: Arc::from(method_name),
                receiver: None,
                arguments: Arc::from(operands.iter().map(|o| (**o).clone()).collect::<Vec<_>>()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![width.clone(); arity]),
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
            ty: width,
            evidence: expression.evidence.clone(),
        }))
    }

    fn math_of(ty: &TypeConstraint, operands: &[Arc<SemanticExpression>]) -> TypeKey {
        if matches!(ty, TypeConstraint::Float { width: 64, .. })
            && operands
                .iter()
                .all(|operand| matches!(&operand.ty, TypeConstraint::Float { width: 64, .. }))
        {
            math_type()
        } else {
            mathf_type()
        }
    }

    fn is_exp2(name: &str) -> bool {
        matches!(
            name,
            "call.exp2" | "call.exp2f" | "exp2" | "exp2f" | "arm64.exp2" | "Exp2"
        )
    }

    fn pow2(
        call_name: &str,
        power: &Arc<SemanticExpression>,
        declared: Option<&TypeConstraint>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let ty = if call_name.ends_with("exp2f") {
            TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            }
        } else {
            Self::float_type_declared(declared, power, evidence)
        };
        let is_double = matches!(&ty, TypeConstraint::Float { width: 64, .. });
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(
                    if is_double { math_type() } else { mathf_type() },
                    "Pow",
                )),
                display_name: Arc::from("Pow"),
                receiver: None,
                arguments: Arc::from(vec![
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: if is_double {
                                ConstValue::F64(2.0)
                            } else {
                                ConstValue::F32(2.0)
                            },
                            written_to_register: false,
                        },
                        ty: ty.clone(),
                        evidence: evidence.clone(),
                    },
                    (**power).clone(),
                ]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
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
            evidence: evidence.clone(),
        })
    }

    fn abs_call(
        operand: Arc<SemanticExpression>,
        intrinsic: &Arc<SemanticExpression>,
        arguments: &[Arc<SemanticExpression>],
    ) -> Arc<SemanticExpression> {
        let width = Self::float_type_of(intrinsic, arguments);
        let owner = Self::math_of(&width, arguments);
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner, "Abs")),
                display_name: Arc::from("Abs"),
                receiver: None,
                arguments: Arc::from(vec![(*operand).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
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
            ty: width,
            evidence: intrinsic.evidence.clone(),
        })
    }

    fn float_type_declared(
        declared: Option<&TypeConstraint>,
        power: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        if matches!(&power.ty, TypeConstraint::Float { width, .. } if *width <= 32) {
            return TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            };
        }
        if let Some(TypeConstraint::Float { width, .. }) = declared
            && *width <= 64
        {
            return TypeConstraint::Float {
                width: *width,
                evidence: evidence.clone(),
            };
        }
        TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        }
    }

    fn float_type_of(
        intrinsic: &Arc<SemanticExpression>,
        operands: &[Arc<SemanticExpression>],
    ) -> TypeConstraint {
        let sources: Vec<Arc<SemanticExpression>> = if operands.is_empty() {
            match &intrinsic.kind {
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                    arguments.iter().map(|a| Arc::new(a.clone())).collect()
                }
                _ => Vec::new(),
            }
        } else {
            operands.to_vec()
        };
        let widths: Vec<i32> = sources
            .iter()
            .filter_map(|item| match &item.ty {
                TypeConstraint::Float { width, .. } => Some(*width),
                _ => None,
            })
            .collect();
        let width = if !widths.is_empty() && widths.iter().all(|w| *w <= 32) {
            32
        } else if widths.iter().any(|w| *w == 64) && widths.iter().all(|w| matches!(w, 32 | 64)) {
            64
        } else if matches!(&intrinsic.ty, TypeConstraint::Float { width, .. } if *width <= 64) {
            match &intrinsic.ty {
                TypeConstraint::Float { width, .. } => *width,
                _ => unreachable!(),
            }
        } else {
            32
        };
        TypeConstraint::Float {
            width,
            evidence: intrinsic.evidence.clone(),
        }
    }

    fn try_integer_min_max(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        let method = match name.as_ref() {
            "arm64.smax" | "arm64.umax" => "Max",
            "arm64.smin" | "arm64.umin" => "Min",
            _ => return None,
        };
        if arguments.len() < 2
            || !Self::is_scalar_integer_or_zero_float(&arguments[0])
            || !Self::is_scalar_integer_or_zero_float(&arguments[1])
            || (!Self::is_scalar_integer(&arguments[0]) && !Self::is_scalar_integer(&arguments[1]))
        {
            return None;
        }
        let is_unsigned = matches!(name.as_ref(), "arm64.umax" | "arm64.umin");
        let mut ty = Self::integer_type(&arguments[0], &arguments[1], expression);
        if is_unsigned
            && let TypeConstraint::Integer { signedness, .. } = &ty
            && *signedness != Signedness::Unsigned
        {
            ty = TypeConstraint::Integer {
                width: match &ty {
                    TypeConstraint::Integer { width, .. } => *width,
                    _ => unreachable!(),
                },
                signedness: Signedness::Unsigned,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            };
        }
        let cast_if_needed = |argument: &SemanticExpression| -> SemanticExpression {
            let fitted = Self::fit_integer(argument, &ty);
            if is_unsigned
                && !matches!(&fitted.kind, SemanticExpressionKind::Constant { .. })
                && !matches!(
                    &fitted.ty,
                    TypeConstraint::Integer {
                        signedness: Signedness::Unsigned,
                        ..
                    }
                )
            {
                SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: Arc::new(fitted),
                    },
                    ty: ty.clone(),
                    evidence: argument.evidence.clone(),
                }
            } else {
                fitted
            }
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(math_type(), method)),
                display_name: Arc::from(method),
                receiver: None,
                arguments: Arc::from(vec![
                    cast_if_needed(&arguments[0]),
                    cast_if_needed(&arguments[1]),
                ]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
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
            evidence: expression.evidence.clone(),
        }))
    }

    fn fit_integer(value: &SemanticExpression, ty: &TypeConstraint) -> SemanticExpression {
        let zero_float = matches!(&value.kind, SemanticExpressionKind::Constant { value: ConstValue::F32(v), .. } if *v == 0.0)
            || matches!(&value.kind, SemanticExpressionKind::Constant { value: ConstValue::F64(v), .. } if *v == 0.0);
        if zero_float {
            if let TypeConstraint::Integer {
                width, signedness, ..
            } = ty
            {
                let zero = match (*width, signedness) {
                    (w, Signedness::Unsigned) if w <= 32 => ConstValue::U32(0),
                    (w, _) if w <= 32 => ConstValue::I32(0),
                    (_, Signedness::Unsigned) => ConstValue::U64(0),
                    _ => ConstValue::I64(0),
                };
                return SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: zero,
                        written_to_register: false,
                    },
                    ty: ty.clone(),
                    evidence: value.evidence.clone(),
                };
            }
        }
        let TypeConstraint::Integer {
            width: target_width,
            signedness: target_signedness,
            ..
        } = ty
        else {
            return value.clone();
        };
        let SemanticExpressionKind::Constant {
            value: const_value, ..
        } = &value.kind
        else {
            return value.clone();
        };
        let Some(number) = SemanticConstants::try_int64_value(const_value) else {
            return value.clone();
        };
        if *target_signedness == Signedness::Unsigned {
            if *target_width <= 32 {
                if (i32::MIN as i64..=u32::MAX as i64).contains(&number) {
                    return SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::U32(number as u32),
                            written_to_register: false,
                        },
                        ty: ty.clone(),
                        evidence: value.evidence.clone(),
                    };
                }
                return value.clone();
            }
            return SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::U64(number as u64),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: value.evidence.clone(),
            };
        }
        if *target_width <= 32 && (i32::MIN as i64..=i32::MAX as i64).contains(&number) {
            return SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I32(number as i32),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: value.evidence.clone(),
            };
        }
        value.clone()
    }

    fn is_scalar_integer_or_zero_float(expression: &SemanticExpression) -> bool {
        Self::is_scalar_integer(expression)
            || matches!(&expression.kind, SemanticExpressionKind::Constant { value: ConstValue::F32(v), .. } if *v == 0.0)
            || matches!(&expression.kind, SemanticExpressionKind::Constant { value: ConstValue::F64(v), .. } if *v == 0.0)
    }

    fn is_scalar_integer(expression: &SemanticExpression) -> bool {
        matches!(&expression.ty, TypeConstraint::Integer { .. })
            || matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
                if matches!(value, ConstValue::I8(_) | ConstValue::U8(_) | ConstValue::I16(_) | ConstValue::U16(_) | ConstValue::I32(_) | ConstValue::U32(_) | ConstValue::I64(_) | ConstValue::U64(_) | ConstValue::Char(_)))
    }

    fn integer_type(
        left: &SemanticExpression,
        right: &SemanticExpression,
        intrinsic: &Arc<SemanticExpression>,
    ) -> TypeConstraint {
        if let Some(narrow) = Self::narrow_integer(left, right) {
            return narrow;
        }
        if matches!(&intrinsic.ty, TypeConstraint::Integer { .. }) {
            return intrinsic.ty.clone();
        }
        if let (
            TypeConstraint::Integer { width: lw, .. },
            TypeConstraint::Integer { width: rw, .. },
        ) = (&left.ty, &right.ty)
        {
            return if lw >= rw {
                left.ty.clone()
            } else {
                right.ty.clone()
            };
        }
        if matches!(&left.ty, TypeConstraint::Integer { .. }) {
            return left.ty.clone();
        }
        if matches!(&right.ty, TypeConstraint::Integer { .. }) {
            return right.ty.clone();
        }
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: intrinsic.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    fn narrow_integer(
        left: &SemanticExpression,
        right: &SemanticExpression,
    ) -> Option<TypeConstraint> {
        if matches!(&left.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
            && Self::fits_int(right)
        {
            return Some(left.ty.clone());
        }
        if matches!(&right.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
            && Self::fits_int(left)
        {
            return Some(right.ty.clone());
        }
        None
    }

    fn fits_int(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        SemanticConstants::try_int64_value(value)
            .is_some_and(|number| (i32::MIN as i64..=i32::MAX as i64).contains(&number))
    }

    fn unextended(value: &SemanticExpression, ty: Option<&TypeConstraint>) -> SemanticExpression {
        if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
            && operator.as_ref() == "sign_extend"
            && matches!(&operand.ty, TypeConstraint::Integer { width, .. } if *width > 1 && *width <= 32)
            && (ty.is_none()
                || ty.is_some_and(
                    |ty| matches!(ty, TypeConstraint::Integer { width, .. } if *width <= 32),
                ))
        {
            return (**operand).clone();
        }
        value.clone()
    }

    fn try_math_name(name: &str) -> Option<(&'static str, usize)> {
        match name {
            "arm64.fmaxnm" | "arm64.fmax" => Some(("Max", 2)),
            "arm64.fminnm" | "arm64.fmin" => Some(("Min", 2)),
            "arm64.fabs" => Some(("Abs", 1)),
            _ => None,
        }
    }

    fn try_simd_bound(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let (mask, when_true, when_false) = Self::try_select(expression, definitions)?;
        Self::try_bound_select(&mask, &when_true, &when_false, definitions)
    }

    fn try_scalar_select(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some((mask, when_true, when_false)) = Self::try_select(expression, definitions)
            && let Some((compare_left, compare_op, compare_right)) =
                Self::try_compare(&mask, definitions)
            && Self::is_scalar(&compare_left)
            && Self::is_scalar(&compare_right)
            && Self::same_arm(
                &Arc::new(Self::float_bits(&when_true, &when_false)),
                &Arc::new(Self::float_bits(&when_false, &when_true)),
                definitions,
            )
        {
            let evidence = expression.evidence.clone();
            let condition = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(compare_op),
                    left: Arc::new(Self::float_bits(&compare_left, &compare_right)),
                    right: Arc::new(Self::float_bits(&compare_right, &compare_left)),
                },
                ty: TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: evidence.clone(),
            });
            let true_value = Self::float_bits(&when_true, &when_false);
            let arm_type = if matches!(&true_value.ty, TypeConstraint::Unknown { .. }) {
                expression.ty.clone()
            } else {
                true_value.ty.clone()
            };
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("cselect"),
                    arguments: Arc::from(vec![
                        (*condition).clone(),
                        true_value,
                        Self::float_bits(&when_false, &when_true),
                    ]),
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
                ty: arm_type,
                evidence,
            }));
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && Self::is_bit_select(name)
            && let Some((selector, set_arm, clear_arm)) = Self::try_select(expression, definitions)
        {
            let flag = TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            };
            if let Some(truth) = Self::mask_truth(&selector, definitions, &flag, 0)
                && Self::same_arm(&set_arm, &clear_arm, definitions)
            {
                let arm_type = if matches!(&set_arm.ty, TypeConstraint::Unknown { .. }) {
                    expression.ty.clone()
                } else {
                    set_arm.ty.clone()
                };
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("cselect"),
                        arguments: Arc::from(vec![
                            (*truth).clone(),
                            (*set_arm).clone(),
                            (*clear_arm).clone(),
                        ]),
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
                    ty: arm_type,
                    evidence: expression.evidence.clone(),
                }));
            }
        }
        None
    }

    fn is_scalar(expression: &Arc<SemanticExpression>) -> bool {
        matches!(
            &expression.ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
        ) || matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_)
                    | ConstValue::F64(_)
                    | ConstValue::I32(_)
                    | ConstValue::I64(_)
                    | ConstValue::U32(_)
                    | ConstValue::U64(_),
                ..
            }
        )
    }

    fn float_bits(
        value: &Arc<SemanticExpression>,
        other: &Arc<SemanticExpression>,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::Constant {
            value: _bits_value, ..
        } = &value.kind
            && matches!(&value.ty, TypeConstraint::Integer { width: 32, .. })
            && matches!(&other.ty, TypeConstraint::Float { width: 32, .. })
            && let Some(word) = SemanticConstants::try_int64(value)
        {
            return SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F32(f32::from_bits(word as u32)),
                    written_to_register: false,
                },
                ty: other.ty.clone(),
                evidence: value.evidence.clone(),
            };
        }
        (**value).clone()
    }

    fn same_arm(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let a = SemanticDefinitions::deref(left, definitions);
        let b = SemanticDefinitions::deref(right, definitions);
        match (&a.ty, &b.ty) {
            (TypeConstraint::Float { .. }, TypeConstraint::Float { .. }) => true,
            (TypeConstraint::Integer { .. }, TypeConstraint::Integer { .. }) => true,
            (
                TypeConstraint::ManagedValue { ty: left_type, .. },
                TypeConstraint::ManagedValue { ty: right_type, .. },
            ) => TypeKey::same_definition(left_type, right_type),
            _ => false,
        }
    }

    fn try_bound_select(
        mask: &Arc<SemanticExpression>,
        when_true: &Arc<SemanticExpression>,
        when_false: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let (left, op, right) = Self::try_compare(mask, definitions)?;
        let true_arm = Self::deref_component(when_true, definitions);
        let false_arm = Self::deref_component(when_false, definitions);

        let nested_hit = Self::try_min_max_call(&true_arm)
            .map(|hit| (true_arm.clone(), hit))
            .or_else(|| Self::try_min_max_call(&false_arm).map(|hit| (false_arm.clone(), hit)));
        if let Some((nested_arm, (nested_name, nested_value, nested_bound))) = nested_hit {
            let other = if Self::same(&nested_arm, &nested_value, definitions)
                || Self::is_min_max_call(&nested_arm)
            {
                when_false.clone()
            } else {
                when_true.clone()
            };
            // 只有按大小比出来的掩码才是在两个界之间选，且比较另一侧须匹配 other（界）。
            if (Self::is_greater(op) || Self::is_less(op))
                && ((Self::same(&nested_value, &left, definitions)
                    && Self::same(&other, &right, definitions))
                    || (Self::same(&nested_value, &right, definitions)
                        && Self::same(&other, &left, definitions)))
            {
                let (low, high) = if nested_name == "Min" {
                    (other.clone(), nested_bound.clone())
                } else {
                    (nested_bound.clone(), other.clone())
                };
                return Some(Self::clamp_call(&nested_value, &low, &high, mask));
            }
        }

        if !Self::is_greater(op) && !Self::is_less(op) {
            return None;
        }

        let (value, bound, take_bound_when_true) = if Self::same(when_true, &right, definitions)
            && Self::same(when_false, &left, definitions)
        {
            (left.clone(), right.clone(), true)
        } else if Self::same(when_true, &left, definitions)
            && Self::same(when_false, &right, definitions)
        {
            (right.clone(), left.clone(), false)
        } else if Self::same(when_false, &right, definitions)
            && Self::same(when_true, &left, definitions)
        {
            (left.clone(), right.clone(), false)
        } else if Self::same(when_false, &left, definitions)
            && Self::same(when_true, &right, definitions)
        {
            (right.clone(), left.clone(), false)
        } else {
            return None;
        };

        // 实参按真臂在前排：Min(a, b) = a < b ? a : b，NaN 时与选择取假臂逐位相同。
        let choose_bound_when_below = Self::is_less(op) == take_bound_when_true;
        let integral =
            !Self::is_floating(&value, definitions) && !Self::is_floating(&bound, definitions);
        let name = if choose_bound_when_below {
            "Max"
        } else {
            "Min"
        };
        if integral {
            let limited = if Arc::ptr_eq(&value, &left) { 0 } else { 1 };
            let call = Self::math_call(name, &left, &right, mask);
            let mut call_inner = (*call).clone();
            if let SemanticExpressionKind::Call {
                limited_argument, ..
            } = &mut call_inner.kind
            {
                *limited_argument = Some(limited);
            }
            Some(Arc::new(call_inner))
        } else {
            let call = Self::math_call(name, &bound, &value, mask);
            let mut call_inner = (*call).clone();
            if let SemanticExpressionKind::Call {
                limited_argument, ..
            } = &mut call_inner.kind
            {
                *limited_argument = Some(1);
            }
            Some(Arc::new(call_inner))
        }
    }

    fn is_floating(value: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        matches!(&value.ty, TypeConstraint::Float { .. })
            || matches!(
                &SemanticDefinitions::deref(value, definitions).ty,
                TypeConstraint::Float { .. }
            )
            || matches!(
                &value.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(_) | ConstValue::F64(_),
                    ..
                }
            )
    }

    fn try_select(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "ssa.select"
            && arguments.len() == 3
        {
            return Some((
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
                Arc::new(arguments[2].clone()),
            ));
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !Self::is_bit_select(name) || !(2..=3).contains(&arguments.len()) {
            return None;
        }
        if arguments.len() == 3 {
            return Self::try_three_arg_select(name, arguments);
        }
        Self::try_two_arg_select(name, arguments, definitions)
    }

    fn try_three_arg_select(
        name: &str,
        arguments: &[SemanticExpression],
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        let dest = Arc::new(arguments[0].clone());
        let first = Arc::new(arguments[1].clone());
        let second = Arc::new(arguments[2].clone());
        match name {
            "arm64.bif" => Some((second, dest, first)),
            "arm64.bit" => Some((second, first, dest)),
            "arm64.bsl" => Some((dest, first, second)),
            _ => None,
        }
    }

    fn try_two_arg_select(
        name: &str,
        arguments: &[SemanticExpression],
        definitions: &Definitions,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        if arguments.len() != 2 {
            return None;
        }
        let first = Arc::new(arguments[0].clone());
        let second = Arc::new(arguments[1].clone());
        let first_is_compare = Self::try_compare(&first, definitions).is_some();
        let second_is_compare = Self::try_compare(&second, definitions).is_some();
        if !first_is_compare && !second_is_compare {
            return None;
        }
        let (value, compare) = if first_is_compare && !second_is_compare {
            (second.clone(), first.clone())
        } else {
            (first.clone(), second.clone())
        };
        let (left, _op, right) = Self::try_compare(&compare, definitions)?;
        let recovered = if Self::same(&value, &left, definitions) {
            right.clone()
        } else if Self::same(&value, &right, definitions) {
            left.clone()
        } else {
            Self::recover_inf_flush_value(&value, &left, &right, definitions)?
        };
        match name {
            "arm64.bif" => Some((compare, recovered, value)),
            "arm64.bit" => Some((compare, value, recovered)),
            "arm64.bsl" => Some((compare, value, recovered)),
            _ => None,
        }
    }

    fn try_compare(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(
        Arc<SemanticExpression>,
        &'static str,
        Arc<SemanticExpression>,
    )> {
        let mut current = SemanticDefinitions::deref(expression, definitions);
        // 掩码寄存器拆了 lane：取构造的那一路。
        if matches!(&current.kind, SemanticExpressionKind::Field { .. })
            && let Some(projected) = HfaValuePacking::constructed_lane_arc(&current, definitions)
        {
            current = SemanticDefinitions::deref(&projected, definitions);
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), ">" | ">=" | "<" | "<=" | "==")
        {
            let op = match operator.as_ref() {
                ">" => ">",
                ">=" => ">=",
                "<" => "<",
                "<=" => "<=",
                _ => "==",
            };
            return Some((left.clone(), op, right.clone()));
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        let op = Self::compare_operator(name)?;
        if arguments.is_empty() {
            return None;
        }
        let is_int_compare = name.starts_with("arm64.cm");
        let left = if is_int_compare {
            Arc::new(Self::normalize_integer_operand(&Arc::new(
                arguments[0].clone(),
            )))
        } else {
            Arc::new(arguments[0].clone())
        };
        let right = if arguments.len() >= 2 {
            if is_int_compare {
                Arc::new(Self::normalize_integer_operand(&Arc::new(
                    arguments[1].clone(),
                )))
            } else {
                Arc::new(arguments[1].clone())
            }
        } else if is_int_compare {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(0),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: current.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: current.evidence.clone(),
            })
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F32(0.0),
                    written_to_register: false,
                },
                ty: Self::float_type_of(&current, &[]),
                evidence: current.evidence.clone(),
            })
        };
        Some((left, op, right))
    }

    fn normalize_integer_operand(expression: &Arc<SemanticExpression>) -> SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(single),
                ..
            } => SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I32(single.to_bits() as i32),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(dbl),
                ..
            } => SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(dbl.to_bits() as i64),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Signed,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(
                operator.as_ref(),
                "&" | "|" | "^" | "<<" | ">>" | ">>u" | "+" | "-" | "*"
            ) =>
            {
                Self::normalize_integer_binary(expression, operator, left, right)
            }
            _ => (**expression).clone(),
        }
    }

    fn normalize_integer_binary(
        binary: &Arc<SemanticExpression>,
        operator: &Arc<str>,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> SemanticExpression {
        let new_left = Self::normalize_integer_operand(left);
        let new_right = Self::normalize_integer_operand(right);
        let ty = match &binary.ty {
            TypeConstraint::Float { width, .. } => TypeConstraint::Integer {
                width: *width,
                signedness: Signedness::Signed,
                evidence: binary.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            other => other.clone(),
        };
        if Arc::ptr_eq(&Arc::new(new_left.clone()), left)
            && Arc::ptr_eq(&Arc::new(new_right.clone()), right)
            && ty == binary.ty
        {
            return (**binary).clone();
        }
        SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: Arc::new(new_left),
                right: Arc::new(new_right),
            },
            ty,
            evidence: binary.evidence.clone(),
        }
    }

    fn is_bit_select(name: &str) -> bool {
        matches!(name, "arm64.bsl" | "arm64.bif" | "arm64.bit")
    }

    fn is_greater(op: &str) -> bool {
        matches!(op, ">" | ">=")
    }

    fn is_less(op: &str) -> bool {
        matches!(op, "<" | "<=")
    }

    fn try_min_max_call(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(
        &'static str,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        let SemanticExpressionKind::Call {
            display_name,
            arguments,
            limited_argument,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if arguments.len() != 2 {
            return None;
        }
        let name = match display_name.as_ref() {
            "Min" => "Min",
            "Max" => "Max",
            _ => return None,
        };
        let limited = limited_argument.unwrap_or(0) as usize;
        let value = Arc::new(arguments[limited].clone());
        let bound = Arc::new(arguments[1 - limited].clone());
        Some((name, value, bound))
    }

    fn is_min_max_call(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Call { display_name, arguments, .. }
            if matches!(display_name.as_ref(), "Min" | "Max") && arguments.len() == 2)
    }

    fn math_call(
        name: &str,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        origin: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if Self::is_scalar_integer(left)
            && Self::is_scalar_integer(right)
            && !matches!(&origin.ty, TypeConstraint::Float { .. })
            && !matches!(&left.ty, TypeConstraint::Float { .. })
            && !matches!(&right.ty, TypeConstraint::Float { .. })
        {
            let ty = Self::integer_operand_type(left, right, &origin.evidence);
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(MethodKey::new(math_type(), name)),
                    display_name: Arc::from(name),
                    receiver: None,
                    arguments: Arc::from(vec![
                        Self::fit_integer(&Self::unextended(left, Some(&ty)), &ty),
                        Self::fit_integer(&Self::unextended(right, Some(&ty)), &ty),
                    ]),
                    dispatch: CallDispatch::Direct,
                    parameter_types: Arc::from(Vec::new()),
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
                evidence: origin.evidence.clone(),
            });
        }
        let width = {
            let synthetic = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("arm64.fmin"),
                    arguments: Arc::from(vec![(**left).clone(), (**right).clone()]),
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
                ty: origin.ty.clone(),
                evidence: origin.evidence.clone(),
            });
            Self::float_type_of(&synthetic, &[left.clone(), right.clone()])
        };
        let owner = Self::math_of(&width, &[left.clone(), right.clone()]);
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner, name)),
                display_name: Arc::from(name),
                receiver: None,
                arguments: Arc::from(vec![(**left).clone(), (**right).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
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
            ty: width,
            evidence: origin.evidence.clone(),
        })
    }

    fn clamp_call(
        value: &Arc<SemanticExpression>,
        low: &Arc<SemanticExpression>,
        high: &Arc<SemanticExpression>,
        origin: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(mathf_unity_type(), "Clamp")),
                display_name: Arc::from("Clamp"),
                receiver: None,
                arguments: Arc::from(vec![(**value).clone(), (**low).clone(), (**high).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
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
            ty: if matches!(
                &origin.ty,
                TypeConstraint::Float { .. } | TypeConstraint::ManagedValue { .. }
            ) {
                origin.ty.clone()
            } else {
                value.ty.clone()
            },
            evidence: origin.evidence.clone(),
        })
    }

    fn integer_operand_type(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        let widths: Vec<i32> = [left, right]
            .iter()
            .filter(|item| !Self::fits_int(item))
            .filter_map(|item| match &Self::unextended(item, None).ty {
                TypeConstraint::Integer { width, .. } if *width > 1 => Some(*width),
                _ => None,
            })
            .collect();
        let width = if widths.is_empty() {
            32
        } else if widths.iter().all(|w| *w <= 32) {
            32
        } else {
            *widths.iter().max().expect("non-empty")
        };
        TypeConstraint::Integer {
            width,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    fn same(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let a = Self::peel_cast(left, definitions);
        let b = Self::peel_cast(right, definitions);
        if Arc::ptr_eq(&a, &b) || a == b {
            return true;
        }
        match (&a.kind, &b.kind) {
            (
                SemanticExpressionKind::Local { id: x, .. },
                SemanticExpressionKind::Local { id: y, .. },
            ) => x == y,
            (
                SemanticExpressionKind::Parameter { index: x, .. },
                SemanticExpressionKind::Parameter { index: y, .. },
            ) => x == y,
            (
                SemanticExpressionKind::Constant { value: vx, .. },
                SemanticExpressionKind::Constant { value: vy, .. },
            ) => match (Self::try_double(vx), Self::try_double(vy)) {
                (Some(dx), Some(dy)) => dx == dy,
                _ => false,
            },
            (
                SemanticExpressionKind::Binary {
                    operator: oa,
                    left: la,
                    right: ra,
                },
                SemanticExpressionKind::Binary {
                    operator: ob,
                    left: lb,
                    right: rb,
                },
            ) => {
                oa == ob
                    && ((Self::same(la, lb, definitions) && Self::same(ra, rb, definitions))
                        || (matches!(oa.as_ref(), "+" | "*" | "+f" | "*f")
                            && Self::same(la, rb, definitions)
                            && Self::same(ra, lb, definitions)))
            }
            (
                SemanticExpressionKind::Unary {
                    operator: oa,
                    operand: pa,
                },
                SemanticExpressionKind::Unary {
                    operator: ob,
                    operand: pb,
                },
            ) => oa == ob && Self::same(pa, pb, definitions),
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    is_static: sa,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    is_static: sb,
                },
            ) => {
                ka.name == kb.name
                    && sa == sb
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(ra), Some(rb)) => Self::same(ra, rb, definitions),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: na,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: nb,
                    arguments: ab,
                    ..
                },
            ) => {
                na == nb
                    && aa.len() == ab.len()
                    && aa.iter().zip(ab.iter()).all(|(l, r)| {
                        Self::same(&Arc::new(l.clone()), &Arc::new(r.clone()), definitions)
                    })
            }
            _ => false,
        }
    }

    fn try_double(value: &ConstValue) -> Option<f64> {
        match value {
            ConstValue::F32(v) => Some(*v as f64),
            ConstValue::F64(v) => Some(*v),
            ConstValue::I32(v) => Some(*v as f64),
            ConstValue::I64(v) => Some(*v as f64),
            ConstValue::U32(v) => Some(*v as f64),
            ConstValue::U64(v) => Some(*v as f64),
            ConstValue::I16(v) => Some(*v as f64),
            ConstValue::U16(v) => Some(*v as f64),
            ConstValue::I8(v) => Some(*v as f64),
            ConstValue::U8(v) => Some(*v as f64),
            _ => None,
        }
    }

    fn try_half_sum(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "+f") {
            return None;
        }
        let left_half = Self::try_half(left, definitions)?;
        let right_half = Self::try_half(right, definitions)?;
        if !Self::same(&left_half, &right_half, definitions) {
            return None;
        }
        Some(left_half)
    }

    fn try_half(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let current = Self::peel_cast(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "*" | "*f") {
            return None;
        }
        if Self::is_half(right, definitions) {
            return (matches!(&left.ty, TypeConstraint::Float { .. })
                || matches!(&right.ty, TypeConstraint::Float { .. }))
            .then(|| left.clone());
        }
        if Self::is_half(left, definitions) {
            return (matches!(&left.ty, TypeConstraint::Float { .. })
                || matches!(&right.ty, TypeConstraint::Float { .. }))
            .then(|| right.clone());
        }
        None
    }

    fn is_half(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = Self::peel_cast(expression, definitions);
        Self::try_double_constant(&current) == Some(0.5)
    }

    fn try_double_constant(expression: &Arc<SemanticExpression>) -> Option<f64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        Self::try_double(value)
    }

    fn try_pair_lane_non_positive(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        components: &HashMap<i32, TypeKey>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let (bits, _zero_on_right) = Self::try_zero_side(left, right, definitions)?;
        let polarity = operator.as_ref() == "==";
        let peeled = Self::peel_low_bit(&bits, definitions);
        let mask = Self::try_lane_and(&peeled, definitions)?;
        let mut defined = SemanticDefinitions::deref(&mask, definitions);
        defined = Self::peel_or_zero(&defined, definitions);
        let inverted_operand = match &defined.kind {
            SemanticExpressionKind::Unary {
                operator: op,
                operand,
            } if op.as_ref() == "~" => SemanticDefinitions::deref(operand, definitions),
            _ => return None,
        };
        let (doubled, op, right_cmp) = Self::try_compare(&inverted_operand, definitions)?;
        if op != "<=" || !Self::is_zero(&right_cmp, definitions) {
            return None;
        }
        let vector = Self::try_doubled_pair(&doubled, definitions)?;
        let evidence = expression.evidence.clone();
        let flag = if matches!(&expression.ty, TypeConstraint::Integer { width: 1, .. }) {
            expression.ty.clone()
        } else {
            TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        let lane0 = Self::component(&vector, 0, components, definitions, &evidence);
        let lane1 = Self::component(&vector, 1, components, definitions, &evidence);
        let zero = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::F32(0.0),
                written_to_register: false,
            },
            ty: TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        });
        let relation = if polarity { "<=" } else { ">" };
        let join = if polarity { "||" } else { "&&" };
        let make = |lane: Arc<SemanticExpression>| {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(relation),
                    left: lane,
                    right: zero.clone(),
                },
                ty: flag.clone(),
                evidence: evidence.clone(),
            })
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(join),
                left: make(lane0),
                right: make(lane1),
            },
            ty: flag,
            evidence,
        }))
    }

    fn try_zero_side(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        if Self::is_zero(right, definitions) {
            return Some((left.clone(), true));
        }
        if Self::is_zero(left, definitions) {
            return Some((right.clone(), false));
        }
        None
    }

    fn peel_low_bit(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = Self::peel_cast(expression, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && operator.as_ref() == "&"
            && (Self::is_one(left, definitions) || Self::is_one(right, definitions))
        {
            let other = if Self::is_one(left, definitions) {
                right.clone()
            } else {
                left.clone()
            };
            current = Self::peel_cast(&other, definitions);
        }
        current
    }

    fn is_one(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        matches!(&current.kind, SemanticExpressionKind::Constant { value, .. }
            if matches!(value, ConstValue::I32(1) | ConstValue::I64(1) | ConstValue::U32(1) | ConstValue::U64(1)))
    }

    fn try_lane_and(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        if Self::is_lane(right, left, 1, definitions) {
            return Some(left.clone());
        }
        if Self::is_lane(left, right, 1, definitions) {
            return Some(right.clone());
        }
        if Self::is_lane(left, right, 0, definitions) && Self::is_lane(right, left, 1, definitions)
        {
            return Some(Self::lane_host(left));
        }
        None
    }

    fn is_lane(
        lane: &Arc<SemanticExpression>,
        host: &Arc<SemanticExpression>,
        index: i32,
        definitions: &Definitions,
    ) -> bool {
        let current = SemanticDefinitions::deref(lane, definitions);
        matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]) == Some(index as i64)
                && Self::same(&Arc::new(arguments[0].clone()), host, definitions))
    }

    fn lane_host(lane: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &lane.kind
            && name.as_ref() == "load.compound_part"
            && !arguments.is_empty()
        {
            return Arc::new(arguments[0].clone());
        }
        lane.clone()
    }

    fn peel_or_zero(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && operator.as_ref() == "|"
            && (Self::is_zero(left, definitions) || Self::is_zero(right, definitions))
        {
            return if Self::is_zero(left, definitions) {
                left.clone()
            } else {
                right.clone()
            };
        }
        current
    }

    fn try_doubled_pair(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut lanes: HashMap<i64, Arc<SemanticExpression>> = HashMap::new();
        let mut host = expression.clone();
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &host.kind
        {
            if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
                break;
            }
            let lane = SemanticConstants::try_int64(&arguments[1])?;
            lanes.insert(lane, Arc::new(arguments[2].clone()));
            host = Arc::new(arguments[0].clone());
        }
        let lane0 = lanes.get(&0)?;
        let lane1 = lanes.get(&1)?;
        if lanes.len() > 2
            || !Self::is_doubled_lane(lane0, &host, 0, definitions)
            || !Self::is_doubled_lane(lane1, &host, 1, definitions)
        {
            return None;
        }
        Some(host)
    }

    fn is_doubled_lane(
        expression: &Arc<SemanticExpression>,
        vector: &Arc<SemanticExpression>,
        lane: i32,
        definitions: &Definitions,
    ) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        matches!(&current.kind, SemanticExpressionKind::Binary { operator, left, right }
            if matches!(operator.as_ref(), "+" | "+f")
                && Self::same(left, right, definitions)
                && Self::is_lane(left, vector, lane, definitions))
    }

    fn component(
        vector: &Arc<SemanticExpression>,
        lane: i32,
        components: &HashMap<i32, TypeKey>,
        definitions: &Definitions,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let defined = SemanticDefinitions::deref(vector, definitions);
        let mut key: Option<TypeKey> = match &defined.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => match &vector.ty {
                TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                _ => None,
            },
        };
        if key.is_none()
            && let SemanticExpressionKind::Local { id, .. } = &vector.kind
            && let Some(known) = components.get(id)
        {
            key = Some(known.clone());
        }
        if let Some(owner) = key
            && let Some(name) = Self::component_name(&owner.name, lane)
        {
            let receiver = if matches!(&vector.kind, SemanticExpressionKind::Local { .. })
                && !matches!(&vector.ty, TypeConstraint::ManagedValue { .. })
            {
                Arc::new(SemanticExpression {
                    kind: vector.kind.clone(),
                    ty: TypeConstraint::ManagedValue {
                        ty: owner.clone(),
                        evidence: evidence.clone(),
                    },
                    evidence: vector.evidence.clone(),
                })
            } else if matches!(&defined.ty, TypeConstraint::ManagedValue { .. }) {
                defined.clone()
            } else {
                vector.clone()
            };
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: FieldKey::new(owner, Arc::from(name)),
                    receiver: Some(receiver),
                    is_static: false,
                },
                ty: TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            });
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.compound_part"),
                arguments: Arc::from(vec![
                    (**vector).clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(lane as i64),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: evidence.clone(),
                    },
                ]),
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
            ty: TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }

    fn collect_component_locals(method: &SemanticMethod) -> HashMap<i32, TypeKey> {
        let mut found: HashMap<i32, TypeKey> = HashMap::new();
        let mut conflict: HashSet<i32> = HashSet::new();
        for expression in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty: key, .. } = &expression.ty else {
                continue;
            };
            if Self::component_name(&key.name, 0).is_none() || conflict.contains(id) {
                continue;
            }
            match found.get(id) {
                Some(existing) if existing != key => {
                    found.remove(id);
                    conflict.insert(*id);
                }
                _ => {
                    found.insert(*id, key.clone());
                }
            }
        }
        found
    }

    fn mentions_local(expression: &Arc<SemanticExpression>, id: i32) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id: local, .. } if *local == id))
    }

    fn component_name(type_name: &str, lane: i32) -> Option<&'static str> {
        match (type_name, lane) {
            ("Vector2", 0) => Some("x"),
            ("Vector2", 1) => Some("y"),
            ("Vector3", 0) => Some("x"),
            ("Vector3", 1) => Some("y"),
            ("Vector3", 2) => Some("z"),
            ("Vector4" | "Quaternion", 0) => Some("x"),
            ("Vector4" | "Quaternion", 1) => Some("y"),
            ("Vector4" | "Quaternion", 2) => Some("z"),
            ("Vector4" | "Quaternion", 3) => Some("w"),
            ("Color", 0) => Some("r"),
            ("Color", 1) => Some("g"),
            ("Color", 2) => Some("b"),
            ("Color", 3) => Some("a"),
            _ => None,
        }
    }

    fn try_mask_bit_test(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "arm64.tbz" | "arm64.tbnz")
            && arguments.len() == 2
        {
            let bit_index = SemanticConstants::try_int64(&arguments[1])?;
            if !(0..32).contains(&bit_index) {
                return None;
            }
            let flag = if matches!(&expression.ty, TypeConstraint::Integer { width: 1, .. }) {
                expression.ty.clone()
            } else {
                TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                }
            };
            let tested_truth =
                Self::mask_truth(&Arc::new(arguments[0].clone()), definitions, &flag, 0)?;
            return Some(if name.as_ref() == "arm64.tbnz" {
                tested_truth
            } else {
                Self::not_expr(tested_truth, &flag)
            });
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let (bits, _zero_on_right) = Self::try_zero_side(left, right, definitions)?;
        let peeled_bits = Self::peel_cast(&bits, definitions);
        let SemanticExpressionKind::Binary {
            operator: and_op,
            left: and_left,
            right: and_right,
        } = &peeled_bits.kind
        else {
            return None;
        };
        if and_op.as_ref() != "&" {
            return None;
        }
        let mask = if Self::is_single_lane_bit(and_right, definitions) {
            Some(and_left.clone())
        } else if Self::is_single_lane_bit(and_left, definitions) {
            Some(and_right.clone())
        } else {
            None
        }?;
        let flag = if matches!(&expression.ty, TypeConstraint::Integer { width: 1, .. }) {
            expression.ty.clone()
        } else {
            TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        let truth = Self::mask_truth(&mask, definitions, &flag, 0)?;
        Some(if operator.as_ref() == "!=" {
            truth
        } else {
            Self::not_expr(truth, &flag)
        })
    }

    fn is_single_lane_bit(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        SemanticConstants::try_int64(&current)
            .is_some_and(|bit| bit > 0 && bit <= 0x8000_0000 && (bit & (bit - 1)) == 0)
    }

    fn mask_truth(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        flag: &TypeConstraint,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 8 {
            return None;
        }
        let current = SemanticDefinitions::deref(expression, definitions);
        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && arguments.len() == 2 => {
                let lane = SemanticConstants::try_int64(&arguments[1])?;
                let inserted =
                    Self::inserted_mask_lane(&Arc::new(arguments[0].clone()), lane, definitions)?;
                Self::mask_truth(&inserted, definitions, flag, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.lane_splat" && arguments.len() == 1 => Self::mask_truth(
                &Arc::new(arguments[0].clone()),
                definitions,
                flag,
                depth + 1,
            ),
            SemanticExpressionKind::Field { .. } => {
                let projected = HfaValuePacking::constructed_lane_arc(&current, definitions)?;
                Self::mask_truth(&projected, definitions, flag, depth + 1)
            }
            SemanticExpressionKind::Constant { .. } if Self::is_zero(&current, definitions) => {
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::Bool(false),
                        written_to_register: false,
                    },
                    ty: flag.clone(),
                    evidence: current.evidence.clone(),
                }))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                let (condition, when_true, when_false) = (
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                    Arc::new(arguments[2].clone()),
                );
                if Self::is_all_ones(&when_true) && Self::is_zero(&when_false, definitions) {
                    return Some(condition);
                }
                if Self::is_zero(&when_true, definitions) && Self::is_all_ones(&when_false) {
                    return Some(Self::not_expr(condition, flag));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.cmtst" && arguments.len() == 2 => {
                let norm_left = Self::normalize_integer_operand(&Arc::new(arguments[0].clone()));
                let norm_right = Self::normalize_integer_operand(&Arc::new(arguments[1].clone()));
                let int_type = if matches!(&norm_left.ty, TypeConstraint::Integer { .. }) {
                    norm_left.ty.clone()
                } else {
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: current.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    }
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("!="),
                        left: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from("&"),
                                left: Arc::new(norm_left),
                                right: Arc::new(norm_right),
                            },
                            ty: int_type.clone(),
                            evidence: current.evidence.clone(),
                        }),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(0),
                                written_to_register: false,
                            },
                            ty: int_type,
                            evidence: current.evidence.clone(),
                        }),
                    },
                    ty: flag.clone(),
                    evidence: current.evidence.clone(),
                }))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::compare_operator(name).is_some() && matches!(arguments.len(), 1 | 2) => {
                let op = Self::compare_operator(name)?;
                let is_int_compare = name.starts_with("arm64.cm");
                let arg_left = if is_int_compare {
                    Self::normalize_integer_operand(&Arc::new(arguments[0].clone()))
                } else {
                    arguments[0].clone()
                };
                let arg_right = if arguments.len() == 2 {
                    if is_int_compare {
                        Self::normalize_integer_operand(&Arc::new(arguments[1].clone()))
                    } else {
                        arguments[1].clone()
                    }
                } else if is_int_compare {
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: current.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: current.evidence.clone(),
                    }
                } else {
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::F32(0.0),
                            written_to_register: false,
                        },
                        ty: Self::float_type_of(&current, &[]),
                        evidence: current.evidence.clone(),
                    }
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(op),
                        left: Arc::new(arg_left),
                        right: Arc::new(arg_right),
                    },
                    ty: flag.clone(),
                    evidence: current.evidence.clone(),
                }))
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "~" => {
                let inner = Self::mask_truth(operand, definitions, flag, depth + 1)?;
                Some(Self::not_expr(inner, flag))
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "cast" | "bit_cast") =>
            {
                Self::mask_truth(operand, definitions, flag, depth + 1)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&" | "|" | "^") => {
                if Self::is_zero(left, definitions) || Self::is_zero(right, definitions) {
                    let other = if Self::is_zero(left, definitions) {
                        right.clone()
                    } else {
                        left.clone()
                    };
                    return if operator.as_ref() == "&" {
                        Some(Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::Bool(false),
                                written_to_register: false,
                            },
                            ty: flag.clone(),
                            evidence: current.evidence.clone(),
                        }))
                    } else {
                        Self::mask_truth(&other, definitions, flag, depth + 1)
                    };
                }
                let left_truth = Self::mask_truth(left, definitions, flag, depth + 1)?;
                let right_truth = Self::mask_truth(right, definitions, flag, depth + 1)?;
                if Self::is_false(&left_truth) || Self::is_false(&right_truth) {
                    let kept = if Self::is_false(&left_truth) {
                        right_truth
                    } else {
                        left_truth
                    };
                    return if operator.as_ref() == "&" {
                        Some(Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::Bool(false),
                                written_to_register: false,
                            },
                            ty: flag.clone(),
                            evidence: current.evidence.clone(),
                        }))
                    } else {
                        Some(kept)
                    };
                }
                let joined = match operator.as_ref() {
                    "&" => "&&",
                    "|" => "||",
                    _ => "!=",
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(joined),
                        left: left_truth,
                        right: right_truth,
                    },
                    ty: flag.clone(),
                    evidence: current.evidence.clone(),
                }))
            }
            _ => None,
        }
    }

    fn is_false(truth: &Arc<SemanticExpression>) -> bool {
        matches!(
            &truth.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(false),
                ..
            }
        )
    }

    fn is_all_ones(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if matches!(value, ConstValue::I32(-1) | ConstValue::I64(-1) | ConstValue::U32(u32::MAX) | ConstValue::U64(u64::MAX)))
    }

    fn inserted_mask_lane(
        vector: &Arc<SemanticExpression>,
        lane: i64,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = SemanticDefinitions::deref(vector, definitions);
        for _step in 0..8 {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && name.as_ref() == "insert.compound_part"
                && arguments.len() == 3
            {
                let index = SemanticConstants::try_int64(&arguments[1])?;
                if index == lane {
                    return Some(Arc::new(arguments[2].clone()));
                }
                current = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
                continue;
            }
            if matches!(&current.kind, SemanticExpressionKind::Constant { .. })
                && Self::is_zero(&current, definitions)
            {
                return Some(current.clone());
            }
            return None;
        }
        None
    }

    fn not_expr(
        operand: Arc<SemanticExpression>,
        flag: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Unary {
            operator,
            operand: inner,
        } = &operand.kind
            && operator.as_ref() == "!"
        {
            return inner.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("!"),
                operand: operand.clone(),
            },
            ty: flag.clone(),
            evidence: operand.evidence.clone(),
        })
    }

    fn try_masked_value(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        Self::masked_value_side(left, right, expression, definitions)
            .or_else(|| Self::masked_value_side(right, left, expression, definitions))
    }

    fn masked_value_side(
        value: &Arc<SemanticExpression>,
        mask: &Arc<SemanticExpression>,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut compare = Self::peel_cast(mask, definitions);
        let mut inverted = false;
        if let SemanticExpressionKind::Unary { operator, operand } = &compare.kind
            && operator.as_ref() == "~"
        {
            inverted = true;
            compare = Self::peel_cast(operand, definitions);
        }
        let TypeConstraint::Float { width, .. } = &value.ty else {
            return None;
        };
        if Self::is_comparison_mask(value, definitions) {
            return None;
        }
        let (left, _op, right) = Self::try_compare(&compare, definitions)?;
        let lane_float = |operand: &Arc<SemanticExpression>| matches!(&operand.ty, TypeConstraint::Float { width: w, .. } if w == width);
        if !lane_float(&left) || !lane_float(&right) {
            return None;
        }
        let zero = SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: if *width == 64 {
                    ConstValue::F64(0.0)
                } else {
                    ConstValue::F32(0.0)
                },
                written_to_register: false,
            },
            ty: value.ty.clone(),
            evidence: expression.evidence.clone(),
        };
        let select = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("ssa.select"),
                arguments: Arc::from(if inverted {
                    vec![(*compare).clone(), zero, (**value).clone()]
                } else {
                    vec![(*compare).clone(), (**value).clone(), zero]
                }),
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
            ty: value.ty.clone(),
            evidence: expression.evidence.clone(),
        });
        Self::try_simd_bound(&select, definitions)
            .or_else(|| Self::try_scalar_select(&select, definitions))
    }

    fn is_comparison_mask(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let mut peeled = Self::peel_cast(expression, definitions);
        if let SemanticExpressionKind::Unary { operator, operand } = &peeled.kind
            && operator.as_ref() == "~"
        {
            peeled = Self::peel_cast(operand, definitions);
        }
        if matches!(&peeled.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if Self::compare_operator(name).is_some())
        {
            return true;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && matches!(operator.as_ref(), "&" | "|" | "^")
        {
            return (Self::is_comparison_mask(left, definitions)
                && (Self::is_comparison_mask(right, definitions)
                    || Self::is_uniform_bits(right, definitions)))
                || (Self::is_comparison_mask(right, definitions)
                    && Self::is_uniform_bits(left, definitions));
        }
        false
    }

    fn is_uniform_bits(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let peeled = Self::peel_cast(expression, definitions);
        let SemanticExpressionKind::Constant { value, .. } = &peeled.kind else {
            return false;
        };
        match value {
            ConstValue::F32(v) => matches!(v.to_bits(), 0 | u32::MAX),
            ConstValue::F64(v) => matches!(v.to_bits(), 0 | u64::MAX),
            _ => matches!(
                SemanticConstants::try_int64_value(value),
                Some(0) | Some(-1)
            ),
        }
    }

    fn try_float_to_int_sentinel(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && Self::is_bit_select(name)
            && let Some((select_mask, select_true, select_false)) =
                Self::try_select(expression, definitions)
            && let Some((select_left, select_op, select_right)) =
                Self::try_compare(&select_mask, definitions)
        {
            let condition = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(select_op),
                    left: select_left.clone(),
                    right: select_right.clone(),
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: select_mask.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: select_mask.evidence.clone(),
            });
            let resolve =
                |value: &Arc<SemanticExpression>| SemanticDefinitions::deref(value, definitions);
            return FloatToIntSentinelFold::try_fold(
                &condition,
                &select_true,
                &select_false,
                Some(&resolve),
            );
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return Self::folded_float_to_int_sentinel(expression, definitions);
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return Self::folded_float_to_int_sentinel(expression, definitions);
        }
        let (mask, when_true, when_false) = (
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            Arc::new(arguments[2].clone()),
        );
        let Some((left, op, right)) = Self::try_compare(&mask, definitions) else {
            return Self::folded_float_to_int_sentinel(expression, definitions);
        };
        if op != "==" {
            return Self::folded_float_to_int_sentinel(expression, definitions);
        }
        let condition = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("=="),
                left: left.clone(),
                right: right.clone(),
            },
            ty: TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: mask.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: mask.evidence.clone(),
        });
        let false_arm = SemanticDefinitions::deref(&when_false, definitions);
        let Some(value) = FloatToIntSentinel::try_unwrap(
            &condition,
            &SemanticDefinitions::deref(&when_true, definitions),
            &false_arm,
        ) else {
            return Self::folded_float_to_int_sentinel(expression, definitions);
        };
        let integer = if matches!(&false_arm.ty, TypeConstraint::Integer { .. }) {
            false_arm.ty.clone()
        } else if matches!(&expression.ty, TypeConstraint::Integer { .. }) {
            expression.ty.clone()
        } else {
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("float_convert"),
                operand: value,
            },
            ty: integer,
            evidence: expression.evidence.clone(),
        }))
    }

    fn folded_float_to_int_sentinel(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let resolve =
            |value: &Arc<SemanticExpression>| SemanticDefinitions::deref(value, definitions);
        FloatToIntSentinelFold::try_fold_select(expression, Some(&resolve))
    }

    fn try_inf_flush(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let (mask, when_true, when_false) = Self::try_select(expression, definitions)?;
        let (left, op, right) = Self::try_compare(&mask, definitions)?;
        if op != "==" {
            return None;
        }
        if Self::is_positive_infinity(&right, definitions)
            && Self::is_zero_like(&when_true, definitions)
            && Self::is_kept_finite(&when_false, &left, definitions)
        {
            return Some(when_false);
        }
        if Self::is_positive_infinity(&left, definitions)
            && Self::is_zero_like(&when_true, definitions)
            && Self::is_kept_finite(&when_false, &right, definitions)
        {
            return Some(when_false);
        }
        None
    }

    fn is_kept_finite(
        kept: &Arc<SemanticExpression>,
        compared: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        if Self::same(kept, compared, definitions) {
            return true;
        }
        let peeled = Self::peel_cast(kept, definitions);
        matches!(&peeled.kind, SemanticExpressionKind::Field { receiver: Some(receiver), .. }
            if Self::same(receiver, compared, definitions))
    }

    fn is_positive_infinity(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let current = Self::peel_cast(expression, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "arm64.dup"
            && arguments.len() == 1
        {
            return Self::is_positive_infinity(&Arc::new(arguments[0].clone()), definitions);
        }
        let SemanticExpressionKind::Constant { value, .. } = &current.kind else {
            return false;
        };
        match value {
            ConstValue::F32(v) => v.is_infinite() && v.is_sign_positive(),
            ConstValue::F64(v) => v.is_infinite() && v.is_sign_positive(),
            ConstValue::I32(bits) => *bits == 0x7F80_0000,
            ConstValue::U32(bits) => *bits == 0x7F80_0000,
            ConstValue::I64(bits) => matches!(*bits, 0x7F80_0000 | 0x7FF0_0000_0000_0000),
            ConstValue::U64(bits) => matches!(*bits, 0x7F80_0000_u64 | 0x7FF0_0000_0000_0000_u64),
            _ => false,
        }
    }

    fn recover_inf_flush_value(
        dest: &Arc<SemanticExpression>,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        if !Self::is_zero_like(dest, definitions) {
            return None;
        }
        if Self::is_positive_infinity(right, definitions) {
            return Some(left.clone());
        }
        Self::is_positive_infinity(left, definitions).then(|| right.clone())
    }

    fn is_zero_like(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = Self::peel_cast(expression, definitions);
        let SemanticExpressionKind::Constant { value, .. } = &current.kind else {
            return false;
        };
        match value {
            ConstValue::F32(v) => *v == 0.0,
            ConstValue::F64(v) => *v == 0.0,
            ConstValue::I32(bits) => *bits == 0 || *bits == i32::MIN,
            ConstValue::I64(bits) => matches!(*bits, 0 | -2_147_483_648 | 2_147_483_648),
            ConstValue::U32(bits) => matches!(*bits, 0 | 0x8000_0000),
            ConstValue::U64(bits) => matches!(*bits, 0 | 0x8000_0000),
            ConstValue::Null => true,
            _ => SemanticConstants::try_int64_value(value) == Some(0),
        }
    }

    fn peel_cast(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = Self::deref_component(expression, definitions);
        for _depth in 0..4 {
            let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
                return current;
            };
            if matches!(operator.as_ref(), "~" | "-" | "!") {
                return current;
            }
            current = Self::deref_component(operand, definitions);
        }
        current
    }

    fn deref_component(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = SemanticDefinitions::deref(expression, definitions);
        let mut visited: HashSet<i32> = HashSet::new();
        for _hops in 0..32 {
            let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } = &current.kind
            else {
                break;
            };
            let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind else {
                break;
            };
            if !visited.insert(*owner_id) {
                break;
            }
            let Some(constructed) = definitions.get(owner_id) else {
                break;
            };
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } = &constructed.kind
            else {
                break;
            };
            if !members.is_empty() {
                break;
            }
            let at = (0..arguments.len()).find(|lane| {
                Self::component_name(&object_type.name, *lane as i32) == Some(key.name.as_ref())
            });
            let Some(at) = at else {
                break;
            };
            current = SemanticDefinitions::deref(&Arc::new(arguments[at].clone()), definitions);
        }
        current
    }

    fn is_zero(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        matches!(&current.kind, SemanticExpressionKind::Constant { value, .. }
            if matches!(value, ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U32(0) | ConstValue::U64(0) | ConstValue::F32(0.0) | ConstValue::F64(0.0) | ConstValue::Null))
    }

    fn is_libm_owner(method: Option<&MethodKey>) -> bool {
        method.is_none_or(|method| {
            matches!(
                method.declaring_type.name.as_ref(),
                "MathF" | "Mathf" | "Math"
            )
        })
    }
}
