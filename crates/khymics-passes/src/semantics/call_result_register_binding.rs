//! Port of `Khymics.Decompiler/Semantics/CallResultRegisterBinding.cs`.
//!
//! 调用结果寄存器按身份绑定（docs/ORIGIN_ENGINE.md M3 的第一块：调用结果是根，身份 =（哪条调用指令，哪颗寄存器））。
//! 调用之后、重新定义之前被读到的寄存器只能是结果寄存器，装的是返回值的哪一部分由返回类型定。
//! 这里只按身份：占位值 → 来源引擎查出（调用指令，寄存器）→ 语义层证据里恰好带着这条调用指令、并且支配这次读的那一句调用 →
//! 按它已解出的返回类型定角色 → 写成那次调用结果的整颗 / 元素 / 第几格。
//!
//! NOTE(port): C# keys `SsaOperation` dictionaries by reference equality;
//! per project convention Rust uses
//! `analysis::specialization::runtime_specializer::operation_match_key` as
//! the identity key. `OriginScope.Current` maps to `OriginScope::current()`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint, TypeConstraintShape,
};

use crate::analysis::origins::call_result_roles::{CallResultRoles, ResultRole, ResultRoleKind};
use crate::analysis::origins::origin_analysis::OriginFacts;
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::specialization::runtime_specializer::{
    OperationMatchKey, operation_match_key,
};

use super::access_path_folding::AccessPathFolding;
use super::instance_offset_fields::InstanceOffsetFields;
use super::register_lanes::RegisterLanes;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_resolvers::{AbiLayoutClassifier, IInstanceFieldLookup};

const CLOBBER_PREFIX: &str = "调用破坏了 caller-saved 寄存器";
const LIVE_IN_PREFIX: &str = "未绑定的 SSA live-in ";

/// C# `record CallResultRegisterBindingResult(SemanticMethod Method, int Bound)`.
#[derive(Debug)]
pub struct CallResultRegisterBindingResult {
    pub method: SemanticMethod,
    pub bound: i32,
}

pub struct CallResultRegisterBinding;

struct ReadSite {
    block: i32,
    index: usize,
    placeholder: Arc<SemanticExpression>,
    call_key: OperationMatchKey,
    register: String,
}

impl CallResultRegisterBinding {
    pub fn apply(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> CallResultRegisterBindingResult {
        let Some(facts) = OriginScope::current() else {
            return CallResultRegisterBindingResult { method, bound: 0 };
        };
        let Some(abi) = abi else {
            return CallResultRegisterBindingResult { method, bound: 0 };
        };

        // 占位值的每一处出现：在哪一句里、是哪次调用的哪颗寄存器。
        let mut reads: Vec<ReadSite> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let Some((call, register)) = Self::result_register(&facts, &expression) {
                        reads.push(ReadSite {
                            block: block.id,
                            index,
                            placeholder: expression.clone(),
                            call_key: operation_match_key(&call),
                            register,
                        });
                    }
                }
            }
        }
        if reads.is_empty() {
            return CallResultRegisterBindingResult { method, bound: 0 };
        }

        // 语义层的调用语句：证据里恰好一条调用指令的顶层调用。尾巴复制会让同一条指令有几句。
        let wanted: HashSet<OperationMatchKey> =
            reads.iter().map(|read| read.call_key.clone()).collect();
        let mut sites: IndexMap<OperationMatchKey, Vec<(i32, usize, Arc<SemanticExpression>)>> =
            IndexMap::new();
        let mut assignments: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *assignments.entry(*id).or_insert(0) += 1;
                }
                let call = match &statement.kind {
                    SemanticStatementKind::Assign { value, .. }
                    | SemanticStatementKind::Expression { value }
                        if matches!(&value.kind, SemanticExpressionKind::Call { .. }) =>
                    {
                        Some(value.clone())
                    }
                    _ => None,
                };
                if let Some(call) = call {
                    let ops = facts.calls_in(&call.evidence);
                    if let [operation] = ops.as_slice()
                        && wanted.contains(&operation_match_key(operation))
                    {
                        sites
                            .entry(operation_match_key(operation))
                            .or_default()
                            .push((block.id, index, call));
                    }
                }
            }
        }

        let mut dominators: Option<SemanticDominators> = None;
        let mut next_local = method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|expr| match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        // 调用语句 → 承载整颗返回值的局部（现成的只赋值一次的结果局部，或新起的）。
        let mut carriers: HashMap<(i32, usize), (Arc<SemanticExpression>, bool)> = HashMap::new();
        // 按出现的位置记替换：同一个占位结点对象可能出现在几句里，各处支配它的调用语句不一定是同一句。
        // NOTE(port): replacements/garbage 以结构相等为键（Rust IR 的 Call 实参按值存储，
        // 指针身份跨 Walk/Map 不保持；C# 是引用相等）。
        let mut replacements: HashMap<
            (i32, usize),
            Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)>,
        > = HashMap::new();
        // 调用之后确定没有值的寄存器（按出现的位置）：不是那次调用的结果寄存器。
        let mut undefined: HashMap<(i32, usize), Vec<Arc<SemanticExpression>>> = HashMap::new();
        let mut retyped: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut bound = 0i32;

        for read in &reads {
            // x2–x17、v4 以上对任何返回类型都不是结果寄存器：不用知道调的是谁。
            if CallResultRoles::of(None, &read.register, Some(abi)).kind == ResultRoleKind::None {
                undefined
                    .entry((read.block, read.index))
                    .or_default()
                    .push(read.placeholder.clone());
                continue;
            }

            let already = replacements
                .get(&(read.block, read.index))
                .is_some_and(|done| {
                    done.iter().any(|(ph, _)| {
                        SemanticDefinitions::structurally_equal(ph, &read.placeholder)
                    })
                });
            if already {
                continue;
            }
            let Some(candidates) = sites.get(&read.call_key) else {
                continue;
            };
            let dominating: Vec<&(i32, usize, Arc<SemanticExpression>)> = candidates
                .iter()
                .filter(|site| {
                    if site.0 == read.block {
                        site.1 < read.index
                    } else {
                        dominators
                            .get_or_insert_with(|| SemanticDominators::compute(&method))
                            .dominates(site.0, read.block)
                    }
                })
                .take(2)
                .collect();
            let chosen = match dominating.as_slice() {
                [only] => *only,
                _ => {
                    // 这次调用的返回值确定不占这颗寄存器（返回 void、标量不占 x1……）：调用之后它里面没有值，见下面的死实参。
                    if let [known] = dominating.as_slice()
                        && !matches!(
                            &known.2.ty,
                            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                        )
                        && CallResultRoles::of(Some(&known.2.ty), &read.register, Some(abi)).kind
                            == ResultRoleKind::None
                    {
                        undefined
                            .entry((read.block, read.index))
                            .or_default()
                            .push(read.placeholder.clone());
                    }
                    continue;
                }
            };
            if matches!(
                &chosen.2.ty,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            ) {
                continue;
            }
            let role = CallResultRoles::of(Some(&chosen.2.ty), &read.register, Some(abi));
            if !role.carries() {
                continue;
            }

            let key = (chosen.0, chosen.1);
            if !carriers.contains_key(&key) {
                let statement = &method
                    .blocks
                    .iter()
                    .find(|block| block.id == chosen.0)
                    .expect("site block exists")
                    .statements[chosen.1];
                let carrier = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        // 现成的结果局部当承载：只赋值一次（就是这次调用），并且没被按寄存器宽度定成别的型。
                        let target_id = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        if assignments.get(&target_id).copied().unwrap_or(0) != 1
                            || !(matches!(&target.ty, TypeConstraint::Unknown { .. })
                                || TypeConstraintShape::same(Some(&target.ty), Some(&chosen.2.ty))
                                || role.kind == ResultRoleKind::Whole)
                        {
                            continue;
                        }
                        (target.clone(), false)
                    }
                    _ => {
                        let local = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Local {
                                id: next_local,
                                preferred_name: None,
                                ssa_identity: 0,
                            },
                            ty: chosen.2.ty.clone(),
                            evidence: chosen.2.evidence.clone(),
                        });
                        next_local += 1;
                        (local, true)
                    }
                };
                carriers.insert(key, carrier);
            }
            let (carrier_local, carrier_fresh) = carriers.get(&key).cloned().unwrap();

            let whole = Arc::new(SemanticExpression {
                kind: carrier_local.kind.clone(),
                ty: chosen.2.ty.clone(),
                evidence: carrier_local.evidence.clone(),
            });
            let evidence = read.placeholder.evidence.clone();
            let value = match role.kind {
                ResultRoleKind::Whole => Some(whole.clone()),
                ResultRoleKind::Element => Some(Self::element(&whole, role, lookup, &evidence)),
                ResultRoleKind::Word => Some(Self::word(&whole, role, &evidence)),
                _ => None,
            };
            let Some(value) = value else {
                continue;
            };

            replacements
                .entry((read.block, read.index))
                .or_default()
                .push((read.placeholder.clone(), value));
            bound += 1;
            // 结果局部降层时没定型（目标没解出）的，各处出现一并按返回类型定；已按寄存器宽度定了型的（v0 的 f32）留给 HFA 整颗认定那一层。
            if !carrier_fresh && matches!(&carrier_local.ty, TypeConstraint::Unknown { .. }) {
                if let SemanticExpressionKind::Local { id, .. } = &carrier_local.kind {
                    retyped.insert(*id, chosen.2.ty.clone());
                }
            }
        }

        if bound == 0 && undefined.is_empty() {
            return CallResultRegisterBindingResult { method, bound: 0 };
        }

        let dead = std::cell::Cell::new(0i32);
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                let here = replacements.get(&(block.id, index));
                let garbage = undefined.get(&(block.id, index));
                let has_here = here.is_some_and(|h| !h.is_empty());
                let has_garbage = garbage.is_some_and(|g| !g.is_empty());
                let mut next_statement = if !has_here && !has_garbage && retyped.is_empty() {
                    statement.clone()
                } else {
                    let here_ref = here;
                    let garbage_ref = garbage;
                    SemanticExpressionMap::map_statement(statement, &|expression| {
                        if let SemanticExpressionKind::Unknown { .. } = &expression.kind
                            && let Some(map) = here_ref
                            && let Some((_, value)) = map.iter().find(|(ph, _)| {
                                SemanticDefinitions::structurally_equal(ph, &expression)
                            })
                        {
                            return value.clone();
                        }
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                            && let Some(ty) = retyped.get(id)
                            && matches!(&expression.ty, TypeConstraint::Unknown { .. })
                        {
                            return Arc::new(SemanticExpression {
                                kind: expression.kind.clone(),
                                ty: ty.clone(),
                                evidence: expression.evidence.clone(),
                            });
                        }
                        if let Some(garbage_set) = garbage_ref {
                            let mut dead_count = dead.get();
                            let replaced =
                                Self::dead_arguments(&expression, garbage_set, &mut dead_count);
                            dead.set(dead_count);
                            if let Some(arguments) = replaced {
                                let mut kind = expression.kind.clone();
                                match &mut kind {
                                    SemanticExpressionKind::Call {
                                        arguments: args, ..
                                    }
                                    | SemanticExpressionKind::NewObject {
                                        arguments: args, ..
                                    } => {
                                        *args = arguments;
                                    }
                                    _ => {}
                                }
                                return Arc::new(SemanticExpression {
                                    kind,
                                    ty: expression.ty.clone(),
                                    evidence: expression.evidence.clone(),
                                });
                            }
                        }
                        expression
                    })
                };

                if let Some((carrier_local, true)) = carriers.get(&(block.id, index)).cloned() {
                    let carrier_call = match &next_statement.kind {
                        SemanticStatementKind::Expression { value } => Some(value.clone()),
                        SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
                        _ => None,
                    };
                    if matches!(
                        &next_statement.kind,
                        SemanticStatementKind::Expression { .. }
                    ) && carrier_call
                        .as_ref()
                        .is_some_and(|v| matches!(&v.kind, SemanticExpressionKind::Call { .. }))
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: carrier_local,
                                value: carrier_call.unwrap(),
                            },
                            evidence: next_statement.evidence.clone(),
                        });
                        continue;
                    }
                    if let SemanticStatementKind::Assign { target, .. } = &next_statement.kind
                        && carrier_call
                            .as_ref()
                            .is_some_and(|v| matches!(&v.kind, SemanticExpressionKind::Call { .. }))
                    {
                        let call_value = carrier_call.unwrap();
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: carrier_local.clone(),
                                value: call_value,
                            },
                            evidence: next_statement.evidence.clone(),
                        });
                        next_statement = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: carrier_local,
                            },
                            evidence: next_statement.evidence.clone(),
                        };
                    }
                }
                statements.push(next_statement);
            }
            blocks.push(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }

        if bound == 0 && dead.get() == 0 {
            return CallResultRegisterBindingResult { method, bound: 0 };
        }

        CallResultRegisterBindingResult {
            method: AccessPathFolding::with_blocks(&method, blocks),
            bound: bound + dead.get(),
        }
    }

    /// 实参位置上是「调用之后确定没有值的寄存器」：这个实参在机器码里不存在。传什么都不改变行为，写成形参类型的默认值。
    /// 只换直接摆在实参位置上的；拿去运算、写进内存的没有值的寄存器照旧留成看得见的未知值。
    fn dead_arguments(
        expression: &Arc<SemanticExpression>,
        garbage: &[Arc<SemanticExpression>],
        dead: &mut i32,
    ) -> Option<Arc<[SemanticExpression]>> {
        let (arguments, parameters): (&[SemanticExpression], &[TypeConstraint]) =
            match &expression.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => (arguments, parameter_types),
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => (arguments, parameter_types),
                _ => return None,
            };
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            if !matches!(&argument.kind, SemanticExpressionKind::Unknown { .. })
                || !garbage.iter().any(|ph| {
                    SemanticDefinitions::structurally_equal(ph, &Arc::new(argument.clone()))
                })
            {
                continue;
            }
            let ty = if !parameters.is_empty()
                && index < parameters.len()
                && !matches!(
                    &parameters[index],
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                ) {
                parameters[index].clone()
            } else {
                argument.ty.clone()
            };
            let builder = builder.get_or_insert_with(|| arguments.to_vec());
            builder[index] = SemanticExpression {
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
                evidence: argument.evidence.clone(),
            };
            *dead += 1;
        }
        builder.map(Arc::from)
    }

    /// 结果寄存器在调用之后被读到的那些调用（按身份：占位值 → 调用指令）。
    pub fn calls_with_read_results(method: &SemanticMethod) -> HashSet<OperationMatchKey> {
        let mut calls: HashSet<OperationMatchKey> = HashSet::new();
        let Some(facts) = OriginScope::current() else {
            return calls;
        };
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let Some((call, _)) = Self::result_register(&facts, &expression) {
                        calls.insert(operation_match_key(&call));
                    }
                }
            }
        }
        calls
    }

    /// 每次调用之后被占位值读取的结果寄存器集合（按来源引擎身份）。
    pub fn read_result_registers(
        method: &SemanticMethod,
    ) -> IndexMap<OperationMatchKey, HashSet<String>> {
        let mut map: IndexMap<OperationMatchKey, HashSet<String>> = IndexMap::new();
        let Some(facts) = OriginScope::current() else {
            return map;
        };
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let Some((call, register)) = Self::result_register(&facts, &expression) {
                        map.entry(operation_match_key(&call))
                            .or_default()
                            .insert(register);
                    }
                }
            }
        }
        map
    }

    /// 内联没有签名的纯浮点原生函数后，把调用点之后按来源身份读到该函数结果寄存器（`v0..v3`）的占位值直接绑定到对应的内联结果局部。
    pub fn bind_native_result_registers(
        method: SemanticMethod,
        call: &khymics_core::ir::SsaOperation,
        register_locals: &HashMap<String, Arc<SemanticExpression>>,
    ) -> SemanticMethod {
        if register_locals.is_empty() {
            return method;
        }
        let Some(facts) = OriginScope::current() else {
            return method;
        };
        let call_key = operation_match_key(call);
        let mut changed = false;
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let mut block_changed = false;
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                            if let Some((owner, register)) =
                                Self::result_register(&facts, &expression)
                                && operation_match_key(&owner) == call_key
                                && let Some(local) = register_locals.get(&register)
                            {
                                return local.clone();
                            }
                            expression
                        });
                        if next != *statement {
                            block_changed = true;
                        }
                        next
                    })
                    .collect();
                if block_changed {
                    changed = true;
                }
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(if block_changed {
                        statements
                    } else {
                        block.statements.to_vec()
                    }),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        if changed {
            AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    /// 身份核对，给还按「降层记下的结果局部号」接占位的旧趟用：占位值在 SSA 里是被哪条调用指令破坏出来的，`producer` 就得是那条指令的调用。
    /// 记号记的是局部号——共享尾巴按臂换号之后，同一个号可能只剩别的臂上的那次调用。
    /// 引擎说不出占位是哪次调用的（别的方法体里搬进来的）照旧放行。
    pub fn same_call(placeholder: &SemanticExpression, producer: &SemanticExpression) -> bool {
        let Some(facts) = OriginScope::current() else {
            return true;
        };
        let Some((killer, _)) = Self::result_register(&facts, placeholder) else {
            return true;
        };
        let killer_key = operation_match_key(&killer);
        facts
            .calls_in(&producer.evidence)
            .iter()
            .any(|call| operation_match_key(call) == killer_key)
    }

    /// 占位值是哪次调用之后的哪颗寄存器；不是调用结果寄存器（入口就没人写过的活入值、别的指令破坏的）为空。
    pub fn result_register(
        facts: &OriginFacts,
        unknown: &SemanticExpression,
    ) -> Option<(khymics_core::ir::SsaOperation, String)> {
        let SemanticExpressionKind::Unknown { reason, address } = &unknown.kind else {
            return None;
        };
        let address = (*address)?;
        if let Some(register) = reason.strip_prefix(CLOBBER_PREFIX) {
            let register = register.trim();
            if register.is_empty() || register.contains(' ') {
                return None;
            }
            return facts
                .call_at(address)
                .map(|call| (call, register.to_string()));
        }
        let name = reason.strip_prefix(LIVE_IN_PREFIX)?;
        let name = match name.find(' ') {
            Some(end) => &name[..end],
            None => name,
        };
        // 「R#版本」：SSA 里这颗值若是被一次调用破坏出来的版本，就是那次调用之后的 R。
        let hash = name.find('#')?;
        if hash == 0 {
            return None;
        }
        let version: i32 = name[hash + 1..].parse().ok()?;
        let value = facts.value_named(&name[..hash], version)?;
        let (killer, variable) = facts.call_of(value)?;
        if OriginFacts::call_address(&killer) == Some(address) {
            Some((killer, variable))
        } else {
            None
        }
    }

    /// HFA 的第 k 个元素：布局上那个位移的同宽浮点字段，找不到写成第 k 条 lane。
    fn element(
        whole: &Arc<SemanticExpression>,
        role: ResultRole,
        lookup: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if let Some(lookup) = lookup
            && let TypeConstraint::ManagedValue { ty: owner, .. } = &whole.ty
            && let Some(field) = InstanceOffsetFields::resolve(
                owner,
                role.index as i64 * (role.width / 8) as i64,
                whole,
                lookup,
                None,
                evidence,
                None,
            )
            && matches!(&field.ty, TypeConstraint::Float { width, .. } if *width == role.width)
        {
            return Arc::new(field);
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.compound_part"),
                arguments: Arc::from([
                    (**whole).clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: khymics_core::ir::ConstValue::I64(role.index as i64),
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
                width: role.width,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }

    /// 两寄存器聚合的第 k 个 8 字节：写成值的第 k 格（`RegisterLanes.LoadLane`）。
    fn word(
        whole: &Arc<SemanticExpression>,
        role: ResultRole,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        RegisterLanes::load_lane(whole, role.index, evidence)
    }
}
