//! Port of `Khymics.Decompiler/Semantics/RuntimeStructureFolding.cs`.
//! icall 间接调用重写经 `VirtualDispatchFolding::bind_native_call` +
//! `IndirectResultAbi::admit`（C# `BindNativeCall` + `IndirectResultAbi.Admit`）。

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::{EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, ManagedArrayType, SemanticBlock,
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint, TypeofName,
};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::profiles::Il2CppRuntimeLayout;

use super::runtime_structure_facts::{IRuntimeStructureFacts, RuntimeObject, RuntimeObjectKind};
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    DispatchMethodInfo, IStaticFieldLookup, IVirtualDispatchResolver, MetadataUsageBinding,
    MetadataUsageKind, SemanticConstantValue,
};
use super::virtual_dispatch_folding::VirtualDispatchFolding;

/// C# `{struct}Result` — 内部；公开 `apply` 保持既有签名。
pub struct RuntimeStructureFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 抽象值。
#[derive(Clone, Debug)]
enum Value {
    /// 镜像里一个已知的数值地址。
    Address {
        at: u64,
        origin: u64,
        relocated: bool,
    },
    /// 一个运行时对象的指针。
    Object {
        item: RuntimeObject,
        shared: bool,
        in_scope: bool,
    },
    CurrentMethod,
    StaticFields(TypeKey),
    ClassRgctx(TypeKey),
    MethodRgctx(MethodKey),
    Interior {
        base: Box<Value>,
        offset: i64,
    },
    Instance(TypeKey),
    InstanceKlass(TypeKey),
    InternalCall(DispatchMethodInfo),
}

/// 运行时结构来源推断：沿定义链对每颗值做抽象解释，证明的值换成标准写法。
pub struct RuntimeStructureFolding;

pub const INTERNAL_CALL_PREFIX: &str = "runtime.icall:";

/// `Value` 没有 `PartialEq`（`RuntimeObject`/`DispatchMethodInfo` 未派生）：按判别式与关键字段比，
/// 够用在「几路来源是不是同一颗值」的判定（常量字段不在内）。
fn same_value(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (
            Value::Address {
                at: a1,
                origin: o1,
                relocated: r1,
            },
            Value::Address {
                at: a2,
                origin: o2,
                relocated: r2,
            },
        ) => a1 == a2 && o1 == o2 && r1 == r2,
        (
            Value::Object {
                item: i1,
                shared: s1,
                in_scope: c1,
            },
            Value::Object {
                item: i2,
                shared: s2,
                in_scope: c2,
            },
        ) => {
            std::mem::discriminant(&i1.kind) == std::mem::discriminant(&i2.kind)
                && i1.binding.display_name == i2.binding.display_name
                && i1.binding.ty == i2.binding.ty
                && i1.binding.method == i2.binding.method
                && s1 == s2
                && c1 == c2
        }
        (Value::CurrentMethod, Value::CurrentMethod) => true,
        (Value::StaticFields(a), Value::StaticFields(b)) => a == b,
        (Value::ClassRgctx(a), Value::ClassRgctx(b)) => a == b,
        (Value::MethodRgctx(a), Value::MethodRgctx(b)) => a == b,
        (
            Value::Interior {
                base: b1,
                offset: o1,
            },
            Value::Interior {
                base: b2,
                offset: o2,
            },
        ) => o1 == o2 && same_value(b1, b2),
        (Value::Instance(a), Value::Instance(b)) => a == b,
        (Value::InstanceKlass(a), Value::InstanceKlass(b)) => a == b,
        (Value::InternalCall(a), Value::InternalCall(b)) => {
            a.method == b.method && a.name == b.name
        }
        _ => false,
    }
}

impl RuntimeStructureFolding {
    /// 一颗值是不是规范写法的 klass，且 T 正是 Il2CppDefaults 里某一格指向的类。
    pub fn is_defaults_class_token(
        expression: &SemanticExpression,
        lookup: &dyn IStaticFieldLookup,
    ) -> Option<TypeKey> {
        is_defaults_class_token(expression, lookup)
    }

    pub fn has_internal_call_pointers(method: &SemanticMethod) -> bool {
        method.blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                SemanticExpressionWalk::all_statement(s).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.as_ref().starts_with(INTERNAL_CALL_PREFIX))
                })
            })
        })
    }

    pub fn apply(
        method: SemanticMethod,
        facts: Option<&dyn IRuntimeStructureFacts>,
        statics: Option<&dyn IStaticFieldLookup>,
        dispatch: Option<&dyn IVirtualDispatchResolver>,
    ) -> SemanticMethod {
        apply_result(method, facts, statics, dispatch).method
    }
}

pub fn is_defaults_class_token(
    expression: &SemanticExpression,
    lookup: &dyn IStaticFieldLookup,
) -> Option<TypeKey> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        is_slot_address,
        ..
    } = &expression.kind
    else {
        return None;
    };
    if *is_slot_address || !name.as_ref().starts_with("metadata.type:") {
        return None;
    }
    let TypeConstraint::ManagedReference {
        ty: Some(candidate),
        ..
    } = &expression.ty
    else {
        return None;
    };
    for offset in (0..1024).step_by(8) {
        if let Some(slot) = lookup.defaults_class_at(offset)
            && slot.name == candidate.name
            && slot.namespace == candidate.namespace
        {
            return Some(slot);
        }
    }
    None
}

pub fn apply_result(
    method: SemanticMethod,
    facts: Option<&dyn IRuntimeStructureFacts>,
    statics: Option<&dyn IStaticFieldLookup>,
    dispatch: Option<&dyn IVirtualDispatchResolver>,
) -> RuntimeStructureFoldingResult {
    let Some(facts) = facts else {
        return RuntimeStructureFoldingResult { method, folded: 0 };
    };
    let Some(layout) = facts.runtime_layout() else {
        return RuntimeStructureFoldingResult { method, folded: 0 };
    };
    let mut current = method.clone();
    let mut folded_total = 0i32;
    for _round in 0..4 {
        let mut analysis = Analysis::new(&current, facts, statics, dispatch, &layout);
        let mut blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in current.blocks.clone() {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                analysis.set_site(&block, index);
                if analysis.is_once_flag_store(statement)
                    || analysis.is_internal_call_slot_store(statement)
                {
                    changed = true;
                    continue;
                }
                if let Some(lanes) = analysis.rewrite_pair(statement) {
                    changed = true;
                    statements.extend(lanes);
                    continue;
                }
                let next = analysis.rewrite(statement);
                changed |= !std::ptr::eq(&next, statement);
                statements.push(next);
            }
            if changed {
                blocks.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        folded_total += analysis.folded;
        let class_guards = analysis.class_guards;
        if !blocks.is_empty() {
            current = SemanticReachability::keep_reachable(&current, &blocks);
        }
        if class_guards == 0 {
            break;
        }
    }
    if folded_total == 0 {
        RuntimeStructureFoldingResult { method, folded: 0 }
    } else {
        RuntimeStructureFoldingResult {
            method: current,
            folded: folded_total,
        }
    }
}

struct Analysis<'a> {
    method: &'a SemanticMethod,
    facts: &'a dyn IRuntimeStructureFacts,
    statics: Option<&'a dyn IStaticFieldLookup>,
    dispatch: Option<&'a dyn IVirtualDispatchResolver>,
    layout: &'a Il2CppRuntimeLayout,
    definitions: IndexMap<i32, Arc<SemanticExpression>>,
    assignments: IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    locals: IndexMap<i32, Option<Value>>,
    provisional: IndexMap<i32, (Option<Value>, bool, IndexSet<i32>)>,
    blocks: IndexMap<i32, SemanticBlock>,
    reads: IndexMap<i32, i32>,
    once_flags: HashSet<u64>,
    internal_call_slots: IndexMap<u64, (DispatchMethodInfo, u64)>,
    site_block_id: i32,
    site_index: usize,
    folded: i32,
    class_guards: i32,
    /// 正在求值的局部（跨 `evaluate` 的整个递归）。`pointer` 会另起一次
    /// `evaluate`（新的 `visiting`），只靠 `visiting` 认不出经指针读绕回来的环；
    /// 这里在 `Analysis` 层面记住在途局部，环上再遇直接放弃求值。
    evaluating: RefCell<HashSet<i32>>,
}

impl<'a> Analysis<'a> {
    fn new(
        method: &'a SemanticMethod,
        facts: &'a dyn IRuntimeStructureFacts,
        statics: Option<&'a dyn IStaticFieldLookup>,
        dispatch: Option<&'a dyn IVirtualDispatchResolver>,
        layout: &'a Il2CppRuntimeLayout,
    ) -> Analysis<'a> {
        let mut analysis = Analysis {
            method,
            facts,
            statics,
            dispatch,
            layout,
            definitions: SemanticDefinitions::collect(method),
            assignments: IndexMap::new(),
            locals: IndexMap::new(),
            provisional: IndexMap::new(),
            blocks: method.blocks.iter().map(|b| (b.id, b.clone())).collect(),
            reads: IndexMap::new(),
            once_flags: HashSet::new(),
            internal_call_slots: IndexMap::new(),
            site_block_id: 0,
            site_index: 0,
            folded: 0,
            class_guards: 0,
            evaluating: RefCell::new(HashSet::new()),
        };
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let mut visit = |read: &SemanticExpression| {
                    if let SemanticExpressionKind::Local { id, .. } = &read.kind {
                        *analysis.reads.entry(*id).or_insert(0) += 1;
                    }
                };
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        SemanticExpressionWalk::for_each(Some(value), &mut visit);
                    }
                    _ => SemanticExpressionWalk::for_each_statement(statement, &mut visit),
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    analysis
                        .assignments
                        .entry(*id)
                        .or_default()
                        .push(value.clone());
                }
            }
        }
        analysis.collect_once_flags();
        analysis.collect_internal_call_slots();
        analysis
    }

    fn set_site(&mut self, block: &SemanticBlock, index: usize) {
        self.site_block_id = block.id;
        self.site_index = index;
    }

    fn collect_internal_call_slots(&mut self) {
        let mut found: IndexMap<u64, (DispatchMethodInfo, u64)> = IndexMap::new();
        let mut others: HashSet<u64> = HashSet::new();
        let predecessors = SemanticFlow::predecessors(self.method, true, None);
        for block in self.method.blocks.clone() {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                else {
                    continue;
                };
                if name.as_ref() != "store.unknown" || arguments.len() < 2 {
                    continue;
                }
                let Some(at) = self.pointer_address(&arguments[1..]) else {
                    continue;
                };
                if *access_width != 0 && *access_width != 8 {
                    others.insert(at);
                    continue;
                }
                if self.facts.usage_slot(at).is_some() {
                    others.insert(at);
                    continue;
                }
                let stored =
                    if let SemanticExpressionKind::Local { id: carried, .. } = &arguments[0].kind {
                        self.reaching_assignment(&block, index, *carried, &predecessors)
                            .unwrap_or_else(|| Arc::new(arguments[0].clone()))
                    } else {
                        Arc::new(arguments[0].clone())
                    };
                let mut names: HashSet<u64> = HashSet::new();
                let resolved_ok =
                    self.resolved_into(&stored, at, &mut names, &mut HashSet::new(), 0);
                let single_name = (names.len() == 1).then(|| *names.iter().next().expect("one"));
                let accept = resolved_ok
                    && single_name.is_some_and(|text| {
                        self.facts
                            .internal_call_named_at(text)
                            .is_some_and(|resolved| {
                                !found.contains_key(&at) || found[&at].0.method == resolved.method
                            })
                    });
                if accept {
                    let text = single_name.expect("name");
                    let resolved = self.facts.internal_call_named_at(text).expect("resolved");
                    found.insert(at, (resolved, text));
                } else {
                    others.insert(at);
                }
            }
        }
        for (at, slot) in found {
            if !others.contains(&at) {
                self.internal_call_slots.insert(at, slot);
            }
        }
        if !self.internal_call_slots.is_empty() {
            self.locals.clear();
            self.provisional.clear();
        }
    }

    fn reaching_assignment(
        &self,
        block: &SemanticBlock,
        index: usize,
        local: i32,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = block.clone();
        let mut from = index as i64 - 1;
        for _ in 0..6 {
            while from >= 0 {
                if let SemanticStatementKind::Assign { target, value } =
                    &current.statements[from as usize].kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                {
                    return Some(value.clone());
                }
                from -= 1;
            }
            let before = predecessors.get(&current.id)?;
            let mut distinct: Vec<i32> = before.clone();
            distinct.sort_unstable();
            distinct.dedup();
            if distinct.len() != 1 {
                return None;
            }
            let previous = self.blocks.get(&distinct[0])?;
            if previous.id == block.id {
                return None;
            }
            current = previous.clone();
            from = current.statements.len() as i64 - 1;
        }
        None
    }

    fn resolved_into(
        &self,
        value: &Arc<SemanticExpression>,
        slot: u64,
        names: &mut HashSet<u64>,
        visited: &mut HashSet<i32>,
        depth: usize,
    ) -> bool {
        if depth > 16 {
            return false;
        }
        match &value.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if !visited.insert(*id) {
                    return true;
                }
                if let Some(defined) = self.definitions.get(id) {
                    return self.resolved_into(defined, slot, names, visited, depth + 1);
                }
                self.assignments.get(id).is_some_and(|sources| {
                    !sources.is_empty()
                        && sources.iter().all(|source| {
                            self.resolved_into(source, slot, names, visited, depth + 1)
                        })
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "call.unknown" && !arguments.is_empty() => {
                if let Some(Value::Address {
                    at: text,
                    relocated: false,
                    ..
                }) = self.evaluate(&Arc::new(arguments[0].clone()))
                    && self.facts.internal_call_named_at(text).is_some()
                {
                    names.insert(text);
                    true
                } else {
                    false
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown" && !arguments.is_empty() => self
                .pointer_address(arguments)
                .is_some_and(|read| read == slot),
            _ => false,
        }
    }

    fn is_internal_call_slot_store(&mut self, statement: &SemanticStatement) -> bool {
        if self.internal_call_slots.is_empty() {
            return false;
        }
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if name.as_ref() != "store.unknown" || arguments.len() < 2 {
            return false;
        }
        if self
            .pointer_address(&arguments[1..])
            .is_some_and(|at| self.internal_call_slots.contains_key(&at))
        {
            self.folded += 1;
            true
        } else {
            false
        }
    }

    fn internal_call_slot(&self, load: &SemanticExpression) -> Option<(DispatchMethodInfo, u64)> {
        if self.internal_call_slots.is_empty() {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            access_width,
            ..
        } = &load.kind
        else {
            return None;
        };
        if *access_width != 0 && *access_width != 8 {
            return None;
        }
        let at = self.pointer_address(arguments)?;
        self.internal_call_slots.get(&at).cloned()
    }

    fn reaching_value(&self, pointer: &Arc<SemanticExpression>) -> Option<Value> {
        if !matches!(pointer.kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        let block = self.blocks.get(&self.site_block_id)?;
        let reached =
            SemanticDefinitions::reaching(pointer, self.method, block, self.site_index, None);
        if matches!(reached.kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        self.evaluate(&reached)
    }

    fn internal_call_pointer(
        method_info: &DispatchMethodInfo,
        name: u64,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(format!(
                    "{}{}::{}",
                    INTERNAL_CALL_PREFIX,
                    method_info.method.declaring_type.full_name(),
                    method_info.name
                )),
                arguments: Arc::from(vec![SemanticExpression::constant(
                    ConstValue::U64(name),
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Unsigned,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence.clone(),
                )]),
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
            TypeConstraint::NativePointer {
                pointee: None,
                address_space: khymics_core::ir::MemoryRegion::UnknownHeap,
                evidence: evidence.clone(),
            },
            evidence.clone(),
        ))
    }

    fn internal_call_invocation(
        &mut self,
        call: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &call.kind
        else {
            return None;
        };
        if name.as_ref() != "call.indirect" || arguments.is_empty() {
            return None;
        }
        let last = Arc::new(arguments.last().expect("last").clone());
        let target = self
            .evaluate(&last)
            .or_else(|| self.reaching_value(&last))?;
        let Value::InternalCall(info) = target else {
            return None;
        };
        // C# `BindNativeCall(call, info, _facts as IAbiLayoutClassifier, _facts as IInstanceFieldLookup)`。
        let facts = self.facts;
        let abi = facts
            .abi_layout_classifier()
            .map(|abi| abi as &dyn super::semantic_resolvers::AbiLayoutClassifier);
        let fields = facts
            .instance_fields_lookup()
            .map(|fields| fields as &dyn super::semantic_resolvers::IInstanceFieldLookup);
        let (receiver, arguments) =
            VirtualDispatchFolding::bind_native_call(call, &info, abi, fields)?;
        let mapped: Vec<SemanticExpression> = self
            .map_all(&arguments)
            .iter()
            .map(|argument| (**argument).clone())
            .collect();
        let receiver = receiver.map(|receiver| self.map_expr(&receiver));
        let SemanticExpressionKind::RuntimeIntrinsic {
            structure_return, ..
        } = &call.kind
        else {
            return None;
        };
        let structure_return =
            super::indirect_result_abi::IndirectResultAbi::admit(
                info.return_type.as_ref(),
                structure_return.clone(),
                abi,
            );
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(info.method.clone()),
                display_name: info.name.clone(),
                receiver,
                arguments: Arc::from(mapped),
                dispatch: CallDispatch::Direct,
                parameter_types: info.parameter_types.clone(),
                structure_return,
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
            ty: info.return_type.clone().unwrap_or_else(|| call.ty.clone()),
            evidence: call.evidence.clone(),
        }))
    }

    fn collect_once_flags(&mut self) {
        let mut others: HashSet<u64> = HashSet::new();
        let statements: Vec<SemanticStatement> = self
            .method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter().cloned())
            .collect();
        for statement in &statements {
            let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
            else {
                continue;
            };
            if name.as_ref() != "store.unknown" || arguments.len() < 2 {
                continue;
            }
            let Some(at) = self.pointer_address(&arguments[1..]) else {
                continue;
            };
            let is_one = if *access_width == 1 {
                match SemanticConstants::try_int64(&arguments[0]) {
                    Some(written) => written == 1,
                    None => matches!(
                        self.evaluate(&Arc::new(arguments[0].clone())),
                        Some(Value::Address {
                            at: 1,
                            origin: 0,
                            relocated: false
                        })
                    ),
                }
            } else {
                false
            };
            if is_one && self.facts.usage_slot(at).is_none() {
                self.once_flags.insert(at);
            } else {
                others.insert(at);
            }
        }
        self.once_flags.retain(|at| !others.contains(at));
    }

    fn is_once_flag_store(&mut self, statement: &SemanticStatement) -> bool {
        if self.once_flags.is_empty() {
            return false;
        }
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return false;
        };
        if name.as_ref() != "store.unknown" || *access_width != 1 || arguments.len() < 2 {
            return false;
        }
        if self
            .pointer_address(&arguments[1..])
            .is_some_and(|at| self.once_flags.contains(&at))
        {
            self.folded += 1;
            true
        } else {
            false
        }
    }

    fn rewrite_pair(&mut self, statement: &SemanticStatement) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound" || *access_width <= 0 || arguments.len() < 3 {
            return None;
        }
        let rest_len = arguments.len() - 3;
        if rest_len > 1 || *access_width % 2 != 0 {
            return None;
        }
        let target = self.pointer(&arguments[2..])?;
        let ev = statement.evidence.clone();
        let lane = *access_width / 2;
        let first = self.static_field(&target, lane, &ev)?;
        let second = self.static_field(&offset_value(&target, lane as i64), lane, &ev)?;
        self.folded += 1;
        self.report("写", &first);
        self.report("写", &second);
        let low = Arc::new(arguments[0].clone());
        let high = Arc::new(arguments[1].clone());
        Some(vec![
            assign_stmt(first.clone(), bits_of(self.map_expr(&low), &first.ty), &ev),
            assign_stmt(
                second.clone(),
                bits_of(self.map_expr(&high), &second.ty),
                &ev,
            ),
        ])
    }

    fn rewrite(&mut self, statement: &SemanticStatement) -> SemanticStatement {
        // 类初始化守卫：恒为已完成那侧。
        if let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &statement.kind
            && let Some(ready_side) = self
                .known_side(condition.clone(), *true_block, *false_block)
                .or_else(|| self.equivalent_side(*true_block, *false_block, condition))
        {
            self.folded += 1;
            self.class_guards += 1;
            if trace_enabled() {
                eprintln!(
                    "[runtime] {}::{} 类初始化守卫 → B{}",
                    self.method.method.declaring_type.name, self.method.method.name, ready_side
                );
            }
            return SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: ready_side,
                },
                evidence: statement.evidence.clone(),
            };
        }
        // 静态字段上的写。
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
            && name.as_ref() == "store.unknown"
            && arguments.len() >= 2
            && let Some(target) = self.pointer(&arguments[1..])
            && let Some(field) = self.static_field(&target, *access_width, &statement.evidence)
        {
            self.folded += 1;
            self.report("写", &field);
            let value = self.map_expr(&Arc::new(arguments[0].clone()));
            return assign_stmt(field, value, &statement.evidence);
        }
        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_target = if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    target.clone()
                } else {
                    self.map_expr(target)
                };
                let new_value = self.map_expr(value);
                if std::ptr::eq(new_target.as_ref(), target.as_ref())
                    && std::ptr::eq(new_value.as_ref(), value.as_ref())
                {
                    return statement.clone();
                }
                SemanticStatementKind::Assign {
                    target: new_target,
                    value: new_value,
                }
            }
            SemanticStatementKind::Expression { value } => {
                let mapped = self.map_expr(value);
                if std::ptr::eq(mapped.as_ref(), value.as_ref()) {
                    return statement.clone();
                }
                SemanticStatementKind::Expression { value: mapped }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let mapped = self.map_expr(value);
                if std::ptr::eq(mapped.as_ref(), value.as_ref()) {
                    return statement.clone();
                }
                SemanticStatementKind::Return {
                    value: Some(mapped),
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let mapped = self.map_expr(value);
                if std::ptr::eq(mapped.as_ref(), value.as_ref()) {
                    return statement.clone();
                }
                SemanticStatementKind::Throw {
                    value: mapped,
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let mapped = self.map_expr(condition);
                if std::ptr::eq(mapped.as_ref(), condition.as_ref()) {
                    return statement.clone();
                }
                SemanticStatementKind::ConditionalBranch {
                    condition: mapped,
                    true_block: *true_block,
                    false_block: *false_block,
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let mapped = self.map_all(arguments);
                if mapped
                    .iter()
                    .zip(arguments.iter())
                    .all(|(a, b)| std::ptr::eq(&**a, b))
                {
                    return statement.clone();
                }
                SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(mapped.iter().map(|a| (**a).clone()).collect::<Vec<_>>()),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                }
            }
            _ => return statement.clone(),
        };
        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    fn map_all(&mut self, items: &[SemanticExpression]) -> Vec<Arc<SemanticExpression>> {
        items
            .iter()
            .map(|item| self.map_expr(&Arc::new(item.clone())))
            .collect()
    }

    fn map_expr(&mut self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        // typeof(T)：实参证明是 T 的句柄时只把实参换成类型令牌。
        if let SemanticExpressionKind::Call {
            method: Some(m),
            arguments,
            ..
        } = &expression.kind
            && m.name.as_ref() == "GetTypeFromHandle"
            && m.declaring_type.name.as_ref() == "Type"
            && m.declaring_type.namespace.as_ref() == "System"
            && arguments.len() == 1
        {
            let handle = Arc::new(arguments[0].clone());
            let is_zero_arg_intrinsic = matches!(&handle.kind,
                SemanticExpressionKind::RuntimeIntrinsic { arguments: args, .. } if args.is_empty());
            let is_slot_address = matches!(
                &handle.kind,
                SemanticExpressionKind::RuntimeIntrinsic {
                    is_slot_address: true,
                    ..
                }
            );
            if !is_zero_arg_intrinsic
                && !is_slot_address
                && let Some(handled) = self.handle_of(&handle)
            {
                self.folded += 1;
                let token = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from(format!("metadata.type:{handled}")),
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
                    handle.ty.clone(),
                    handle.evidence.clone(),
                ));
                self.report("typeof", &token);
                let mut expr = (**expression).clone();
                if let SemanticExpressionKind::Call {
                    arguments: args, ..
                } = &mut expr.kind
                {
                    let mut new_args: Vec<SemanticExpression> = (**args).to_vec();
                    new_args[0] = (*token).clone();
                    *args = Arc::from(new_args);
                }
                return Arc::new(expr);
            }
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && name.as_ref() == "load.unknown"
            && let Some(replacement) = self.canonical(expression)
        {
            self.folded += 1;
            self.report("读", &replacement);
            return replacement;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && name.as_ref() == "call.indirect"
            && let Some(invocation) = self.internal_call_invocation(expression)
        {
            self.folded += 1;
            self.report("icall", &invocation);
            return invocation;
        }
        // Children first (outer-to-inner in C# is actually outermost-first;
        // the checks above already handled whole-node replacements).
        let mut expr = (**expression).clone();
        match &mut expr.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                *receiver = self.map_expr(receiver);
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                *left = self.map_expr(left);
                *right = self.map_expr(right);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                *operand = self.map_expr(operand);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                if let Some(rec) = receiver {
                    *rec = self.map_expr(rec);
                }
                *arguments = Arc::from(
                    self.map_all(arguments)
                        .iter()
                        .map(|a| (**a).clone())
                        .collect::<Vec<_>>(),
                );
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                *arguments = Arc::from(
                    self.map_all(arguments)
                        .iter()
                        .map(|a| (**a).clone())
                        .collect::<Vec<_>>(),
                );
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                *array = self.map_expr(array);
                *index = self.map_expr(index);
                if let Some(second) = second {
                    *second = self.map_expr(second);
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                *arguments = Arc::from(
                    self.map_all(arguments)
                        .iter()
                        .map(|a| (**a).clone())
                        .collect::<Vec<_>>(),
                );
            }
            _ => {}
        }
        Arc::new(expr)
    }

    fn canonical(&mut self, load: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            access_width,
            ..
        } = &load.kind
        else {
            return None;
        };
        let pointer = self.pointer(arguments)?;
        if self.is_once_flag_load(load) {
            return Some(Arc::new(SemanticExpression::constant(
                ConstValue::I64(1),
                load.ty.clone(),
                load.evidence.clone(),
            )));
        }
        if let Some((native, named)) = self.internal_call_slot(load) {
            return Some(Self::internal_call_pointer(&native, named, &load.evidence));
        }
        if let Some(field) = self.static_field(&pointer, *access_width, &load.evidence) {
            return Some(field);
        }
        let _ = access_width;
        let loaded = self.load_value(&pointer)?;
        let Value::Object {
            item,
            shared,
            in_scope,
        } = loaded
        else {
            return None;
        };
        if shared {
            return None;
        }
        if in_scope && !has_bare_definition(&item) || !is_open_type_parameter(&item) {
            usage_expression_of(&item, &load.evidence)
        } else {
            None
        }
    }

    fn static_field(
        &self,
        pointer: &Value,
        width: i32,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let (basis, offset) = split_value(pointer);
        let Value::StaticFields(owner) = basis else {
            return None;
        };
        let binding =
            self.facts
                .static_field_at(&owner, offset, &self.method.method.declaring_type)?;
        let field = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: binding.key.clone(),
                receiver: None,
                is_static: true,
            },
            binding.ty.clone(),
            evidence.clone(),
        ));
        if width <= 0 {
            return match &binding.ty {
                TypeConstraint::ManagedValue { .. } => None,
                _ => Some(field),
            };
        }
        self.narrow_field(&field, width, evidence)
    }

    fn narrow_field(
        &self,
        field: &Arc<SemanticExpression>,
        width: i32,
        _evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let current = field.clone();
        for _ in 0..6 {
            let storage = storage_of(
                &current.ty,
                self.statics,
                &self.method.method.declaring_type,
            );
            if storage == width {
                return Some(current);
            }
            let TypeConstraint::ManagedValue { ty: inner, .. } = &current.ty else {
                return None;
            };
            if storage <= 0 || width > storage {
                return None;
            }
            // NOTE(port): C# casts the static lookup to IInstanceFieldLookup here;
            // a borrowed `dyn IStaticFieldLookup` cannot be downcast in Rust, so
            // this refinement is skipped (same blocker as storage_of).
            let _ = inner;
            return None;
        }
        None
    }

    fn known_side(
        &self,
        condition: Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
    ) -> Option<i32> {
        self.evaluate_condition(&condition, 0)
            .map(|taken| if taken { true_block } else { false_block })
    }

    fn evaluate_condition(
        &self,
        condition: &Arc<SemanticExpression>,
        depth: usize,
    ) -> Option<bool> {
        if depth > 6 {
            return None;
        }
        match &condition.kind {
            SemanticExpressionKind::Local { id, .. } => {
                let defined = self.definitions.get(id)?;
                self.evaluate_condition(defined, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.tbnz" | "arm64.tbz") && arguments.len() == 2 => {
                let index = SemanticConstants::try_int64(&arguments[1])?;
                if !(0..64).contains(&index) {
                    return None;
                }
                let value = self.known_value(&Arc::new(arguments[0].clone()), depth + 1)?;
                let set = ((value >> index) & 1) != 0;
                Some(if name.as_ref() == "arm64.tbnz" {
                    set
                } else {
                    !set
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.condition.eq" | "arm64.condition.ne")
                && arguments.len() == 1 =>
            {
                let (left, right) = self.compared(&Arc::new(arguments[0].clone()), depth + 1);
                let (left, right) = (left?, right?);
                Some(if name.as_ref().ends_with(".eq") {
                    left == right
                } else {
                    left != right
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "==" | "eq" | "!=" | "ne") => {
                let left_value = self.known_value(left, depth + 1)?;
                let right_value = self.known_value(right, depth + 1)?;
                Some(if matches!(operator.as_ref(), "==" | "eq") {
                    left_value == right_value
                } else {
                    left_value != right_value
                })
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if operator.as_ref() == "!" => self
                .evaluate_condition(operand, depth + 1)
                .map(|inner| !inner),
            _ => None,
        }
    }

    fn compared(
        &self,
        flags: &Arc<SemanticExpression>,
        depth: usize,
    ) -> (Option<i64>, Option<i64>) {
        let mut current = flags.clone();
        for _ in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(defined) = self.definitions.get(id)
            {
                current = defined.clone();
            } else {
                break;
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &current.kind
            && operator.as_ref() == "compare"
        {
            (
                self.known_value(left, depth),
                self.known_value(right, depth),
            )
        } else {
            (None, None)
        }
    }

    fn known_value(&self, expression: &Arc<SemanticExpression>, depth: usize) -> Option<i64> {
        if depth > 8 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => SemanticConstants::try_int64(expression),
            SemanticExpressionKind::Local { id, .. } => {
                let defined = self.definitions.get(id)?;
                self.known_value(defined, depth + 1)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "zero_extend" | "truncate" | "cast" | "sign_extend"
            ) =>
            {
                self.known_value(operand, depth + 1)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "&" | "|" | "^" | "+" | "-") => {
                let left = self.known_value(left, depth + 1)?;
                let right = self.known_value(right, depth + 1)?;
                Some(match operator.as_ref() {
                    "&" => left & right,
                    "|" => left | right,
                    "^" => left ^ right,
                    "+" => left.wrapping_add(right),
                    _ => left.wrapping_sub(right),
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown" && !arguments.is_empty() => {
                let load_arc = Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
                (self.is_cctor_finished(&load_arc)
                    || self.is_once_flag_load(&load_arc)
                    || self.internal_call_slot(&load_arc).is_some())
                .then_some(1)
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref().starts_with(INTERNAL_CALL_PREFIX) =>
            {
                Some(1)
            }
            _ => None,
        }
    }

    fn is_cctor_finished(&self, load: &Arc<SemanticExpression>) -> bool {
        let Some(finished) = self.layout.class_cctor_finished else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            access_width,
            ..
        } = &load.kind
        else {
            return false;
        };
        if *access_width != 0 && *access_width != 4 {
            return false;
        }
        let Some(pointer) = self.pointer(arguments) else {
            return false;
        };
        let (basis, offset) = split_value(&pointer);
        matches!(&basis, Value::Object { item, .. } if item.kind == RuntimeObjectKind::Klass)
            && offset == finished
    }

    fn is_once_flag_load(&self, load: &Arc<SemanticExpression>) -> bool {
        if self.once_flags.is_empty() {
            return false;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            access_width,
            ..
        } = &load.kind
        else {
            return false;
        };
        if *access_width != 0 && *access_width != 1 {
            return false;
        }
        self.pointer_address(arguments)
            .is_some_and(|at| self.once_flags.contains(&at))
    }

    fn equivalent_side(
        &self,
        true_block: i32,
        false_block: i32,
        condition: &Arc<SemanticExpression>,
    ) -> Option<i32> {
        if !self.reads_class_only(condition, 0) {
            return None;
        }
        if true_block == false_block {
            return Some(true_block);
        }
        if self.only_dead_class_reads(true_block, false_block) {
            Some(false_block)
        } else if self.only_dead_class_reads(false_block, true_block) {
            Some(true_block)
        } else {
            None
        }
    }

    fn only_dead_class_reads(&self, arm: i32, join: i32) -> bool {
        let Some(block) = self.blocks.get(&arm) else {
            return false;
        };
        if !block.exception_successors.is_empty() || block.statements.is_empty() {
            return false;
        }
        let last = block.statements.last().expect("last");
        if !matches!(&last.kind, SemanticStatementKind::Branch { target_block } if *target_block == join)
        {
            return false;
        }
        block.statements[..block.statements.len() - 1].iter().all(|statement| {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if self.reads.get(id).copied().unwrap_or(0) == 0)
                    && self.reads_class_only(value, 0))
        })
    }

    fn reads_class_only(&self, expression: &Arc<SemanticExpression>, depth: usize) -> bool {
        if depth >= 6 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Binary { left, right, .. } => {
                self.reads_class_only(left, depth + 1) && self.reads_class_only(right, depth + 1)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                self.reads_class_only(operand, depth + 1)
            }
            SemanticExpressionKind::Local { id, .. } => self
                .definitions
                .get(id)
                .is_some_and(|defined| self.reads_class_only(defined, depth + 1)),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown" && !arguments.is_empty() => {
                let Some(pointer) = self.pointer(arguments) else {
                    return false;
                };
                let (basis, offset) = split_value(&pointer);
                let is_klass = matches!(&basis, Value::Object { item, .. } if item.kind == RuntimeObjectKind::Klass)
                    || matches!(basis, Value::InstanceKlass(_));
                is_klass
                    && offset != self.layout.static_fields
                    && Some(offset) != self.layout.class_rgctx_data
            }
            _ => false,
        }
    }

    fn handle_of(&self, expression: &Arc<SemanticExpression>) -> Option<String> {
        let value = self.evaluate(expression)?;
        let (basis, offset) = split_value(&value);
        match &basis {
            Value::Object { item, shared, .. } if !shared && offset == 0 => {
                if item.kind == RuntimeObjectKind::TypeHandle && is_open_type_parameter(item) {
                    return None;
                }
                match (&item.kind, &item.binding.ty) {
                    (RuntimeObjectKind::TypeHandle, Some(ty)) => Some(typeof_name(ty)),
                    _ => None,
                }
            }
            Value::Object { item, shared, .. } if !shared => {
                if item.kind == RuntimeObjectKind::Klass
                    && Some(offset) == self.layout.byval_arg
                    && is_open_type_parameter(item)
                {
                    return None;
                }
                match (&item.kind, &item.binding.ty) {
                    (RuntimeObjectKind::Klass, Some(ty)) => Some(typeof_name(ty)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn pointer(&self, parts: &[SemanticExpression]) -> Option<Value> {
        let mut pointer: Option<Value> = None;
        let mut offset: i64 = 0;
        for part in parts {
            if let Some(constant) = SemanticConstants::try_int64(part)
                && pointer.is_some()
            {
                offset += constant;
                continue;
            }
            if pointer.is_some() {
                return None;
            }
            pointer = Some(self.evaluate(&Arc::new(part.clone()))?);
        }
        pointer.map(|p| offset_value(&p, offset))
    }

    fn pointer_address(&self, parts: &[SemanticExpression]) -> Option<u64> {
        match self.pointer(parts)? {
            Value::Address {
                at,
                relocated: false,
                ..
            } => Some(at),
            _ => None,
        }
    }

    fn evaluate(&self, expression: &Arc<SemanticExpression>) -> Option<Value> {
        self.evaluate_inner(expression, &mut Vec::new())
    }

    fn evaluate_inner(
        &self,
        expression: &Arc<SemanticExpression>,
        visiting: &mut Vec<i32>,
    ) -> Option<Value> {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => {
                let constant = SemanticConstants::try_int64(expression)?;
                Some(Value::Address {
                    at: constant as u64,
                    origin: 0,
                    relocated: false,
                })
            }
            SemanticExpressionKind::Local { id, .. } => self.evaluate_local(*id, visiting),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(c) = SemanticConstants::try_int64(right)
                    && let Some(left_value) = self.evaluate_inner(left, visiting)
                {
                    return Some(offset_value(&left_value, c));
                }
                if let Some(c) = SemanticConstants::try_int64(left)
                    && let Some(right_value) = self.evaluate_inner(right, visiting)
                {
                    return Some(offset_value(&right_value, c));
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "-" | "sub") => {
                let c = SemanticConstants::try_int64(right)?;
                let left_value = self.evaluate_inner(left, visiting)?;
                Some(offset_value(&left_value, -c))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                let c = SemanticConstants::try_int64(&arguments[1])?;
                let base = self.evaluate_inner(&Arc::new(arguments[0].clone()), visiting)?;
                Some(offset_value(&base, c))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.address_writeback" | "arm64.store_writeback"
            ) && arguments.len() == 2 =>
            {
                let c = SemanticConstants::try_int64(&arguments[1])?;
                let base = self.evaluate_inner(&Arc::new(arguments[0].clone()), visiting)?;
                Some(offset_value(&base, c))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "runtime.methodinfo" && arguments.is_empty() => {
                Some(Value::CurrentMethod)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.unknown" | "call.indirect")
                && !arguments.is_empty()
                && self.returns_first_argument(&expression.evidence) =>
            {
                self.evaluate_inner(&Arc::new(arguments[0].clone()), visiting)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "call.unknown" && !arguments.is_empty() => {
                let Value::Address {
                    at: text,
                    relocated: false,
                    ..
                } = self.evaluate_inner(&Arc::new(arguments[0].clone()), visiting)?
                else {
                    return None;
                };
                self.facts
                    .internal_call_named_at(text)
                    .map(Value::InternalCall)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref().starts_with(INTERNAL_CALL_PREFIX) && arguments.len() == 1 => {
                let Value::Address {
                    at: text,
                    relocated: false,
                    ..
                } = self.evaluate_inner(&Arc::new(arguments[0].clone()), visiting)?
                else {
                    return None;
                };
                self.facts
                    .internal_call_named_at(text)
                    .map(Value::InternalCall)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "cast" | "sign_extend" | "truncate")
                && !matches!(expression.ty, TypeConstraint::Float { .. })
                && !matches!(operand.ty, TypeConstraint::Float { .. })
                && !matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width < 64) =>
            {
                self.evaluate_inner(operand, visiting)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown" && !arguments.is_empty() => {
                let pointer = self.pointer(arguments)?;
                self.load_value(&pointer)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                is_slot_address,
                ..
            } if name.as_ref().starts_with("metadata.") && !arguments.is_empty() => {
                let slot = self.pointer(arguments)?;
                if *is_slot_address {
                    self.load_value(&slot)
                } else {
                    self.usage_value(&slot, expression)
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                is_slot_address,
                ..
            } if name.as_ref().starts_with("metadata.type:") && !is_slot_address => {
                let TypeConstraint::ManagedReference { ty: Some(ty), .. } = &expression.ty else {
                    return None;
                };
                Some(Value::Object {
                    item: RuntimeObject {
                        kind: RuntimeObjectKind::Klass,
                        binding: MetadataUsageBinding {
                            kind: MetadataUsageKind::Type,
                            display_name: Arc::from(ty.full_name()),
                            ty: Some(ty.clone()),
                            method: None,
                            field: None,
                            constant: SemanticConstantValue::None,
                            is_slot_address: false,
                            constrained_call: false,
                        },
                    },
                    shared: false,
                    in_scope: false,
                })
            }
            SemanticExpressionKind::Parameter { .. } if matches!(&expression.ty, TypeConstraint::ManagedReference { ty: Some(declared), .. } if self.is_class(declared)) =>
            {
                let TypeConstraint::ManagedReference {
                    ty: Some(declared), ..
                } = &expression.ty
                else {
                    unreachable!()
                };
                Some(Value::Instance(declared.clone()))
            }
            SemanticExpressionKind::Field { .. } if matches!(&expression.ty, TypeConstraint::ManagedReference { ty: Some(field_type), .. } if self.is_class(field_type)) =>
            {
                let TypeConstraint::ManagedReference {
                    ty: Some(field_type),
                    ..
                } = &expression.ty
                else {
                    unreachable!()
                };
                Some(Value::Instance(field_type.clone()))
            }
            SemanticExpressionKind::Call {
                method: Some(_), ..
            } if matches!(&expression.ty, TypeConstraint::ManagedReference { ty: Some(returned), .. } if self.is_class(returned)) =>
            {
                let TypeConstraint::ManagedReference {
                    ty: Some(returned), ..
                } = &expression.ty
                else {
                    unreachable!()
                };
                Some(Value::Instance(returned.clone()))
            }
            _ => None,
        }
    }

    fn evaluate_local(&self, id: i32, visiting: &mut Vec<i32>) -> Option<Value> {
        // NOTE(port): C# 的 provisional/open 缓存把「靠抄回环假设算出的结论」
        // 只在外层求值期间复用；此处以 visiting 集合近似（环上抄回不带来新值），
        // 结论不跨顶层求值缓存——行为等价、代价是多算几次（正确性优先）。
        if visiting.contains(&id) {
            return None;
        }
        if let Some(cached) = self.locals.get(&id) {
            return cached.clone();
        }
        // 通过 pointer -> evaluate 进入的嵌套顶层求值会拿到全新的 visiting；
        // 用 evaluating 记录正在求值的局部，跨顶层重入时视为环并放弃。
        let entered = self.evaluating.borrow_mut().insert(id);
        if !entered {
            return None;
        }
        visiting.push(id);
        let result = if let Some(defined) = self.definitions.get(&id) {
            self.evaluate_inner(defined, visiting)
        } else if let Some(sources) = self.assignments.get(&id)
            && sources.len() > 1
        {
            let mut value: Option<Value> = None;
            let mut any = false;
            let mut failed = false;
            for source in sources {
                // 抄回正在求值的局部的一路不带来新值。
                if matches!(&source.kind, SemanticExpressionKind::Local { id: copied, .. } if visiting.contains(copied))
                {
                    continue;
                }
                let each = self.evaluate_inner(source, visiting);
                match each {
                    None => {
                        failed = true;
                        break;
                    }
                    Some(each_value) => {
                        if any && !value.as_ref().is_some_and(|v| same_value(v, &each_value)) {
                            failed = true;
                            break;
                        }
                        value = Some(each_value);
                        any = true;
                    }
                }
            }
            if failed { None } else { value }
        } else if let Some(sources) = self.assignments.get(&id)
            && sources.len() == 1
        {
            self.evaluate_inner(&sources[0], visiting)
        } else {
            None
        };
        visiting.pop();
        self.evaluating.borrow_mut().remove(&id);
        result
    }

    fn returns_first_argument(&self, evidence: &EvidenceSet) -> bool {
        evidence.items().iter().any(|item| {
            item.source_kind == EvidenceSourceKind::Instruction
                && item
                    .address_start
                    .is_some_and(|site| self.facts.call_returns_first_argument(site))
        })
    }

    fn usage_value(&self, pointer: &Value, intrinsic: &SemanticExpression) -> Option<Value> {
        let Value::Address {
            at,
            origin,
            relocated,
            ..
        } = pointer
        else {
            return None;
        };
        if *relocated && at != origin {
            return None;
        }
        let usage = self.facts.usage_slot(*at).or_else(|| {
            self.facts
                .try_relocation_target(*at)
                .and_then(|target| self.facts.usage_slot(target))
        })?;
        if let TypeConstraint::ManagedReference {
            ty: Some(named), ..
        } = &intrinsic.ty
            && let Some(resolved) = &usage.binding.ty
            && matches!(
                usage.kind,
                RuntimeObjectKind::Klass | RuntimeObjectKind::TypeHandle
            )
            && !TypeKey::same_definition(named, resolved)
        {
            return None;
        }
        if let TypeConstraint::ManagedReference {
            ty: Some(named), ..
        } = &intrinsic.ty
            && let Some(resolved) = &usage.binding.ty
            && matches!(
                usage.kind,
                RuntimeObjectKind::Klass | RuntimeObjectKind::TypeHandle
            )
            && !TypeKey::same_definition(named, resolved)
        {
            return None;
        }
        Some(Value::Object {
            item: usage,
            shared: false,
            in_scope: false,
        })
    }

    fn load_value(&self, pointer: &Value) -> Option<Value> {
        if let Value::Address {
            at,
            origin,
            relocated,
            ..
        } = pointer
        {
            if (!relocated || at == origin)
                && let Some(usage) = self.facts.usage_slot(*at)
            {
                return Some(Value::Object {
                    item: usage,
                    shared: false,
                    in_scope: false,
                });
            }
            if !relocated && let Some((native, _)) = self.internal_call_slots.get(at) {
                return Some(Value::InternalCall(native.clone()));
            }
            if let Some(defaults) = self.facts.defaults_address()
                && let Some(size) = self.layout.defaults_size
                && *at >= defaults
                && *at < defaults + size as u64
            {
                let slot = (*at - defaults) as i64;
                let ty = self
                    .layout
                    .defaults_init_classes
                    .as_ref()
                    .and_then(|m| m.get(&slot))
                    .or_else(|| {
                        self.layout
                            .defaults_classes
                            .as_ref()
                            .and_then(|m| m.get(&slot))
                    })?;
                return Some(Value::Object {
                    item: RuntimeObject {
                        kind: RuntimeObjectKind::Klass,
                        binding: MetadataUsageBinding {
                            kind: MetadataUsageKind::Type,
                            display_name: Arc::from(ty.full_name()),
                            ty: Some(ty.clone()),
                            method: None,
                            field: None,
                            constant: SemanticConstantValue::None,
                            is_slot_address: false,
                            constrained_call: false,
                        },
                    },
                    shared: false,
                    in_scope: false,
                });
            }
            if !relocated || at == origin {
                // NOTE: relocation target branch below handles the rest.
            }
            return self
                .facts
                .try_relocation_target(*at)
                .map(|target| Value::Address {
                    at: target,
                    origin: target,
                    relocated: true,
                });
        }
        let (basis, offset) = split_value(pointer);
        match &basis {
            Value::Instance(instance_type) if offset == 0 => {
                Some(Value::InstanceKlass(instance_type.clone()))
            }
            Value::InstanceKlass(lower) if self.layout.interface_dispatch.is_some() => {
                let vtable = self
                    .layout
                    .interface_dispatch
                    .as_ref()
                    .expect("dispatch")
                    .vtable;
                let pointer_size = self.layout.pointer_size;
                if offset > vtable
                    && (offset - vtable) % (2 * pointer_size) == pointer_size
                    && let Some(dispatch) = self.dispatch
                    && let Some(info) = dispatch.resolve_virtual_method(
                        lower,
                        ((offset - vtable) / (2 * pointer_size)) as i32,
                    )
                {
                    let virtual_method = info.method.clone();
                    Some(Value::Object {
                        item: RuntimeObject {
                            kind: RuntimeObjectKind::Method,
                            binding: MetadataUsageBinding {
                                kind: MetadataUsageKind::Method,
                                display_name: Arc::from(virtual_method.name.clone()),
                                ty: None,
                                method: Some(virtual_method.clone()),
                                field: None,
                                constant: SemanticConstantValue::None,
                                is_slot_address: false,
                                constrained_call: false,
                            },
                        },
                        shared: false,
                        in_scope: false,
                    })
                } else {
                    None
                }
            }
            Value::Object { item, shared, .. } if item.kind == RuntimeObjectKind::Klass => {
                let Some(owner) = item.binding.ty.clone() else {
                    return None;
                };
                if offset == self.layout.static_fields {
                    let resolved_owner = if *shared {
                        self.facts.own_class_view(&owner).unwrap_or(owner)
                    } else {
                        owner
                    };
                    return Some(Value::StaticFields(resolved_owner));
                }
                if Some(offset) == self.layout.class_rgctx_data {
                    return Some(Value::ClassRgctx(owner));
                }
                if Some(offset) == self.layout.class_element_class
                    && ManagedArrayType::is_array_key(&owner)
                    && let Some(element) = element_klass(&owner)
                {
                    return Some(element);
                }
                None
            }
            Value::CurrentMethod => {
                if Some(offset) == self.layout.method_info_klass {
                    let declaring = self.method.method.declaring_type.clone();
                    let klass_value = klass_value(&declaring);
                    if is_generic_type(&declaring) {
                        return match klass_value {
                            Value::Object { item, .. } => Some(Value::Object {
                                item,
                                shared: true,
                                in_scope: false,
                            }),
                            _ => None,
                        };
                    }
                    return Some(klass_value);
                }
                if Some(offset) == self.layout.method_info_rgctx_data {
                    return Some(Value::MethodRgctx(self.method.method.clone()));
                }
                None
            }
            Value::Object { item, .. } if item.kind == RuntimeObjectKind::Method => {
                let Some(method) = item.binding.method.clone() else {
                    return None;
                };
                if Some(offset) == self.layout.method_info_klass {
                    return Some(klass_value(&method.declaring_type));
                }
                if Some(offset) == self.layout.method_info_rgctx_data {
                    return Some(Value::MethodRgctx(method));
                }
                None
            }
            Value::ClassRgctx(owner) if offset >= 0 && offset % self.layout.pointer_size == 0 => {
                let entry = self
                    .facts
                    .class_rgctx_entry(owner, (offset / self.layout.pointer_size) as i32)?;
                Some(Value::Object {
                    item: entry,
                    shared: false,
                    in_scope: has_type_parameters(&self.method.method.declaring_type)
                        && TypeKey::same_definition(owner, &self.method.method.declaring_type),
                })
            }
            Value::MethodRgctx(owner) if offset >= 0 && offset % self.layout.pointer_size == 0 => {
                let entry = self
                    .facts
                    .method_rgctx_entry(owner, (offset / self.layout.pointer_size) as i32)?;
                Some(Value::Object {
                    item: entry,
                    shared: false,
                    in_scope: false,
                })
            }
            _ => None,
        }
    }

    fn is_class(&self, ty: &TypeKey) -> bool {
        // C# `_statics is IInstanceFieldLookup lookup && IsInterface == false && IsValueType == false`。
        let Some(statics) = self.statics else {
            return false;
        };
        let Some(lookup) = statics.instance_fields_lookup() else {
            return false;
        };
        let context = Some(&self.method.method.declaring_type);
        lookup.is_interface(ty, context) == Some(false)
            && lookup.is_value_type(ty, context) == Some(false)
    }

    fn report(&self, action: &str, _replacement: &Arc<SemanticExpression>) {
        if trace_enabled() {
            eprintln!(
                "[runtime] {}::{} {}",
                self.method.method.declaring_type.name, self.method.method.name, action
            );
        }
    }
}

fn trace_enabled() -> bool {
    crate::cached_env!("IL2CPP_TRACE_RUNTIME") == Some("1")
}

fn assign_stmt(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}

fn bits_of(value: Arc<SemanticExpression>, slot: &TypeConstraint) -> Arc<SemanticExpression> {
    if let Some(bits) = SemanticConstants::try_int64(&value) {
        return match slot {
            TypeConstraint::Float { width: 64, .. } => Arc::new(SemanticExpression::constant(
                ConstValue::F64(f64::from_bits(bits as u64)),
                slot.clone(),
                value.evidence.clone(),
            )),
            TypeConstraint::Float { width: 32, .. } => Arc::new(SemanticExpression::constant(
                ConstValue::F32(f32::from_bits(bits as i32 as u32)),
                slot.clone(),
                value.evidence.clone(),
            )),
            _ => value,
        };
    }
    value
}

fn offset_value(value: &Value, delta: i64) -> Value {
    if delta == 0 {
        return value.clone();
    }
    match value {
        Value::Address {
            at,
            origin,
            relocated,
        } => Value::Address {
            at: at.wrapping_add(delta as u64),
            origin: *origin,
            relocated: *relocated,
        },
        Value::Interior {
            base,
            offset: inner_offset,
        } => {
            if inner_offset + delta == 0 {
                (**base).clone()
            } else {
                Value::Interior {
                    base: base.clone(),
                    offset: inner_offset + delta,
                }
            }
        }
        _ => Value::Interior {
            base: Box::new(value.clone()),
            offset: delta,
        },
    }
}

fn split_value(value: &Value) -> (Value, i64) {
    match value {
        Value::Interior { base, offset } => ((**base).clone(), *offset),
        _ => (value.clone(), 0),
    }
}

fn usage_expression_of(
    item: &RuntimeObject,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let binding = &item.binding;
    let kind_name = match binding.kind {
        MetadataUsageKind::Type => "type",
        MetadataUsageKind::Method => "method",
        MetadataUsageKind::Field => "field",
        MetadataUsageKind::StringLiteral => "stringliteral",
        MetadataUsageKind::RuntimeGenericContext => "runtimegenericcontext",
        MetadataUsageKind::Unknown => "unknown",
    };
    let name = if binding.display_name.trim().is_empty() {
        format!("metadata.{kind_name}")
    } else {
        format!("metadata.{kind_name}:{}", binding.display_name)
    };
    match item.kind {
        RuntimeObjectKind::Klass | RuntimeObjectKind::TypeHandle => binding.ty.clone().map(|ty| {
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
                    usage_method: None,
                    usage_field: None,
                },
                TypeConstraint::ManagedReference {
                    ty: Some(ty),
                    evidence: evidence.clone(),
                },
                evidence.clone(),
            ))
        }),
        RuntimeObjectKind::Method => binding.method.clone().map(|method| {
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
                    usage_method: Some(method),
                    usage_field: None,
                },
                TypeConstraint::NativePointer {
                    pointee: None,
                    address_space: khymics_core::ir::MemoryRegion::UnknownHeap,
                    evidence: evidence.clone(),
                },
                evidence.clone(),
            ))
        }),
        RuntimeObjectKind::Field => binding.field.clone().map(|field| {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from(format!(
                        "metadata.field_offset:{}.{}",
                        field.declaring_type.full_name(),
                        field.name
                    )),
                    arguments: Arc::from(Vec::new()),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: Some(field),
                },
                TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence.clone(),
            ))
        }),
        _ => None,
    }
}

fn storage_of(
    ty: &TypeConstraint,
    statics: Option<&dyn IStaticFieldLookup>,
    context: &TypeKey,
) -> i32 {
    match ty {
        TypeConstraint::Integer { width: 1, .. } => 1,
        TypeConstraint::Integer { width, .. } => width / 8,
        TypeConstraint::Float { width, .. } => width / 8,
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer { width, .. } => width / 8,
            _ => 0,
        },
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
        // NOTE(port): C# `Narrow` 里 `_statics is IInstanceFieldLookup` 才能量
        // 值类型体积；Rust trait object 不能向下转型到 IInstanceFieldLookup，
        // 故 ManagedValue 尺寸记 0（窄化不触发）。lead 接线时若 statics 实际
        // 是 FactDbSemanticAdapters，应由调用方另传 instance lookup。
        TypeConstraint::ManagedValue { ty: _, .. } => {
            let _ = (statics, context);
            0
        }
        _ => 0,
    }
}

fn typeof_name(ty: &TypeKey) -> String {
    if ty.generic_arguments.is_empty() == false {
        TypeofName::of(ty)
    } else {
        ty.full_name()
    }
}

fn is_open_type_parameter(item: &RuntimeObject) -> bool {
    matches!(
        item.kind,
        RuntimeObjectKind::Klass | RuntimeObjectKind::TypeHandle
    ) && item.binding.ty.as_ref().is_some_and(|ty| is_open(ty, 0))
}

fn is_open(ty: &TypeKey, depth: usize) -> bool {
    depth < 8
        && ((ty.assembly.is_empty()
            && ty.namespace.is_empty()
            && ty.generic_arguments.is_empty()
            && !ty.name.contains('.'))
            || (ty.name.contains('`') && ty.generic_arguments.is_empty())
            || ty
                .generic_arguments
                .iter()
                .any(|arg| is_open(arg, depth + 1)))
}

fn has_bare_definition(item: &RuntimeObject) -> bool {
    item.binding
        .ty
        .as_ref()
        .is_some_and(|ty| is_bare_definition(ty, 0))
}

fn is_bare_definition(ty: &TypeKey, depth: usize) -> bool {
    depth < 8
        && ((ty.name.contains('`') && ty.generic_arguments.is_empty())
            || ty
                .generic_arguments
                .iter()
                .any(|arg| is_bare_definition(arg, depth + 1)))
}

fn has_type_parameters(ty: &TypeKey) -> bool {
    ty.generic_arguments.is_empty() == false
        || ty.name.contains('`')
        || ty.name.contains('<')
        || ty.namespace.contains('`')
        || ty.namespace.contains('<')
}

fn is_generic_type(ty: &TypeKey) -> bool {
    ty.name.contains('`')
        || (ty.name.contains('<') && ty.name.ends_with('>'))
        || !ty.generic_arguments.is_empty()
}

fn klass_value(ty: &TypeKey) -> Value {
    Value::Object {
        item: RuntimeObject {
            kind: RuntimeObjectKind::Klass,
            binding: MetadataUsageBinding {
                kind: MetadataUsageKind::Type,
                display_name: Arc::from(ty.full_name()),
                ty: Some(ty.clone()),
                method: None,
                field: None,
                constant: SemanticConstantValue::None,
                is_slot_address: false,
                constrained_call: false,
            },
        },
        shared: false,
        in_scope: false,
    }
}

fn element_klass(array: &TypeKey) -> Option<Value> {
    let element = ManagedArrayType::try_element(&TypeConstraint::ManagedReference {
        ty: Some(array.clone()),
        evidence: EvidenceSet::empty(),
    })?;
    let element_type = match &element {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => key.clone(),
        TypeConstraint::ManagedValue { ty: key, .. } => key.clone(),
        TypeConstraint::Enum { ty: key, .. } => key.clone(),
        _ => return None,
    };
    Some(klass_value(&element_type))
}
