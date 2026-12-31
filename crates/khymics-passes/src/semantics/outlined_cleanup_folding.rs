//! Port of `Khymics.Decompiler/Semantics/OutlinedCleanupFolding.cs`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::load_unknown_trace::LoadUnknownTrace;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{DispatchMethodInfo, IConstantMemoryReader, INamedMethodResolver};

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）— 内部；公开 `apply` 保持既有签名。
pub struct OutlinedCleanupFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// il2cpp 把 try/finally 里的释放描成一个不进 script.json 的小函数；
/// 调用点只剩 `call.unknown(&sp+N)`。这里按 AArch64 编码把清理调用展开回来。
pub struct OutlinedCleanupFolding;

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub field_offset: i64,
    pub callee: u64,
}

impl OutlinedCleanupFolding {
    pub fn apply(
        method: SemanticMethod,
        image: Option<&dyn IConstantMemoryReader>,
        methods: Option<&dyn INamedMethodResolver>,
    ) -> SemanticMethod {
        apply_result(method, image, methods).method
    }
}

pub fn apply_result(
    method: SemanticMethod,
    image: Option<&dyn IConstantMemoryReader>,
    methods: Option<&dyn INamedMethodResolver>,
) -> OutlinedCleanupFoldingResult {
    let (Some(image), Some(methods)) = (image, methods) else {
        return OutlinedCleanupFoldingResult { method, folded: 0 };
    };
    let declaring_type = &method.method.declaring_type;
    let mut folded = 0i32;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    // 改写后每个块里每条语句对应的原始语句下标（展开会把一条候选换成多条）。
    let mut rewritten_origins: IndexMap<i32, Vec<usize>> = IndexMap::new();
    // 每个候选调用点只反汇编一次：展开与回收两趟共用同一份结果。
    let mut matches: HashMap<u64, Option<Vec<Step>>> = HashMap::new();
    // 指针槽表、`this` 接收者与唯一定义表只跟方法有关：按需算一次，别在每个候选调用点重走全方法。
    let mut definitions_cache: Option<IndexMap<i32, Arc<SemanticExpression>>> = None;
    let mut pointers_cache: Option<IndexMap<i64, SemanticExpression>> = None;
    let mut receiver_cache: Option<Option<Arc<SemanticExpression>>> = None;
    let trace_detail = crate::cached_env!("IL2CPP_TRACE_PASSES") == Some("1");
    let total_started = std::time::Instant::now();
    let mut t_defs: u128 = 0;
    let mut t_pointers: u128 = 0;
    let mut t_expand: u128 = 0;
    let mut n_candidates: u64 = 0;
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut origins: Vec<usize> = Vec::new();
        let mut changed = false;
        for (index, statement) in block.statements.iter().enumerate() {
            let expanded = match &statement.kind {
                SemanticStatementKind::Expression { value }
                    if matches!(
                        &value.kind,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name,
                            arguments,
                            ..
                        } if name.as_ref() == "call.unknown" && arguments.len() == 1
                    ) =>
                {
                    n_candidates += 1;
                    let t0 = std::time::Instant::now();
                    let definitions = definitions_cache
                        .get_or_insert_with(|| unique_definitions(&method));
                    t_defs += t0.elapsed().as_micros();
                    let t0 = std::time::Instant::now();
                    let pointers = pointers_cache
                        .get_or_insert_with(|| pointer_slots(&method, definitions));
                    t_pointers += t0.elapsed().as_micros();
                    let receiver =
                        receiver_cache.get_or_insert_with(|| instance_receiver(&method));
                    let t0 = std::time::Instant::now();
                    let expanded = try_expand(
                        value,
                        image,
                        methods,
                        declaring_type,
                        definitions,
                        pointers,
                        receiver.as_ref(),
                        &mut matches,
                    );
                    t_expand += t0.elapsed().as_micros();
                    expanded
                }
                _ => None,
            };
            match expanded {
                Some(calls) => {
                    if !changed {
                        statements.extend(block.statements[..index].iter().cloned());
                        origins.extend(0..index);
                        changed = true;
                    }
                    folded += 1;
                    origins.extend(std::iter::repeat_n(index, calls.len()));
                    statements.extend(calls);
                }
                None => {
                    if changed {
                        statements.push(statement.clone());
                        origins.push(index);
                    }
                }
            }
        }
        if changed {
            rewritten_origins.insert(block.id, origins);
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
    if trace_detail && total_started.elapsed().as_micros() > 5_000 {
        eprintln!(
            "[cleanup-detail] {} total={:.1}ms defs={:.1}ms pointers={:.1}ms expand={:.1}ms candidates={} folded={}",
            method.method,
            total_started.elapsed().as_micros() as f64 / 1000.0,
            t_defs as f64 / 1000.0,
            t_pointers as f64 / 1000.0,
            t_expand as f64 / 1000.0,
            n_candidates,
            folded,
        );
    }
    if folded == 0 {
        return OutlinedCleanupFoldingResult { method, folded: 0 };
    }
    let definitions = definitions_cache.get_or_insert_with(|| unique_definitions(&method));
    // 填进清理表的「局部地址」写，展开之后没有读者。
    let consumed_started = std::time::Instant::now();
    let consumed = consumed_stores(&method, image, &definitions, &mut matches);
    if trace_detail && consumed_started.elapsed().as_micros() > 5_000 {
        eprintln!(
            "[cleanup-detail] {} consumed={:.1}ms",
            method.method,
            consumed_started.elapsed().as_micros() as f64 / 1000.0,
        );
    }
    if !consumed.is_empty() {
        for (block_index, block) in method.blocks.iter().enumerate() {
            let existing = rewritten.shift_remove(&block.id);
            let statements: &[SemanticStatement] = existing
                .as_ref()
                .map(|b| &b.statements[..])
                .unwrap_or(&block.statements[..]);
            let origins: Option<&[usize]> = if existing.is_some() {
                rewritten_origins.get(&block.id).map(|o| o.as_slice())
            } else {
                None
            };
            let is_consumed = |index: usize| -> bool {
                let original = origins.map_or(index, |o| o[index]);
                consumed.contains(&(block_index, original))
            };
            if !(0..statements.len()).any(is_consumed) {
                if let Some(existing) = existing {
                    rewritten.insert(block.id, existing);
                }
                continue;
            }
            let kept: Vec<SemanticStatement> = statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !is_consumed(*index))
                .map(|(_, statement)| statement.clone())
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    kept,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    OutlinedCleanupFoldingResult {
        method: SemanticReachability::keep_reachable(&method, &rewritten),
        folded,
    }
}

/// 从入口往下认清理表：至少两次「ldr xt, [base, #off]; ldr x1, [xt]; bl」，然后 ret（或空检查后 ret）。
pub fn try_match(read: &dyn Fn(u64) -> Option<u32>, entry: u64) -> Option<Vec<Step>> {
    let mut found: Vec<Step> = Vec::new();
    let mut base_register: i32 = 0;
    let mut field_register: Option<i32> = None;
    let mut field_offset: Option<i64> = None;
    let mut want_call = false;
    let mut epilogue = false;
    for index in 0..80u64 {
        let pc = entry.wrapping_add(index * 4);
        let word = read(pc)?;
        if word == 0xD65F_03C0 {
            if found.len() < 2 || want_call {
                return None;
            }
            return Some(found);
        }
        if epilogue {
            if is_stack_pair(word) || is_compare_branch(word) {
                continue;
            }
            return None;
        }
        if is_stack_pair(word) {
            continue;
        }
        if !want_call
            && found.is_empty()
            && let Some((moved, source)) = try_mov_register(word)
            && source == 0
            && (19..=28).contains(&moved)
        {
            base_register = moved;
            continue;
        }
        if !want_call
            && let Some((loaded, load_base, load_offset)) = try_ldr_unsigned(word)
            && load_base == base_register
        {
            field_register = Some(loaded);
            field_offset = Some(load_offset);
            continue;
        }
        if !want_call
            && let (Some(temp), Some(offset)) = (field_register, field_offset)
            && let Some((argument, argument_base, argument_offset)) = try_ldr_unsigned(word)
            && argument == 1
            && argument_base == temp
            && argument_offset == 0
        {
            want_call = true;
            let _ = offset;
            continue;
        }
        if want_call && let Some(target) = try_branch_link(word, pc) {
            found.push(Step {
                field_offset: field_offset?,
                callee: target,
            });
            field_register = None;
            field_offset = None;
            want_call = false;
            continue;
        }
        if !want_call && found.len() >= 2 && is_compare_branch(word) {
            epilogue = true;
            field_register = None;
            field_offset = None;
            continue;
        }
        return None;
    }
    None
}

fn try_expand(
    intrinsic: &SemanticExpression,
    image: &dyn IConstantMemoryReader,
    methods: &dyn INamedMethodResolver,
    declaring_type: &TypeKey,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    pointers: &IndexMap<i64, SemanticExpression>,
    receiver: Option<&Arc<SemanticExpression>>,
    matches: &mut HashMap<u64, Option<Vec<Step>>>,
) -> Option<Vec<SemanticStatement>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &intrinsic.kind
    else {
        return None;
    };
    if name.as_ref() != "call.unknown" || arguments.len() != 1 {
        return None;
    }
    let entry = target_address(&intrinsic.evidence)?;
    let steps = cached_match(matches, image, entry)?;
    let struct_base = try_offset(&arguments[0], definitions)?;
    let receiver = receiver?;
    let mut built = Vec::new();
    for step in &steps {
        let callee: DispatchMethodInfo = methods.method_at(step.callee)?;
        if callee.is_static == Some(true)
            || callee.parameter_count != 1
            || !TypeKey::same_definition(&callee.method.declaring_type, declaring_type)
        {
            return None;
        }
        let pointee = pointers.get(&(struct_base + step.field_offset))?;
        let parameter = if callee.parameter_types.len() == 1 {
            callee.parameter_types[0].clone()
        } else {
            TypeConstraint::unknown(intrinsic.evidence.clone())
        };
        let return_type =
            callee
                .return_type
                .clone()
                .unwrap_or_else(|| TypeConstraint::ManagedValue {
                    ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                    evidence: intrinsic.evidence.clone(),
                });
        let loaded = load_expr(pointee, &parameter, &intrinsic.evidence);
        let call = SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(callee.method.clone()),
                display_name: callee.name.clone(),
                receiver: Some(receiver.clone()),
                arguments: Arc::from(vec![(*loaded).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: if callee.parameter_types.len() == 1 {
                    callee.parameter_types.clone()
                } else {
                    Arc::from(Vec::new())
                },
                structure_return: None,
                inlined_accessor: Default::default(),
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
            return_type,
            intrinsic.evidence.clone(),
        );
        built.push(SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(call),
            },
            evidence: intrinsic.evidence.clone(),
        });
    }
    Some(built)
}

fn cached_match(
    matches: &mut HashMap<u64, Option<Vec<Step>>>,
    image: &dyn IConstantMemoryReader,
    entry: u64,
) -> Option<Vec<Step>> {
    if let Some(found) = matches.get(&entry) {
        return found.clone();
    }
    // 清理函数的编码只跟镜像与入口地址有关：跨方法共用一份，别每个方法重读一遍。
    static GLOBAL: std::sync::OnceLock<std::sync::Mutex<HashMap<u64, Option<Vec<Step>>>>> =
        std::sync::OnceLock::new();
    let global = GLOBAL.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Some(found) = global
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&entry)
        .cloned()
    {
        matches.insert(entry, found.clone());
        return found;
    }
    let found = try_match(&|address| read_word(image, address), entry);
    global
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(entry, found.clone());
    matches.insert(entry, found.clone());
    found
}

fn consumed_stores(
    method: &SemanticMethod,
    image: &dyn IConstantMemoryReader,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    matches: &mut HashMap<u64, Option<Vec<Step>>>,
) -> HashSet<(usize, usize)> {
    let mut consumed: HashSet<(usize, usize)> = HashSet::new();
    // 每条语句的指针写只算一次（原先每个清理调用都把全方法重走一遍）。
    let mut writes_by_statement: Vec<((usize, usize), Vec<(i64, SemanticExpression)>)> =
        Vec::new();
    let mut stores_by_address: HashMap<i64, Vec<usize>> = HashMap::new();
    for (block_index, block) in method.blocks.iter().enumerate() {
        for (statement_index, store) in block.statements.iter().enumerate() {
            let writes = pointer_writes(store, definitions);
            if !writes.is_empty() {
                let index = writes_by_statement.len();
                for (at, _) in &writes {
                    stores_by_address.entry(*at).or_default().push(index);
                }
                writes_by_statement.push(((block_index, statement_index), writes));
            }
        }
    }
    let mut consumed_flags: Vec<bool> = vec![false; writes_by_statement.len()];
    let mut candidates: Vec<usize> = Vec::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Expression { value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                continue;
            };
            if name.as_ref() != "call.unknown" || arguments.len() != 1 {
                continue;
            }
            let Some(entry) = target_address(&value.evidence) else {
                continue;
            };
            let Some(steps) = cached_match(matches, image, entry) else {
                continue;
            };
            let Some(struct_base) = try_offset(&arguments[0], definitions) else {
                continue;
            };
            let needed: IndexSet<i64> = steps
                .iter()
                .map(|step| struct_base + step.field_offset)
                .collect();
            candidates.clear();
            for at in &needed {
                if let Some(indices) = stores_by_address.get(at) {
                    candidates.extend(indices.iter().copied());
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            for index in &candidates {
                let (_, writes) = &writes_by_statement[*index];
                if writes.iter().all(|w| needed.contains(&w.0) || is_integer_zero(&w.1)) {
                    consumed_flags[*index] = true;
                }
            }
        }
    }
    for (index, (position, _)) in writes_by_statement.iter().enumerate() {
        if consumed_flags[index] {
            consumed.insert(*position);
        }
    }
    consumed
}

fn pointer_writes(
    statement: &SemanticStatement,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Vec<(i64, SemanticExpression)> {
    let mut writes = Vec::new();
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return writes;
    };
    if name.as_ref() == "store.unknown" && matches!(arguments.len(), 2 | 3) {
        let mut offset = 0i64;
        if arguments.len() == 3 {
            let Some(value) = SemanticConstants::try_int64(&arguments[2]) else {
                return writes;
            };
            offset = value;
        }
        if let Some(at) = try_offset(&arguments[1], definitions) {
            writes.push((at + offset, arguments[0].clone()));
        }
        return writes;
    }
    if name.as_ref() == "store.compound"
        && arguments.len() == 4
        && let Some(compound_offset) = SemanticConstants::try_int64(&arguments[3])
        && let Some(at) = try_offset(&arguments[2], definitions)
    {
        writes.push((at + compound_offset, arguments[0].clone()));
        writes.push((at + compound_offset + 8, arguments[1].clone()));
    }
    writes
}

fn pointer_slots(
    method: &SemanticMethod,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> IndexMap<i64, SemanticExpression> {
    let mut slots: IndexMap<i64, SemanticExpression> = IndexMap::new();
    let mut ambiguous: IndexSet<i64> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for (at, value) in pointer_writes(statement, definitions) {
                if is_integer_zero(&value) || try_offset(&value, definitions).is_none() {
                    continue;
                }
                if let Some(existing) = slots.get(&at)
                    && !same_expression(existing, &value, definitions)
                {
                    ambiguous.insert(at);
                    continue;
                }
                slots.insert(at, value);
            }
        }
    }
    for at in ambiguous {
        slots.shift_remove(&at);
    }
    slots
}

fn load_expr(
    address: &SemanticExpression,
    ty: &TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &address.kind
        && matches!(operator.as_ref(), "+" | "add")
        && let Some(displacement) = SemanticConstants::try_int64(right)
    {
        return intrinsic_load((**left).clone(), displacement, right, ty, evidence);
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &address.kind
        && matches!(operator.as_ref(), "+" | "add")
        && let Some(displacement) = SemanticConstants::try_int64(left)
    {
        return intrinsic_load((**right).clone(), displacement, left, ty, evidence);
    }
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(LoadUnknownTrace::name("OutlinedCleanupFolding")),
            arguments: Arc::from(vec![address.clone()]),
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
        ty.clone(),
        evidence.clone(),
    ))
}

fn intrinsic_load(
    base: SemanticExpression,
    displacement: i64,
    displacement_expr: &SemanticExpression,
    ty: &TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("load.unknown"),
            arguments: Arc::from(vec![
                base,
                SemanticExpression::constant(
                    khymics_core::ir::ConstValue::I64(displacement),
                    displacement_expr.ty.clone(),
                    evidence.clone(),
                ),
            ]),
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
        ty.clone(),
        evidence.clone(),
    ))
}

fn instance_receiver(method: &SemanticMethod) -> Option<Arc<SemanticExpression>> {
    if method.is_static {
        return None;
    }
    for parameter in method.parameters.iter() {
        if matches!(
            parameter.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) {
            return Some(Arc::new(parameter.clone()));
        }
    }
    // C# 认为 parameters 里应有 index<0 的 this（lowering 已放入），找不到时
    // 也按 C# 返回合成的 `this` 参数（Index = -1）。
    Some(Arc::new(SemanticExpression::parameter(
        -1,
        "this",
        TypeConstraint::ManagedReference {
            ty: Some(method.method.declaring_type.clone()),
            evidence: EvidenceSet::empty(),
        },
        EvidenceSet::empty(),
    )))
}

fn target_address(evidence: &EvidenceSet) -> Option<u64> {
    evidence
        .items()
        .iter()
        .find(|item| item.rule_id.as_ref() == "call.target")
        .and_then(|item| item.address_start)
}

fn read_word(image: &dyn IConstantMemoryReader, address: u64) -> Option<u32> {
    image.try_read_u32(address)
}

fn unique_definitions(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
    let mut counts: IndexMap<i32, i32> = IndexMap::new();
    let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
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
    for (id, count) in &counts {
        if *count != 1 {
            values.shift_remove(id);
        }
    }
    values
}

fn same_expression(
    left: &SemanticExpression,
    right: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    match (
        try_offset(left, definitions),
        try_offset(right, definitions),
    ) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

fn try_offset(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<i64> {
    try_offset_depth(expression, definitions, 0)
}

fn try_offset_depth(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    depth: usize,
) -> Option<i64> {
    if depth > 8 {
        return None;
    }
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => {
            let definition = definitions.get(id)?;
            try_offset_depth(definition, definitions, depth + 1)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add")
            && let Some(added) = SemanticConstants::try_int64(right) =>
        {
            try_offset_depth(left, definitions, depth + 1).map(|offset| offset + added)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add")
            && let Some(added) = SemanticConstants::try_int64(left) =>
        {
            try_offset_depth(right, definitions, depth + 1).map(|offset| offset + added)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "-" | "sub")
            && let Some(subtracted) = SemanticConstants::try_int64(right) =>
        {
            try_offset_depth(left, definitions, depth + 1).map(|offset| offset - subtracted)
        }
        _ => FramePointerAddressFolding::try_lost_stack_pointer(expression),
    }
}

fn is_integer_zero(value: &SemanticExpression) -> bool {
    SemanticConstants::try_int64(value) == Some(0)
}

fn is_stack_pair(word: u32) -> bool {
    (word & 0xFFC0_03E0) == 0xA980_03E0
        || (word & 0xFFC0_03E0) == 0xA900_03E0
        || (word & 0xFFC0_03E0) == 0xA8C0_03E0
        || (word & 0xFFC0_03E0) == 0xA940_03E0
}

fn is_compare_branch(word: u32) -> bool {
    word & 0x7E00_0000 == 0x3400_0000
}

fn try_mov_register(word: u32) -> Option<(i32, i32)> {
    if word & 0x7FE0_FFE0 != 0x2A00_03E0 {
        return None;
    }
    Some(((word & 0x1F) as i32, ((word >> 16) & 0x1F) as i32))
}

fn try_ldr_unsigned(word: u32) -> Option<(i32, i32, i64)> {
    if word & 0xFFC0_0000 != 0xF940_0000 {
        return None;
    }
    Some((
        (word & 0x1F) as i32,
        ((word >> 5) & 0x1F) as i32,
        (((word >> 10) & 0xFFF) * 8) as i64,
    ))
}

fn try_branch_link(word: u32, pc: u64) -> Option<u64> {
    if word >> 26 != 0b100101 {
        return None;
    }
    let imm26 = sign_extend((word & 0x3FF_FFFF) as i64, 26);
    Some(pc.wrapping_add((imm26 * 4) as u64))
}

fn sign_extend(value: i64, bits: u32) -> i64 {
    let shift = 64 - bits;
    (value << shift) >> shift
}
