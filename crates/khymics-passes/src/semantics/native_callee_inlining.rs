//! Port of `Khymics.Decompiler/Semantics/NativeCalleeInlining.cs`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticLocalRenumbering, SemanticMethod,
    SemanticStatement, SemanticStatementKind, SsaOperation, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::specialization::runtime_specializer::operation_match_key;

use super::call_result_register_binding::CallResultRegisterBinding;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::runtime_operations::RuntimeOperation;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IClosureMethodResolver, IInstanceFieldLookup};

#[derive(Clone, Debug)]
pub struct NativeCalleeInliningResult {
    pub method: SemanticMethod,
    pub folded: i32,
    /// 被内联点（块号 → SSA 操作），供后续帧落地使用。
    pub inlined_at: IndexMap<i32, SsaOperation>,
}

/// 把不在 metadata 里的小原生函数按 SSA IR 内联进语义方法。
pub struct NativeCalleeInlining;

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;
type RegisterMap = IndexMap<String, ExprRef>;

const MAXIMUM_BLOCKS: usize = 12;
const MAXIMUM_STATEMENTS: usize = 64;
const MAXIMUM_FRAME_HELPER_BLOCKS: usize = 48;
const MAXIMUM_FRAME_HELPER_STATEMENTS: usize = 128;
const MAXIMUM_INLINES: i32 = 64;
const LIVE_IN_PREFIX: &str = "未绑定的 SSA live-in ";

struct InlineState {
    rejected: HashSet<u64>,
    block_ancestors: IndexMap<i32, IndexSet<u64>>,
    regions: IndexMap<i32, SsaOperation>,
}

impl NativeCalleeInlining {
    pub fn apply(
        mut method: SemanticMethod,
        natives: Option<&dyn IClosureMethodResolver>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> NativeCalleeInliningResult {
        let Some(natives) = natives else {
            return NativeCalleeInliningResult {
                method,
                folded: 0,
                inlined_at: IndexMap::new(),
            };
        };
        let mut folded = 0;
        let mut state = InlineState {
            rejected: HashSet::new(),
            block_ancestors: IndexMap::new(),
            regions: IndexMap::new(),
        };
        for _round in 0..MAXIMUM_INLINES {
            match Self::inline_once(method.clone(), natives, lookup, &mut state) {
                Some(next) => {
                    method = next;
                    folded += 1;
                }
                None => break,
            }
        }
        NativeCalleeInliningResult {
            method,
            folded,
            inlined_at: state.regions,
        }
    }

    fn trace(message: &str) {
        if crate::cached_env!("IL2CPP_TRACE_NATIVE") == Some("1") {
            eprintln!("[native] {}", message);
        }
    }

    fn inline_once(
        method: SemanticMethod,
        natives: &dyn IClosureMethodResolver,
        lookup: Option<&dyn IInstanceFieldLookup>,
        state: &mut InlineState,
    ) -> Option<SemanticMethod> {
        let reads = Self::read_locals(&method);
        let definitions = SemanticDefinitions::collect(&method);
        // 结果寄存器在调用之后被读到的调用：返回值有人要，哪怕调用语句上没有结果局部。
        let read_result_registers = CallResultRegisterBinding::read_result_registers(&method);
        for block in &method.blocks {
            let ancestors: IndexSet<u64> = state
                .block_ancestors
                .get(&block.id)
                .cloned()
                .unwrap_or_default();
            for index in 0..block.statements.len() {
                let Some((call, target, result)) =
                    Self::try_call_site(&block.statements[index], &reads)
                else {
                    continue;
                };
                if state.rejected.contains(&target) || ancestors.contains(&target) {
                    continue;
                }
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
                    continue;
                };
                if Self::is_class_helper_call(arguments) {
                    continue;
                }
                let Some(register_map) = Self::build_register_map(&call) else {
                    continue;
                };
                let site_evidence = Self::site_evidence(&block.statements[index]);
                let site_operation = OriginScope::current().and_then(|facts| {
                    let calls = facts.calls_in(&site_evidence);
                    if calls.len() == 1 {
                        Some(calls[0].clone())
                    } else {
                        None
                    }
                });
                let read_regs: Option<HashSet<String>> = site_operation
                    .as_ref()
                    .and_then(|op| read_result_registers.get(&operation_match_key(op)).cloned());
                let register_read = result.is_none()
                    && site_operation.is_some()
                    && read_regs.as_ref().is_some_and(|regs| !regs.is_empty());
                let multi_float_lanes: i32 = if site_operation.is_some()
                    && read_regs.as_ref().is_some_and(|regs| {
                        !regs.is_empty()
                            && regs
                                .iter()
                                .all(|reg| matches!(reg.as_str(), "v0" | "v1" | "v2" | "v3"))
                            && regs
                                .iter()
                                .any(|reg| matches!(reg.as_str(), "v1" | "v2" | "v3"))
                    })
                    && (result.is_none()
                        || matches!(&result.as_ref().map(|r| &r.kind), Some(SemanticExpressionKind::Local { .. }) if Self::register_class(result.as_ref().unwrap()) != Some(false)))
                {
                    read_regs
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|reg| reg.as_bytes()[1] as i32 - b'0' as i32)
                        .max()
                        .unwrap_or(0)
                        + 1
                } else {
                    0
                };
                if (2..=4).contains(&multi_float_lanes) && site_operation.is_some() {
                    if let Some(multi_body) =
                        natives.resolve_native_float_lanes(target, multi_float_lanes)
                        && !Self::calls_target(&multi_body, target)
                        && Self::eligible(&multi_body, &register_map, false)
                        && Self::is_pure_multi_float_leaf(&multi_body, multi_float_lanes)
                    {
                        let (inlined_multi, multi_blocks, multi_tail) = Self::inline_multi_float(
                            &method,
                            block,
                            index,
                            &multi_body,
                            &register_map,
                            lookup,
                            multi_float_lanes,
                            result.as_ref().map(|r| (**r).clone()),
                            site_operation.as_ref().unwrap(),
                            &site_evidence,
                        );
                        return Some(Self::track(
                            inlined_multi,
                            block,
                            target,
                            &site_evidence,
                            &multi_blocks,
                            multi_tail,
                            state,
                        ));
                    }
                    if register_read {
                        Self::trace(&format!(
                            "0x{:X} 多浮点叶子 ({} lanes) 不并",
                            target, multi_float_lanes
                        ));
                        state.rejected.insert(target);
                        continue;
                    }
                }

                if register_read && site_operation.is_some() {
                    if let Some(forwarded) = natives.resolve_native_function(target)
                        && !Self::calls_target(&forwarded, target)
                        && Self::eligible(&forwarded, &register_map, false)
                        && let Some(return_type) = Self::forwarded_return_type(&forwarded)
                    {
                        let (inlined, forwarded_blocks, forwarded_tail) = Self::inline_splice(
                            &method,
                            block,
                            index,
                            &forwarded,
                            &register_map,
                            lookup,
                            None,
                            Some((return_type, site_evidence.clone())),
                        );
                        return Some(Self::track(
                            inlined,
                            block,
                            target,
                            &site_evidence,
                            &forwarded_blocks,
                            forwarded_tail,
                            state,
                        ));
                    }
                    // 仅读 v0 占位：先探实际返回浮点宽度，避免将 double 静默窄化为 float。
                    let probed_width =
                        Self::infer_native_float_return_width(natives, target, &site_evidence);
                    let fp_type = TypeConstraint::Float {
                        width: probed_width,
                        evidence: site_evidence.clone(),
                    };
                    let v0_probe = SemanticExpression::local(
                        0,
                        Some(Arc::from("v0")),
                        fp_type.clone(),
                        site_evidence.clone(),
                    );
                    if read_regs
                        .as_ref()
                        .is_some_and(|regs| regs.len() == 1 && regs.contains("v0"))
                        && let Some(fp_body) =
                            natives.resolve_native_function_typed(target, Some(&fp_type))
                        && !Self::calls_target(&fp_body, target)
                        && Self::eligible(&fp_body, &register_map, false)
                        && Self::is_pure_reader(&fp_body)
                        && Self::return_fits_result(&fp_body, Some(&v0_probe))
                    {
                        let (inlined, fp_blocks, fp_tail) = Self::inline_single_float_register_read(
                            &method,
                            block,
                            index,
                            &fp_body,
                            &register_map,
                            lookup,
                            site_operation.as_ref().unwrap(),
                            &site_evidence,
                        );
                        return Some(Self::track(
                            inlined,
                            block,
                            target,
                            &site_evidence,
                            &fp_blocks,
                            fp_tail,
                            state,
                        ));
                    }
                    state.rejected.insert(target);
                    continue;
                }

                let frame_helper = result.is_none()
                    && !arguments.is_empty()
                    && Self::is_frame_object(&arguments[0], &definitions, 0);
                let element_helper = !arguments.is_empty()
                    && (ManagedArrayType::is_array(&arguments[0].ty)
                        || Self::is_array_new_result(&arguments[0], &definitions));
                if !frame_helper && !element_helper && result.is_none() {
                    continue;
                }

                let mut body = natives.resolve_native_function(target);
                // 调用点读的是 v0（浮点结果）：没有签名时按浮点返回再提升一遍。
                if !frame_helper
                    && result.is_some()
                    && body
                        .as_ref()
                        .is_some_and(|b| !Self::return_fits_result(b, result.as_deref()))
                    && matches!(Self::register_class(result.as_ref().unwrap()), Some(true))
                    && !Self::reads_later_float_lanes(&method, block, index)
                {
                    let width = if matches!(
                        result.as_ref().unwrap().ty,
                        TypeConstraint::Float { width: 64, .. }
                    ) {
                        64
                    } else {
                        32
                    };
                    let fp_type = TypeConstraint::Float {
                        width,
                        evidence: result.as_ref().unwrap().evidence.clone(),
                    };
                    body = natives.resolve_native_function_typed(target, Some(&fp_type));
                }

                let body_ok = match &body {
                    None => false,
                    Some(b) => {
                        !Self::calls_target(b, target)
                            && Self::eligible(b, &register_map, frame_helper)
                            && (frame_helper
                                || ((element_helper || Self::is_pure_reader(b))
                                    && Self::return_fits_result(b, result.as_deref())))
                    }
                };
                if !body_ok {
                    if Self::trace_enabled() {
                        Self::trace(&format!(
                            "0x{:X} 不并：{}",
                            target,
                            body.as_ref()
                                .map(|b| format!("{:?}", b.blocks.len()))
                                .unwrap_or_else(|| "没有体".to_string())
                        ));
                    }
                    state.rejected.insert(target);
                    continue;
                }
                let body = body.unwrap();
                let (inlined, body_blocks, tail) = Self::inline_splice(
                    &method,
                    block,
                    index,
                    &body,
                    &register_map,
                    lookup,
                    result.clone().map(|r| (*r).clone()),
                    None,
                );
                return Some(Self::track(
                    inlined,
                    block,
                    target,
                    &site_evidence,
                    &body_blocks,
                    tail,
                    state,
                ));
            }
        }
        None
    }

    fn trace_enabled() -> bool {
        crate::cached_env!("IL2CPP_TRACE_NATIVE") == Some("1")
    }

    fn is_array_new_result(expression: &SemanticExpression, definitions: &Definitions) -> bool {
        let derefed = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        matches!(derefed.kind, SemanticExpressionKind::NewArray { .. })
            || matches!(&derefed.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }
                if derefed.runtime_operation() == Some(RuntimeOperation::ArrayNew))
    }

    /// 记下这次并进来的块属于哪条宿主调用指令与祖先调用栈。
    fn track(
        inlined: SemanticMethod,
        site: &SemanticBlock,
        target: u64,
        site_evidence: &EvidenceSet,
        body_blocks: &[i32],
        continuation: i32,
        state: &mut InlineState,
    ) -> SemanticMethod {
        let parent_ancestors: IndexSet<u64> = state
            .block_ancestors
            .get(&site.id)
            .cloned()
            .unwrap_or_default();
        if !parent_ancestors.is_empty() {
            state
                .block_ancestors
                .insert(continuation, parent_ancestors.clone());
        }
        let mut child_ancestors = parent_ancestors;
        child_ancestors.insert(target);
        for body_block in body_blocks {
            state
                .block_ancestors
                .insert(*body_block, child_ancestors.clone());
        }
        let mut host: Option<SsaOperation> = None;
        if let Some(outer) = state.regions.get(&site.id) {
            host = Some(outer.clone());
            state.regions.insert(continuation, outer.clone());
        } else if let Some(facts) = OriginScope::current() {
            let calls = facts.calls_in(site_evidence);
            if calls.len() == 1 {
                host = Some(calls[0].clone());
            }
        }
        if let Some(host) = host {
            for body_block in body_blocks {
                state.regions.insert(*body_block, host.clone());
            }
        }
        inlined
    }

    /// `call.unknown(实参…)`（或结果没人读的 `x = call.unknown(…)`），证据里带着直接调用目标地址。
    fn try_call_site(
        statement: &SemanticStatement,
        reads: &IndexSet<i32>,
    ) -> Option<(ExprRef, u64, Option<ExprRef>)> {
        let found = match &statement.kind {
            SemanticStatementKind::Expression { value } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.unknown") => {
                Some(value.clone())
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.unknown") =>
            {
                Some(value.clone())
            }
            _ => None,
        }?;
        let mut result: Option<ExprRef> = None;
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && reads.contains(id)
        {
            result = Some(target.clone());
        }
        let target = Self::target_address(&found.evidence)?;
        Some((found, target, result))
    }

    fn build_register_map(call: &ExprRef) -> Option<RegisterMap> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            argument_registers,
            float_registers,
            ..
        } = &call.kind
        else {
            return None;
        };
        let mut map: RegisterMap = IndexMap::new();
        if !argument_registers.is_empty() {
            // 与 ArgumentRegisters 长度不再对齐时绝不能盲目按位置硬绑。
            if argument_registers.len() != arguments.len() {
                return None;
            }
            for (i, argument) in arguments.iter().enumerate() {
                let reg = &argument_registers[i];
                let bytes = reg.as_bytes();
                if reg.len() == 2
                    && matches!(bytes[0], b'x' | b'w' | b'v' | b's' | b'd' | b'q')
                    && (b'0'..=b'7').contains(&bytes[1])
                {
                    let key = if matches!(bytes[0], b'x' | b'w') {
                        format!("x{}", bytes[1] as char)
                    } else {
                        format!("v{}", bytes[1] as char)
                    };
                    map.entry(key).or_insert_with(|| Arc::new(argument.clone()));
                }
            }
        } else {
            for (i, argument) in arguments.iter().enumerate().take(8) {
                map.entry(format!("x{}", i))
                    .or_insert_with(|| Arc::new(argument.clone()));
            }
        }
        for (i, float_register) in float_registers.iter().enumerate().take(8) {
            if !SemanticExpression::is_float_register_hole(&Arc::new(float_register.clone())) {
                map.entry(format!("v{}", i))
                    .or_insert_with(|| Arc::new(float_register.clone()));
            }
        }
        Some(map)
    }

    fn calls_target(body: &SemanticMethod, target: u64) -> bool {
        body.blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.unknown")
                    && Self::target_address(&node.evidence) == Some(target)
            })
    }

    fn infer_native_float_return_width(
        natives: &dyn IClosureMethodResolver,
        target: u64,
        site_evidence: &EvidenceSet,
    ) -> i32 {
        let probe = TypeConstraint::Float {
            width: 64,
            evidence: site_evidence.clone(),
        };
        if let Some(body64) = natives.resolve_native_function_typed(target, Some(&probe)) {
            let returns: Vec<ExprRef> = body64
                .blocks
                .iter()
                .flat_map(|b| b.statements.iter())
                .filter_map(|statement| match &statement.kind {
                    SemanticStatementKind::Return { value: Some(v) } => Some(v.clone()),
                    _ => None,
                })
                .collect();
            if !returns.is_empty()
                && returns.iter().all(|v| {
                    matches!(
                        Self::unwrap_return_cast(v).ty,
                        TypeConstraint::Float { width: 64, .. }
                    )
                })
            {
                return 64;
            }
        }
        32
    }

    fn unwrap_return_cast(expression: &ExprRef) -> ExprRef {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                Arc::new(arguments[0].clone())
            }
            _ => expression.clone(),
        }
    }

    fn site_evidence(statement: &SemanticStatement) -> EvidenceSet {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => value.evidence.clone(),
            SemanticStatementKind::Assign { value, .. } => value.evidence.clone(),
            _ => statement.evidence.clone(),
        }
    }

    /// 被调函数每个出口返回的都是一次已解析调用的结果、类型相同：那就是它的返回类型。
    fn forwarded_return_type(body: &SemanticMethod) -> Option<TypeConstraint> {
        let mut ty: Option<TypeConstraint> = None;
        for block in &body.blocks {
            let Some(SemanticStatementKind::Return { value }) =
                block.statements.last().map(|s| &s.kind)
            else {
                continue;
            };
            let Some(value) = value.as_ref() else {
                continue;
            };
            let value = Self::unwrap_return_cast(value);
            let SemanticExpressionKind::Call {
                method: Some(_), ..
            } = &value.kind
            else {
                return None;
            };
            let returned_type = &value.ty;
            if matches!(
                returned_type,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            ) {
                return None;
            }
            if let Some(existing) = &ty
                && !TypeConstraintShape::same(Some(existing), Some(returned_type))
            {
                return None;
            }
            ty = Some(returned_type.clone());
        }
        ty
    }

    /// 求值有没有副作用要留：调用、分配、未解开的运行时指令。
    fn has_effects(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
            })
    }

    /// 第一实参是类型令牌（TypeInfo）：这是没绑上名字的运行时 helper，不是用户方法的本地副本。
    fn is_class_helper_call(arguments: &[SemanticExpression]) -> bool {
        !arguments.is_empty()
            && matches!(&arguments[0].kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("metadata.type"))
    }

    /// 调用方帧上的地址：入口 sp（或叫 sp 的局部、它的单一定义）加减常量。
    fn is_frame_object(
        expression: &SemanticExpression,
        definitions: &Definitions,
        depth: i32,
    ) -> bool {
        if depth >= 8 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                if matches!(left.kind, SemanticExpressionKind::Constant { .. }) {
                    return Self::is_frame_object(right, definitions, depth + 1);
                }
                if matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
                    return Self::is_frame_object(left, definitions, depth + 1);
                }
                false
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                if matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. }) {
                    Self::is_frame_object(&arguments[1], definitions, depth + 1)
                } else if matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }) {
                    Self::is_frame_object(&arguments[0], definitions, depth + 1)
                } else {
                    false
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
            ) && !arguments.is_empty() =>
            {
                Self::is_frame_object(&arguments[0], definitions, depth + 1)
            }
            SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } if name.as_ref() == "sp" => true,
            SemanticExpressionKind::Local { id, .. } => {
                definitions.get(id).is_some_and(|definition| {
                    Self::is_frame_object(definition, definitions, depth + 1)
                })
            }
            _ => FramePointerAddressFolding::is_frame_address(expression),
        }
    }

    fn target_address(evidence: &EvidenceSet) -> Option<u64> {
        evidence
            .items()
            .iter()
            .find(|item| item.rule_id.as_ref() == "call.target")
            .and_then(|item| item.address_start)
    }

    /// 被调函数的体：小、无环、出口只有 return / throw，入参只用到调用点给得出的那几个。
    fn eligible(body: &SemanticMethod, register_map: &RegisterMap, frame_helper: bool) -> bool {
        let max_blocks = if frame_helper {
            MAXIMUM_FRAME_HELPER_BLOCKS
        } else {
            MAXIMUM_BLOCKS
        };
        let max_statements = if frame_helper {
            MAXIMUM_FRAME_HELPER_STATEMENTS
        } else {
            MAXIMUM_STATEMENTS
        };
        if body.blocks.is_empty()
            || body.blocks.len() > max_blocks
            || body
                .blocks
                .iter()
                .map(|b| b.statements.len())
                .sum::<usize>()
                > max_statements
            || body
                .blocks
                .iter()
                .any(|b| !b.exception_successors.is_empty())
        {
            return false;
        }
        for block in &body.blocks {
            let last_ok = matches!(
                block.statements.last().map(|s| &s.kind),
                Some(SemanticStatementKind::Return { .. })
                    | Some(SemanticStatementKind::Throw { .. })
                    | Some(SemanticStatementKind::Branch { .. })
                    | Some(SemanticStatementKind::ConditionalBranch { .. })
            );
            if !last_ok {
                return false;
            }
            for expression in block
                .statements
                .iter()
                .flat_map(SemanticExpressionWalk::all_statement)
            {
                match &expression.kind {
                    SemanticExpressionKind::Parameter { index, .. } => {
                        let reg = Self::register(body, *index);
                        if reg < 0 || !register_map.contains_key(&format!("x{}", reg)) {
                            return false;
                        }
                    }
                    SemanticExpressionKind::Unknown { reason, .. }
                        if reason.starts_with(LIVE_IN_PREFIX) =>
                    {
                        match Self::live_in_argument_register(reason) {
                            Some(live_reg) if register_map.contains_key(&live_reg) => {}
                            _ => return false,
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.as_ref() == "runtime.methodinfo" =>
                    {
                        if !register_map
                            .contains_key(&format!("x{}", Self::method_info_register(body)))
                        {
                            return false;
                        }
                    }
                    SemanticExpressionKind::Lambda { .. } => return false,
                    _ => {}
                }
            }
        }
        Self::is_acyclic(body)
    }

    /// 取值函数：每个出口都返回一个值；没有写内存、没有未解析的调用、没有异常对象构造。
    fn is_pure_reader(body: &SemanticMethod) -> bool {
        for statement in body.blocks.iter().flat_map(|b| b.statements.iter()) {
            match &statement.kind {
                SemanticStatementKind::Return { value: None } => return false,
                SemanticStatementKind::StoreIntrinsic { .. } => return false,
                SemanticStatementKind::Assign { target, .. }
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    return false;
                }
                SemanticStatementKind::Throw { .. } => return false,
                _ => {}
            }
            let roots = SemanticExpressionWalk::roots(statement);
            if roots
                .iter()
                .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                .any(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::NewObject { .. }
                            | SemanticExpressionKind::NewArray { .. }
                    ) || matches!(
                        &node.kind,
                        SemanticExpressionKind::Call { method: None, .. }
                    ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.starts_with("call.") || name.starts_with("store."))
                })
            {
                return false;
            }
        }
        body.blocks.iter().any(|block| {
            matches!(
                block.statements.last().map(|s| &s.kind),
                Some(SemanticStatementKind::Return { .. })
            )
        })
    }

    fn return_fits_result(body: &SemanticMethod, result: Option<&SemanticExpression>) -> bool {
        let Some(result) = result else {
            return true;
        };
        let Some(expected) = Self::register_class(result) else {
            return true;
        };
        for block in &body.blocks {
            if let Some(SemanticStatementKind::Return {
                value: Some(returned),
            }) = block.statements.last().map(|s| &s.kind)
                && let Some(actual) = Self::register_class(returned)
                && actual != expected
            {
                return false;
            }
        }
        true
    }

    /// 调用之后还读 v1–v3：被调方以同构浮点聚合返回时只按 s0 收成一个 float 不收。
    fn reads_later_float_lanes(
        method: &SemanticMethod,
        block: &SemanticBlock,
        index: usize,
    ) -> bool {
        let blocks: IndexMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut statements: Vec<SemanticStatement> =
            block.statements.iter().skip(index + 1).cloned().collect();
        let mut current = block;
        for _hop in 0..4 {
            let Some(SemanticStatementKind::Branch { target_block: next }) =
                current.statements.last().map(|s| &s.kind)
            else {
                break;
            };
            let Some(successor) = blocks.get(next) else {
                break;
            };
            statements.extend(successor.statements.iter().cloned());
            current = successor;
        }
        statements
            .iter()
            .flat_map(SemanticExpressionWalk::roots)
            .flat_map(|root| SemanticExpressionWalk::all(Some(&root)))
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Unknown { reason, .. } if Self::is_later_float_lane(reason))
            })
    }

    fn is_later_float_lane(reason: &str) -> bool {
        const CLOBBERED: &str = "调用破坏了 caller-saved 寄存器 ";
        let register = if let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX) {
            Some(rest)
        } else if let Some(rest) = reason.strip_prefix(CLOBBERED) {
            Some(rest)
        } else {
            None
        };
        let Some(register) = register else {
            return false;
        };
        let register = match register.find('#') {
            Some(hash) => &register[..hash],
            None => register,
        };
        matches!(register, "v1" | "v2" | "v3")
    }

    /// 值落在哪类寄存器：true 是 SIMD / 浮点，false 是通用寄存器。
    fn register_class(value: &SemanticExpression) -> Option<bool> {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                return Self::register_class(&arguments[0]);
            }
            _ => {}
        }
        match &value.ty {
            TypeConstraint::Float { .. } => Some(true),
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::Integer { .. } => Some(false),
            _ => match &value.kind {
                SemanticExpressionKind::Local {
                    preferred_name: Some(name),
                    ..
                } if name.len() >= 2 && name.as_bytes()[1].is_ascii_digit() => {
                    match name.as_bytes()[0] {
                        b'v' | b's' | b'd' | b'q' => Some(true),
                        b'x' | b'w' => Some(false),
                        _ => None,
                    }
                }
                _ => None,
            },
        }
    }

    /// 降层按 il2cpp 约定把声明形参之后的那个寄存器记成隐藏的 MethodInfo*。
    fn method_info_register(body: &SemanticMethod) -> i32 {
        (if body.is_static { 0 } else { 1 })
            + body
                .parameters
                .iter()
                .filter(|p| matches!(&p.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0))
                .count() as i32
    }

    /// 形参所在的实参寄存器：实例方法的 this（下标 -1）在 x0，第 i 个形参在 x(i+1)。
    fn register(body: &SemanticMethod, parameter_index: i32) -> i32 {
        if body.is_static {
            parameter_index
        } else {
            parameter_index + 1
        }
    }

    /// `未绑定的 SSA live-in x3#0` → `"x3"`、`v0#0`/`s0#0`/`d0#0` → `"v0"`。
    fn live_in_argument_register(reason: &str) -> Option<String> {
        let name = reason.strip_prefix(LIVE_IN_PREFIX)?;
        let name = match name.find('#') {
            Some(hash) => &name[..hash],
            None => name,
        };
        let bytes = name.as_bytes();
        if name.len() != 2 || !(b'0'..=b'7').contains(&bytes[1]) {
            return None;
        }
        match bytes[0] {
            b'x' | b'w' => Some(format!("x{}", bytes[1] as char)),
            b'v' | b's' | b'd' | b'q' => Some(format!("v{}", bytes[1] as char)),
            _ => None,
        }
    }

    fn is_pure_multi_float_leaf(body: &SemanticMethod, lane_count: i32) -> bool {
        if !Self::is_pure_reader(body) {
            return false;
        }
        let mut has_return = false;
        for block in &body.blocks {
            let Some(SemanticStatementKind::Return { value }) =
                block.statements.last().map(|s| &s.kind)
            else {
                continue;
            };
            let Some(value) = value.as_ref() else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                return false;
            };
            if name.as_ref() != "abi.return_lanes" || arguments.len() as i32 != lane_count {
                return false;
            }
            if arguments
                .iter()
                .any(|lane| Self::register_class(lane) == Some(false))
            {
                return false;
            }
            has_return = true;
        }
        has_return
    }

    fn project_float_lane_zero(
        mapped: &ExprRef,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> ExprRef {
        if let Some(lookup) = lookup
            && let TypeConstraint::ManagedValue { ty: mv, .. } = &mapped.ty
            && let Some(first_float) = lookup
                .find_instance_field(mv, 0, Some(context))
                .filter(|binding| matches!(binding.ty, TypeConstraint::Float { .. }))
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: first_float.key,
                    receiver: Some(mapped.clone()),
                    is_static: false,
                },
                ty: first_float.ty,
                evidence: mapped.evidence.clone(),
            });
        }
        mapped.clone()
    }

    fn inline_single_float_register_read(
        method: &SemanticMethod,
        site: &SemanticBlock,
        index: usize,
        body: &SemanticMethod,
        register_map: &RegisterMap,
        lookup: Option<&dyn IInstanceFieldLookup>,
        site_operation: &SsaOperation,
        site_evidence: &EvidenceSet,
    ) -> (SemanticMethod, Vec<i32>, i32) {
        let local_base = Self::max_regular_local_id(method) + 1;
        let body_max_local = Self::body_max_local(body);
        let returned_type = body
            .blocks
            .iter()
            .filter_map(|b| b.statements.last())
            .filter_map(|statement| match &statement.kind {
                SemanticStatementKind::Return { value } => value
                    .as_ref()
                    .map(|v| Self::unwrap_return_cast(v).ty.clone()),
                _ => None,
            })
            .find(|ty| matches!(ty, TypeConstraint::Float { .. }))
            .unwrap_or(TypeConstraint::Float {
                width: 32,
                evidence: site_evidence.clone(),
            });
        let result_local = SemanticExpression::local(
            local_base + body_max_local + 1,
            None,
            returned_type,
            site_evidence.clone(),
        );
        let (inlined, body_blocks, continuation) = Self::inline_splice(
            method,
            site,
            index,
            body,
            register_map,
            lookup,
            Some(result_local.clone()),
            None,
        );
        let mut register_locals: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
        register_locals.insert("v0".to_string(), Arc::new(result_local));
        (
            CallResultRegisterBinding::bind_native_result_registers(
                inlined,
                site_operation,
                &register_locals,
            ),
            body_blocks,
            continuation,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn inline_multi_float(
        method: &SemanticMethod,
        site: &SemanticBlock,
        index: usize,
        body: &SemanticMethod,
        register_map: &RegisterMap,
        lookup: Option<&dyn IInstanceFieldLookup>,
        lane_count: i32,
        existing_lane0: Option<SemanticExpression>,
        site_operation: &SsaOperation,
        site_evidence: &EvidenceSet,
    ) -> (SemanticMethod, Vec<i32>, i32) {
        let mut next_block = method.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
        let continuation = next_block;
        next_block += 1;
        let tail = continuation;
        let block_map: IndexMap<i32, i32> = body
            .blocks
            .iter()
            .map(|block| {
                let mapped = next_block;
                next_block += 1;
                (block.id, mapped)
            })
            .collect();
        let body_blocks: Vec<i32> = block_map.values().copied().collect();
        let local_base = Self::max_regular_local_id(method) + 1;
        let body_max_local = Self::body_max_local(body);
        let mut next_fresh = local_base + body_max_local + 1;
        let lane_width = if body
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .filter_map(|statement| match &statement.kind {
                SemanticStatementKind::Return { value: Some(v) } => Some(v.clone()),
                _ => None,
            })
            .filter(|v| matches!(&v.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "abi.return_lanes"))
            .flat_map(|v| match &v.kind {
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                    arguments.iter().map(|a| Arc::new(a.clone())).collect::<Vec<_>>()
                }
                _ => Vec::new(),
            })
            .any(|a| matches!(a.ty, TypeConstraint::Float { width: 64, .. }))
        {
            64
        } else {
            32
        };
        let lane_float_type = TypeConstraint::Float {
            width: lane_width,
            evidence: site_evidence.clone(),
        };
        let mut lane_locals: Vec<SemanticExpression> = Vec::new();
        let mut reg_map: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
        for lane in 0..lane_count {
            let local = if lane == 0
                && let Some(existing) = &existing_lane0
            {
                let mut existing = existing.clone();
                if !matches!(existing.ty, TypeConstraint::Float { .. }) {
                    existing.ty = lane_float_type.clone();
                }
                existing
            } else {
                let fresh = SemanticExpression::local(
                    next_fresh,
                    None,
                    lane_float_type.clone(),
                    site_evidence.clone(),
                );
                next_fresh += 1;
                fresh
            };
            reg_map.insert(format!("v{}", lane), Arc::new(local.clone()));
            lane_locals.push(local);
        }
        let context = method.method.declaring_type.clone();
        let exceptions = site.exception_successors.clone();
        let mut inlined_blocks: Vec<SemanticBlock> = Vec::new();
        for block in &body.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Return { value: Some(value) } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "abi.return_lanes") =>
                    {
                        let SemanticExpressionKind::RuntimeIntrinsic {
                            arguments: lanes, ..
                        } = &value.kind
                        else {
                            unreachable!()
                        };
                        for (i, lane_expr) in lanes.iter().enumerate() {
                            let mapped = SemanticExpressionMap::map(
                                Arc::new(lane_expr.clone()),
                                &|expression: ExprRef| {
                                    Self::substitute(
                                        expression,
                                        body,
                                        register_map,
                                        lookup,
                                        &context,
                                        local_base,
                                    )
                                },
                            );
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(lane_locals[i].clone()),
                                    value: mapped,
                                },
                                evidence: statement.evidence.clone(),
                            });
                        }
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch { target_block: tail },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    SemanticStatementKind::Return { .. } => {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch { target_block: tail },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    SemanticStatementKind::Branch { target_block } => {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: block_map[target_block],
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } => {
                        let mapped_condition = SemanticExpressionMap::map(
                            condition.clone(),
                            &|expression: ExprRef| {
                                Self::substitute(
                                    expression,
                                    body,
                                    register_map,
                                    lookup,
                                    &context,
                                    local_base,
                                )
                            },
                        );
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::ConditionalBranch {
                                condition: mapped_condition,
                                true_block: block_map[true_block],
                                false_block: block_map[false_block],
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    _ => {
                        statements.push(SemanticExpressionMap::map_statement(
                            statement,
                            &|expression: ExprRef| {
                                Self::substitute(
                                    expression,
                                    body,
                                    register_map,
                                    lookup,
                                    &context,
                                    local_base,
                                )
                            },
                        ));
                    }
                }
            }
            inlined_blocks.push(SemanticBlock::with_exception_successors(
                block_map[&block.id],
                statements,
                exceptions.clone(),
            ));
        }
        let head = SemanticBlock::with_exception_successors(
            site.id,
            {
                let mut statements: Vec<SemanticStatement> = site.statements[..index].to_vec();
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: block_map[&body.entry_block_id],
                    },
                    evidence: site.statements[index].evidence.clone(),
                });
                statements
            },
            exceptions.clone(),
        );
        let rest = SemanticBlock::with_exception_successors(
            tail,
            site.statements[index + 1..].to_vec(),
            exceptions,
        );
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            result.add_block(if block.id == site.id {
                head.clone()
            } else {
                block.clone()
            });
        }
        result.add_block(rest);
        for block in inlined_blocks {
            result.add_block(block);
        }
        result.diagnostics.extend_from(&method.diagnostics);
        (
            CallResultRegisterBinding::bind_native_result_registers(
                result,
                site_operation,
                &reg_map,
            ),
            body_blocks,
            continuation,
        )
    }

    fn substitute(
        expression: ExprRef,
        body: &SemanticMethod,
        register_map: &RegisterMap,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        local_base: i32,
    ) -> ExprRef {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, .. } => {
                let reg = Self::register(body, *index);
                register_map
                    .get(&format!("x{}", reg))
                    .cloned()
                    .unwrap_or_else(|| expression.clone())
            }
            SemanticExpressionKind::Unknown { reason, .. }
                if reason.starts_with(LIVE_IN_PREFIX)
                    && Self::live_in_argument_register(reason)
                        .is_some_and(|live_reg| register_map.contains_key(&live_reg)) =>
            {
                let live_reg = Self::live_in_argument_register(reason).unwrap();
                let mapped = register_map[&live_reg].clone();
                if live_reg.starts_with('v') {
                    Self::project_float_lane_zero(&mapped, lookup, context)
                } else {
                    mapped
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "runtime.methodinfo" =>
            {
                let reg = Self::method_info_register(body);
                register_map
                    .get(&format!("x{}", reg))
                    .cloned()
                    .unwrap_or_else(|| expression.clone())
            }
            SemanticExpressionKind::Local {
                id,
                preferred_name,
                ssa_identity,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: id + local_base,
                    preferred_name: preferred_name.clone(),
                    ssa_identity: *ssa_identity,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression,
        }
    }

    fn substitute_with_map(
        expression: ExprRef,
        body: &SemanticMethod,
        effective_map: &RegisterMap,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        local_base: i32,
    ) -> ExprRef {
        Self::substitute(expression, body, effective_map, lookup, context, local_base)
    }

    fn max_regular_local_id(method: &SemanticMethod) -> i32 {
        method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. }
                    if *id < SemanticLocalRenumbering::NESTED_BASE =>
                {
                    Some(*id)
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    fn body_max_local(body: &SemanticMethod) -> i32 {
        body.blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    #[allow(clippy::too_many_arguments)]
    fn inline_splice(
        method: &SemanticMethod,
        site: &SemanticBlock,
        index: usize,
        body: &SemanticMethod,
        register_map: &RegisterMap,
        lookup: Option<&dyn IInstanceFieldLookup>,
        mut result_local: Option<SemanticExpression>,
        carried: Option<(TypeConstraint, EvidenceSet)>,
    ) -> (SemanticMethod, Vec<i32>, i32) {
        let mut next_block = method.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
        let continuation = next_block;
        next_block += 1;
        let tail = continuation;
        let block_map: IndexMap<i32, i32> = body
            .blocks
            .iter()
            .map(|block| {
                let mapped = next_block;
                next_block += 1;
                (block.id, mapped)
            })
            .collect();
        let body_blocks: Vec<i32> = block_map.values().copied().collect();
        let local_base = Self::max_regular_local_id(method) + 1;
        let body_locals = Self::body_max_local(body);
        let mut next_fresh = local_base + body_locals + 1;
        let context = method.method.declaring_type.clone();

        // 若被调体会写内存或实参是非平凡表达式，先落临时局部拍快照。
        let body_has_writes = body.blocks.iter().flat_map(|b| b.statements.iter()).any(|s| {
            matches!(s.kind, SemanticStatementKind::StoreIntrinsic { .. })
                || matches!(&s.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. } | SemanticExpressionKind::Dereference { .. }))
                || Self::has_effects_statement(s)
        });
        let mut arg_snapshots: Vec<SemanticStatement> = Vec::new();
        let mut effective_map: RegisterMap = register_map.clone();
        if body_has_writes {
            let site_ev = site.statements[index].evidence.clone();
            for (reg_key, arg_expr) in register_map.iter() {
                if !Self::is_snapshot_safe_arg(arg_expr) {
                    let snapshot = SemanticExpression::local(
                        next_fresh,
                        None,
                        arg_expr.ty.clone(),
                        site_ev.clone(),
                    );
                    next_fresh += 1;
                    arg_snapshots.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(snapshot.clone()),
                            value: arg_expr.clone(),
                        },
                        evidence: site_ev.clone(),
                    });
                    effective_map.insert(reg_key.clone(), Arc::new(snapshot));
                }
            }
        }

        if let Some((carried_type, carried_site)) = &carried {
            result_local = Some(SemanticExpression::local(
                next_fresh,
                None,
                carried_type.clone(),
                carried_site.clone(),
            ));
        }

        let exceptions = site.exception_successors.clone();
        let mut inlined_blocks: Vec<SemanticBlock> = Vec::new();
        for block in &body.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Return {
                        value: Some(unread),
                    } if result_local.is_none() && Self::has_effects(unread.as_ref()) => {
                        let returned = Self::returned_value(
                            unread,
                            body,
                            &effective_map,
                            lookup,
                            &context,
                            local_base,
                            carried.as_ref(),
                        );
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Expression { value: returned },
                            evidence: statement.evidence.clone(),
                        });
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch { target_block: tail },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    SemanticStatementKind::Return { .. }
                        if result_local.is_none()
                            || matches!(
                                &statement.kind,
                                SemanticStatementKind::Return { value: None, .. }
                            ) =>
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch { target_block: tail },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    SemanticStatementKind::Return {
                        value: Some(returned_value),
                    } => {
                        let target = result_local.as_ref().expect("result local present");
                        let mapped = Self::returned_value(
                            returned_value,
                            body,
                            &effective_map,
                            lookup,
                            &context,
                            local_base,
                            carried.as_ref(),
                        );
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(target.clone()),
                                value: mapped,
                            },
                            evidence: statement.evidence.clone(),
                        });
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch { target_block: tail },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    SemanticStatementKind::Branch { target_block } => {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: block_map[target_block],
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } => {
                        let mapped_condition = SemanticExpressionMap::map(
                            condition.clone(),
                            &|expression: ExprRef| {
                                Self::substitute_with_map(
                                    expression,
                                    body,
                                    &effective_map,
                                    lookup,
                                    &context,
                                    local_base,
                                )
                            },
                        );
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::ConditionalBranch {
                                condition: mapped_condition,
                                true_block: block_map[true_block],
                                false_block: block_map[false_block],
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    _ => {
                        statements.push(SemanticExpressionMap::map_statement(
                            statement,
                            &|expression: ExprRef| {
                                Self::substitute_with_map(
                                    expression,
                                    body,
                                    &effective_map,
                                    lookup,
                                    &context,
                                    local_base,
                                )
                            },
                        ));
                    }
                }
            }
            inlined_blocks.push(SemanticBlock::with_exception_successors(
                block_map[&block.id],
                statements,
                exceptions.clone(),
            ));
        }

        let head = SemanticBlock::with_exception_successors(
            site.id,
            {
                let mut statements: Vec<SemanticStatement> = site.statements[..index].to_vec();
                statements.extend(arg_snapshots);
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: block_map[&body.entry_block_id],
                    },
                    evidence: site.statements[index].evidence.clone(),
                });
                statements
            },
            exceptions.clone(),
        );
        let rest = SemanticBlock::with_exception_successors(
            tail,
            site.statements[index + 1..].to_vec(),
            exceptions,
        );
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(method, false);
        for block in &method.blocks {
            result.add_block(if block.id == site.id {
                head.clone()
            } else {
                block.clone()
            });
        }
        result.add_block(rest);
        for block in inlined_blocks {
            result.add_block(block);
        }
        result.diagnostics.extend_from(&method.diagnostics);
        (result, body_blocks, continuation)
    }

    fn returned_value(
        value: &ExprRef,
        body: &SemanticMethod,
        effective_map: &RegisterMap,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        local_base: i32,
        carried: Option<&(TypeConstraint, EvidenceSet)>,
    ) -> ExprRef {
        // 原生函数没有 metadata 签名，返回值外面那层 abi.return_cast 只是转成它的「未知」返回类型。
        let inner = Self::unwrap_return_cast(value);
        let mapped = SemanticExpressionMap::map(inner.clone(), &|expression: ExprRef| {
            Self::substitute_with_map(expression, body, effective_map, lookup, context, local_base)
        });
        if let Some((_, identity)) = carried
            && matches!(mapped.kind, SemanticExpressionKind::Call { .. })
        {
            let SemanticExpressionKind::Call {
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
            } = &mapped.kind
            else {
                unreachable!()
            };
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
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
                ty: mapped.ty.clone(),
                evidence: mapped.evidence.union(identity),
            });
        }
        mapped
    }

    fn is_snapshot_safe_arg(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::AddressOf { target } => matches!(
                target.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("metadata."),
            _ => false,
        }
    }

    fn has_effects_statement(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::roots(statement)
            .iter()
            .any(|root| Self::has_effects(root))
    }

    fn read_locals(method: &SemanticMethod) -> IndexSet<i32> {
        let mut reads: IndexSet<i32> = IndexSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let roots: Vec<ExprRef> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    vec![value.clone()]
                }
                _ => SemanticExpressionWalk::roots(statement),
            };
            for node in roots
                .iter()
                .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
            {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    reads.insert(*id);
                }
            }
        }
        reads
    }

    fn is_acyclic(body: &SemanticMethod) -> bool {
        fn visit(
            id: i32,
            blocks: &IndexMap<i32, &SemanticBlock>,
            state: &mut IndexMap<i32, i32>,
        ) -> bool {
            match state.get(&id).copied().unwrap_or(0) {
                1 => return false,
                2 => return true,
                _ => {}
            }
            let Some(block) = blocks.get(&id) else {
                return false;
            };
            state.insert(id, 1);
            for successor in SemanticReachability::statement_successors(block) {
                if !visit(successor, blocks, state) {
                    return false;
                }
            }
            state.insert(id, 2);
            true
        }
        let blocks: IndexMap<i32, &SemanticBlock> = body.blocks.iter().map(|b| (b.id, b)).collect();
        let mut state: IndexMap<i32, i32> = IndexMap::new();
        visit(body.entry_block_id, &blocks, &mut state)
    }
}
