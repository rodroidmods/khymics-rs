//! Port of `Khymics.Decompiler/Semantics/CalleeOutlining.cs` (central file;
//! class name in C# is `CalleeOutliningFolding`).
//!
//! NOTE(port): `CtorlessAllocations` / `ConstructionTriggers` /
//! `ArgumentlessNewObjects` / `InaccessibleWritesToNewObject` /
//! `BaseConstructorTriggers` live in the C# Constructors partial
//! (`CalleeOutlining.Constructors.cs`); the Rust partial
//! (`callee_outlining_constructors.rs`) lands them as inherent methods
//! on `CalleeOutliningFolding`.
//! NOTE(port): `OutlineIdentities::new` takes `Option<Arc<dyn
//! ICalleeOutliningFacts>>` (symbols file); `apply` receives the same
//! `Arc` so identities resolve to metadata member identities (`f:<index>` /
//! `m:<index>` / `v:<slot>:<name>`) exactly like the C# side.
//! NOTE(port): the C# `ConditionalWeakTable` template cache and the
//! `out folded` count of `DropInlinedParameterlessConstructors` are not
//! mirrored: `TemplateInfo` is rebuilt per candidate, and
//! `drop_inlined_constructors` (inlined constructors partial) returns only
//! the method, so drops do not seed `folded` / the final dead-local pass.
//! NOTE(port): C#'s `AsyncLocal<int> _depth` is a thread-local cell;
//! `failed` (reference-equality set in C#) is a structural-equality
//! `HashSet<SemanticStatement>`; `RuntimeIntrinsic.Operation == Box` has no
//! Rust field and is recognised by name/evidence only (see IsBoxingOperation).

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, SyntheticNoreturn, TypeConstraint,
    TypeConstraintShape,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::callee_outlining_facts::{ICalleeOutliningFacts, OutliningCandidate, OutliningMember};
use super::callee_outlining_matcher::{OutlineMatch, OutlineMatcher};
use super::callee_outlining_symbols::{OutlineEvaluator, OutlineIdentities};
use super::dead_local_elimination::DeadLocalElimination;
use super::inlined_accessors::InlinedAccessorBodies;
use super::method_summary_builder::MethodSummaryBuilder;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_flow::NonNullFlow;
use super::semantic_reachability::SemanticReachability;
use super::semantic_substitution::SemanticSubstitution;
use super::shared_generic_placeholders;

#[derive(Clone, Debug)]
pub struct CalleeOutliningResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 反内联（callee outlining）central partial。
pub struct CalleeOutliningFolding;

const MAX_TEMPLATE_STATEMENTS: i32 = 128;
const MAX_TEMPLATE_BLOCKS: i32 = 32;
const MAX_BACKTRACK: i32 = 16;
const MAX_REWRITES: i32 = 512;
const MAX_ARGUMENT_EFFECTS: i32 = 4;

thread_local! {
    static OUTLINE_DEPTH: Cell<i32> = Cell::new(0);
}

fn outline_depth() -> i32 {
    OUTLINE_DEPTH.with(|depth| depth.get())
}

fn set_outline_depth(value: i32) {
    OUTLINE_DEPTH.with(|depth| depth.set(value));
}

fn trace_level() -> i32 {
    static LEVEL: OnceLock<i32> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        crate::cached_env!("IL2CPP_TRACE_OUTLINE")
            .and_then(|value| value.parse::<i32>().ok())
            .unwrap_or(0)
    })
}

fn trace(level: i32, method: &SemanticMethod, message: &str) {
    if trace_level() >= level {
        eprintln!("[outline] {}: {}", method.method, message);
    }
}

/// 分配之后的写触发的内联构造：候选取这个类型的实例构造函数。
/// 派生类构造里被内联的直接基类构造：候选取直接基类的实例构造函数，写回 `: base(args)`。
pub(crate) struct Trigger {
    pub(crate) member: OutliningMember,
    pub(crate) receiver: Option<Arc<SemanticExpression>>,
    pub(crate) constructing: Option<TypeKey>,
    pub(crate) base_constructor: Option<TypeKey>,
}

/// C# `failed` is a reference-equality set of statements. Rust statements are
/// values inside `Arc<[SemanticStatement]>` slices, so identity is the address
/// of the statement in its block slice; unchanged blocks keep the same slice
/// across rewrite rounds (the rewrite only rebuilds the entry block), and the
/// slices are pinned here so a freed slice's address is never reused while the
/// set is live.
struct FailedStatements {
    addresses: HashSet<usize>,
    pinned: Vec<Arc<[SemanticStatement]>>,
}

impl FailedStatements {
    fn new() -> Self {
        Self {
            addresses: HashSet::new(),
            pinned: Vec::new(),
        }
    }

    fn pin(&mut self, method: &SemanticMethod) {
        for block in &method.blocks {
            self.pinned.push(block.statements.clone());
        }
    }

    fn contains(&self, statement: &SemanticStatement) -> bool {
        self.addresses
            .contains(&(statement as *const SemanticStatement as usize))
    }

    fn insert(&mut self, statement: &SemanticStatement) {
        self.addresses
            .insert(statement as *const SemanticStatement as usize);
    }
}

impl CalleeOutliningFolding {
    pub fn apply(
        method: SemanticMethod,
        facts: Option<Arc<dyn ICalleeOutliningFacts>>,
    ) -> CalleeOutliningResult {
        let Some(facts) = facts else {
            return CalleeOutliningResult { method, folded: 0 };
        };
        if method.blocks.is_empty() {
            return CalleeOutliningResult { method, folded: 0 };
        }

        // IL2CPP_TRACE_OUTLINE=1 时报告本趟（含惰性提升模板）的耗时；嵌套提升里的那次不重复计。
        let depth = outline_depth();
        let clock = if trace_level() >= 1 && depth == 0 {
            Some(Instant::now())
        } else {
            None
        };
        set_outline_depth(depth + 1);
        let result = Self::apply_inner(method, &facts);
        set_outline_depth(depth);
        if let Some(clock) = clock {
            eprintln!(
                "[outline-time] {:.1} {}",
                clock.elapsed().as_secs_f64() * 1000.0,
                result.method.method
            );
        }
        result
    }

    fn apply_inner(
        mut method: SemanticMethod,
        facts: &Arc<dyn ICalleeOutliningFacts>,
    ) -> CalleeOutliningResult {
        let identities = OutlineIdentities::new(Some(facts.clone()));
        let mut failed = FailedStatements::new();
        let mut template_infos: HashMap<(u64, Arc<str>, Arc<str>), Arc<TemplateInfo>> =
            HashMap::new();
        // 内联的无参构造体先按模板删：它们是对 this 的原始字段写，下面的写回会先把它们改成 setter 调用，就对不上模板了。
        // NOTE(port): C# 的 `out folded` 计数在 Rust partial 里被丢弃（见文件头）。
        method = Self::drop_inlined_constructors(method, Some(facts.as_ref()));
        let trace = crate::cached_env!("IL2CPP_TRACE_PASSES") == Some("1");
        let mut folded = 0;
        let mut timers: [u128; 4] = [0; 4];
        let mut resume: Option<(i32, usize)> = None;
        for _round in 0..MAX_REWRITES {
            let started = std::time::Instant::now();
            let Some((next, next_resume)) = Self::rewrite_once(
                &method,
                facts.as_ref(),
                &identities,
                &mut failed,
                &mut template_infos,
                &mut timers,
                resume,
            ) else {
                break;
            };
            if trace {
                eprintln!(
                    "[outline round {}] {}ms",
                    folded,
                    started.elapsed().as_millis()
                );
            }
            method = next;
            resume = Some(next_resume);
            folded += 1;
        }
        if crate::cached_env!("IL2CPP_TRACE_PASSES") == Some("1") {
            let total = timers[0] + timers[1] + timers[2] + timers[3];
            if total > 20_000 {
                eprintln!(
                    "[outline-detail] {} triggers={:.1}ms try_trigger={:.1}ms forwarder={:.1}ms body={:.1}ms",
                    method.method,
                    timers[0] as f64 / 1000.0,
                    timers[1] as f64 / 1000.0,
                    timers[2] as f64 / 1000.0,
                    timers[3] as f64 / 1000.0,
                );
            }
        }
        if folded == 0 {
            CalleeOutliningResult { method, folded: 0 }
        } else {
            CalleeOutliningResult {
                method: DeadLocalElimination::apply(method),
                folded,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite_once(
        method: &SemanticMethod,
        facts: &dyn ICalleeOutliningFacts,
        identities: &OutlineIdentities,
        failed: &mut FailedStatements,
        template_infos: &mut HashMap<(u64, Arc<str>, Arc<str>), Arc<TemplateInfo>>,
        timers: &mut [u128; 4],
        resume: Option<(i32, usize)>,
    ) -> Option<(SemanticMethod, (i32, usize))> {
        failed.pin(method);
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut predecessors: Option<IndexMap<i32, IndexSet<i32>>> = None;
        // 区域入口处必非空的局部（区域前已解引用过的对象）：空引用的位置对不对，对它们无从谈起。
        let mut non_null: Option<NonNullFlow> = None;
        let constructions = Self::ctorless_allocations(method);
        let definitions = SemanticDefinitions::collect(method);
        let allocated = Self::argumentless_new_objects(method);
        let start_block = resume.and_then(|(id, _)| {
            method
                .blocks
                .iter()
                .position(|block| block.id == id)
        });
        let (start_block, start_index) = match (start_block, resume) {
            (Some(position), Some((_, index))) => (position, index),
            _ => (0, 0),
        };
        for (block_position, block) in method.blocks.iter().enumerate() {
            if block_position < start_block {
                continue;
            }
            let first = if block_position == start_block {
                start_index
            } else {
                0
            };
            for index in first..block.statements.len() {
                let statement = &block.statements[index];
                if failed.contains(statement) {
                    continue;
                }

                let t_trig = std::time::Instant::now();
                let mut triggers = Self::triggers(statement, &method.method, facts);
                triggers.extend(Self::construction_triggers(
                    block,
                    index,
                    &constructions,
                    &definitions,
                    facts,
                ));
                triggers.extend(Self::inaccessible_writes_to_new_object(
                    statement,
                    &allocated,
                    &method.method,
                    facts,
                ));
                // 只在写这个构造本身时收 `: base(args)`。提升模板时不收：调用方里内联进来的构造体是基类构造的原样调用（`x..ctor[最上层的基类](name, null)`），
                // 模板写回成中间那层就对不上了（g3 `new DesignEvent(eventName, customFields)` 曾留成 CallUnknown(".ctor", …)）。
                if outline_depth() <= 1 {
                    triggers.extend(Self::base_constructor_triggers(statement, method, facts));
                }
                timers[0] += t_trig.elapsed().as_micros();

                if triggers.is_empty() {
                    continue;
                }

                let predecessors = predecessors.get_or_insert_with(|| Self::predecessors(method));
                let t_try = std::time::Instant::now();
                for trigger in &triggers {
                    if let Some((rewritten, trigger_pos, entry_pos)) = Self::try_trigger(
                        method,
                        &blocks,
                        predecessors,
                        block,
                        index,
                        trigger,
                        facts,
                        identities,
                        &mut non_null,
                        template_infos,
                        timers,
                    ) {
                        timers[1] += t_try.elapsed().as_micros();
                        let resume = Self::resume_point(&rewritten, trigger_pos, entry_pos);
                        return Some((rewritten, resume));
                    }
                }
                timers[1] += t_try.elapsed().as_micros();

                let t_fwd = std::time::Instant::now();
                for trigger in &triggers {
                    if let Some(forwarded) =
                        Self::try_forwarder(method, block, index, trigger, facts)
                    {
                        timers[2] += t_fwd.elapsed().as_micros();
                        return Some((forwarded, (block.id, index)));
                    }
                }
                timers[2] += t_fwd.elapsed().as_micros();

                failed.insert(statement);
            }
        }

        Self::try_empty_constructors(method, &constructions, facts)
            .map(|method| (method, (0, 0)))
    }

    /// Where the next rewrite round can resume: the earliest of the trigger and
    /// the matched region entry in the rewritten method's block order. Blocks and
    /// statements before it were already tried (and recorded in `failed`) or were
    /// replaced by the rewrite.
    fn resume_point(
        method: &SemanticMethod,
        trigger: (i32, usize),
        entry: (i32, usize),
    ) -> (i32, usize) {
        let position = |id: i32| method.blocks.iter().position(|block| block.id == id);
        match (position(trigger.0), position(entry.0)) {
            (Some(trigger_block), Some(entry_block)) => {
                if entry_block < trigger_block
                    || (entry_block == trigger_block && entry.1 <= trigger.1)
                {
                    entry
                } else {
                    trigger
                }
            }
            (Some(_), None) => trigger,
            (None, Some(_)) => entry,
            (None, None) => (0, 0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_trigger(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, IndexSet<i32>>,
        block: &SemanticBlock,
        index: usize,
        trigger: &Trigger,
        facts: &dyn ICalleeOutliningFacts,
        identities: &OutlineIdentities,
        non_null: &mut Option<NonNullFlow>,
        template_infos: &mut HashMap<(u64, Arc<str>, Arc<str>), Arc<TemplateInfo>>,
        timers: &mut [u128; 4],
    ) -> Option<(SemanticMethod, (i32, usize), (i32, usize))> {
        let mut candidates = match (&trigger.constructing, &trigger.base_constructor) {
            (Some(constructed), _) | (_, Some(constructed)) => {
                facts.constructors(&method.method, constructed)
            }
            (None, None) => {
                facts.candidates(&method.method, &trigger.member, trigger.receiver.as_deref())
            }
        };
        // 最大吞咽优先：在覆写方法体内联了 `base.M()` 时（如 `AbstractCompositeCollectible.Dispose` 内联 `base.Dispose()`），
        // 必须先尝试同名基类方法和非属性访问器的多语句方法，再尝试单字段 `set_*`/`get_*` 访问器；
        // 否则 `set_Prefab(null)` 会先啃掉 `base.Dispose()` 里的 `<Prefab>k__BackingField = null`，导致 `base.Dispose()` 匹配失败并留下不可访问的事件字段写（CS0070）。
        if trigger.constructing.is_none()
            && trigger.base_constructor.is_none()
            && candidates.len() > 1
        {
            let is_this_trigger = matches!(
                trigger.receiver.as_deref().map(|expr| &expr.kind),
                Some(SemanticExpressionKind::Parameter { index, .. }) if *index < 0
            );
            let current_name = method.method.name.clone();
            candidates.sort_by_key(|candidate| {
                if is_this_trigger && !candidate.is_static && candidate.method.name == current_name
                {
                    0
                } else if !candidate.method.name.starts_with("set_")
                    && !candidate.method.name.starts_with("get_")
                {
                    1
                } else {
                    2
                }
            });
        }
        for candidate in &candidates {
            let t_body = std::time::Instant::now();
            let body = facts.body(candidate);
            timers[3] += t_body.elapsed().as_micros();
            let Some(template) = body else {
                continue;
            };

            // C# 按函数体实例缓存在 ConditionalWeakTable 里；这里按候选方法键缓存（同一趟 apply 内有效）。
            let info = template_infos
                .entry((
                    candidate.address,
                    candidate.method.declaring_type.name.clone(),
                    candidate.method.name.clone(),
                ))
                .or_insert_with(|| Arc::new(TemplateInfo::build(&template, identities)))
                .clone();
            // 虚调用按槽比：模板里叫基类的方法，触发点按接收者定成了覆写。
            let slot_touched = trigger
                .member
                .virtual_identity()
                .map(|slot| info.touched.contains(&slot))
                .unwrap_or(false);
            if !info.valid || !(info.touched.contains(&trigger.member.identity()) || slot_touched) {
                trace(
                    2,
                    method,
                    &format!(
                        "候选 {} 不可用：{}",
                        candidate.method,
                        if info.valid {
                            "不触及触发成员"
                        } else {
                            &info.reason
                        }
                    ),
                );
                continue;
            }

            let mut last: Option<String> = None;
            let mut best = -1;
            // 先试没有前导实参求值的切法，再允许接收者 / 实参里带调用（最早的入口先试）。
            let entries = Self::entries(blocks, predecessors, block, index);
            for argument_effects in 0..=MAX_ARGUMENT_EFFECTS {
                for &(entry, start) in &entries {
                    let flow = non_null.get_or_insert_with(|| {
                        NonNullFlow::compute(method, &IndexSet::new(), true)
                    });
                    let non_null_set = flow.non_null_before(&blocks[&entry], start);
                    let mut matcher = OutlineMatcher::new(
                        blocks,
                        &template,
                        &info.blocks,
                        identities,
                        entry,
                        start as i32,
                        argument_effects,
                        Some(&non_null_set),
                    );
                    let Some(matched) = matcher.run() else {
                        let attempt = format!(
                            "B{}[{}] A={}: {}",
                            entry, start, argument_effects, matcher.reason
                        );
                        if matcher.progress > best {
                            best = matcher.progress;
                            last = Some(attempt.clone());
                        }
                        trace(
                            3,
                            method,
                            &format!("  {} {}", candidate.method.name, attempt),
                        );
                        continue;
                    };

                    match Self::rewrite(
                        method,
                        blocks,
                        predecessors,
                        &matched,
                        &matcher,
                        candidate,
                        &template,
                        facts,
                        trigger.constructing.as_ref(),
                    ) {
                        Ok(rewritten) => {
                            trace(
                                1,
                                method,
                                &format!(
                                    "写回 {} @B{}[{}]（触发 {}）",
                                    candidate.method, entry, start, trigger.member.name
                                ),
                            );
                            return Some((rewritten, (block.id, index), (entry, start)));
                        }
                        Err(reason) => {
                            last = Some(format!(
                                "B{}[{}] A={}: {}",
                                entry, start, argument_effects, reason
                            ));
                            best = i32::MAX;
                        }
                    }
                }
            }

            trace(
                2,
                method,
                &format!(
                    "候选 {} 未匹配（触发 {}）：{}",
                    candidate.method,
                    trigger.member.name,
                    last.as_deref().unwrap_or("")
                ),
            );
        }

        None
    }

    /// 只转发一次的包装（`static A GetAwaiter(this W w) => Impl(w);`）内联之后，调用方里只剩对不可访问的 `Impl` 的调用，
    /// 有返回值，按区域比对的 void 写回认不了。包装的体恰是一句 `return Impl(p0, …, pn-1)`（形参按位原样传）时，
    /// `Impl(a0, …)` 与 `Wrapper(a0, …)` 的实参求值、副作用与返回值完全一样，调用原地换成包装。
    /// 包装常有重载（每种 awaitable 一个 GetAwaiter）：实参静态类型要逐个等于包装的形参类型，C# 才绑得到它；
    /// 两个包装都对得上就不猜。
    fn try_forwarder(
        method: &SemanticMethod,
        block: &SemanticBlock,
        index: usize,
        trigger: &Trigger,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<SemanticMethod> {
        if !trigger.member.is_method || trigger.receiver.is_some() {
            return None;
        }

        let statement = &block.statements[index];
        let sites: Vec<Arc<SemanticExpression>> = Self::without_lambda_bodies(statement)
            .into_iter()
            .filter(|expression| {
                matches!(
                    &expression.kind,
                    SemanticExpressionKind::Call {
                        receiver: None,
                        dispatch: CallDispatch::Direct,
                        method: Some(target),
                        ..
                    } if facts.resolve_method(target).map(|member| member.identity())
                        == Some(trigger.member.identity())
                )
            })
            .collect();
        let [site] = sites.as_slice() else {
            return None;
        };
        let site = site.clone();
        let SemanticExpressionKind::Call {
            arguments: site_arguments,
            ..
        } = &site.kind
        else {
            return None;
        };
        let site_arguments = site_arguments.clone();

        let definitions = SemanticDefinitions::collect(method);
        let mut replacement: Option<Arc<SemanticExpression>> = None;
        for candidate in facts.forwarders(&method.method, &trigger.member) {
            // C# `ParameterTypes.IsDefault`（未恢复签名）在 Rust 里落成空表。
            let Some(template) = facts.body(&candidate) else {
                continue;
            };
            if (!candidate.parameter_types.is_empty()
                && candidate.parameter_types.len() != site_arguments.len())
                || !facts.is_metadata_return_compatible(&candidate, &site.ty)
                || !Self::forwards_to(&template, &trigger.member, facts)
                || !Self::binds_by_exact_types(&site_arguments, &template)
            {
                continue;
            }
            let ordered_parameters = Self::ordered_parameters(&template);
            if !site_arguments
                .iter()
                .zip(&ordered_parameters)
                .all(|(argument, parameter)| {
                    Self::is_outline_argument_compatible(argument, &parameter.ty, &definitions)
                })
            {
                continue;
            }

            if replacement.is_some() {
                trace(
                    2,
                    method,
                    &format!("转发包装不唯一（触发 {}）", trigger.member.name),
                );
                return None;
            }

            let parameter_types = Self::parameter_types(&template, &site_arguments);
            replacement = Some(Arc::new(Self::make_call(
                &candidate.method,
                None,
                site_arguments.to_vec(),
                CallDispatch::Direct,
                Self::call_type(&site.ty, &candidate, &template),
                site.evidence.clone(),
                parameter_types,
            )));
        }

        let replacement = replacement?;

        if let SemanticExpressionKind::Call {
            method: Some(replaced_method),
            ..
        } = &replacement.kind
        {
            trace(
                1,
                method,
                &format!(
                    "转发写回 {}（触发 {}）",
                    replaced_method, trigger.member.name
                ),
            );
        }
        let rewritten = SemanticExpressionRewrite::statement(
            statement,
            &|node: Arc<SemanticExpression>| {
                if Arc::ptr_eq(&node, &site) {
                    replacement.clone()
                } else {
                    node
                }
            },
            false,
        );
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for existing in &method.blocks {
            result.add_block(if existing.id == block.id {
                let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
                statements[index] = rewritten.clone();
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                )
            } else {
                existing.clone()
            });
        }
        result.copy_metadata_from(method, true);

        Some(result)
    }

    /// 包装的体只有一句 `return target(p0, …, pn-1)`：静态、直接调用、形参按位原样传。
    fn forwards_to(
        template: &SemanticMethod,
        target: &OutliningMember,
        facts: &dyn ICalleeOutliningFacts,
    ) -> bool {
        let parameters = template
            .parameters
            .iter()
            .filter(|parameter| parameter_index(parameter) >= 0)
            .count();
        if !template.is_static || template.blocks.len() != 1 {
            return false;
        }
        let entry = &template.blocks[0];
        if !entry.exception_successors.is_empty() || entry.statements.len() != 1 {
            return false;
        }
        let SemanticStatementKind::Return { value: Some(value) } = &entry.statements[0].kind else {
            return false;
        };
        let SemanticExpressionKind::Call {
            method: Some(called),
            receiver: None,
            dispatch: CallDispatch::Direct,
            arguments,
            ..
        } = &value.kind
        else {
            return false;
        };
        facts.resolve_method(called).map(|member| member.identity()) == Some(target.identity())
            && arguments.len() == parameters
            && arguments.iter().enumerate().all(|(position, argument)| {
                matches!(&argument.kind, SemanticExpressionKind::Parameter { index, .. }
                    if *index == position as i32)
            })
    }

    /// 每个实参的静态类型都与包装对应形参的类型相同（同一个类型键，含泛型实参）。
    pub(crate) fn binds_by_exact_types(
        arguments: &[SemanticExpression],
        template: &SemanticMethod,
    ) -> bool {
        let parameters = Self::ordered_parameters(template);
        arguments.len() == parameters.len()
            && arguments
                .iter()
                .zip(&parameters)
                .all(|(argument, parameter)| {
                    match (
                        Self::static_type(&argument.ty),
                        Self::static_type(&parameter.ty),
                    ) {
                        (Some(actual), Some(declared)) => actual == declared,
                        _ => false,
                    }
                })
    }

    fn static_type(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    /// 换成候选的调用之后这颗值的类型：调用的结果是签名上声明的返回类型（ECMA-335），不是被换掉的那一处的。
    /// 两者可以不同而机器码一样：同宽枚举 / 整数之间的转换、引用的向上转换在 IL 里都不产生指令（`unit => (LengthUnit)m_Unit` 读的是私有嵌套枚举
    /// Length.Unit，按字段定型判等的另一边就写成 `Length.Unit.Pixel`，CS0019）；接收这颗值的那一处要什么类型由它自己补转换。
    /// 声明说不清（见 `declared_return`）、或一边是引用一边不是（那就不是这样的转换）时留原来的。
    pub(crate) fn call_type(
        replaced: &TypeConstraint,
        candidate: &OutliningCandidate,
        body: &SemanticMethod,
    ) -> TypeConstraint {
        match Self::declared_return(candidate, body) {
            Some(declared)
                if (matches!(replaced, TypeConstraint::ManagedReference { .. })
                    == matches!(declared, TypeConstraint::ManagedReference { .. })
                    // 被替掉的式子若是未定型的 64 位寄存器汇合（如 `ssa.select(_token == 0, _value:JValue, _token:JContainer)` 的 `i64:Unknown`），
                    // 已经与候选方法体统一成功，结果类型就是候选方法在 ECMA-335 元数据里声明的引用返回类型（如 `JToken`），不能退回 `i64:Unknown` 迫使发射 `FromPointer`。
                    || matches!(declared, TypeConstraint::ManagedReference { .. })
                        && matches!(
                            replaced,
                            TypeConstraint::Unknown { .. }
                                | TypeConstraint::Integer {
                                    width: 64,
                                    signedness: Signedness::Unknown,
                                    ..
                                }
                        )) =>
            {
                declared
            }
            _ => replaced.clone(),
        }
    }

    /// 候选体上签名声明的返回类型。泛型的返回类型在这份共享体里写的是 object（或共享形），那时说不清，交 null。
    pub(crate) fn declared_return(
        candidate: &OutliningCandidate,
        body: &SemanticMethod,
    ) -> Option<TypeConstraint> {
        if candidate.method.generic_arity == 0
            && !candidate.method.declaring_type.name.contains('`')
            && !candidate.method.declaring_type.namespace.contains('`')
            && matches!(
                body.return_type,
                TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
            )
        {
            Some(body.return_type.clone())
        } else {
            None
        }
    }

    /// 语句里所有从当前方法不可访问的字段 / 方法引用（含赋值目标）。
    fn triggers(
        statement: &SemanticStatement,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Vec<Trigger> {
        let mut result = Vec::new();
        let mut seen: HashSet<(bool, i32)> = HashSet::new();
        SemanticExpressionWalk::for_each_evaluated_statement(statement, &mut |expression| {
            let (member, receiver) = match &expression.kind {
                SemanticExpressionKind::Field { key, receiver, .. }
                    if !OutlineEvaluator::is_array_length(expression) =>
                {
                    (facts.resolve_field(key), receiver.clone())
                }
                // 虚调用也算：从外面调不到的 protected 虚方法（`effect.OnDispose()`）一样只能来自内联进来的方法体。
                SemanticExpressionKind::Call {
                    method: Some(target),
                    dispatch,
                    receiver,
                    ..
                } if matches!(
                    dispatch,
                    CallDispatch::Direct | CallDispatch::Base | CallDispatch::Virtual
                ) =>
                {
                    (facts.resolve_method(target), receiver.clone())
                }
                _ => return,
            };

            let Some(member) = member else {
                return;
            };
            if !seen.insert((member.is_method, member.index)) {
                return;
            }

            if facts.is_accessible(caller, &member) == Some(false) {
                result.push(Trigger {
                    member,
                    receiver,
                    constructing: None,
                    base_constructor: None,
                });
            }
        });

        result
    }

    /// 语句里的表达式，不进 lambda 体（那是另一个方法的代码）。
    fn without_lambda_bodies(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        let mut result = Vec::new();
        let mut pending: Vec<Arc<SemanticExpression>> = SemanticExpressionWalk::roots(statement);
        while let Some(expression) = pending.pop() {
            let is_lambda = matches!(expression.kind, SemanticExpressionKind::Lambda { .. });
            result.push(expression.clone());
            if is_lambda {
                continue;
            }

            for child in SemanticExpressionWalk::children(&expression) {
                pending.push(child);
            }
        }
        result
    }

    /// 区域入口候选：触发语句所在块里往前至多 `MaxBacktrack` 条（最早的先试，
    /// 提前的读一起进区域），再试唯一前驱块的尾部（触发点落在被调方法的某一臂里时）。
    fn entries(
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, IndexSet<i32>>,
        block: &SemanticBlock,
        index: usize,
    ) -> Vec<(i32, usize)> {
        let mut result = Vec::new();
        for start in index.saturating_sub(MAX_BACKTRACK as usize)..=index {
            result.push((block.id, start));
        }

        if let Some(preds) = predecessors.get(&block.id)
            && preds.len() == 1
        {
            let predecessor = *preds.iter().next().unwrap();
            if predecessor != block.id
                && let Some(previous) = blocks.get(&predecessor)
                && !previous.statements.is_empty()
            {
                let last = previous.statements.len() - 1;
                for start in last.saturating_sub(MAX_BACKTRACK as usize)..=last {
                    result.push((previous.id, start));
                }
            }
        }

        result
    }

    fn predecessors(method: &SemanticMethod) -> IndexMap<i32, IndexSet<i32>> {
        let mut result: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                result.entry(successor).or_default().insert(block.id);
            }
        }

        result
    }

    /// 同一个静态类型：核心库的类型在不同来源里挂的程序集名不同（局部上的 `System.Private.CoreLib:System.String`、形参上的
    /// `mscorlib.dll:System.String`，g3 AnalyticsApi 的 `new VoodooWebProxy(proxyServer)` 曾因此认不出），按定义与类型实参比。
    fn same_static_type(argument: &TypeConstraint, parameter: &TypeConstraint) -> bool {
        TypeConstraintShape::same(Some(argument), Some(parameter))
            || match (argument, parameter) {
                (
                    TypeConstraint::ManagedReference { ty: Some(a), .. },
                    TypeConstraint::ManagedReference { ty: Some(b), .. },
                ) => Self::same_key(a, b),
                (
                    TypeConstraint::ManagedValue { ty: a, .. },
                    TypeConstraint::ManagedValue { ty: b, .. },
                ) => Self::same_key(a, b),
                _ => false,
            }
    }

    fn same_key(left: &TypeKey, right: &TypeKey) -> bool {
        TypeKey::same_definition(left, right)
            && left.arguments().len() == right.arguments().len()
            && left
                .arguments()
                .iter()
                .zip(right.arguments().iter())
                .all(|(first, second)| Self::same_key(first, second))
    }

    fn is_zero_literal_for(argument: &SemanticExpression, parameter: &TypeConstraint) -> bool {
        matches!(parameter, TypeConstraint::Float { width, .. } if *width >= 0)
            && matches!(&argument.kind, SemanticExpressionKind::Constant { .. })
            && matches!(&argument.ty, TypeConstraint::Integer { width, .. }
                if matches!(parameter, TypeConstraint::Float { width: bits, .. } if *width == *bits))
            && SemanticConstants::try_int64(argument) == Some(0)
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, IndexSet<i32>>,
        matched: &OutlineMatch,
        matcher: &OutlineMatcher,
        candidate: &OutliningCandidate,
        template: &SemanticMethod,
        facts: &dyn ICalleeOutliningFacts,
        constructing: Option<&TypeKey>,
    ) -> Result<SemanticMethod, String> {
        let Some(entry) = blocks.get(&matched.entry_block) else {
            return Err("入口块不存在".to_string());
        };
        // 间接分支（跳表）的边不在前驱表里，跨块区域的单入口判不了；区域全在入口块里时只能从第 Start 句顺序进入，与它无关。
        if !matched.inner_blocks.is_empty()
            && method.blocks.iter().any(|block| {
                block.statements.iter().any(|statement| {
                    matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
                })
            })
        {
            return Err("方法里有间接分支".to_string());
        }

        // 单入口：区域内部块的前驱都在区域里；try 区域也不能跨。
        for inner in &matched.inner_blocks {
            if let Some(preds) = predecessors.get(inner)
                && preds
                    .iter()
                    .any(|pred| *pred != entry.id && !matched.inner_blocks.contains(pred))
            {
                return Err(format!("B{} 有区域外的前驱", inner));
            }

            // 没有调用的块（一次字段写）在 LSDA 里没有调用点，没有异常后继，不说明它在 try 外。
            let inner_block = &blocks[inner];
            if !inner_block.exception_successors.is_empty()
                && inner_block.exception_successors != entry.exception_successors
            {
                return Err(format!("B{} 的异常后继与入口不同", inner));
            }
        }

        // 接收者与分发：可覆写的方法只能对 this 写成 base.M()。
        let mut dispatch = CallDispatch::Direct;
        if !candidate.is_static {
            let Some(receiver) = &matched.receiver else {
                return Err("实例方法缺接收者".to_string());
            };

            if candidate.is_overridable {
                if !matches!(
                    &receiver.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) || method.is_static
                    || !facts.is_strict_subclass(&method.method, candidate.member.declaring_type)
                    || !facts.is_nearest_base_implementation(&method.method, candidate)
                {
                    return Err("可覆写方法的内联副本不在派生类的 this 上".to_string());
                }

                dispatch = CallDispatch::Base;
            }
        }

        let start = (matched.start.max(0) as usize).min(entry.statements.len());
        // 区域里定义的局部不能在区域外被读。
        let mut kept: Vec<SemanticStatement> = entry.statements[..start].iter().cloned().collect();
        if !matched.deferred.is_empty() {
            kept.extend(matched.deferred.iter().cloned());
        }

        let mut end_block: Option<SemanticBlock> = None;
        if let Some((end_block_id, end_index)) = matched.straight_end {
            let block = blocks[&end_block_id].clone();
            let from = (end_index.max(0) as usize).min(block.statements.len());
            kept.extend(block.statements[from..].iter().cloned());
            end_block = Some(block);
        } else if !matched.tail.is_empty() {
            kept.extend(matched.tail.iter().cloned());
        }

        let removed_blocks = &matched.inner_blocks;
        let mut used: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            if block.id == entry.id || removed_blocks.contains(&block.id) {
                continue;
            }

            for statement in block.statements.iter() {
                Self::collect_reads(statement, &mut used);
            }
        }

        for statement in &kept {
            Self::collect_reads(statement, &mut used);
        }

        let evidence = entry
            .statements
            .get(start.min(entry.statements.len().saturating_sub(1)))
            .map(|statement| statement.evidence.clone())
            .unwrap_or_default();
        let Some(mut arguments) =
            Self::fill_unused_arguments(method, template, matched, dispatch, &evidence)
        else {
            return Err("没用到的值类型形参写不出实参".to_string());
        };

        // 外提后新建调用自己的接收者与实参（含实参里的 lambda 捕获局部）同样在区域外被读：
        // 若被删区域里定义了其中某个局部，删掉它就会留下「未定义局部值」（如 DefaultContractResolver 的闭包捕获）。
        if let Some(receiver_expression) = &matched.receiver {
            Self::collect_expression_reads(receiver_expression, &mut used);
        }

        for argument_expression in &arguments {
            Self::collect_expression_reads(&Arc::new(argument_expression.clone()), &mut used);
        }

        for local in matcher.assigned_locals() {
            if used.contains(local) {
                return Err(format!("区域里定义的局部 {} 在区域外被读", local));
            }
        }

        // 非同名重载的转发包装（如 BinaryPrefs.SetString(string, string) / SetInt(string, int) / SetBool / SetDouble
        // 同调一个 AddKey(string, object)）：即使没有同名同元数重载，实参与形参的类型大类也不能根本冲突（否则把 SetInt("k", 5) 误写成 SetString("k", 5)）。
        let definitions = SemanticDefinitions::collect(method);
        let ordered_parameters = Self::ordered_parameters(template);
        if !arguments
            .iter()
            .zip(&ordered_parameters)
            .all(|(argument, parameter)| {
                Self::is_outline_argument_compatible(argument, &parameter.ty, &definitions)
            })
        {
            return Err("实参静态类型与候选形参类型大类冲突".to_string());
        }

        // 同名同元数的重载（new DamageEntry(SkillData) / (BuffData) / (int)）：实参的静态类型和这一个的形参逐个相同，C# 决议就落到它；否则保守不写回。
        if candidate.has_same_arity_overload
            && !arguments
                .iter()
                .zip(&ordered_parameters)
                .all(|(first, second)| {
                    // 字面量在寄存器里没有符号（`mov w1, wzr`）：写出来就是形参的类型，决议照样落到这一个。
                    let integer_width_matches = matches!(
                        &first.kind,
                        SemanticExpressionKind::Constant { .. }
                    ) && match (&first.ty, &second.ty) {
                        (
                            TypeConstraint::Integer {
                                width: literal_width,
                                ..
                            },
                            TypeConstraint::Integer {
                                width: declared_width,
                                ..
                            },
                        ) => *literal_width == *declared_width || *declared_width == 1,
                        _ => false,
                    };
                    Self::same_static_type(&first.ty, &second.ty)
                        || integer_width_matches
                        // 字符串字面量的静态类型就是 string（常量上的引用类型不带键）：g3 SimpleJSON 的 `new JSONData("")` 在 (string) / (int) / (float)… 里只落到 (string)。
                        || (matches!(&first.kind, SemanticExpressionKind::Constant {
                            value: ConstValue::Str(_),
                            ..
                        }) && matches!(&second.ty, TypeConstraint::ManagedReference { ty: Some(ty), .. }
                            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "String"))
                        || Self::is_zero_literal_for(first, &second.ty)
                })
        {
            return Err("有同元数的重载，实参的静态类型定不到这一个".to_string());
        }

        // 浮点形参上的 0（`movi d0, #0` 在 IR 里还是整数 0）写成形参类型的字面量，重载决议才落得到这一个。
        arguments = arguments
            .into_iter()
            .zip(Self::ordered_parameters(template))
            .map(|(argument, parameter)| {
                if candidate.has_same_arity_overload
                    && Self::is_zero_literal_for(&argument, &parameter.ty)
                {
                    SemanticExpression::constant(
                        if matches!(&parameter.ty, TypeConstraint::Float { width: 64, .. }) {
                            ConstValue::F64(0.0)
                        } else {
                            ConstValue::F32(0.0)
                        },
                        parameter.ty.clone(),
                        argument.evidence.clone(),
                    )
                } else {
                    argument
                }
            })
            .collect();

        let parameter_types = Self::parameter_types(template, &arguments);
        let mut call = Self::make_call(
            &candidate.method,
            matched.receiver.clone(),
            arguments.clone(),
            dispatch,
            template.return_type.clone(),
            evidence.clone(),
            parameter_types.clone(),
        );
        // 模板恰好是平凡 setter（一句把形参写进 this 的字段，自动属性的 set 就是）：二进制里这就是一次字段写，按内联 setter 标上，
        // 之后的数据流与结构化照字段写对待（sanandreas EscapeState 里夹在逐分量拷贝中间的 set_IsPanicButtonOn）。
        if let Some(stored) = InlinedAccessorBodies::trivial_setter_field(template)
            && let SemanticExpressionKind::Call {
                inlined_accessor,
                inlined_field,
                ..
            } = &mut call.kind
        {
            *inlined_accessor = InlinedAccessorKind::Setter;
            *inlined_field = Some(stored);
        }

        let mut statements: Vec<SemanticStatement> =
            entry.statements[..start].iter().cloned().collect();
        // 内联构造：写回在所有分配折叠之后，直接写成 `x = new T(args)`；到达 x 的那几次分配随之没人读，由收尾的死代码删除拿掉。
        if let Some(created) = constructing {
            let Some(receiver_expression) = &matched.receiver else {
                return Err("构造的接收者不是局部".to_string());
            };
            let SemanticExpressionKind::Local {
                id: constructed_id, ..
            } = &receiver_expression.kind
            else {
                return Err("构造的接收者不是局部".to_string());
            };
            let constructed_id = *constructed_id;
            let constructed = receiver_expression.clone();

            // 新对象上那次无参的 `.ctor()`（方法里没有 T 自己的构造调用，见 CtorlessAllocations）是 T 的构造链里的基类构造：
            // 被调方自己的体里把它消掉了，调用方这一侧还留着。`new T(args)` 本身就包含它（C# 的 `: base()`），一起收掉。
            for index in (0..statements.len()).rev() {
                if matches!(&statements[index].kind, SemanticStatementKind::Expression { value }
                    if matches!(&value.kind, SemanticExpressionKind::Call {
                        method: Some(constructor),
                        receiver: Some(callee),
                        arguments: ctor_arguments,
                        ..
                    } if constructor.name.as_ref() == ".ctor"
                        && ctor_arguments.is_empty()
                        && matches!(&callee.kind, SemanticExpressionKind::Local { id, .. } if *id == constructed_id)))
                {
                    statements.remove(index);
                }
            }

            // 安全性守护：若在本次构造赋值之前，constructed 已经被其他语句读取/别名引用（例如 `alias = x` 或先写了未纳入本次构造的字段），
            // 把匹配区域重写成 `x = new T(args)` 会保留前面的 `object_new` 并分裂出两个不同对象（静默错码）。
            if Self::is_local_read_before_definition(
                constructed_id,
                entry.id,
                &statements,
                blocks,
                predecessors,
            ) {
                return Err(format!("构造前对象 {} 已被读取或别名引用", constructed_id));
            }

            let new_object = SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: created.clone(),
                    arguments: Arc::from(arguments),
                    parameter_types,
                    members: Arc::from(Vec::new()),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: if matches!(constructed.ty, TypeConstraint::ManagedValue { .. }) {
                    TypeConstraint::ManagedValue {
                        ty: created.clone(),
                        evidence: evidence.clone(),
                    }
                } else {
                    TypeConstraint::ManagedReference {
                        ty: Some(created.clone()),
                        evidence: evidence.clone(),
                    }
                },
                evidence: evidence.clone(),
            };
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: constructed,
                    value: Arc::new(new_object),
                },
                evidence: evidence.clone(),
            });
        } else {
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(call),
                },
                evidence: evidence.clone(),
            });
        }
        if !matched.deferred.is_empty() {
            statements.extend(matched.deferred.iter().cloned());
        }

        if let Some(end) = &end_block {
            let (_, end_index) = matched.straight_end.unwrap();
            let from = (end_index.max(0) as usize).min(end.statements.len());
            statements.extend(end.statements[from..].iter().cloned());
        } else if !matched.tail.is_empty() {
            for statement in matched.tail.iter() {
                if statement.evidence.items().is_empty()
                    && let SemanticStatementKind::Branch { target_block } = &statement.kind
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: *target_block,
                        },
                        evidence: evidence.clone(),
                    });
                } else {
                    statements.push(statement.clone());
                }
            }
        } else {
            return Err("没有出口".to_string());
        }

        // 原来可达、换掉区域之后不可达的块（出口前只做转发的空块）一并去掉；原本就不可达的块不动。
        let replaced = SemanticBlock::with_exception_successors(
            entry.id,
            statements,
            entry.exception_successors.clone(),
        );
        let reachable_before = Self::reachable(method.entry_block_id, blocks);
        let after: IndexMap<i32, SemanticBlock> = blocks
            .iter()
            .filter(|(id, _)| !removed_blocks.contains(*id))
            .map(|(id, block)| {
                (
                    *id,
                    if *id == entry.id {
                        replaced.clone()
                    } else {
                        block.clone()
                    },
                )
            })
            .collect();
        let reachable_after = Self::reachable(method.entry_block_id, &after);
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            let Some(kept_block) = after.get(&block.id) else {
                continue;
            };
            if reachable_before.contains(&block.id) && !reachable_after.contains(&block.id) {
                continue;
            }

            result.add_block(kept_block.clone());
        }
        result.copy_metadata_from(method, true);

        Ok(result)
    }

    /// 检查 `local_id` 在当前匹配点之前（从入口块前缀逆向追溯到其最近定义为止）是否已被任意语句读取。
    /// 若已被读取（例如先赋给了别名局部或先写了不属于本次构造的字段），把后续写替换成 `x = new T(args)` 会保留先前的分配并分裂对象身份。
    fn is_local_read_before_definition(
        local_id: i32,
        entry_block_id: i32,
        entry_prefix: &[SemanticStatement],
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, IndexSet<i32>>,
    ) -> bool {
        for statement in entry_prefix.iter().rev() {
            if Self::statement_reads_local(statement, local_id) {
                return true;
            }

            if matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
            {
                return false;
            }
        }

        let Some(entry_preds) = predecessors.get(&entry_block_id) else {
            return false;
        };

        let mut visited: IndexSet<i32> = IndexSet::new();
        let mut queue: VecDeque<i32> = VecDeque::new();
        for pred in entry_preds {
            if visited.insert(*pred) {
                queue.push_back(*pred);
            }
        }

        while let Some(current) = queue.pop_front() {
            let Some(block) = blocks.get(&current) else {
                continue;
            };

            let mut killed = false;
            for statement in block.statements.iter().rev() {
                if Self::statement_reads_local(statement, local_id) {
                    return true;
                }

                if matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
                {
                    killed = true;
                    break;
                }
            }

            if !killed && let Some(prevs) = predecessors.get(&current) {
                for pred in prevs {
                    if visited.insert(*pred) {
                        queue.push_back(*pred);
                    }
                }
            }
        }

        false
    }

    fn statement_reads_local(statement: &SemanticStatement, local_id: i32) -> bool {
        let mut reads: HashSet<i32> = HashSet::new();
        Self::collect_reads(statement, &mut reads);
        reads.contains(&local_id)
    }

    /// 模板体里没用到的形参：值不影响语义。`base.M(...)` 时同位同型的调用方形参就是源码里
    /// 透传的那个；否则传类型的零值（引用 / 基元）。结构体零值写不成常量，不写回。
    fn fill_unused_arguments(
        method: &SemanticMethod,
        template: &SemanticMethod,
        matched: &OutlineMatch,
        dispatch: CallDispatch,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticExpression>> {
        let parameters = Self::ordered_parameters(template);
        let mut result: Vec<SemanticExpression> = Vec::with_capacity(matched.arguments.len());
        for index in 0..matched.arguments.len() {
            if let Some(bound) = &matched.arguments[index] {
                result.push(bound.clone());
                continue;
            }

            let declared = parameters.get(index)?;
            if dispatch == CallDispatch::Base
                && let Some(own) = method
                    .parameters
                    .iter()
                    .find(|parameter| parameter_index(parameter) == parameter_index(declared))
                && OutlineEvaluator::kind(&own.ty, true)
                    == OutlineEvaluator::kind(&declared.ty, true)
            {
                result.push(own.clone());
                continue;
            }

            // NOTE(port): C# 的 `Unrepresentable` 哨兵落成 `None`。
            let zero = match &declared.ty {
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                    ConstValue::Null
                }
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => ConstValue::I64(0),
                TypeConstraint::Float { width: 32, .. } => ConstValue::F32(0.0),
                TypeConstraint::Float { .. } => ConstValue::F64(0.0),
                _ => return None,
            };

            result.push(SemanticExpression::constant(
                zero,
                declared.ty.clone(),
                evidence.clone(),
            ));
        }

        Some(result)
    }

    /// 写回调用的形参类型：基元（bool / 整数 / 浮点 / 枚举）取模板自己声明的类型，发射端才会把寄存器里的
    /// 1 写成 true、补上窄化；引用 / 值类型（含共享泛型的 T）沿用实参自己的类型，不凭共享体加转换。
    /// 引用形参上的整数 0（`xzr`）是空引用：实参自己的类型只是那枚 64 位寄存器，取声明的引用类型，
    /// 发射端才写 null（ColorGradingComponent 的 `model.bakedLut = null` 曾写成 `bakedLut = 0L`）。
    fn parameter_types(
        template: &SemanticMethod,
        arguments: &[SemanticExpression],
    ) -> Arc<[TypeConstraint]> {
        let declared = Self::ordered_parameters(template);
        let mut result: Vec<TypeConstraint> = Vec::with_capacity(arguments.len());
        for (index, argument) in arguments.iter().enumerate() {
            result.push(
                if index < declared.len()
                    && (matches!(
                        declared[index].ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    ) || matches!(declared[index].ty, TypeConstraint::ManagedReference { .. })
                        && Self::is_integer_zero(argument)
                        // 枚举形参（元数据里是值类型键）上的寄存器整数：按形参写才写得成成员名（`UnitType = UnitType.Wall`，不是编不过的 `UnitType = 3`）。
                        || matches!(declared[index].ty, TypeConstraint::ManagedValue { .. })
                            && matches!(argument.ty, TypeConstraint::Integer { .. })
                        // 实参是共享实现的实例（`new Nullable<Int32Enum>(1)`），形参是同一个定义的闭合实例（`DefaultValueHandling?`）：
                        // 占位只说这段代码是共用的，值在这里就是形参的那个实例。
                        || shared_generic_placeholders::is_shared_instance_of(
                            &argument.ty,
                            &declared[index].ty,
                        ))
                {
                    declared[index].ty.clone()
                } else {
                    argument.ty.clone()
                },
            );
        }

        Arc::from(result)
    }

    fn is_integer_zero(argument: &SemanticExpression) -> bool {
        matches!(
            argument.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
        ) && matches!(
            &argument.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::I32(0)
                    | ConstValue::I64(0)
                    | ConstValue::U32(0)
                    | ConstValue::U64(0),
                ..
            }
        )
    }

    /// 写回候选调用时的最小类型大类相容性校验：防止把经装箱转发到同一私有方法（如 `AddKey(string, object)`）
    /// 的不同公开包装（`SetInt` / `SetBool` / `SetDouble` / `SetString`）张冠李戴。
    /// 仅拦截 C# 绝无可能隐式或无损匹配的跨大类冲突（string vs 非零数字/bool/浮点、浮点 vs 整数/bool/string、bool vs 浮点/string）。
    fn is_outline_argument_compatible(
        actual: &SemanticExpression,
        declared: &TypeConstraint,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let resolved_arc = SemanticDefinitions::deref(&Arc::new(actual.clone()), definitions);
        let resolved: &SemanticExpression = &resolved_arc;
        let is_boxed_value = Self::is_boxing_operation(resolved);
        let is_string_type = |ty: &TypeConstraint| {
            matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "String")
        };
        let is_actual_string = !is_boxed_value
            && (matches!(
                &resolved.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Str(_),
                    ..
                }
            ) || is_string_type(&actual.ty)
                || is_string_type(&resolved.ty));
        let is_actual_bool = matches!(
            &resolved.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(_),
                ..
            }
        ) || matches!(actual.ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(resolved.ty, TypeConstraint::Integer { width: 1, .. });
        let is_actual_float = matches!(
            &resolved.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_) | ConstValue::F64(_),
                ..
            }
        ) || matches!(actual.ty, TypeConstraint::Float { .. })
            || matches!(resolved.ty, TypeConstraint::Float { .. });
        let is_actual_non_zero_int = matches!(
            &resolved.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::I8(_)
                    | ConstValue::I16(_)
                    | ConstValue::I32(_)
                    | ConstValue::I64(_)
                    | ConstValue::U8(_)
                    | ConstValue::U16(_)
                    | ConstValue::U32(_)
                    | ConstValue::U64(_),
                ..
            }
        ) && !Self::is_integer_zero(resolved);

        if is_string_type(declared) {
            // 装箱产生的是值类型实例（il2cpp_value_box），绝不可能是 string（如 BinaryPrefs.AddKey(key, box(5)) 绝非 SetString(key, 5)）。
            return !is_boxed_value
                && !is_actual_bool
                && !is_actual_float
                && !is_actual_non_zero_int;
        }

        if let TypeConstraint::Float {
            width: declared_float_width,
            ..
        } = declared
        {
            let is_actual_double =
                matches!(
                    &resolved.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::F64(_),
                        ..
                    }
                ) || matches!(actual.ty, TypeConstraint::Float { width: 64, .. })
                    || matches!(resolved.ty, TypeConstraint::Float { width: 64, .. });
            if *declared_float_width == 32 && is_actual_double {
                return false;
            }

            return !is_boxed_value && !is_actual_string && !is_actual_bool;
        }

        if matches!(declared, TypeConstraint::Integer { width: 1, .. }) {
            return !is_boxed_value && !is_actual_string && !is_actual_float;
        }

        if matches!(declared, TypeConstraint::Integer { width, .. } if *width > 1) {
            return !is_boxed_value
                && !is_actual_string
                && !is_actual_float
                && !matches!(
                    &resolved.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Bool(_),
                        ..
                    }
                );
        }

        true
    }

    fn is_boxing_operation(expression: &SemanticExpression) -> bool {
        // NOTE(port): C# 的 `Operation == RuntimeOperation.Box` 在 Rust IR 无此字段，按名字/证据认。
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return false;
        };
        name.as_ref() == "box"
            || name.as_ref() == "value.box"
            || {
                let lowered = name.to_ascii_lowercase();
                lowered.contains("box") && !lowered.contains("unbox")
            }
            || expression.evidence.items().iter().any(|item| {
                item.rule_id.as_ref() == "helper.value_box"
                    || item.rule_id.as_ref() == "box"
                    || item.note.to_ascii_lowercase().contains("value_box")
            })
    }

    fn reachable(entry: i32, blocks: &IndexMap<i32, SemanticBlock>) -> HashSet<i32> {
        let mut reachable: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![entry];
        while let Some(current) = pending.pop() {
            if !reachable.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };

            for successor in SemanticReachability::successors(block) {
                pending.push(successor);
            }
        }

        reachable
    }

    /// 语句读到的局部（赋值目标本身不算读）。
    fn collect_reads(statement: &SemanticStatement, used: &mut HashSet<i32>) {
        let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                vec![value.clone()]
            }
            _ => SemanticExpressionWalk::roots(statement),
        };
        for root in &roots {
            Self::collect_expression_reads(root, used);
        }
    }

    fn collect_expression_reads(root: &Arc<SemanticExpression>, used: &mut HashSet<i32>) {
        for expression in SemanticExpressionWalk::all(Some(root)) {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                used.insert(*id);
            }
        }
    }

    fn ordered_parameters(template: &SemanticMethod) -> Vec<SemanticExpression> {
        let mut parameters: Vec<SemanticExpression> = template
            .parameters
            .iter()
            .filter(|parameter| parameter_index(parameter) >= 0)
            .cloned()
            .collect();
        parameters.sort_by_key(parameter_index);
        parameters
    }

    fn make_call(
        method: &MethodKey,
        receiver: Option<Arc<SemanticExpression>>,
        arguments: Vec<SemanticExpression>,
        dispatch: CallDispatch,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        parameter_types: Arc<[TypeConstraint]>,
    ) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(method.clone()),
                display_name: method.name.clone(),
                receiver,
                arguments: Arc::from(arguments),
                dispatch,
                parameter_types,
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
            evidence,
        }
    }
}

fn parameter_index(parameter: &SemanticExpression) -> i32 {
    match &parameter.kind {
        SemanticExpressionKind::Parameter { index, .. } => *index,
        _ => -1,
    }
}

fn statement_type_name(statement: &SemanticStatement) -> &'static str {
    match &statement.kind {
        SemanticStatementKind::MemoryFence { .. } => "MemoryFence",
        SemanticStatementKind::Assign { .. } => "Assign",
        SemanticStatementKind::Expression { .. } => "Expression",
        SemanticStatementKind::Return { .. } => "Return",
        SemanticStatementKind::Throw { .. } => "Throw",
        SemanticStatementKind::StoreIntrinsic { .. } => "StoreIntrinsic",
        SemanticStatementKind::Branch { .. } => "Branch",
        SemanticStatementKind::ConditionalBranch { .. } => "ConditionalBranch",
        SemanticStatementKind::IndirectBranch { .. } => "IndirectBranch",
    }
}

/// 候选模板的静态检查结果（按函数体实例缓存）。
struct TemplateInfo {
    valid: bool,
    reason: String,
    blocks: IndexMap<i32, SemanticBlock>,
    touched: HashSet<String>,
}

impl TemplateInfo {
    fn build(template: &SemanticMethod, identities: &OutlineIdentities) -> Self {
        let blocks: IndexMap<i32, SemanticBlock> = template
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        if let Some(reason) = Self::invalid(template, &blocks) {
            return Self {
                valid: false,
                reason,
                blocks,
                touched: HashSet::new(),
            };
        }

        let mut info = Self {
            valid: true,
            reason: String::new(),
            blocks,
            touched: HashSet::new(),
        };
        // 触及集合取自模板自己的摘要：读、写、调用到的成员。
        let summary = MethodSummaryBuilder::new(false).build(template);
        for effect in summary.reads.iter().chain(summary.writes.iter()) {
            if let Some(field) = &effect.location.field {
                info.touched.insert(identities.field(field).to_string());
            }
        }

        for call in summary.calls.iter() {
            // C# `Method(target, displayName)` 的 arity 缺省 -1。
            info.touched.insert(
                identities
                    .method(call.target.as_ref(), &call.display_name, -1)
                    .to_string(),
            );
            if call.dispatch == CallDispatch::Virtual {
                info.touched.insert(
                    identities
                        .virtual_method(
                            call.target.as_ref(),
                            &call.display_name,
                            call.arguments.len() as i32,
                        )
                        .to_string(),
                );
            }
        }

        info
    }

    fn invalid(template: &SemanticMethod, blocks: &IndexMap<i32, SemanticBlock>) -> Option<String> {
        if template.blocks.len() > MAX_TEMPLATE_BLOCKS as usize {
            return Some("块太多".to_string());
        }

        if template
            .blocks
            .iter()
            .map(|block| block.statements.len())
            .sum::<usize>()
            > MAX_TEMPLATE_STATEMENTS as usize
        {
            return Some("语句太多".to_string());
        }

        let is_void = matches!(
            &template.return_type,
            TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Void"
        );
        if !is_void && !matches!(template.return_type, TypeConstraint::Unknown { .. }) {
            return Some("有返回值".to_string());
        }

        let mut effects = 0;
        for block in &template.blocks {
            if !block.exception_successors.is_empty() {
                return Some("有异常落地点".to_string());
            }

            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(
                            target.kind,
                            SemanticExpressionKind::Field { .. }
                                | SemanticExpressionKind::ArrayElement { .. }
                        ) =>
                    {
                        effects += 1;
                    }
                    SemanticStatementKind::Assign { .. } => {}
                    SemanticStatementKind::Expression { .. }
                    | SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
                    | SemanticStatementKind::Return { value: None } => {}
                    SemanticStatementKind::Throw { .. }
                        if SyntheticNoreturn::is_terminator(statement) => {}
                    _ => return Some(format!("语句 {}", statement_type_name(statement))),
                }

                for expression in SemanticExpressionWalk::all_statement(statement) {
                    match &expression.kind {
                        // 条件选择（ssa.select / cselect）是纯运算（比对器按 OutlineEvaluator.SelectKey 求值）。
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if SemanticSubstitution::is_select(name) => {}
                        SemanticExpressionKind::Unknown { .. } => {
                            return Some("含 Unknown".to_string());
                        }
                        SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                            return Some("含 RuntimeIntrinsic".to_string());
                        }
                        SemanticExpressionKind::Lambda { .. } => {
                            return Some("含 Lambda".to_string());
                        }
                        SemanticExpressionKind::Await { .. } => {
                            return Some("含 Await".to_string());
                        }
                        SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. } => {
                            effects += 1;
                        }
                        _ => {}
                    }
                }
            }
        }

        if effects == 0 {
            return Some("没有副作用（纯读取归 getter 映射）".to_string());
        }

        if Self::has_cycle(template, blocks) {
            Some("有环".to_string())
        } else {
            None
        }
    }

    fn has_cycle(template: &SemanticMethod, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
        fn visit(
            id: i32,
            blocks: &IndexMap<i32, SemanticBlock>,
            state: &mut IndexMap<i32, i32>,
        ) -> bool {
            match state.get(&id) {
                Some(1) => return true,
                Some(2) => return false,
                _ => {}
            }

            state.insert(id, 1);
            if let Some(block) = blocks.get(&id) {
                let successors = SemanticReachability::statement_successors(block);
                for successor in successors {
                    if visit(successor, blocks, state) {
                        return true;
                    }
                }
            }

            state.insert(id, 2);
            false
        }

        let mut state: IndexMap<i32, i32> = IndexMap::new();
        visit(template.entry_block_id, blocks, &mut state)
    }
}
