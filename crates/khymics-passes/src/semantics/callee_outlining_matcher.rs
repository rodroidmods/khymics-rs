//! Port of `Khymics.Decompiler/Semantics/CalleeOutlining.Matcher.cs`
//! (sibling of `callee_outlining.rs`). Full faithful port of `OutlineMatcher`
//! (Run/Walk/Unify/canon/deref checks/materialize), the nested
//! `OutlineMaterializer`, and the `OutlineMatch` record.
//!
//! Adaptations forced by the Rust siblings (no behaviour invented):
//! - C# exceptions (`OutlineUnsupportedException`) propagate as `Result`
//!   through `walk`, and are turned into `Fail` at `run` exactly like the
//!   C# catch in `Run`.
//! - `OutlineIdentities` arrives by reference but `OutlineEvaluator` needs
//!   an `Arc`; a fresh identities value sharing the same `facts` is built
//!   (identity strings are recomputed deterministically, caches are not
//!   shared with the caller's instance).
//! - Rust clones `OutlineSym` values (evaluator clones locals), so C#
//!   `ReferenceEquals` sites use structural record equality (`sym_eq`).
//! - Contract `materialize(&self, ..)` / `next_argument_effect()` expose
//!   the C# nested materializer state kept behind `RefCell`s; `run`'s
//!   internal materialization uses a fresh materializer as in C# and syncs
//!   that state when it finishes.

use std::cell::RefCell;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    SyntheticNoreturn, TypeConstraint,
};

use super::callee_outlining_symbols::{
    OutlineConstants, OutlineEffect, OutlineEffectKind, OutlineEvaluator, OutlineIdentities,
    OutlineLoc, OutlineState, OutlineSym, OutlineUnsupportedException, SELECT_KEY,
};
use super::known_pure_calls::KnownPureCalls;
use super::semantic_dump::SemanticDump;

const MAX_REGION_BLOCKS: usize = 6;
const MAX_DEFERRED_STORES: usize = 8;
/// 纯读取器的“读任何地方”（见 `ICalleeOutliningFacts.PureReads`）。
const EVERYWHERE_IDENTITY: &str = "f:-1";

/// 一次成功比对：区域怎么切、模板形参绑到调用方的哪些值。
#[derive(Clone, Debug)]
pub struct OutlineMatch {
    pub entry_block: i32,
    pub start: i32,
    pub inner_blocks: IndexSet<i32>,
    pub tail: Arc<[SemanticStatement]>,
    pub straight_end: Option<(i32, i32)>,
    pub receiver: Option<Arc<SemanticExpression>>,
    pub arguments: Arc<[Option<SemanticExpression>]>,
    pub deferred: Arc<[SemanticStatement]>,
}

#[derive(Clone, Copy)]
struct TemplatePos {
    block: i32,
    index: i32,
}

/// `entered == false`：停在块首、还没决定这块是区域内部还是出口。
#[derive(Clone, Copy)]
struct CallerPos {
    block: i32,
    index: i32,
    entered: bool,
}

struct Checkpoint {
    bindings: IndexMap<i32, OutlineSym>,
    inner: IndexSet<i32>,
    assigned: IndexSet<i32>,
    paths: usize,
    exit_set: bool,
    tail: Arc<[SemanticStatement]>,
    tail_key: Option<String>,
}

/// 模板 CFG 与调用方区域的逐路径符号等价比对器。
pub struct OutlineMatcher {
    pub reason: Arc<str>,
    /// 比对走到多远（对上的副作用 + 分支）。
    pub progress: i32,
    caller_blocks: IndexMap<i32, SemanticBlock>,
    template_entry_block: i32,
    template_is_static: bool,
    template_parameters: Arc<[SemanticExpression]>,
    template_blocks: IndexMap<i32, SemanticBlock>,
    identities: Arc<OutlineIdentities>,
    template_eval: OutlineEvaluator,
    caller_eval: OutlineEvaluator,
    entry: i32,
    start: i32,
    argument_effects: i32,
    template_branches: bool,
    bindings: IndexMap<i32, OutlineSym>,
    inner: IndexSet<i32>,
    assigned_locals: IndexSet<i32>,
    deferred: Vec<SemanticStatement>,
    paths: Vec<(OutlineState, OutlineState)>,
    entry_locals: Option<IndexMap<i32, OutlineSym>>,
    region_start: i32,
    exit_set: bool,
    tail: Arc<[SemanticStatement]>,
    tail_key: Option<String>,
    straight_end: Option<(i32, i32)>,
    /// 区域入口处必非空的调用方局部（区域前已解引用过）。
    non_null: IndexSet<i32>,
    mat_next_argument_effect: RefCell<i32>,
    // 同步记录最近一次物化的失败原因（契约无读取口，仅留状态）。
    #[allow(dead_code)]
    mat_reason: RefCell<Arc<str>>,
}

impl OutlineMatcher {
    pub fn new(
        caller_blocks: &IndexMap<i32, SemanticBlock>,
        template: &SemanticMethod,
        template_blocks: &IndexMap<i32, SemanticBlock>,
        identities: &OutlineIdentities,
        entry: i32,
        start: i32,
        argument_effects: i32,
        non_null: Option<&IndexSet<i32>>,
    ) -> Self {
        // NOTE(port): evaluator needs Arc<OutlineIdentities>; rebuild one
        // over the same facts (see file header).
        let identities = Arc::new(OutlineIdentities::new(identities.facts.clone()));
        let template_branches = template_blocks.values().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(
                    statement.kind,
                    SemanticStatementKind::ConditionalBranch { .. }
                )
            })
        });
        Self {
            reason: Arc::from(""),
            progress: 0,
            caller_blocks: caller_blocks.clone(),
            template_entry_block: template.entry_block_id,
            template_is_static: template.is_static,
            template_parameters: template.parameters.clone(),
            template_blocks: template_blocks.clone(),
            template_eval: OutlineEvaluator::new(identities.clone(), true),
            caller_eval: OutlineEvaluator::new(identities.clone(), false),
            identities,
            entry,
            start,
            argument_effects,
            template_branches,
            bindings: IndexMap::new(),
            inner: IndexSet::new(),
            assigned_locals: IndexSet::new(),
            deferred: Vec::new(),
            paths: Vec::new(),
            entry_locals: None,
            region_start: -1,
            exit_set: false,
            tail: Arc::from(Vec::<SemanticStatement>::new()),
            tail_key: None,
            straight_end: None,
            non_null: non_null.cloned().unwrap_or_default(),
            mat_next_argument_effect: RefCell::new(0),
            mat_reason: RefCell::new(Arc::from("")),
        }
    }

    pub fn assigned_locals(&self) -> &IndexSet<i32> {
        &self.assigned_locals
    }

    pub fn next_argument_effect(&self) -> i32 {
        *self.mat_next_argument_effect.borrow()
    }

    /// 把绑定值写回成区域起点处可求值的 IR 表达式（C# 嵌套
    /// `OutlineMaterializer.Materialize`；顺序状态经 `RefCell` 延续）。
    pub fn materialize(&self, sym: &OutlineSym) -> Option<Arc<SemanticExpression>> {
        let (_, cs) = self.paths.first()?;
        let cs = cs.clone();
        let seeded = *self.mat_next_argument_effect.borrow();
        let mut materializer = OutlineMaterializer {
            owner: self,
            cs: &cs,
            next_argument_effect: seeded,
            reason: Arc::from(""),
        };
        let result = materializer.materialize(sym);
        *self.mat_next_argument_effect.borrow_mut() = materializer.next_argument_effect;
        *self.mat_reason.borrow_mut() = materializer.reason.clone();
        result
    }

    fn body_start(&self) -> i32 {
        self.region_start + self.argument_effects
    }

    pub fn run(&mut self) -> Option<OutlineMatch> {
        match self.run_inner() {
            Ok(result) => result,
            Err(exception) => self.fail(&exception.reason),
        }
    }

    fn run_inner(&mut self) -> Result<Option<OutlineMatch>, OutlineUnsupportedException> {
        let mut caller_state = OutlineState::default();
        let entry_block = self.caller_blocks[&self.entry].clone();
        // 区域前缀照样求值：它定义的局部（提到前面的 _items 读之类）在区域里按值展开。
        for index in 0..self.start {
            let statement = entry_block.statements[index as usize].clone();
            if Self::is_terminator(&statement) {
                return Ok(self.fail("前缀里有终结语句"));
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && matches!(target.kind, SemanticExpressionKind::Parameter { .. })
            {
                return Ok(self.fail("前缀给形参赋值"));
            }
            match self
                .caller_eval
                .execute(&statement, &mut caller_state, None)
            {
                Ok(()) => {}
                Err(_) => {
                    // 前缀里不支持的语句：它定义的局部换成新的不透明值；除非它只写调用方自己的
                    // 值类型局部、且没有调用，否则可能改任何内存——记一次屏障副作用，
                    // 之前读到的值在区域起点都不再算数。
                    let fresh = Self::fresh_object_store(&statement, &caller_state);
                    Self::forget_definitions(&statement, &mut caller_state, index);
                    if let Some(fresh) = fresh {
                        caller_state.effects.push(Self::barrier_with_fresh(fresh));
                    } else if !Self::writes_only_value_local(&statement) {
                        caller_state.effects.push(Self::barrier());
                    }
                }
            }
        }

        self.region_start = caller_state.effects.len() as i32;
        self.freeze_stale_prefix_locals(&mut caller_state, &entry_block);
        self.entry_locals = Some(caller_state.locals.clone());
        if !self.walk(
            TemplatePos {
                block: self.template_entry_block,
                index: 0,
            },
            CallerPos {
                block: self.entry,
                index: self.start,
                entered: true,
            },
            OutlineState::default(),
            caller_state,
            0,
        )? {
            return Ok(None);
        }

        if !self.exit_set {
            return Ok(self.fail("没有出口"));
        }

        if !self.tail.is_empty()
            && let Some(SemanticStatementKind::Branch { target_block: exit }) =
                self.tail.last().map(|statement| &statement.kind)
            && (*exit == self.entry || self.inner.contains(exit))
        {
            return Ok(self.fail("出口落在区域里"));
        }

        if !self.check_derefs() {
            return Ok(None);
        }

        Ok(self.materialize_match())
    }

    fn fail(&mut self, reason: &str) -> Option<OutlineMatch> {
        self.reason = Arc::from(reason);
        None
    }

    fn fail_b(&mut self, reason: &str) -> bool {
        self.reason = Arc::from(reason);
        false
    }

    /// 前缀局部是读出来那一刻的快照：读之后前缀里又有可能别名的副作用时，它已经不等于
    /// 区域起点上同一处内存的值，只能当原子（就是那个局部）用，不能再按读展开。
    fn freeze_stale_prefix_locals(&mut self, state: &mut OutlineState, entry: &SemanticBlock) {
        let snapshot: Vec<(i32, OutlineSym)> = state
            .locals
            .iter()
            .map(|(id, v)| (*id, v.clone()))
            .collect();
        for (id, value) in snapshot {
            if self.valid_at_region_start(&value, state) {
                continue;
            }
            let mut node: Option<Arc<SemanticExpression>> = None;
            for index in (0..self.start).rev() {
                if let SemanticStatementKind::Assign { target, .. } =
                    &entry.statements[index as usize].kind
                    && let SemanticExpressionKind::Local { id: lid, .. } = &target.kind
                    && *lid == id
                {
                    node = Some(target.clone());
                    break;
                }
            }
            match node {
                None => {
                    state.locals.shift_remove(&id);
                }
                Some(node) => {
                    // 键带上“前缀快照”标记：不能与同一局部的块入口值混同。
                    state.locals.insert(
                        id,
                        OutlineSym::Atom {
                            key: Arc::from(format!("l{}@prefix", id).as_str()),
                            origin: node,
                        },
                    );
                }
            }
        }
    }

    fn valid_at_region_start(&self, sym: &OutlineSym, state: &OutlineState) -> bool {
        match sym {
            OutlineSym::Load { loc, time, .. } => {
                Self::no_alias_between(state, *time, self.region_start, &|effect| {
                    Self::may_alias_loc(effect, loc)
                }) && self.valid_at_region_start_loc(loc, state)
            }
            OutlineSym::Pure {
                footprint,
                receiver,
                args,
                time,
                ..
            } => {
                Self::no_alias_between(state, *time, self.region_start, &|effect| {
                    Self::may_alias_footprint(effect, footprint, receiver.as_deref())
                }) && receiver
                    .as_ref()
                    .map(|r| self.valid_at_region_start(r, state))
                    .unwrap_or(true)
                    && args
                        .iter()
                        .all(|arg| self.valid_at_region_start(arg, state))
            }
            OutlineSym::Op { args, .. } => args
                .iter()
                .all(|arg| self.valid_at_region_start(arg, state)),
            OutlineSym::Project { value, .. } => self.valid_at_region_start(value, state),
            OutlineSym::Length { array, .. } => self.valid_at_region_start(array, state),
            _ => true,
        }
    }

    fn valid_at_region_start_loc(&self, loc: &OutlineLoc, state: &OutlineState) -> bool {
        match loc {
            OutlineLoc::Field { root, .. } => self.valid_at_region_start(root, state),
            OutlineLoc::Element { array, indices } => {
                self.valid_at_region_start(array, state)
                    && indices
                        .iter()
                        .all(|idx| self.valid_at_region_start(idx, state))
            }
            _ => true,
        }
    }

    fn no_alias_between(
        state: &OutlineState,
        from: i32,
        to: i32,
        alias: &dyn Fn(&OutlineEffect) -> bool,
    ) -> bool {
        let mut index = from;
        while index < to && index < state.effects.len() as i32 {
            if alias(&state.effects[index as usize]) {
                return false;
            }
            index += 1;
        }
        true
    }

    fn barrier() -> OutlineEffect {
        OutlineEffect {
            kind: OutlineEffectKind::Call,
            loc: None,
            value: None,
            method: Some(Arc::from("?barrier")),
            dispatch: CallDispatch::Direct,
            receiver: None,
            args: Arc::from(Vec::<OutlineSym>::new()),
            origin: None,
            synthetic: false,
            fresh_root: None,
        }
    }

    fn barrier_with_fresh(fresh: OutlineSym) -> OutlineEffect {
        OutlineEffect {
            fresh_root: Some(Box::new(fresh)),
            ..Self::barrier()
        }
    }

    /// 语句只写调用方自己的局部（值类型局部的字段，或 `store.*` 的目的地址就是值类型局部），
    /// 求值里也没有调用 / 堆分配：它碰不到堆上的任何字段。
    fn writes_only_value_local(statement: &SemanticStatement) -> bool {
        let mut destination: SemanticExpression;
        let inputs: Vec<Arc<SemanticExpression>>;
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                destination = (**target).clone();
                loop {
                    let step = match &destination.kind {
                        SemanticExpressionKind::Field {
                            receiver: Some(receiver),
                            ..
                        } if OutlineEvaluator::is_value_receiver(receiver) => {
                            Some((**receiver).clone())
                        }
                        _ => None,
                    };
                    match step {
                        Some(next) => destination = next,
                        None => break,
                    }
                }
                inputs = vec![value.clone()];
            }
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } if name.starts_with("store.") && arguments.len() >= 2 => {
                destination = arguments[arguments.len() - 2].clone();
                inputs = arguments.iter().map(|a| Arc::new(a.clone())).collect();
            }
            _ => return false,
        }
        if !matches!(destination.kind, SemanticExpressionKind::Local { .. })
            || (matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && !matches!(destination.ty, TypeConstraint::ManagedValue { .. }))
        {
            return false;
        }
        Self::inputs_no_heap_effect(&inputs)
    }

    fn inputs_no_heap_effect(inputs: &[Arc<SemanticExpression>]) -> bool {
        inputs
            .iter()
            .flat_map(|expr| SemanticExpressionWalk::all(Some(expr)))
            .all(|expr| match &expr.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::Await { .. } => false,
                SemanticExpressionKind::NewObject { .. } => {
                    matches!(expr.ty, TypeConstraint::ManagedValue { .. })
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    Self::is_read_only_intrinsic(name)
                }
                _ => true,
            })
    }

    /// `store.*` 的目的地址是本前缀里刚分配出来的对象（构造后的逐字段初始化）、实参里没有调用：
    /// 只改那个新对象。返回它的符号值；否则 null。
    fn fresh_object_store(
        statement: &SemanticStatement,
        state: &OutlineState,
    ) -> Option<OutlineSym> {
        // 写到哪个对象上：store.* 的目的地址，或（剥掉值类型字段链之后）字段写的接收者。
        let mut destination: Option<SemanticExpression> = None;
        let mut inputs: Vec<Arc<SemanticExpression>> = Vec::new();
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } if name.starts_with("store.") && arguments.len() >= 2 => {
                destination = Some(arguments[arguments.len() - 2].clone());
                inputs = arguments.iter().map(|a| Arc::new(a.clone())).collect();
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Field { .. }) =>
            {
                let mut target_expr = (**target).clone();
                loop {
                    let step = match &target_expr.kind {
                        SemanticExpressionKind::Field {
                            receiver: Some(receiver),
                            ..
                        } if OutlineEvaluator::is_value_receiver(receiver) => {
                            Some((**receiver).clone())
                        }
                        _ => None,
                    };
                    match step {
                        Some(next) => target_expr = next,
                        None => break,
                    }
                }
                destination = match &target_expr.kind {
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } => Some((**receiver).clone()),
                    _ => None,
                };
                inputs = vec![value.clone()];
            }
            _ => {}
        }

        let destination = destination?;
        let SemanticExpressionKind::Local { id, .. } = &destination.kind else {
            return None;
        };
        let value = state.locals.get(id)?;
        let OutlineSym::Result { effect, .. } = value else {
            return None;
        };
        if *effect >= state.effects.len() as i32
            || state.effects[*effect as usize].kind != OutlineEffectKind::Allocate
            || Self::escaped(value, state)
        {
            return None;
        }
        if Self::inputs_no_heap_effect(&inputs) {
            Some(value.clone())
        } else {
            None
        }
    }

    /// 新对象分配之后被写进别处、或当实参 / 接收者交给过调用：可能有别的引用指着它。
    fn escaped(allocation: &OutlineSym, state: &OutlineState) -> bool {
        fn mentions(sym: &OutlineSym, allocation_effect: i32) -> bool {
            match sym {
                OutlineSym::Result { effect, .. } => *effect == allocation_effect,
                OutlineSym::Op { args, .. } => args.iter().any(|a| mentions(a, allocation_effect)),
                OutlineSym::Load { loc, .. } => match loc {
                    OutlineLoc::Field { root, .. } => mentions(root, allocation_effect),
                    OutlineLoc::Element { array, indices } => {
                        mentions(array, allocation_effect)
                            || indices.iter().any(|i| mentions(i, allocation_effect))
                    }
                    _ => false,
                },
                OutlineSym::Pure { receiver, args, .. } => {
                    receiver
                        .as_ref()
                        .map(|r| mentions(r, allocation_effect))
                        .unwrap_or(false)
                        || args.iter().any(|a| mentions(a, allocation_effect))
                }
                OutlineSym::Project { value, .. } => mentions(value, allocation_effect),
                OutlineSym::Length { array, .. } => mentions(array, allocation_effect),
                _ => false,
            }
        }
        let allocation_effect = allocation_effect_value(allocation);
        if allocation_effect < 0 {
            return false;
        }
        for index in (allocation_effect + 1) as usize..state.effects.len() {
            let effect = &state.effects[index];
            if effect
                .value
                .as_ref()
                .map(|v| mentions(v, allocation_effect))
                .unwrap_or(false)
                || effect
                    .receiver
                    .as_ref()
                    .map(|r| mentions(r, allocation_effect))
                    .unwrap_or(false)
                || effect.args.iter().any(|a| mentions(a, allocation_effect))
            {
                return true;
            }
            if let Some(OutlineLoc::Element { indices, .. }) = &effect.loc
                && indices.iter().any(|i| mentions(i, allocation_effect))
            {
                return true;
            }
        }
        false
    }

    /// 只读 / 纯换算的运行时占位：读内存、ABI 搬运、指针换算、未定义值。其余一律当可能写内存。
    fn is_read_only_intrinsic(name: &str) -> bool {
        name.starts_with("load.")
            || name.starts_with("abi.")
            || name.starts_with("insert.")
            || name.starts_with("extract.")
            || matches!(
                name,
                "ToPointer" | "FromPointer" | "Default" | "Uninitialized"
            )
    }

    /// 重新定义的局部是一个新值：键里带上定义位置，不与它先前的值（同一局部号）混同。
    /// 对值类型局部的字段写（`v.x = …`）同样改了这个局部。
    fn forget_definitions(statement: &SemanticStatement, state: &mut OutlineState, index: i32) {
        let mut target: Option<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => Some((**target).clone()),
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } if name.starts_with("store.") && arguments.len() >= 2 => {
                Some(arguments[arguments.len() - 2].clone())
            }
            _ => None,
        };
        loop {
            let step = match &target {
                Some(current) => match &current.kind {
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } if OutlineEvaluator::is_value_receiver(receiver) => {
                        Some((**receiver).clone())
                    }
                    _ => None,
                },
                None => None,
            };
            match step {
                Some(next) => target = Some(next),
                None => break,
            }
        }
        let local_id = target.as_ref().and_then(|t| match &t.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        });
        if let Some(id) = local_id {
            let local = target.unwrap();
            state.locals.insert(
                id,
                OutlineSym::Atom {
                    key: Arc::from(format!("l{}@{}", id, index).as_str()),
                    origin: Arc::new(local),
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(
        &mut self,
        t_in: TemplatePos,
        c_in: CallerPos,
        ts_in: OutlineState,
        cs_in: OutlineState,
        matched: i32,
    ) -> Result<bool, OutlineUnsupportedException> {
        let mut ts = ts_in;
        let mut cs = cs_in;
        let mut t = t_in;
        let mut c = c_in;
        // 1. 模板走到下一个终结语句（跟随 goto，模板无环）。
        let mut steps = 0;
        let template_terminator: SemanticStatement;
        loop {
            steps += 1;
            if steps > 256 {
                return Ok(self.fail_b("模板路径过长"));
            }
            let block = &self.template_blocks[&t.block];
            if t.index >= block.statements.len() as i32 {
                return Ok(self.fail_b("模板块没有终结语句"));
            }
            let statement = block.statements[t.index as usize].clone();
            if let SemanticStatementKind::Branch { target_block } = statement.kind {
                t = TemplatePos {
                    block: target_block,
                    index: 0,
                };
                continue;
            }
            if Self::is_terminator(&statement) {
                template_terminator = statement;
                break;
            }
            self.template_eval.execute(&statement, &mut ts, None)?;
            t.index += 1;
        }

        let template_effects = ts.effects.len() as i32;
        let template_returns = matches!(
            template_terminator.kind,
            SemanticStatementKind::Return { .. }
        );
        if matches!(
            &template_terminator.kind,
            SemanticStatementKind::Return { value: Some(_) }
        ) {
            return Ok(self.fail_b("v1 只写回无返回值的被调方法"));
        }

        // 模板在这里按形参分支，调用方却可能没有这个分支：实参是常量，内联后分支被折掉了。按调用方走的那一臂特化；
        // 调用方真有这个分支时两臂都走不通（它在模板那一臂没有的地方分支），退回下面的逐臂比对。
        if let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &template_terminator.kind
        {
            let condition = condition.clone();
            let (true_block, false_block) = (*true_block, *false_block);
            let condition_sym = self.template_eval.eval(&condition, &mut ts)?;
            let checkpoint = self.save_checkpoint();
            for arm in [true, false] {
                if self.decide(&condition_sym, arm)
                    && self.walk(
                        TemplatePos {
                            block: if arm { true_block } else { false_block },
                            index: 0,
                        },
                        c,
                        ts.clone(),
                        cs.clone(),
                        matched,
                    )?
                {
                    return Ok(true);
                }
                self.restore_checkpoint(&checkpoint);
            }
        }

        // 2. 调用方走到对应位置。
        loop {
            steps += 1;
            if steps > 512 {
                return Ok(self.fail_b("调用方路径过长"));
            }

            if !c.entered {
                // 模板这一段没有副作用就返回：这块是出口，不进入。
                if template_returns && self.body_effects(&cs) == template_effects {
                    if !self.sync_effects(&ts, &cs, matched, template_effects) {
                        return Ok(false);
                    }
                    let tail = vec![SemanticStatement::new(
                        SemanticStatementKind::Branch {
                            target_block: c.block,
                        },
                        EvidenceSet::empty(),
                    )];
                    return Ok(self.record_tail(&tail, &ts, &cs));
                }
                if !self.enter_block(c.block) {
                    return Ok(false);
                }
                c.index = 0;
                c.entered = true;
            }

            let block_len = self.caller_blocks[&c.block].statements.len() as i32;
            if c.index >= block_len {
                return Ok(self.fail_b("调用方块没有终结语句"));
            }
            let statement = self.caller_blocks[&c.block].statements[c.index as usize].clone();

            if template_returns
                && self.body_effects(&cs) == template_effects
                && cs.effects.len() as i32 > self.region_start
            {
                // 模板这一路做完副作用就返回，调用方这一路的最后一次副作用是已证不返回的调用（后面只剩合成的终结符）：
                // 模板里那次调用是尾调用（`b ThrowCore`），写出来是「调用；return」，可调用既然不返回，return 到不了——两边等价。
                // 这一路没有出口，不记尾巴（`Error.ThrowArgumentNullException(x, nameof(x))`：`cbz x0; … b ThrowArgumentNullExceptionCore`
                // 内联进调用方成了 `bl ThrowArgumentNullExceptionCore` 加死胡同）。
                if matches!(statement.kind, SemanticStatementKind::Throw { .. })
                    && SyntheticNoreturn::is_terminator(&statement)
                {
                    if !self.sync_effects(&ts, &cs, matched, template_effects) {
                        return Ok(false);
                    }
                    self.paths.push((ts, cs));
                    return Ok(true);
                }
                if !self.template_branches {
                    // 直线模板：副作用全部对上之后立刻收尾，后面的语句留在原处。
                    if !self.sync_effects(&ts, &cs, matched, template_effects) {
                        return Ok(false);
                    }
                    return Ok(self.record_straight_exit(c, &ts, &cs));
                }
                // 有分支的模板：各臂剩下的语句（编译器复制进每一臂的后续）就是出口尾巴。
                if !self.sync_effects(&ts, &cs, matched, template_effects) {
                    return Ok(false);
                }
                let tail: Vec<SemanticStatement> =
                    self.caller_blocks[&c.block].statements[c.index as usize..].to_vec();
                return Ok(self.record_tail(&tail, &ts, &cs));
            }

            if let SemanticStatementKind::Branch { target_block } = statement.kind {
                c = CallerPos {
                    block: target_block,
                    index: 0,
                    entered: false,
                };
                continue;
            }

            if Self::is_terminator(&statement) {
                break;
            }

            // 直线模板余下全是不读内存的同根字段写时（如内联构造里紧跟 base(...) 的默认字段初始化）：
            // clang 指令调度常把调用方对同一非空新对象互不重叠字段的纯写插进这串初始化中间。
            // 这类写与余下模板字段写可交换且不会抛异常，跳过并按原序挪到外提调用之后执行。
            let current_body = self.body_effects(&cs);
            if !self.template_branches
                && template_returns
                && self.deferred.len() < MAX_DEFERRED_STORES
                && current_body > 0
                && current_body < template_effects
                && self.can_defer_interleaved_field_store(
                    &statement,
                    &ts,
                    &mut cs,
                    current_body,
                    template_effects,
                )?
            {
                self.deferred.push(statement);
                c.index += 1;
                continue;
            }

            self.caller_eval
                .execute(&statement, &mut cs, Some(&mut self.assigned_locals))?;
            if self.body_effects(&cs) > template_effects {
                return Ok(self.fail_b("调用方多出副作用"));
            }
            c.index += 1;
        }

        let caller_terminator = self.caller_blocks[&c.block].statements[c.index as usize].clone();
        if !self.sync_effects(&ts, &cs, matched, template_effects) {
            return Ok(false);
        }

        match &template_terminator.kind {
            SemanticStatementKind::Return { .. } => Ok(self.fail_b("模板返回处调用方不在出口")),
            SemanticStatementKind::Throw { .. } => {
                if !matches!(caller_terminator.kind, SemanticStatementKind::Throw { .. }) {
                    return Ok(self.fail_b("模板抛出处调用方不抛出"));
                }
                if SyntheticNoreturn::is_terminator(&template_terminator)
                    && SyntheticNoreturn::is_terminator(&caller_terminator)
                {
                    self.paths.push((ts, cs));
                    return Ok(true);
                }
                Ok(self.fail_b("v1 只认已证不返回调用之后的合成抛出"))
            }
            SemanticStatementKind::ConditionalBranch {
                condition: t_condition,
                true_block: t_true,
                false_block: t_false,
            } => {
                let (t_condition, t_true, t_false) = (t_condition.clone(), *t_true, *t_false);
                let Some((c_condition, c_true, c_false)) = caller_branch_fields(&caller_terminator)
                else {
                    return Ok(self.fail_b("分支形状不同"));
                };
                let condition_t = self.template_eval.eval(&t_condition, &mut ts)?;
                let condition_c = self.caller_eval.eval(&c_condition, &mut cs)?;
                if ts.effects.len() as i32 != template_effects
                    || self.body_effects(&cs) != template_effects
                {
                    return Ok(self.fail_b("分支条件里有副作用"));
                }
                self.progress += 1;
                let snapshot = self.bindings.clone();
                let (caller_true, caller_false) =
                    if self.unify(&condition_t, &condition_c, &ts, &cs) {
                        (c_true, c_false)
                    } else {
                        self.restore_bindings(&snapshot);
                        match negate(&condition_c) {
                            Some(negated) if self.unify(&condition_t, &negated, &ts, &cs) => {
                                (c_false, c_true)
                            }
                            _ => {
                                let reason = format!(
                                    "分支条件不同：{} ≠ {}",
                                    self.canon_template(&condition_t, &ts, &cs),
                                    self.canon_caller(&condition_c, &cs)
                                );
                                return Ok(self.fail_b(&reason));
                            }
                        }
                    };
                if !self.walk(
                    TemplatePos {
                        block: t_true,
                        index: 0,
                    },
                    CallerPos {
                        block: caller_true,
                        index: 0,
                        entered: false,
                    },
                    ts.clone(),
                    cs.clone(),
                    template_effects,
                )? {
                    return Ok(false);
                }
                self.walk(
                    TemplatePos {
                        block: t_false,
                        index: 0,
                    },
                    CallerPos {
                        block: caller_false,
                        index: 0,
                        entered: false,
                    },
                    ts,
                    cs,
                    template_effects,
                )
            }
            _ => {
                let reason = format!(
                    "模板终结语句 {}",
                    statement_type_name(&template_terminator.kind)
                );
                Ok(self.fail_b(&reason))
            }
        }
    }

    fn body_effects(&self, caller_state: &OutlineState) -> i32 {
        caller_state.effects.len() as i32 - self.body_start()
    }

    /// 回溯点：一条特化臂没对上时，比对状态整组退回去再试另一臂。直线出口不在其中：特化只发生在按形参分支的模板里，
    /// 那种模板只记尾巴出口（`RecordTail`）。
    fn save_checkpoint(&self) -> Checkpoint {
        Checkpoint {
            bindings: self.bindings.clone(),
            inner: self.inner.clone(),
            assigned: self.assigned_locals.clone(),
            paths: self.paths.len(),
            exit_set: self.exit_set,
            tail: self.tail.clone(),
            tail_key: self.tail_key.clone(),
        }
    }

    fn restore_checkpoint(&mut self, checkpoint: &Checkpoint) {
        self.restore_bindings(&checkpoint.bindings);
        self.inner = checkpoint.inner.clone();
        self.assigned_locals = checkpoint.assigned.clone();
        self.paths.truncate(checkpoint.paths);
        self.exit_set = checkpoint.exit_set;
        self.tail = checkpoint.tail.clone();
        self.tail_key = checkpoint.tail_key.clone();
    }

    fn enter_block(&mut self, block: i32) -> bool {
        if block == self.entry || !self.caller_blocks.contains_key(&block) {
            return self.fail_b("区域回到入口或目标缺失");
        }
        if self.inner.insert(block) && self.inner.len() > MAX_REGION_BLOCKS {
            return self.fail_b("区域块数超限");
        }
        true
    }

    /// 穿过只有 goto 的空块；落到只有 `return;` 的块时出口就是返回。
    fn resolve_exit(&self, block: i32) -> SemanticStatement {
        let mut visited: IndexSet<i32> = IndexSet::new();
        let mut current = block;
        while visited.insert(current) {
            let Some(found) = self.caller_blocks.get(&current) else {
                break;
            };
            if found.statements.len() == 1
                && let SemanticStatementKind::Branch { target_block } = found.statements[0].kind
            {
                current = target_block;
                continue;
            }
            if found.statements.len() == 1
                && matches!(
                    &found.statements[0].kind,
                    SemanticStatementKind::Return { value: None }
                )
            {
                return found.statements[0].clone();
            }
            break;
        }
        SemanticStatement::new(
            SemanticStatementKind::Branch {
                target_block: current,
            },
            EvidenceSet::empty(),
        )
    }

    /// 出口尾巴：模板返回时调用方本臂剩下的语句（以 goto / return 收尾）。各路径的尾巴必须逐句相同，
    /// 写回后它们原样接在调用之后。只剩一条 goto 时穿过空块归一。
    fn record_tail(
        &mut self,
        statements: &[SemanticStatement],
        ts: &OutlineState,
        cs: &OutlineState,
    ) -> bool {
        if statements.is_empty()
            || !matches!(
                statements.last().unwrap().kind,
                SemanticStatementKind::Branch { .. } | SemanticStatementKind::Return { .. }
            )
        {
            return self.fail_b("出口尾巴不以 goto / return 收尾");
        }
        for statement in &statements[..statements.len() - 1] {
            if Self::is_terminator(statement) {
                return self.fail_b("出口尾巴中间有终结语句");
            }
        }
        let mut tail: Vec<SemanticStatement> = statements.to_vec();
        if let SemanticStatementKind::Branch { target_block } = tail.last().unwrap().kind {
            let resolved = self.resolve_exit(target_block);
            *tail.last_mut().unwrap() = resolved;
        }
        if self.straight_end.is_some() {
            return self.fail_b("出口形状不一致");
        }
        let key = tail
            .iter()
            .map(SemanticDump::statement)
            .collect::<Vec<_>>()
            .join("\n");
        if self.exit_set && self.tail_key.as_deref() != Some(key.as_str()) {
            return self.fail_b("各路径出口不同");
        }
        self.exit_set = true;
        self.tail = Arc::from(tail);
        self.tail_key = Some(key);
        self.paths.push((ts.clone(), cs.clone()));
        true
    }

    fn record_straight_exit(&mut self, c: CallerPos, ts: &OutlineState, cs: &OutlineState) -> bool {
        if self.exit_set {
            return self.fail_b("直线出口重复");
        }
        self.exit_set = true;
        self.straight_end = Some((c.block, c.index));
        self.paths.push((ts.clone(), cs.clone()));
        true
    }

    fn sync_effects(
        &mut self,
        ts: &OutlineState,
        cs: &OutlineState,
        matched: i32,
        count: i32,
    ) -> bool {
        if ts.effects.len() as i32 != count || self.body_effects(cs) != count {
            let reason = format!(
                "副作用条数不同（模板 {}，调用方 {}）",
                ts.effects.len(),
                self.body_effects(cs)
            );
            return self.fail_b(&reason);
        }
        let body_start = self.body_start();
        let mut index = matched;
        while index < count {
            self.progress += 1;
            let snapshot = self.bindings.clone();
            if self.unify_effect(
                &ts.effects[index as usize],
                &cs.effects[(body_start + index) as usize],
                ts,
                cs,
            ) {
                index += 1;
                continue;
            }
            self.restore_bindings(&snapshot);
            let run = Self::field_store_run(&ts.effects, index, count);
            if run >= 2 && self.unify_reordered_stores(ts, cs, index, run) {
                self.progress += run - 1;
                index += run;
                continue;
            }
            let reason = format!(
                "第 {} 条副作用不同：{} ≠ {}",
                index,
                self.describe_effect(&ts.effects[index as usize], ts, cs, true),
                self.describe_effect(&cs.effects[(body_start + index) as usize], ts, cs, false)
            );
            return self.fail_b(&reason);
        }
        true
    }

    /// 从 `start` 起连着几条写同一个根上互不相同字段的存储，值都不读内存。这样一串写的先后不影响结果：
    /// 字段互不重叠，值里没有读，谁先写都一样。clang 内联构造之后按寄存器 / `stp` 配对重排了它们
    /// （RFMaterial 的构造体按 name、density、drag… 写，内联进 RFMaterialPresets 之后成了 solidity、density、drag、name…）。
    /// 值类型字段的分量写按字段路径记（`m_input→accelerator`）：整颗写 `m_input` 之后再写它的分量（或更深的分量）重叠，这一串到此为止；
    /// 反过来的次序（先分量后整颗）在另一侧（模板或调用方）的同一串里照样断开，两侧对不上就不换先后。
    fn field_store_run(effects: &[OutlineEffect], start: i32, end: i32) -> i32 {
        if start >= end {
            return 0;
        }
        let first = &effects[start as usize];
        let (first_field, first_root, first_value) = match (&first.kind, &first.loc, &first.value) {
            (OutlineEffectKind::Store, Some(OutlineLoc::Field { field, root }), Some(value)) => {
                (field.clone(), (**root).clone(), value)
            }
            _ => return 0,
        };
        if reads_memory(first_value) {
            return 0;
        }
        let mut fields: IndexSet<Arc<str>> = IndexSet::new();
        fields.insert(first_field);
        let mut length = 1;
        while start + length < end {
            let next = &effects[(start + length) as usize];
            let (next_field, next_value) = match (&next.kind, &next.loc, &next.value) {
                (
                    OutlineEffectKind::Store,
                    Some(OutlineLoc::Field { field, root }),
                    Some(value),
                ) if sym_eq(root, &first_root) => (field.clone(), value),
                _ => break,
            };
            if reads_memory(next_value) {
                break;
            }
            if fields
                .iter()
                .any(|field| next_field.starts_with(&format!("{}→", field)))
            {
                break;
            }
            if !fields.insert(next_field) {
                break;
            }
            length += 1;
        }
        length
    }

    /// 模板的一串字段写与调用方同位置、同条数的一串按字段配对：字段集合相同，同字段的那两条逐条合一。
    fn unify_reordered_stores(
        &mut self,
        ts: &OutlineState,
        cs: &OutlineState,
        start: i32,
        run: i32,
    ) -> bool {
        let caller_start = self.body_start() + start;
        if Self::field_store_run(&cs.effects, caller_start, caller_start + run) != run {
            return false;
        }
        let snapshot = self.bindings.clone();
        for offset in 0..run {
            let template = &ts.effects[(start + offset) as usize];
            let Some(OutlineLoc::Field { field, .. }) = &template.loc else {
                self.restore_bindings(&snapshot);
                return false;
            };
            let field = field.clone();
            let partner = cs.effects[(caller_start as usize)..(caller_start + run) as usize]
                .iter()
                .find(|effect| match &effect.loc {
                    Some(OutlineLoc::Field { field: f, .. }) => f == &field,
                    _ => false,
                });
            match partner {
                Some(partner) if self.unify_effect(template, partner, ts, cs) => {}
                _ => {
                    self.restore_bindings(&snapshot);
                    return false;
                }
            }
        }
        true
    }

    fn unify_effect(
        &mut self,
        t: &OutlineEffect,
        c: &OutlineEffect,
        ts: &OutlineState,
        cs: &OutlineState,
    ) -> bool {
        if t.kind != c.kind || t.synthetic != c.synthetic {
            return false;
        }
        match t.kind {
            OutlineEffectKind::Store => match (&t.loc, &c.loc, &t.value, &c.value) {
                (Some(tloc), Some(cloc), Some(tvalue), Some(cvalue)) => {
                    self.unify_loc(tloc, cloc, ts, cs) && self.unify(tvalue, cvalue, ts, cs)
                }
                _ => false,
            },
            OutlineEffectKind::Call | OutlineEffectKind::Allocate => {
                if t.method != c.method
                    || t.dispatch != c.dispatch
                    || t.receiver.is_none() != c.receiver.is_none()
                    || t.args.len() != c.args.len()
                {
                    return false;
                }
                if let (Some(trecv), Some(crecv)) = (&t.receiver, &c.receiver)
                    && !self.unify(trecv, crecv, ts, cs)
                {
                    return false;
                }
                for index in 0..t.args.len() {
                    if !self.unify(&t.args[index], &c.args[index], ts, cs) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    // ---- 合一 ----

    fn restore_bindings(&mut self, snapshot: &IndexMap<i32, OutlineSym>) -> bool {
        self.bindings = snapshot.clone();
        true
    }

    /// 让模板的条件取 `value`：条件只由形参与常量组成（`p`、`!p`、`p == 常量`、`p != 常量`）。
    /// 已绑定成常量的形参直接算；没绑定的形参绑成使条件成立的那个常量——值唯一时才行（bool 形参两臂都唯一，
    /// 整数形参只有「等于」那一臂唯一）。条件里有读、调用、区域外的值时不由形参决定，返回 false。
    fn decide(&mut self, condition: &OutlineSym, value: bool) -> bool {
        match condition {
            OutlineSym::Param(index) => {
                let index = *index;
                match self.bindings.get(&index).cloned() {
                    Some(OutlineSym::Const { value: bound, .. }) => const_is_true(&bound) == value,
                    Some(_) => false,
                    None => {
                        self.is_boolean_parameter(index)
                            && self.bind(index, ConstValue::Bool(value))
                    }
                }
            }
            OutlineSym::Op { key, args, .. } if key.starts_with("u!|") && args.len() == 1 => {
                self.decide(&args[0].clone(), !value)
            }
            OutlineSym::Op { key, args, .. }
                if (key.starts_with("b==|") || key.starts_with("b!=|")) && args.len() == 2 =>
            {
                let (parameter, constant) = match (&args[0], &args[1]) {
                    (OutlineSym::Param(p), OutlineSym::Const { value: c, .. }) => {
                        (Some(*p), Some(c.clone()))
                    }
                    (OutlineSym::Const { value: c, .. }, OutlineSym::Param(p)) => {
                        (Some(*p), Some(c.clone()))
                    }
                    _ => (None, None),
                };
                let (Some(parameter), Some(constant)) = (parameter, constant) else {
                    return false;
                };
                // 形参要等于这个常量（== 取真、!= 取假）还是不等于。
                let equal = key.starts_with("b==|") == value;
                if let Some(compared) = self.bindings.get(&parameter).cloned() {
                    return matches!(&compared, OutlineSym::Const{value: v, ..} if (OutlineConstants::key(v)==OutlineConstants::key(&constant)) == equal);
                }
                if equal {
                    return self.bind(parameter, constant);
                }
                // 不等于某个值只对 bool 形参唯一：不等于 0 就是 true，不等于 1 就是 false。
                self.is_boolean_parameter(parameter)
                    && self.bind(
                        parameter,
                        ConstValue::Bool(OutlineConstants::key(&constant) == "i:0"),
                    )
            }
            _ => false,
        }
    }

    fn is_boolean_parameter(&self, index: i32) -> bool {
        let Some(parameter) = self.template_parameters.iter().find(
            |p| matches!(&p.kind, SemanticExpressionKind::Parameter{index: i, ..} if *i == index),
        ) else {
            return false;
        };
        match &parameter.ty {
            TypeConstraint::Integer { width: 1, .. } => true,
            TypeConstraint::ManagedValue { ty, .. } => {
                ty.name.as_ref() == "Boolean" && ty.namespace.as_ref() == "System"
            }
            _ => false,
        }
    }

    /// 形参特化成常量：写回时它就是那个常量实参（类型取形参自己的）。
    fn bind(&mut self, index: i32, value: ConstValue) -> bool {
        let Some(parameter) = self.template_parameters.iter().find(
            |p| matches!(&p.kind, SemanticExpressionKind::Parameter{index: i, ..} if *i == index),
        ) else {
            return false;
        };
        let origin = Arc::new(SemanticExpression::constant(
            value.clone(),
            parameter.ty.clone(),
            parameter.evidence.clone(),
        ));
        self.bindings
            .insert(index, OutlineSym::Const { value, origin });
        true
    }

    fn unify(
        &mut self,
        t: &OutlineSym,
        c: &OutlineSym,
        ts: &OutlineState,
        cs: &OutlineState,
    ) -> bool {
        if !self.has_unbound_parameter(t) {
            return self.canon_template(t, ts, cs) == self.canon_caller(c, cs);
        }
        match t {
            OutlineSym::Param(index) => {
                if !self.bindable(c, cs) {
                    return false;
                }
                self.bindings.insert(*index, c.clone());
                true
            }
            OutlineSym::Op { key, args, .. } => {
                let snapshot = self.bindings.clone();
                if let OutlineSym::Op {
                    key: ckey,
                    args: cargs,
                    ..
                } = c
                    && key == ckey
                    && args.len() == cargs.len()
                {
                    let swapped: Vec<OutlineSym> = if args.len() == 2 {
                        vec![args[1].clone(), args[0].clone()]
                    } else {
                        Vec::new()
                    };
                    if self.unify_all(args, cargs, ts, cs)
                        || (self.restore_bindings(&snapshot)
                            && args.len() == 2
                            && is_commutative(key)
                            && self.unify_all(&swapped, cargs, ts, cs))
                    {
                        return true;
                    }
                    self.restore_bindings(&snapshot);
                }

                // 实参是常量时 clang 把数学运算也折掉了（`SetHeight(2f)`：`_height = MathF.Max(height, 0f)` 成了 `_height = 2f`）：形参取这个常量，算出来还是它就对得上。
                if let OutlineSym::Const { value: folded, .. } = c
                    && let Some(folded_parameter) = self.folded_math_parameter(t, folded)
                    && self.bindable(c, cs)
                {
                    self.bindings.insert(folded_parameter, c.clone());
                    return true;
                }

                // 实参是常量时 clang 把选择折掉了，调用方只剩一臂：挑那一臂，条件里的形参随之特化成常量。
                // 真臂是形参时它什么值都对得上，放到后面试：`on ? handler : null` 对上 null 先当作 on = false。
                if key.as_ref() == SELECT_KEY && args.len() == 3 {
                    let arms: [bool; 2] = if matches!(args[1], OutlineSym::Param(_)) {
                        [false, true]
                    } else {
                        [true, false]
                    };
                    for arm in arms {
                        let chosen = if arm { &args[1] } else { &args[2] };
                        let chosen = chosen.clone();
                        if self.decide(&args[0].clone(), arm) && self.unify(&chosen, c, ts, cs) {
                            return true;
                        }
                        self.restore_bindings(&snapshot);
                    }
                }
                false
            }
            OutlineSym::Load { loc, time, .. } => match c {
                OutlineSym::Load {
                    loc: cloc,
                    time: ctime,
                    ..
                } => {
                    self.unify_loc(loc, cloc, ts, cs)
                        && Self::template_clobber(loc, *time, ts)
                            == self.caller_clobber(cloc, *ctime, cs)
                }
                _ => false,
            },
            OutlineSym::Pure {
                method,
                receiver,
                args,
                footprint,
                time,
                ..
            } => {
                let OutlineSym::Pure {
                    method: cmethod,
                    receiver: creceiver,
                    args: cargs,
                    footprint: cfootprint,
                    time: ctime,
                    ..
                } = c
                else {
                    return false;
                };
                if method != cmethod
                    || receiver.is_none() != creceiver.is_none()
                    || args.len() != cargs.len()
                {
                    return false;
                }
                if let (Some(trecv), Some(crecv)) = (receiver, creceiver)
                    && !self.unify(trecv, crecv, ts, cs)
                {
                    return false;
                }
                self.unify_all(args, cargs, ts, cs)
                    && Self::template_footprint_clobber(footprint, *time, receiver.as_deref(), ts)
                        == self.caller_footprint_clobber(
                            cfootprint,
                            *ctime,
                            creceiver.as_deref(),
                            cs,
                        )
            }
            OutlineSym::Project { value, field, .. } => match c {
                OutlineSym::Project {
                    value: cvalue,
                    field: cfield,
                    ..
                } => field == cfield && self.unify(value, cvalue, ts, cs),
                _ => false,
            },
            OutlineSym::Length { array, .. } => match c {
                OutlineSym::Length { array: carray, .. } => self.unify(array, carray, ts, cs),
                _ => false,
            },
            _ => false,
        }
    }

    /// 取上界 / 下界的数学运算里那个还没绑定的形参，前提是它取 `result` 时运算结果就是它自己。
    fn folded_math_parameter(&self, op: &OutlineSym, result: &ConstValue) -> Option<i32> {
        if !matches!(result, ConstValue::F32(_) | ConstValue::F64(_)) {
            return None;
        }
        let OutlineSym::Op { key, args, .. } = op else {
            return None;
        };
        if args.len() != 2 {
            return None;
        }
        let (parameter, bound) = match (&args[0], &args[1]) {
            (OutlineSym::Param(p), OutlineSym::Const { value: b, .. }) => {
                (Some(*p), Some(b.clone()))
            }
            (OutlineSym::Const { value: b, .. }, OutlineSym::Param(p)) => {
                (Some(*p), Some(b.clone()))
            }
            _ => (None, None),
        };
        let (parameter, bound) = (parameter?, bound?);
        // NOTE(port): C# 判 `bound.Value is float or double or int or long`；
        // Rust ConstValue 按宽度分 variant，整数各宽度都对应这里的 int/long 值。
        if self.bindings.contains_key(&parameter)
            || !matches!(
                bound,
                ConstValue::F32(_)
                    | ConstValue::F64(_)
                    | ConstValue::I8(_)
                    | ConstValue::I16(_)
                    | ConstValue::I32(_)
                    | ConstValue::I64(_)
                    | ConstValue::U8(_)
                    | ConstValue::U16(_)
                    | ConstValue::U32(_)
                    | ConstValue::U64(_)
            )
        {
            return None;
        }
        let value = const_to_double(result);
        let limit = const_to_double(&bound);
        if (key.starts_with("m?:math::Max`") && value >= limit)
            || (key.starts_with("m?:math::Min`") && value <= limit)
        {
            Some(parameter)
        } else {
            None
        }
    }

    fn unify_all(
        &mut self,
        t: &[OutlineSym],
        c: &[OutlineSym],
        ts: &OutlineState,
        cs: &OutlineState,
    ) -> bool {
        if t.len() != c.len() {
            return false;
        }
        for index in 0..t.len() {
            if !self.unify(&t[index], &c[index], ts, cs) {
                return false;
            }
        }
        true
    }

    fn unify_loc(
        &mut self,
        t: &OutlineLoc,
        c: &OutlineLoc,
        ts: &OutlineState,
        cs: &OutlineState,
    ) -> bool {
        match (t, c) {
            (
                OutlineLoc::Field {
                    field: tf,
                    root: troot,
                },
                OutlineLoc::Field {
                    field: cf,
                    root: croot,
                },
            ) => tf == cf && self.unify(troot, croot, ts, cs),
            (OutlineLoc::StaticField(tf), OutlineLoc::StaticField(cf)) => tf == cf,
            (
                OutlineLoc::Element {
                    array: tarray,
                    indices: tindices,
                },
                OutlineLoc::Element {
                    array: carray,
                    indices: cindices,
                },
            ) => {
                tindices.len() == cindices.len()
                    && self.unify(tarray, carray, ts, cs)
                    && tindices
                        .iter()
                        .zip(cindices.iter())
                        .all(|(a, b)| self.unify(a, b, ts, cs))
            }
            _ => false,
        }
    }

    fn has_unbound_parameter(&self, sym: &OutlineSym) -> bool {
        match sym {
            OutlineSym::Param(index) => !self.bindings.contains_key(index),
            OutlineSym::Op { args, .. } => args.iter().any(|a| self.has_unbound_parameter(a)),
            OutlineSym::Load { loc, .. } => self.has_unbound_parameter_loc(loc),
            OutlineSym::Pure { receiver, args, .. } => {
                receiver
                    .as_ref()
                    .map(|r| self.has_unbound_parameter(r))
                    .unwrap_or(false)
                    || args.iter().any(|a| self.has_unbound_parameter(a))
            }
            OutlineSym::Project { value, .. } => self.has_unbound_parameter(value),
            OutlineSym::Length { array, .. } => self.has_unbound_parameter(array),
            _ => false,
        }
    }

    fn has_unbound_parameter_loc(&self, loc: &OutlineLoc) -> bool {
        match loc {
            OutlineLoc::Field { root, .. } => self.has_unbound_parameter(root),
            OutlineLoc::Element { array, indices } => {
                self.has_unbound_parameter(array)
                    || indices.iter().any(|i| self.has_unbound_parameter(i))
            }
            _ => false,
        }
    }

    /// 能绑给形参的调用方值：只依赖区域开始之前的状态（区域前的局部 / 形参 / 常量、
    /// 读之后没被区域里的副作用改过），或是作为实参求值的那几条前导调用的结果。
    fn bindable(&self, sym: &OutlineSym, cs: &OutlineState) -> bool {
        match sym {
            OutlineSym::Atom { .. } | OutlineSym::Const { .. } => true,
            OutlineSym::Op { args, .. } => args.iter().all(|a| self.bindable(a, cs)),
            OutlineSym::Load { loc, time, .. } => {
                self.caller_clobber(loc, *time, cs) == "-1" && self.bindable_loc(loc, cs)
            }
            OutlineSym::Pure {
                receiver,
                args,
                footprint,
                time,
                ..
            } => {
                self.caller_footprint_clobber(footprint, *time, receiver.as_deref(), cs) == "-1"
                    && receiver
                        .as_ref()
                        .map(|r| self.bindable(r, cs))
                        .unwrap_or(true)
                    && args.iter().all(|a| self.bindable(a, cs))
            }
            OutlineSym::Project { value, .. } => self.bindable(value, cs),
            OutlineSym::Length { array, .. } => self.bindable(array, cs),
            OutlineSym::Result { effect, .. } => *effect < self.body_start(),
            _ => false,
        }
    }

    fn bindable_loc(&self, loc: &OutlineLoc, cs: &OutlineState) -> bool {
        match loc {
            OutlineLoc::Field { root, .. } => self.bindable(root, cs),
            OutlineLoc::Element { array, indices } => {
                self.bindable(array, cs) && indices.iter().all(|i| self.bindable(i, cs))
            }
            _ => true,
        }
    }

    // ---- 归一：读 / 纯读取器的值由“最后一次可能别名的副作用”决定 ----

    fn may_alias_loc(effect: &OutlineEffect, loc: &OutlineLoc) -> bool {
        if let Some(fresh) = &effect.fresh_root {
            return match loc {
                OutlineLoc::Field { root, .. } => sym_eq(root, fresh),
                OutlineLoc::Element { array, .. } => sym_eq(array, fresh),
                _ => false,
            };
        }
        match effect.kind {
            OutlineEffectKind::Call => true,
            OutlineEffectKind::Store => match (&effect.loc, loc) {
                (Some(OutlineLoc::Field { field: a, .. }), OutlineLoc::Field { field: b, .. }) => {
                    a == b
                }
                (Some(OutlineLoc::StaticField(a)), OutlineLoc::StaticField(b)) => a == b,
                (Some(OutlineLoc::Element { .. }), OutlineLoc::Element { .. }) => true,
                _ => false,
            },
            _ => false,
        }
    }

    fn may_alias_footprint(
        effect: &OutlineEffect,
        footprint: &[Arc<str>],
        receiver: Option<&OutlineSym>,
    ) -> bool {
        if let Some(fresh) = &effect.fresh_root {
            return receiver.map(|r| sym_eq(r, fresh)).unwrap_or(true);
        }
        match effect.kind {
            OutlineEffectKind::Call => true,
            OutlineEffectKind::Store => {
                footprint.iter().any(|f| f.as_ref() == EVERYWHERE_IDENTITY)
                    || match &effect.loc {
                        Some(OutlineLoc::Field { field, .. })
                        | Some(OutlineLoc::StaticField(field)) => {
                            footprint.iter().any(|f| f == field)
                        }
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn last_alias(
        effects: &[OutlineEffect],
        time: i32,
        alias: &dyn Fn(&OutlineEffect) -> bool,
    ) -> i32 {
        let mut index = std::cmp::min(time, effects.len() as i32) - 1;
        while index >= 0 {
            if alias(&effects[index as usize]) {
                return index;
            }
            index -= 1;
        }
        -1
    }

    fn template_clobber(loc: &OutlineLoc, time: i32, ts: &OutlineState) -> String {
        Self::last_alias(&ts.effects, time, &|effect| {
            Self::may_alias_loc(effect, loc)
        })
        .to_string()
    }

    fn template_footprint_clobber(
        footprint: &[Arc<str>],
        time: i32,
        receiver: Option<&OutlineSym>,
        ts: &OutlineState,
    ) -> String {
        Self::last_alias(&ts.effects, time, &|effect| {
            Self::may_alias_footprint(effect, footprint, receiver)
        })
        .to_string()
    }

    fn caller_clobber(&self, loc: &OutlineLoc, time: i32, cs: &OutlineState) -> String {
        self.normalize_caller(time, cs, &|effect| Self::may_alias_loc(effect, loc))
    }

    fn caller_footprint_clobber(
        &self,
        footprint: &[Arc<str>],
        time: i32,
        receiver: Option<&OutlineSym>,
        cs: &OutlineState,
    ) -> String {
        self.normalize_caller(time, cs, &|effect| {
            Self::may_alias_footprint(effect, footprint, receiver)
        })
    }

    /// 调用方的读按函数体起点（前导实参求值之后）归一：最后一次别名写在体内就记体内序号，
    /// 在体前就是 -1；体前发生的读若在它与体起点之间被别名写过，值已经不是体起点的值，记成不可比。
    fn normalize_caller(
        &self,
        time: i32,
        cs: &OutlineState,
        alias: &dyn Fn(&OutlineEffect) -> bool,
    ) -> String {
        let body_start = self.body_start();
        let last = Self::last_alias(&cs.effects, time, alias);
        if last >= body_start {
            return (last - body_start).to_string();
        }
        if time < body_start {
            let mut index = time;
            while index < body_start && index < cs.effects.len() as i32 {
                if alias(&cs.effects[index as usize]) {
                    return format!("x{}", time);
                }
                index += 1;
            }
        }
        "-1".to_string()
    }

    // ---- 规范串：参数都绑定之后按串比较 ----

    fn canon_template(&self, sym: &OutlineSym, ts: &OutlineState, cs: &OutlineState) -> String {
        match sym {
            OutlineSym::Param(index) => match self.bindings.get(index) {
                Some(bound) => self.canon_caller(bound, cs),
                None => format!("?p{}", index),
            },
            OutlineSym::Const { value, .. } => format!("c:{}", OutlineConstants::key(value)),
            // 条件已定成常量（形参特化成了常量）的选择就是那一臂。
            OutlineSym::Op { key, args, .. } if key.as_ref() == SELECT_KEY && args.len() == 3 => {
                let other = self.canon_template(&args[0], ts, cs);
                match other.as_str() {
                    "c:i:0" => self.canon_template(&args[2], ts, cs),
                    s if s.starts_with("c:i:") => self.canon_template(&args[1], ts, cs),
                    _ => canon_op(
                        key,
                        vec![
                            other,
                            self.canon_template(&args[1], ts, cs),
                            self.canon_template(&args[2], ts, cs),
                        ],
                    ),
                }
            }
            OutlineSym::Op { key, args, .. } => canon_op(
                key,
                args.iter()
                    .map(|a| self.canon_template(a, ts, cs))
                    .collect(),
            ),
            OutlineSym::Load { loc, time, .. } => format!(
                "l:{}@{}",
                self.canon_loc_template(loc, ts, cs),
                Self::template_clobber(loc, *time, ts)
            ),
            OutlineSym::Result { effect, .. } => format!("r:b{}", effect),
            OutlineSym::Pure {
                method,
                receiver,
                args,
                footprint,
                time,
                ..
            } => format!(
                "q:{}({};{})@{}",
                method,
                receiver
                    .as_ref()
                    .map(|r| self.canon_template(r, ts, cs))
                    .unwrap_or_else(|| "-".to_string()),
                args.iter()
                    .map(|a| self.canon_template(a, ts, cs))
                    .collect::<Vec<_>>()
                    .join(","),
                Self::template_footprint_clobber(footprint, *time, receiver.as_deref(), ts)
            ),
            OutlineSym::Project { value, field, .. } => {
                format!("j:{}({})", field, self.canon_template(value, ts, cs))
            }
            OutlineSym::Length { array, .. } => {
                format!("n:({})", self.canon_template(array, ts, cs))
            }
            _ => format!("?{}", sym_type_name(sym)),
        }
    }

    fn canon_loc_template(&self, loc: &OutlineLoc, ts: &OutlineState, cs: &OutlineState) -> String {
        match loc {
            OutlineLoc::Field { field, root } => {
                format!("F{}[{}]", field, self.canon_template(root, ts, cs))
            }
            OutlineLoc::StaticField(field) => format!("S{}", field),
            OutlineLoc::Element { array, indices } => format!(
                "E[{}][{}]",
                self.canon_template(array, ts, cs),
                indices
                    .iter()
                    .map(|i| self.canon_template(i, ts, cs))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        }
    }

    fn canon_caller(&self, sym: &OutlineSym, cs: &OutlineState) -> String {
        match sym {
            OutlineSym::Atom { key, .. } => format!("a:{}", key),
            OutlineSym::Const { value, .. } => format!("c:{}", OutlineConstants::key(value)),
            OutlineSym::Op { key, args, .. } => {
                canon_op(key, args.iter().map(|a| self.canon_caller(a, cs)).collect())
            }
            OutlineSym::Load { loc, time, .. } => format!(
                "l:{}@{}",
                self.canon_loc_caller(loc, cs),
                self.caller_clobber(loc, *time, cs)
            ),
            OutlineSym::Result { effect, .. } => {
                if *effect >= self.body_start() {
                    format!("r:b{}", effect - self.body_start())
                } else {
                    format!("r:p{}", effect)
                }
            }
            OutlineSym::Pure {
                method,
                receiver,
                args,
                footprint,
                time,
                ..
            } => format!(
                "q:{}({};{})@{}",
                method,
                receiver
                    .as_ref()
                    .map(|r| self.canon_caller(r, cs))
                    .unwrap_or_else(|| "-".to_string()),
                args.iter()
                    .map(|a| self.canon_caller(a, cs))
                    .collect::<Vec<_>>()
                    .join(","),
                self.caller_footprint_clobber(footprint, *time, receiver.as_deref(), cs)
            ),
            OutlineSym::Project { value, field, .. } => {
                format!("j:{}({})", field, self.canon_caller(value, cs))
            }
            OutlineSym::Length { array, .. } => {
                format!("n:({})", self.canon_caller(array, cs))
            }
            _ => format!("?{}", sym_type_name(sym)),
        }
    }

    fn canon_loc_caller(&self, loc: &OutlineLoc, cs: &OutlineState) -> String {
        match loc {
            OutlineLoc::Field { field, root } => {
                format!("F{}[{}]", field, self.canon_caller(root, cs))
            }
            OutlineLoc::StaticField(field) => format!("S{}", field),
            OutlineLoc::Element { array, indices } => format!(
                "E[{}][{}]",
                self.canon_caller(array, cs),
                indices
                    .iter()
                    .map(|i| self.canon_caller(i, cs))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        }
    }

    // ---- 区域之后的检查 ----

    /// 潜在 NRE 的位置：每个可能为 null 的根值，第一次解引用之前已有的体内副作用条数两侧必须相同。
    /// 写回的接收者由调用点先做空检查（callvirt），所以调用方必须在体内任何副作用之前就解引用过它。
    fn check_derefs(&mut self) -> bool {
        let receiver = self.bindings.get(&-1).cloned();
        // NOTE(port): 失败原因先记下、跳出路径循环后再写回 `reason`，
        // 避免遍历 `paths` 借用期间调用 `&mut self` 的 `fail_b`。
        let mut failure: Option<String> = None;
        'paths: for (ts, cs) in &self.paths {
            let mut template_first: IndexMap<String, i32> = IndexMap::new();
            for (root, count) in &ts.derefs {
                if matches!(root, OutlineSym::Param(-1)) || Self::is_allocation(root, ts) {
                    continue;
                }
                template_first
                    .entry(self.canon_template(root, ts, cs))
                    .or_insert(*count);
            }

            // 前导实参求值里的解引用由写回后的实参表达式按同样顺序重现，不参与比较；
            // 绑定值内部（接收者链上的纯读取 / 字段读）在体内第一条副作用之前的解引用同理。
            let binding_derefs = self.binding_derefs(cs);
            let body_start = self.body_start();
            let mut caller_first: IndexMap<String, i32> = IndexMap::new();
            for (root, count) in &cs.derefs {
                if *count < body_start || self.known_non_null(root) || Self::is_allocation(root, cs)
                {
                    continue;
                }
                caller_first
                    .entry(self.canon_caller(root, cs))
                    .or_insert(count - body_start);
            }

            for key in &binding_derefs {
                if caller_first.get(key) == Some(&0) {
                    caller_first.shift_remove(key);
                }
            }

            let mut receiver_key: Option<String> = None;
            if let Some(receiver) = &receiver
                && !self.known_non_null(receiver)
            {
                let key = self.canon_caller(receiver, cs);
                // 体开头的几次静态只读调用（`Time.time`：不写托管对象、不抛）被 clang 提到了接收者的空检查前面：
                // 先读后判空和先判空后读看不出差别，空检查算在它们之前（CharacterCombat.RegisterAnimatedAbilityBegin 的 `lastAttackBegin = Time.time`）。
                let mut quiet = 0;
                while body_start + quiet < cs.effects.len() as i32 {
                    let effect = &cs.effects[(body_start + quiet) as usize];
                    let is_quiet = effect.kind == OutlineEffectKind::Call
                        && matches!(&effect.origin, Some(origin)
                            if matches!(&origin.kind, SemanticExpressionKind::Call{receiver: None, ..})
                                && (KnownPureCalls::is_read_only(origin)
                                    || KnownPureCalls::is_pure(origin)));
                    if !is_quiet {
                        break;
                    }
                    quiet += 1;
                }
                let early = cs.derefs.iter().any(|(root, count)| {
                    *count >= self.region_start
                        && *count <= body_start + quiet
                        && self.canon_caller(root, cs) == key
                });
                if !early && !self.prefix_dereferences(&key, cs) {
                    failure = Some("接收者的空检查不在体内副作用之前".to_string());
                    break 'paths;
                }
                receiver_key = Some(key);
            }

            let mut keys: Vec<String> = template_first.keys().cloned().collect();
            for key in caller_first.keys() {
                if !keys.contains(key) {
                    keys.push(key.clone());
                }
            }
            for key in &keys {
                if receiver_key.as_deref() == Some(key.as_str()) {
                    continue;
                }
                match (template_first.get(key), caller_first.get(key)) {
                    (Some(t), Some(c)) if t == c => {}
                    _ => {
                        failure = Some(format!("潜在空引用的位置不同：{}", key));
                        break 'paths;
                    }
                }
            }
        }
        match failure {
            Some(reason) => self.fail_b(&reason),
            None => true,
        }
    }

    /// 绑定值求值时会解引用的根（纯读取的接收者、字段读的对象、数组）。
    fn binding_derefs(&self, cs: &OutlineState) -> IndexSet<String> {
        fn visit(
            matcher: &OutlineMatcher,
            sym: &OutlineSym,
            cs: &OutlineState,
            keys: &mut IndexSet<String>,
        ) {
            match sym {
                OutlineSym::Op { args, .. } => {
                    for arg in args.iter() {
                        visit(matcher, arg, cs, keys);
                    }
                }
                OutlineSym::Load {
                    loc: OutlineLoc::Field { root, .. },
                    ..
                } => {
                    keys.insert(matcher.canon_caller(root, cs));
                    visit(matcher, root, cs, keys);
                }
                OutlineSym::Load {
                    loc: OutlineLoc::Element { array, indices },
                    ..
                } => {
                    keys.insert(matcher.canon_caller(array, cs));
                    visit(matcher, array, cs, keys);
                    for idx in indices.iter() {
                        visit(matcher, idx, cs, keys);
                    }
                }
                OutlineSym::Pure { receiver, args, .. } => {
                    if let Some(receiver) = receiver {
                        keys.insert(matcher.canon_caller(receiver, cs));
                        visit(matcher, receiver, cs, keys);
                    }
                    for arg in args.iter() {
                        visit(matcher, arg, cs, keys);
                    }
                }
                OutlineSym::Project { value, .. } => visit(matcher, value, cs, keys),
                OutlineSym::Length { array, .. } => {
                    keys.insert(matcher.canon_caller(array, cs));
                    visit(matcher, array, cs, keys);
                }
                _ => {}
            }
        }
        let mut keys: IndexSet<String> = IndexSet::new();
        for bound in self.bindings.values() {
            visit(self, bound, cs, &mut keys);
        }
        keys
    }

    /// 接收者在区域前缀里就被解引用过、其后再没有副作用：调用点的空检查已经发生过。
    fn prefix_dereferences(&self, receiver_key: &str, cs: &OutlineState) -> bool {
        self.region_start == self.body_start()
            && cs.derefs.iter().any(|(root, count)| {
                *count == self.region_start && self.canon_caller(root, cs) == receiver_key
            })
    }

    /// this，或在区域起点处必非空的局部（块入口值、前缀里最后一次定义——含不透明的定义、失效读的快照）。
    /// 前缀里被换掉之前抄走的旧值不必在这里排除：它一旦绑到写回调用上，物化时就因 `HoldsAtRegionStart` 不成立而整次放弃。
    fn known_non_null(&self, sym: &OutlineSym) -> bool {
        match sym {
            OutlineSym::Atom { origin, .. } => match &origin.kind {
                SemanticExpressionKind::Parameter { index: -1, .. } => true,
                SemanticExpressionKind::Local { id, .. } => self.non_null.contains(id),
                _ => false,
            },
            _ => false,
        }
    }

    /// 原子就是这个局部在区域起点（写回的调用处）的值：前缀里写过它时（区域起点的局部表里有它）就是那时的最后一个值（同一个对象），
    /// 前缀没写过时是块入口值。前缀里写过的局部都在那张表里（不能代入的定义换成「@位置」原子、失效的读换成前缀快照）。
    fn holds_at_region_start(&self, atom: &OutlineSym, local: i32) -> bool {
        match &self.entry_locals {
            None => true,
            Some(current) => match current.get(&local) {
                None => true,
                // NOTE(port): C# ReferenceEquals；Rust 克隆值后以结构相等代之（见文件头）。
                Some(latest) => sym_eq(latest, atom),
            },
        }
    }

    /// 分配的结果不会是 null。
    fn is_allocation(sym: &OutlineSym, state: &OutlineState) -> bool {
        match sym {
            OutlineSym::Result { effect, .. } => {
                *effect >= 0
                    && *effect < state.effects.len() as i32
                    && state.effects[*effect as usize].kind == OutlineEffectKind::Allocate
            }
            _ => false,
        }
    }

    fn materialize_match(&mut self) -> Option<OutlineMatch> {
        // 每条路径的调用方状态在区域起点之前是同一份，取哪条都一样。
        let cs_state = self.paths[0].1.clone();
        let missing_prefix = self
            .paths
            .iter()
            .any(|(_, other)| (other.effects.len() as i32) < self.body_start());
        if missing_prefix {
            return self.fail("路径缺少前导实参求值");
        }

        let mut materializer = OutlineMaterializer {
            owner: self,
            cs: &cs_state,
            next_argument_effect: self.region_start,
            reason: Arc::from(""),
        };
        *self.mat_next_argument_effect.borrow_mut() = self.region_start;

        let mut receiver: Option<Arc<SemanticExpression>> = None;
        if !self.template_is_static {
            let Some(self_sym) = self.bindings.get(&-1).cloned() else {
                return self.fail("this 没有绑定");
            };
            receiver = materializer.materialize(&self_sym);
            if receiver.is_none() {
                let reason = materializer.reason.clone();
                *self.mat_next_argument_effect.borrow_mut() = materializer.next_argument_effect;
                *self.mat_reason.borrow_mut() = reason.clone();
                let fail_reason = format!("接收者写不回：{}", reason);
                return self.fail(&fail_reason);
            }
        }

        let mut parameters: Vec<Arc<SemanticExpression>> = self
            .template_parameters
            .iter()
            .filter(
                |p| matches!(&p.kind, SemanticExpressionKind::Parameter{index, ..} if *index >= 0),
            )
            .map(|p| Arc::new(p.clone()))
            .collect();
        parameters.sort_by_key(|p| match &p.kind {
            SemanticExpressionKind::Parameter { index, .. } => *index,
            _ => 0,
        });

        let mut arguments: Vec<Option<SemanticExpression>> = Vec::new();
        for parameter in &parameters {
            let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind else {
                continue;
            };
            let index = *index;
            let Some(bound) = self.bindings.get(&index).cloned() else {
                // 模板体里没用到的形参：传什么都等价，由写回方决定。
                arguments.push(None);
                continue;
            };
            match materializer.materialize(&bound) {
                Some(argument) => arguments.push(Some((*argument).clone())),
                None => {
                    let reason = materializer.reason.clone();
                    *self.mat_next_argument_effect.borrow_mut() = materializer.next_argument_effect;
                    *self.mat_reason.borrow_mut() = reason.clone();
                    let fail_reason = format!("形参 {} 写不回：{}", index, reason);
                    return self.fail(&fail_reason);
                }
            }
        }

        let next = materializer.next_argument_effect;
        *self.mat_next_argument_effect.borrow_mut() = next;
        *self.mat_reason.borrow_mut() = materializer.reason.clone();
        if next != self.body_start() {
            return self.fail("前导调用没有全部成为实参");
        }

        Some(OutlineMatch {
            entry_block: self.entry,
            start: self.start,
            inner_blocks: self.inner.clone(),
            tail: self.tail.clone(),
            straight_end: self.straight_end,
            receiver,
            arguments: Arc::from(arguments),
            deferred: Arc::from(self.deferred.clone()),
        })
    }

    /// 直线模板从 `remaining_start` 到 `template_effects` 全是对同一根互不重叠字段的纯写（值不读内存）时，
    /// 调用方插入其中的「对同一非空根的不同字段、右值不读内存且无副作用的写」与它们完全可交换。
    fn can_defer_interleaved_field_store(
        &mut self,
        statement: &SemanticStatement,
        ts: &OutlineState,
        cs: &mut OutlineState,
        remaining_start: i32,
        template_effects: i32,
    ) -> Result<bool, OutlineUnsupportedException> {
        let SemanticStatementKind::Assign { target, value: rhs } = &statement.kind else {
            return Ok(false);
        };
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver_local),
            is_static: false,
        } = &target.kind
        else {
            return Ok(false);
        };
        if !matches!(receiver_local.kind, SemanticExpressionKind::Local { .. }) {
            return Ok(false);
        }
        if Self::field_store_run(&ts.effects, remaining_start, template_effects)
            != template_effects - remaining_start
        {
            return Ok(false);
        }
        let receiver_local = (**receiver_local).clone();
        let rhs = rhs.clone();
        let key = key.clone();

        // 余下模板字段写的目标根须与已匹配的调用方首条副作用接收者同一根（保证对象已解引用 / 必非空）。
        let template_root = match &ts.effects[remaining_start as usize].loc {
            Some(OutlineLoc::Field { root, .. }) => (**root).clone(),
            _ => return Ok(false),
        };
        let mut caller_root: Option<OutlineSym> = None;
        for i in 0..remaining_start {
            let t_effect = &ts.effects[i as usize];
            let c_effect = &cs.effects[(self.body_start() + i) as usize];
            if t_effect.kind == OutlineEffectKind::Call
                && t_effect
                    .receiver
                    .as_ref()
                    .map(|r| sym_eq(r, &template_root))
                    .unwrap_or(false)
                && c_effect.kind == OutlineEffectKind::Call
            {
                caller_root = c_effect.receiver.clone();
                break;
            }
            if t_effect.kind == OutlineEffectKind::Store
                && matches!(&t_effect.loc, Some(OutlineLoc::Field{root, ..}) if sym_eq(root, &template_root))
                && c_effect.kind == OutlineEffectKind::Store
                && matches!(&c_effect.loc, Some(OutlineLoc::Field { .. }))
            {
                if let Some(OutlineLoc::Field { root, .. }) = &c_effect.loc {
                    caller_root = Some((**root).clone());
                }
                break;
            }
        }
        let Some(caller_root) = caller_root else {
            return Ok(false);
        };

        // 右值不能读内存或有副作用（仅局部、形参、常量及纯运算），且接收者就是同一非空对象根。
        if !Self::is_pure_non_memory_expression(&rhs) {
            return Ok(false);
        }
        let evaluated_receiver = self.caller_eval.eval(&receiver_local, cs)?;
        if !sym_eq(&evaluated_receiver, &caller_root) {
            return Ok(false);
        }

        let mut already_stored_in_caller: IndexSet<Arc<str>> = IndexSet::new();
        for i in 0..remaining_start {
            if let OutlineEffect {
                kind: OutlineEffectKind::Store,
                loc: Some(OutlineLoc::Field { field, root }),
                ..
            } = &cs.effects[(self.body_start() + i) as usize]
                && sym_eq(root, &caller_root)
            {
                already_stored_in_caller.insert(field.clone());
            }
        }

        let candidate_field = self.identities.field(&key);
        for i in 0..template_effects {
            let t_effect = &ts.effects[i as usize];
            if t_effect.kind != OutlineEffectKind::Store {
                continue;
            }
            let Some(OutlineLoc::Field {
                field: template_field,
                root,
            }) = &t_effect.loc
            else {
                continue;
            };
            if !sym_eq(root, &template_root) {
                continue;
            }
            if i < remaining_start && already_stored_in_caller.contains(template_field) {
                continue;
            }
            if candidate_field == *template_field
                || template_field.starts_with(&format!("{}→", candidate_field))
                || candidate_field.starts_with(&format!("{}→", template_field))
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn is_pure_non_memory_expression(expr: &SemanticExpression) -> bool {
        match &expr.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Unary { operator, operand }
                if !matches!(operator.as_ref(), "&" | "ref" | "out") =>
            {
                Self::is_pure_non_memory_expression(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
                Self::is_pure_non_memory_expression(left)
                    && Self::is_pure_non_memory_expression(right)
            }
            _ => false,
        }
    }

    fn is_terminator(statement: &SemanticStatement) -> bool {
        matches!(
            statement.kind,
            SemanticStatementKind::Branch { .. }
                | SemanticStatementKind::ConditionalBranch { .. }
                | SemanticStatementKind::Return { .. }
                | SemanticStatementKind::Throw { .. }
                | SemanticStatementKind::IndirectBranch { .. }
        )
    }

    fn describe_effect(
        &self,
        effect: &OutlineEffect,
        ts: &OutlineState,
        cs: &OutlineState,
        template: bool,
    ) -> String {
        let sym = |value: Option<&OutlineSym>| match value {
            None => "-".to_string(),
            Some(v) if template => self.canon_template(v, ts, cs),
            Some(v) => self.canon_caller(v, cs),
        };
        let loc = match &effect.loc {
            Some(OutlineLoc::Field { field, root }) => {
                format!("F{}[{}]", field, sym(Some(root)))
            }
            Some(OutlineLoc::StaticField(field)) => format!("S{}", field),
            Some(OutlineLoc::Element { array, indices }) => format!(
                "E[{}][{}]",
                sym(Some(array)),
                indices
                    .iter()
                    .map(|i| sym(Some(i)))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            None => "-".to_string(),
        };
        format!(
            "{} {} {} = {} recv={} args=({})",
            effect_kind_name(effect.kind),
            effect.method.as_deref().unwrap_or(""),
            loc,
            sym(effect.value.as_ref()),
            sym(effect.receiver.as_ref()),
            effect
                .args
                .iter()
                .map(|a| sym(Some(a)))
                .collect::<Vec<_>>()
                .join(",")
        )
    }

    pub fn describe(&self) -> String {
        let mut pairs: Vec<(&i32, &OutlineSym)> = self.bindings.iter().collect();
        pairs.sort_by_key(|(k, _)| **k);
        let mut result = String::new();
        for (key, value) in pairs {
            result.push_str(&format!("{}={} ", key, sym_type_name(value)));
        }
        result
    }
}

/// 把绑定值写回成区域起点处可求值的 IR 表达式。
struct OutlineMaterializer<'a> {
    owner: &'a OutlineMatcher,
    cs: &'a OutlineState,
    next_argument_effect: i32,
    reason: Arc<str>,
}

impl OutlineMaterializer<'_> {
    fn materialize(&mut self, sym: &OutlineSym) -> Option<Arc<SemanticExpression>> {
        // 区域前缀里已经有局部装着这个值：直接用局部。
        if !matches!(sym, OutlineSym::Atom { .. } | OutlineSym::Const { .. })
            && let Some(locals) = &self.owner.entry_locals
        {
            let mut pairs: Vec<(&i32, &OutlineSym)> = locals.iter().collect();
            pairs.sort_by_key(|(k, _)| **k);
            for (id, value) in pairs {
                // NOTE(port): C# ReferenceEquals；以结构相等代之（见文件头）。
                if sym_eq(value, sym)
                    && let Some(node) = self.local_node(*id)
                {
                    return Some(node);
                }
            }
        }

        match sym {
            OutlineSym::Atom { origin, .. } => {
                if let SemanticExpressionKind::Local { id, .. } = &origin.kind {
                    // 局部在调用点（区域起点）的值必须就是这个原子：块入口值要求前缀没改过它，
                    // 前缀里重新定义的值要求它就是起点上的最新定义。
                    if self.owner.holds_at_region_start(sym, *id) {
                        Some(origin.clone())
                    } else {
                        self.fail("局部在区域起点已不是这个值")
                    }
                } else {
                    Some(origin.clone())
                }
            }
            OutlineSym::Const { origin, .. } => Some(origin.clone()),
            OutlineSym::Op { args, origin, .. } => {
                let mut materialized: Vec<Option<Arc<SemanticExpression>>> = Vec::new();
                for arg in args.iter() {
                    materialized.push(self.materialize(arg));
                }
                if materialized.iter().any(|a| a.is_none()) {
                    return None;
                }
                let args: Vec<Arc<SemanticExpression>> =
                    materialized.into_iter().map(|a| a.unwrap()).collect();
                let mut expr = (**origin).clone();
                match &mut expr.kind {
                    SemanticExpressionKind::Binary { left, right, .. } => {
                        *left = args[0].clone();
                        *right = args[1].clone();
                    }
                    SemanticExpressionKind::Unary { operand, .. } => {
                        *operand = args[0].clone();
                    }
                    SemanticExpressionKind::NewObject { arguments, .. } => {
                        *arguments = owned_args(&args);
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                        *arguments = owned_args(&args);
                    }
                    _ => return self.fail("运算形状"),
                }
                Some(Arc::new(expr))
            }
            OutlineSym::Load { loc, time, origin } => {
                if !self.same_value_at_call_site(*time, &|effect| {
                    OutlineMatcher::may_alias_loc(effect, loc)
                }) {
                    return self.fail("读在写回点的值不同");
                }
                match (loc, &origin.kind) {
                    (OutlineLoc::StaticField(_), _) => Some(origin.clone()),
                    (OutlineLoc::Field { root, .. }, SemanticExpressionKind::Field { .. }) => {
                        let root = self.materialize(root)?;
                        let mut expr = (**origin).clone();
                        if let SemanticExpressionKind::Field { receiver, .. } = &mut expr.kind {
                            *receiver = Some(root);
                        }
                        Some(Arc::new(expr))
                    }
                    (OutlineLoc::Field { root, .. }, SemanticExpressionKind::Call { .. }) => {
                        let root = self.materialize(root)?;
                        let mut expr = (**origin).clone();
                        if let SemanticExpressionKind::Call { receiver, .. } = &mut expr.kind {
                            *receiver = Some(root);
                        }
                        Some(Arc::new(expr))
                    }
                    (
                        OutlineLoc::Element { array, indices },
                        SemanticExpressionKind::ArrayElement { .. },
                    ) => {
                        let array = self.materialize(array)?;
                        if indices.is_empty() {
                            return None;
                        }
                        let mut materialized_indices: Vec<Arc<SemanticExpression>> = Vec::new();
                        for idx in indices.iter() {
                            match self.materialize(idx) {
                                Some(mat) => materialized_indices.push(mat),
                                None => return None,
                            }
                        }
                        let mut expr = (**origin).clone();
                        if let SemanticExpressionKind::ArrayElement {
                            array: expr_array,
                            index,
                            second,
                            extra_indices,
                        } = &mut expr.kind
                        {
                            *expr_array = array;
                            *index = materialized_indices[0].clone();
                            *second = if materialized_indices.len() > 1 {
                                Some(materialized_indices[1].clone())
                            } else {
                                None
                            };
                            *extra_indices = if materialized_indices.len() > 2 {
                                owned_args(&materialized_indices[2..])
                            } else {
                                Arc::from(Vec::<SemanticExpression>::new())
                            };
                        }
                        Some(Arc::new(expr))
                    }
                    _ => self.fail("读形状"),
                }
            }
            OutlineSym::Pure {
                receiver,
                args,
                footprint,
                time,
                origin,
                ..
            } => {
                if !self.same_value_at_call_site(*time, &|effect| {
                    OutlineMatcher::may_alias_footprint(effect, footprint, receiver.as_deref())
                }) {
                    return self.fail("纯读取在写回点的值不同");
                }
                let receiver_mat = match receiver {
                    Some(r) => Some(self.materialize(r)?),
                    None => None,
                };
                let mut materialized: Vec<Option<Arc<SemanticExpression>>> = Vec::new();
                for arg in args.iter() {
                    materialized.push(self.materialize(arg));
                }
                if materialized.iter().any(|a| a.is_none()) {
                    return None;
                }
                let args: Vec<Arc<SemanticExpression>> =
                    materialized.into_iter().map(|a| a.unwrap()).collect();
                let mut expr = (**origin).clone();
                match &mut expr.kind {
                    SemanticExpressionKind::Call {
                        receiver: expr_receiver,
                        arguments,
                        ..
                    } => {
                        *expr_receiver = receiver_mat;
                        *arguments = owned_args(&args);
                    }
                    _ => return None,
                }
                Some(Arc::new(expr))
            }
            OutlineSym::Project { value, origin, .. } => {
                let value = self.materialize(value)?;
                let mut expr = (**origin).clone();
                match &mut expr.kind {
                    SemanticExpressionKind::Field { receiver, .. } => {
                        *receiver = Some(value);
                    }
                    SemanticExpressionKind::Call { receiver, .. } => {
                        *receiver = Some(value);
                    }
                    _ => return self.fail("投影形状"),
                }
                Some(Arc::new(expr))
            }
            OutlineSym::Length { array, origin } => {
                let array = self.materialize(array);
                let Some(array) = array else {
                    return None;
                };
                if !matches!(origin.kind, SemanticExpressionKind::Field { .. }) {
                    return None;
                }
                let mut expr = (**origin).clone();
                if let SemanticExpressionKind::Field { receiver, .. } = &mut expr.kind {
                    *receiver = Some(array);
                }
                Some(Arc::new(expr))
            }
            OutlineSym::Result { effect, .. }
                if *effect >= self.owner.region_start && *effect < self.owner.body_start() =>
            {
                let effect_data = self.cs.effects[*effect as usize].clone();
                let receiver = match &effect_data.receiver {
                    Some(r) => Some(self.materialize(r)?),
                    None => None,
                };
                let mut materialized: Vec<Option<Arc<SemanticExpression>>> = Vec::new();
                for arg in effect_data.args.iter() {
                    materialized.push(self.materialize(arg));
                }
                if materialized.iter().any(|a| a.is_none()) {
                    return None;
                }
                let args: Vec<Arc<SemanticExpression>> =
                    materialized.into_iter().map(|a| a.unwrap()).collect();

                // 前导调用按求值顺序一条条变成实参里的调用：顺序或次数不对就不是同一段代码。
                if *effect != self.next_argument_effect {
                    return self.fail("前导调用的求值顺序不同");
                }
                self.next_argument_effect += 1;

                let Some(origin) = &effect_data.origin else {
                    return self.fail("前导副作用形状");
                };
                let mut expr = (**origin).clone();
                match &mut expr.kind {
                    SemanticExpressionKind::Call {
                        receiver: expr_receiver,
                        arguments,
                        ..
                    } => {
                        *expr_receiver = receiver;
                        *arguments = owned_args(&args);
                    }
                    SemanticExpressionKind::NewObject { arguments, .. } => {
                        *arguments = owned_args(&args);
                    }
                    SemanticExpressionKind::NewArray { length, .. } if args.len() == 1 => {
                        *length = args[0].clone();
                    }
                    _ => return self.fail("前导副作用形状"),
                }
                Some(Arc::new(expr))
            }
            _ => self.fail("值依赖区域里的副作用"),
        }
    }

    fn fail(&mut self, reason: &str) -> Option<Arc<SemanticExpression>> {
        self.reason = Arc::from(reason);
        None
    }

    /// 原读发生在 `time`，写回后在“区域起点 + 已物化的前导调用数”处求值：两点之间不能有别名写。
    fn same_value_at_call_site(&self, time: i32, alias: &dyn Fn(&OutlineEffect) -> bool) -> bool {
        let site = self.next_argument_effect;
        let from = std::cmp::min(time, site);
        let to = std::cmp::max(time, site);
        let mut index = from;
        while index < to && index < self.cs.effects.len() as i32 {
            if alias(&self.cs.effects[index as usize]) {
                return false;
            }
            index += 1;
        }
        true
    }

    fn local_node(&self, id: i32) -> Option<Arc<SemanticExpression>> {
        let entry = &self.owner.caller_blocks[&self.owner.entry];
        for index in (0..self.owner.start).rev() {
            if let SemanticStatementKind::Assign { target, .. } =
                &entry.statements[index as usize].kind
                && let SemanticExpressionKind::Local { id: lid, .. } = &target.kind
                && *lid == id
            {
                return Some(target.clone());
            }
        }
        None
    }
}

fn allocation_effect_value(allocation: &OutlineSym) -> i32 {
    match allocation {
        OutlineSym::Result { effect, .. } => *effect,
        _ => -1,
    }
}

fn caller_branch_fields(
    statement: &SemanticStatement,
) -> Option<(Arc<SemanticExpression>, i32, i32)> {
    match &statement.kind {
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => Some((condition.clone(), *true_block, *false_block)),
        _ => None,
    }
}

fn owned_args(args: &[Arc<SemanticExpression>]) -> Arc<[SemanticExpression]> {
    Arc::from(args.iter().map(|a| (**a).clone()).collect::<Vec<_>>())
}

/// 可交换运算的操作数按规范串排序，`1 + c` 与 `c + 1` 同串。
fn canon_op(key: &str, mut parts: Vec<String>) -> String {
    if parts.len() == 2 && is_commutative(key) {
        parts.sort();
    }
    format!("o:{}({})", key, parts.join(","))
}

fn is_commutative(key: &str) -> bool {
    key.starts_with("b+|")
        || key.starts_with("b+f|")
        || key.starts_with("b*|")
        || key.starts_with("b*f|")
        || key.starts_with("b&|")
        || key.starts_with("b||")
        || key.starts_with("b^|")
        || key.starts_with("b==|")
        || key.starts_with("b!=|")
}

/// 调用方条件取反。整数比较翻成对偶运算符（操作数种类不变）；浮点比较有 NaN，只认显式 `!`。
fn negate(condition: &OutlineSym) -> Option<OutlineSym> {
    if let OutlineSym::Op { key, args, .. } = condition
        && key.starts_with("u!|")
        && args.len() == 1
    {
        return Some(args[0].clone());
    }
    let OutlineSym::Op { key, args, origin } = condition else {
        return None;
    };
    if args.len() != 2 || !key.starts_with('b') {
        return None;
    }
    let bar = key.find('|')?;
    let operation = &key[1..bar];
    let kinds = &key[bar..];
    if kinds.contains("|f") || kinds.contains("|?") {
        return None;
    }
    let inverted = match operation {
        "==" => "!=",
        "!=" => "==",
        "<" => ">=",
        ">=" => "<",
        ">" => "<=",
        "<=" => ">",
        _ => return None,
    };
    Some(OutlineSym::Op {
        key: Arc::from(format!("b{}{}", inverted, kinds).as_str()),
        args: args.clone(),
        origin: origin.clone(),
    })
}

fn reads_memory(value: &OutlineSym) -> bool {
    match value {
        OutlineSym::Load { .. } | OutlineSym::Pure { .. } => true,
        OutlineSym::Op { args, .. } => args.iter().any(reads_memory),
        OutlineSym::Project { value, .. } => reads_memory(value),
        OutlineSym::Length { array, .. } => reads_memory(array),
        _ => false,
    }
}

fn const_is_true(value: &ConstValue) -> bool {
    OutlineConstants::key(value) != "i:0"
}

fn const_to_double(value: &ConstValue) -> f64 {
    match value {
        ConstValue::F32(v) => *v as f64,
        ConstValue::F64(v) => *v,
        ConstValue::I8(v) => *v as f64,
        ConstValue::I16(v) => *v as f64,
        ConstValue::I32(v) => *v as f64,
        ConstValue::I64(v) => *v as f64,
        ConstValue::U8(v) => *v as f64,
        ConstValue::U16(v) => *v as f64,
        ConstValue::U32(v) => *v as f64,
        ConstValue::U64(v) => *v as f64,
        _ => 0.0,
    }
}

/// 结构相等：对应 C# record 的 `==`，并代行 `ReferenceEquals` 处（见文件头）。
fn sym_eq(a: &OutlineSym, b: &OutlineSym) -> bool {
    match (a, b) {
        (
            OutlineSym::Atom {
                key: ak,
                origin: ao,
            },
            OutlineSym::Atom {
                key: bk,
                origin: bo,
            },
        ) => ak == bk && ao == bo,
        (
            OutlineSym::Const {
                value: av,
                origin: ao,
            },
            OutlineSym::Const {
                value: bv,
                origin: bo,
            },
        ) => av == bv && ao == bo,
        (OutlineSym::Param(ai), OutlineSym::Param(bi)) => ai == bi,
        (
            OutlineSym::Op {
                key: ak,
                args: aa,
                origin: ao,
            },
            OutlineSym::Op {
                key: bk,
                args: ba,
                origin: bo,
            },
        ) => {
            ak == bk
                && ao == bo
                && aa.len() == ba.len()
                && aa.iter().zip(ba.iter()).all(|(x, y)| sym_eq(x, y))
        }
        (
            OutlineSym::Load {
                loc: al,
                time: at,
                origin: ao,
            },
            OutlineSym::Load {
                loc: bl,
                time: bt,
                origin: bo,
            },
        ) => at == bt && ao == bo && loc_eq(al, bl),
        (
            OutlineSym::Result {
                effect: ae,
                origin: ao,
            },
            OutlineSym::Result {
                effect: be,
                origin: bo,
            },
        ) => ae == be && ao == bo,
        (
            OutlineSym::Pure {
                method: am,
                receiver: ar,
                args: aa,
                footprint: af,
                time: at,
                origin: ao,
            },
            OutlineSym::Pure {
                method: bm,
                receiver: br,
                args: ba,
                footprint: bf,
                time: bt,
                origin: bo,
            },
        ) => {
            am == bm
                && at == bt
                && ao == bo
                && af[..] == bf[..]
                && opt_sym_eq(ar.as_deref(), br.as_deref())
                && aa.len() == ba.len()
                && aa.iter().zip(ba.iter()).all(|(x, y)| sym_eq(x, y))
        }
        (
            OutlineSym::Project {
                value: av,
                field: af,
                origin: ao,
            },
            OutlineSym::Project {
                value: bv,
                field: bf,
                origin: bo,
            },
        ) => af == bf && ao == bo && sym_eq(av, bv),
        (
            OutlineSym::Length {
                array: aa,
                origin: ao,
            },
            OutlineSym::Length {
                array: ba,
                origin: bo,
            },
        ) => ao == bo && sym_eq(aa, ba),
        _ => false,
    }
}

fn opt_sym_eq(a: Option<&OutlineSym>, b: Option<&OutlineSym>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => sym_eq(x, y),
        _ => false,
    }
}

fn loc_eq(a: &OutlineLoc, b: &OutlineLoc) -> bool {
    match (a, b) {
        (
            OutlineLoc::Field {
                field: af,
                root: ar,
            },
            OutlineLoc::Field {
                field: bf,
                root: br,
            },
        ) => af == bf && sym_eq(ar, br),
        (OutlineLoc::StaticField(af), OutlineLoc::StaticField(bf)) => af == bf,
        (
            OutlineLoc::Element {
                array: aa,
                indices: ai,
            },
            OutlineLoc::Element {
                array: ba,
                indices: bi,
            },
        ) => {
            sym_eq(aa, ba)
                && ai.len() == bi.len()
                && ai.iter().zip(bi.iter()).all(|(x, y)| sym_eq(x, y))
        }
        _ => false,
    }
}

fn sym_type_name(sym: &OutlineSym) -> &'static str {
    match sym {
        OutlineSym::Atom { .. } => "OutlineAtom",
        OutlineSym::Const { .. } => "OutlineConst",
        OutlineSym::Param(_) => "OutlineParam",
        OutlineSym::Op { .. } => "OutlineOp",
        OutlineSym::Load { .. } => "OutlineLoad",
        OutlineSym::Result { .. } => "OutlineResult",
        OutlineSym::Pure { .. } => "OutlinePure",
        OutlineSym::Project { .. } => "OutlineProject",
        OutlineSym::Length { .. } => "OutlineLength",
    }
}

fn effect_kind_name(kind: OutlineEffectKind) -> &'static str {
    match kind {
        OutlineEffectKind::Store => "Store",
        OutlineEffectKind::Call => "Call",
        OutlineEffectKind::Allocate => "Allocate",
        OutlineEffectKind::Throw => "Throw",
    }
}

fn statement_type_name(kind: &SemanticStatementKind) -> &'static str {
    match kind {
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
