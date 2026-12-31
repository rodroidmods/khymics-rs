//! Port of `Khymics.Decompiler/Structuring/StructuredLiveness.cs` (842 lines):
//! 带 goto 的结构化树上的保守前向活跃性：从某个标签往下走，局部的当前值有没有可能先被读到。
//!
//! 改名类 pass（互斥臂拆局部、按类型拆局部）只改写树里的一段。一条 goto 从改名段里跳出去、
//! 或从外面跳进改名段，两边用的就不是同一个编号了；落点处这个局部若还活着，那条路径读到的是
//! 另一个编号里的旧值。这里回答「落点处是否可能活着」：
//! - 沿语句顺序往下走；整句给它赋值（右边不读它）算杀死，任何别的提及都算读。
//! - 嵌套的块 / if / while / do-while / for 逐条路径走进去：每条路径都先整句写它才算杀死，没写它就走完、break、continue
//!   的路径接着往外找（外层循环下一圈先重读上界再测条件的内层循环，不再因为「提到了」就算读）。switch / try / foreach / using /
//!   dispatcher 里只要提到它就算读。没提到时顺着里面的 goto、break、continue 继续找。
//! - 块走完接着走外层：if / case / try 接到外层下一句，循环体走完回到循环头——循环里任何地方提到它
//!   就算读，否则从循环出口接着走。dispatcher 和找不到的标签一律算读。
//! - 同一次查询里已经走过的标签不再走（环上不会多出新的读）。
//!
//! 只看语句结构，跟 Unity / metadata 版本无关。
//!
//! NOTE(port): `StructuredContinuation.AlwaysTransfers` 已改走独立模块
//! `super::structured_continuation::StructuredContinuation`。
//! `FreeJumps.Of`（`StructuredJumpScopes.cs:116-171`）的作用域编码与本文件
//! Frame/Query 的指针身份纠缠，保留本文件私有等价实现（`free_jumps_of`，
//! 原式照抄），不与 `structured_jump_scopes` 的公共 `FreeJumps` 混用。
//! NOTE(port): 核心 `SemanticExpressionKind::Lambda` 的 `structured_body` 已落地；
//! `collect_lambda_locals` 按 C# 口径优先展开结构化体并递归嵌套 lambda。

use std::collections::{HashMap, HashSet};
use std::ops::BitOr;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind,
};

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_walk::StructuredExpressionWalk as StructuredTreeWalk;

// 块在树里的位置：所属语句、外层位置、所属语句在外层块里的下标。树里的子树可能被多处共享引用，
// 所以位置按从根下来的路径记（每个位置一个 Frame 对象，按引用比较），不按块对象。
// Rust 侧 Frame 存进 arena Vec，以下标（帧身份）代替 C# 的对象引用；块与 owner 存指向根树的引用。
struct Frame<'a> {
    block: &'a StructuredStatement,
    owner: Option<&'a StructuredStatement>,
    parent: Option<usize>,
    index_in_parent: i32,
}

/// C# `StructuredLiveness`（internal sealed）。
pub struct StructuredLiveness<'a> {
    captured: HashSet<i32>,
    labels: HashMap<String, (usize, i32)>,
    frames: Vec<Frame<'a>>,
    statements: HashMap<usize, Vec<(usize, i32)>>,
    mentioned: HashMap<usize, HashSet<i32>>,
}

impl<'a> StructuredLiveness<'a> {
    pub fn new(root: &'a StructuredStatement) -> Self {
        let captured = Self::collect_captured(root);
        let mut liveness = Self {
            captured,
            labels: HashMap::new(),
            frames: vec![Frame {
                block: root,
                owner: None,
                parent: None,
                index_in_parent: -1,
            }],
            statements: HashMap::new(),
            mentioned: HashMap::new(),
        };
        liveness.index(0);
        liveness.collect_mentioned(root);
        liveness
    }

    /// 任何被闭包 lambda 或局部函数（`local.function`）捕获的局部在宿主方法里的生命周期不受词法先后顺序约束
    /// （例如局部函数声明排在赋值之前或末尾 return 之后，但可在方法体任意调用点读到该局部），一律按活跃保守处理。
    pub fn collect_captured(root: &StructuredStatement) -> HashSet<i32> {
        let mut result = HashSet::new();
        for lambda in StructuredTreeWalk::all(root).iter() {
            if matches!(lambda.kind, SemanticExpressionKind::Lambda { .. }) {
                Self::collect_lambda_locals(lambda, &mut result);
            }
        }

        result
    }

    fn collect_lambda_locals(lambda: &SemanticExpression, result: &mut HashSet<i32>) {
        for node in walk_all_value(lambda).iter() {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                result.insert(*id);
            }
        }

        if let SemanticExpressionKind::Lambda {
            structured_body: Some(structured),
            ..
        } = &lambda.kind
        {
            for node in StructuredTreeWalk::all(structured).iter() {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    result.insert(*id);
                } else if matches!(&node.kind, SemanticExpressionKind::Lambda { .. }) {
                    Self::collect_lambda_locals(node.as_ref(), result);
                }
            }
        }
    }

    fn collect_mentioned(&mut self, statement: &'a StructuredStatement) -> HashSet<i32> {
        let key = ptr_addr(statement);
        if let Some(existing) = self.mentioned.get(&key) {
            return existing.clone();
        }

        let mut locals: HashSet<i32> = HashSet::new();
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                for node in SemanticExpressionWalk::all_statement(statement).iter() {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        locals.insert(*id);
                    }
                }
            }
            StructuredStatement::If { condition, .. } => {
                add_locals(condition, &mut locals);
            }
            StructuredStatement::While { condition, .. } => {
                add_locals(condition, &mut locals);
            }
            StructuredStatement::DoWhile { condition, .. } => {
                add_locals(condition, &mut locals);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                ..
            } => {
                add_locals(condition, &mut locals);
                // 初值（含附加）与步进（含附加）里的局部与条件一并计入（C# 原式 concat 顺序）。
                let mut nodes = SemanticExpressionWalk::all_statement(initializer);
                if !extra_initializers.is_empty() {
                    for extra in extra_initializers.iter() {
                        nodes.extend(SemanticExpressionWalk::all_statement(extra));
                    }
                }
                nodes.extend(SemanticExpressionWalk::all_statement(iterator));
                if !extra_iterators.is_empty() {
                    for extra in extra_iterators.iter() {
                        nodes.extend(SemanticExpressionWalk::all_statement(extra));
                    }
                }
                for node in nodes.iter() {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        locals.insert(*id);
                    }
                }
            }
            StructuredStatement::ForEach {
                item, collection, ..
            } => {
                add_locals(collection, &mut locals);
                if let Some(item) = item
                    && let SemanticExpressionKind::Local { id, .. } = &item.kind
                {
                    locals.insert(*id);
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                ..
            } => {
                add_locals(initializer, &mut locals);
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                    locals.insert(*id);
                }
            }
            StructuredStatement::GotoCase { case_value, .. } => {
                if let Some(label) = case_value {
                    add_locals(label, &mut locals);
                }
            }
            StructuredStatement::Switch {
                selector, cases, ..
            } => {
                add_locals(selector, &mut locals);
                for branch in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, .. } = branch else {
                        continue;
                    };
                    for matched in matches.iter() {
                        add_locals(&Arc::new(matched.clone()), &mut locals);
                    }
                }
            }
            StructuredStatement::Try { .. } => {
                for clause in all_catches_ref(statement).iter() {
                    if let Some(id) = local_id_opt(clause.exception) {
                        locals.insert(id);
                    }

                    if let Some(filter) = clause.filter {
                        add_locals(&Arc::new(filter.clone()), &mut locals);
                    }
                }
            }
            _ => {}
        }

        if let StructuredStatement::Block { statements, .. } = statement {
            let children: Vec<&'a StructuredStatement> = statements.iter().collect();
            for child in children {
                locals.extend(self.collect_mentioned(child));
            }
        } else {
            for child_block in children_ref(statement) {
                locals.extend(self.collect_mentioned(child_block));
            }
        }

        self.mentioned.insert(key, locals.clone());
        locals
    }

    fn mentions_fast(&self, statement: &StructuredStatement, local: i32) -> bool {
        match self.mentioned.get(&ptr_addr(statement)) {
            Some(locals) => locals.contains(&local),
            None => Self::mentions(statement, local),
        }
    }

    /// 从标签 `label` 落进来的路径上，`local` 的值可能在被整句覆盖之前读到。
    pub fn live_at_label(&self, label: &str, local: i32) -> bool {
        self.captured.contains(&local) || Query::new(self, local).from_label(label)
    }

    /// 语句 `site` 正常走完之后（接着它往下走），`local` 可能先被读到（按全部共享出现位置取并集）。
    pub fn live_after(&self, site: &StructuredStatement, local: i32) -> bool {
        if self.captured.contains(&local) {
            return true;
        }
        let positions = self.positions_of(site);
        if positions.is_empty() {
            return true;
        }

        for (frame, index) in positions {
            if Query::new(self, local).from(frame, index + 1) {
                return true;
            }
        }

        false
    }

    /// 互斥分支臂 `arm`（属于 `site`）沿正常落出、`switch` 内 `break`、
    /// 或自由 `break`/`continue` 离开后，`local` 是否可能先被读到（含循环回边进入下一轮读到另一臂，按全部共享出现位置取并集）。
    pub fn live_on_arm_exit(
        &self,
        arm: &StructuredStatement,
        site: &StructuredStatement,
        local: i32,
    ) -> bool {
        if self.captured.contains(&local) {
            return true;
        }
        let positions = self.positions_of(site);
        if positions.is_empty() {
            return true;
        }

        let is_switch = matches!(site, StructuredStatement::Switch { .. });
        let free = free_jumps_of(arm);
        let exits_to_after_site =
            !StructuredContinuation::always_transfers(arm) || (is_switch && free.break_);
        for (frame, index) in positions {
            if exits_to_after_site && Query::new(self, local).from(frame, index + 1) {
                return true;
            }

            if free.continue_ && Query::new(self, local).from_continue(frame) {
                return true;
            }

            if !is_switch && free.break_ && Query::new(self, local).from_break(frame) {
                return true;
            }
        }

        false
    }

    fn positions_of(&self, site: &StructuredStatement) -> Vec<(usize, i32)> {
        if let Some(positions) = self.statements.get(&ptr_addr(site)) {
            return positions.clone();
        }
        // NOTE(port): Rust 侧语句是值类型，调用方常传入克隆体而非树内引用，指针查不到；
        // 按值相等回退收集全部出现位置（与 C# 对共享子树取并集同向、偏保守）。
        let mut positions = Vec::new();
        for (frame_id, frame) in self.frames.iter().enumerate() {
            for (index, item) in block_statements(frame.block).iter().enumerate() {
                if item == site {
                    positions.push((frame_id, index as i32));
                }
            }
        }
        positions
    }

    fn index(&mut self, frame_id: usize) {
        let block: &'a StructuredStatement = self.frames[frame_id].block;
        let items: Vec<&'a StructuredStatement> = block_statements(block).iter().collect();
        for (index, item) in items.into_iter().enumerate() {
            if let StructuredStatement::Label { name, .. } = item {
                self.labels
                    .entry(name.to_string())
                    .or_insert((frame_id, index as i32));
            }

            self.statements
                .entry(ptr_addr(item))
                .or_default()
                .push((frame_id, index as i32));
            for child in children_ref(item) {
                let child_id = self.frames.len();
                self.frames.push(Frame {
                    block: child,
                    owner: Some(item),
                    parent: Some(frame_id),
                    index_in_parent: index as i32,
                });
                self.index(child_id);
            }
        }
    }

    /// 语句里（任意深处、含条件和循环变量）出现过这个局部。
    pub fn mentions(statement: &StructuredStatement, local: i32) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                return SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    });
            }
            StructuredStatement::If { condition, .. } if reads(condition, local) => {
                return true;
            }
            StructuredStatement::While { condition, .. } if reads(condition, local) => {
                return true;
            }
            StructuredStatement::DoWhile { condition, .. } if reads(condition, local) => {
                return true;
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                ..
            } if reads(condition, local)
                || SemanticExpressionWalk::all_statement(initializer)
                    .iter()
                    .chain(SemanticExpressionWalk::all_statement(iterator).iter())
                    .any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    }) =>
            {
                return true;
            }
            StructuredStatement::ForEach {
                item,
                collection,
                ..
            } if reads(collection, local) || local_id_of_item(item) == Some(local) => {
                return true;
            }
            StructuredStatement::Using {
                resource,
                initializer,
                ..
            } if reads(initializer, local)
                || matches!(&resource.kind, SemanticExpressionKind::Local { id, .. } if *id == local) =>
            {
                return true;
            }
            StructuredStatement::Switch { selector, cases, .. }
                if reads(selector, local)
                    || cases.iter().any(|item| {
                        let StructuredStatement::SwitchCase { matches, .. } = item else {
                            return false;
                        };
                        matches
                            .iter()
                            .any(|matched| reads(&Arc::new(matched.clone()), local))
                    }) =>
            {
                return true;
            }
            StructuredStatement::Try {
                exception: Some(exception),
                ..
            } if local_id(exception.as_ref()) == Some(local) => {
                return true;
            }
            _ => {}
        }

        children_ref(statement).iter().any(|block| {
            block_statements(block)
                .iter()
                .any(|item| Self::mentions(item, local))
        })
    }
}

fn local_id_of_item(item: &Option<Arc<SemanticExpression>>) -> Option<i32> {
    item.as_ref().and_then(|item| local_id(item))
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn add_locals(expression: &Arc<SemanticExpression>, locals: &mut HashSet<i32>) {
    for node in SemanticExpressionWalk::all(Some(expression)).iter() {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            locals.insert(*id);
        }
    }
}

fn reads(expression: &Arc<SemanticExpression>, local: i32) -> bool {
    SemanticExpressionWalk::all(Some(expression))
        .iter()
        .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local))
}

fn walk_all_value(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    let wrapped = Arc::new(expression.clone());
    SemanticExpressionWalk::all(Some(&wrapped))
}

fn goto_targets(statement: &StructuredStatement) -> Vec<String> {
    let mut output = Vec::new();
    collect_goto_targets(statement, &mut output);
    output
}

fn collect_goto_targets(statement: &StructuredStatement, output: &mut Vec<String>) {
    if let StructuredStatement::Goto { target_label, .. } = statement {
        output.push(target_label.to_string());
        return;
    }

    for block in children_ref(statement) {
        for item in block_statements(block) {
            collect_goto_targets(item, output);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Next,
    Read,
    Dead,
}

/// 走进一条语句的那组路径的去向（见 `Query::access`）；全 false 是每条路径都先写了它（或走到 return / throw）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Paths {
    read: bool,
    through: bool,
    break_: bool,
    continue_: bool,
}

impl Paths {
    const READ_FIRST: Paths = Paths {
        read: true,
        through: false,
        break_: false,
        continue_: false,
    };
    const FALLS: Paths = Paths {
        read: false,
        through: true,
        break_: false,
        continue_: false,
    };
}

impl BitOr for Paths {
    type Output = Paths;

    fn bitor(self, right: Paths) -> Paths {
        Paths {
            read: self.read || right.read,
            through: self.through || right.through,
            break_: self.break_ || right.break_,
            continue_: self.continue_ || right.continue_,
        }
    }
}

struct Query<'t, 'a> {
    tree: &'t StructuredLiveness<'a>,
    local: i32,
    visited_labels: HashSet<String>,
    visited_loops: HashSet<usize>,
    visited_positions: HashSet<(usize, i32)>,
    checked_handlers: HashSet<usize>,
    access_cache: HashMap<usize, Paths>,
}

impl<'t, 'a> Query<'t, 'a> {
    fn new(tree: &'t StructuredLiveness<'a>, local: i32) -> Self {
        Self {
            tree,
            local,
            visited_labels: HashSet::new(),
            visited_loops: HashSet::new(),
            visited_positions: HashSet::new(),
            checked_handlers: HashSet::new(),
            access_cache: HashMap::new(),
        }
    }

    fn from_label(&mut self, label: &str) -> bool {
        if !self.visited_labels.insert(label.to_string()) {
            return false;
        }

        match self.tree.labels.get(label) {
            None => true,
            Some(&(frame, index)) => self.from(frame, index + 1),
        }
    }

    fn from(&mut self, frame_id: usize, start: i32) -> bool {
        // 纯可达性查询：一旦找到读整次查询立刻返回 true；因此若 (frame, start) 已经进过（无论正在环上还是已经证无读），
        // 再次进入不可能发现新读，直接剪枝即可将最坏复杂度压回线性 O(N)。
        if !self.visited_positions.insert((frame_id, start)) {
            return false;
        }

        // 在 try 体（或带 finally 的 catch 体）里：抛出或离开时都会进入处理器 / finally，处理器在杀死它之前可能读到就算读。
        let mut current = frame_id;
        while self.tree.frames[current].parent.is_some() {
            if let Some(guarded) = self.tree.frames[current].owner
                && let StructuredStatement::Try {
                    body,
                    is_finally,
                    handler,
                    ..
                } = guarded
            {
                let _ = (is_finally, handler);
                if std::ptr::eq(self.tree.frames[current].block, body.as_ref())
                    && self.checked_handlers.insert(ptr_addr(guarded))
                {
                    for clause in all_catches_ref(guarded).iter() {
                        if local_id_opt(clause.exception) == Some(self.local) {
                            continue;
                        }

                        if (clause
                            .filter
                            .is_some_and(|filter| reads(&Arc::new(filter.clone()), self.local)))
                            || (self.tree.mentions_fast(clause.body, self.local)
                                && self.sequence(clause.body).read)
                        {
                            return true;
                        }
                    }

                    if let Some(finally_block) = effective_finally_ref(guarded)
                        && self.tree.mentions_fast(finally_block, self.local)
                        && self.sequence(finally_block).read
                    {
                        return true;
                    }
                } else if let Some(outer_finally) = effective_finally_ref(guarded)
                    && !std::ptr::eq(self.tree.frames[current].block, outer_finally)
                    && self.tree.mentions_fast(outer_finally, self.local)
                    && self.sequence(outer_finally).read
                {
                    return true;
                }
            }
            current = self.tree.frames[current].parent.expect("loop guard");
        }

        let items: Vec<&'a StructuredStatement> =
            block_statements(self.tree.frames[frame_id].block)
                .iter()
                .collect();
        let mut index = start;
        while (index as usize) < items.len() {
            if index > start && !self.visited_positions.insert((frame_id, index)) {
                return false;
            }

            match self.step(items[index as usize], frame_id) {
                Outcome::Read => return true,
                Outcome::Dead => return false,
                Outcome::Next => {}
            }
            index += 1;
        }

        self.fall_off(frame_id)
    }

    fn step(&mut self, statement: &'a StructuredStatement, frame_id: usize) -> Outcome {
        match statement {
            StructuredStatement::Label { .. } => return Outcome::Next,
            StructuredStatement::Semantic { statement, .. }
                if assign_local_target(statement, self.local).is_some() =>
            {
                let value = assign_local_target(statement, self.local).expect("guard");
                return if reads(value, self.local) {
                    Outcome::Read
                } else {
                    Outcome::Dead
                };
            }
            _ => {}
        }

        if self.tree.mentions_fast(statement, self.local) {
            if !matches!(
                statement,
                StructuredStatement::Block { .. }
                    | StructuredStatement::If { .. }
                    | StructuredStatement::While { .. }
                    | StructuredStatement::DoWhile { .. }
                    | StructuredStatement::For { .. }
                    | StructuredStatement::Try { .. }
                    | StructuredStatement::Switch { .. }
            ) {
                return Outcome::Read;
            }

            // 拆得开的复合语句逐条路径走：没写它就 break / continue 出去的路径照外面的规则接着找。
            let paths = self.access(statement);
            return if paths.read
                || (paths.break_ && self.after_break(frame_id))
                || (paths.continue_ && self.after_continue(frame_id))
            {
                Outcome::Read
            } else if paths.through {
                Outcome::Next
            } else {
                Outcome::Dead
            };
        }

        // 没提到它：顺着里面的跳转找别处的读。
        for target in goto_targets(statement) {
            if self.from_label(&target) {
                return Outcome::Read;
            }
        }

        let free = free_jumps_of(statement);
        if (free.break_ && self.after_break(frame_id))
            || (free.continue_ && self.after_continue(frame_id))
        {
            return Outcome::Read;
        }

        if StructuredContinuation::always_transfers(statement) {
            Outcome::Dead
        } else {
            Outcome::Next
        }
    }

    /// 从语句开头走进去（局部还是查询处的那个值）的各条路径：有一条先读到它；有一条没写它就正常走完；有一条没写它就
    /// break / continue 出这条语句。整句写它（右边不读）的路径到此为止。goto 出去的路径当场从落点接着找，读到就算读。
    /// 只拆块、if、while、do-while、for；别的语句提到它就算读，没提到时照里面的自由跳转算。
    fn access(&mut self, statement: &'a StructuredStatement) -> Paths {
        let key = ptr_addr(statement);
        if let Some(cached) = self.access_cache.get(&key) {
            return *cached;
        }

        let computed = self.compute_access(statement);
        self.access_cache.insert(key, computed);
        computed
    }

    fn compute_access(&mut self, statement: &'a StructuredStatement) -> Paths {
        match statement {
            StructuredStatement::Semantic { statement, .. }
                if assign_local_target(statement, self.local).is_some() =>
            {
                let value = assign_local_target(statement, self.local).expect("guard");
                return if reads(value, self.local) {
                    Paths::READ_FIRST
                } else {
                    Paths::default()
                };
            }
            StructuredStatement::Block { .. } => return self.sequence(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                return if reads(condition, self.local) {
                    Paths::READ_FIRST
                } else {
                    self.sequence(then)
                        | otherwise
                            .as_ref()
                            .map_or(Paths::FALLS, |otherwise| self.sequence(otherwise))
                };
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                // 条件头一次就可以不成立：总有一条没写它就走出去的路径。体里的 break 也落到那里，continue 回到条件。
                return if reads(condition, self.local) || self.sequence(body).read {
                    Paths::READ_FIRST
                } else {
                    Paths::FALLS
                };
            }
            StructuredStatement::DoWhile {
                condition, body, ..
            } => {
                // 体至少走一遍；走完或 continue 的路径去测条件，测完要么再走一遍体（同一组路径），要么出循环。
                let body_paths = self.sequence(body);
                let tested = body_paths.through || body_paths.continue_;
                return if body_paths.read || (tested && reads(condition, self.local)) {
                    Paths::READ_FIRST
                } else {
                    Paths {
                        read: false,
                        through: tested || body_paths.break_,
                        break_: false,
                        continue_: false,
                    }
                };
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                // 初值（含附加初值）依次执行：整句写它即杀死；任何先于它的提及都算读。
                let mut inits: Vec<&SemanticStatement> = vec![initializer];
                if !extra_initializers.is_empty() {
                    inits.extend(extra_initializers.iter());
                }
                for init in inits.iter() {
                    if let Some(value) = assign_local_target(init, self.local) {
                        return if reads(value, self.local) {
                            Paths::READ_FIRST
                        } else {
                            Paths::default()
                        };
                    }

                    if self.mentioned_in(init) {
                        return Paths::READ_FIRST;
                    }
                }

                if reads(condition, self.local) {
                    return Paths::READ_FIRST;
                }

                let body_paths = self.sequence(body);
                let iterator_reads = self.mentioned_in(iterator)
                    || (!extra_iterators.is_empty()
                        && extra_iterators.iter().any(|extra| self.mentioned_in(extra)));
                return if body_paths.read
                    || ((body_paths.through || body_paths.continue_) && iterator_reads)
                {
                    Paths::READ_FIRST
                } else {
                    Paths::FALLS
                };
            }
            StructuredStatement::Try { body, .. } => {
                let catches = all_catches_ref(statement);
                let fin = effective_finally_ref(statement);
                let mut combined = Paths::default();
                for clause in catches.iter() {
                    if local_id_opt(clause.exception) != Some(self.local)
                        && clause
                            .filter
                            .is_some_and(|filter| reads(&Arc::new(filter.clone()), self.local))
                    {
                        return Paths::READ_FIRST;
                    }

                    let handler = if local_id_opt(clause.exception) == Some(self.local) {
                        Paths::default()
                    } else {
                        self.sequence(clause.body)
                    };
                    if handler.read {
                        return Paths::READ_FIRST;
                    }

                    combined = combined | handler;
                }

                let body_paths = self.sequence(body);
                if body_paths.read {
                    return Paths::READ_FIRST;
                }

                let before_finally = body_paths | combined;
                if let Some(fin_block) = fin {
                    let fin_paths = self.sequence(fin_block);
                    if fin_paths.read {
                        return Paths::READ_FIRST;
                    }

                    // finally 在每条离开 try/catch 的路径上都会执行；若 finally 必覆盖它（!fin_paths.through），则出 try 时必已杀死。
                    return if fin_paths.through {
                        before_finally | fin_paths
                    } else {
                        Paths {
                            read: false,
                            through: false,
                            break_: fin_paths.break_,
                            continue_: fin_paths.continue_,
                        }
                    };
                }

                return before_finally;
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                if reads(selector, self.local)
                    || cases.iter().any(|item| {
                        let StructuredStatement::SwitchCase { matches, .. } = item else {
                            return false;
                        };
                        matches
                            .iter()
                            .any(|matched| reads(&Arc::new(matched.clone()), self.local))
                    })
                {
                    return Paths::READ_FIRST;
                }

                let has_default = !block_statements(default).is_empty();
                let mut through = !has_default;
                let mut cont = false;
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        continue;
                    };
                    let arm = self.sequence(body);
                    if arm.read {
                        return Paths::READ_FIRST;
                    }

                    // switch 里的 break 跳出 switch 本身（落到 switch 之后），不是跳出外层循环。
                    through |= arm.through || arm.break_;
                    cont |= arm.continue_;
                }

                if has_default {
                    let fallback = self.sequence(default);
                    if fallback.read {
                        return Paths::READ_FIRST;
                    }

                    through |= fallback.through || fallback.break_;
                    cont |= fallback.continue_;
                }

                return Paths {
                    read: false,
                    through,
                    break_: false,
                    continue_: cont,
                };
            }
            _ => {}
        }

        if self.tree.mentions_fast(statement, self.local) {
            return Paths::READ_FIRST;
        }

        for target in goto_targets(statement) {
            if self.from_label(&target) {
                return Paths::READ_FIRST;
            }
        }

        let free = free_jumps_of(statement);
        Paths {
            read: false,
            through: !StructuredContinuation::always_transfers(statement),
            break_: free.break_,
            continue_: free.continue_,
        }
    }

    fn sequence(&mut self, block: &'a StructuredStatement) -> Paths {
        let mut paths = Paths::FALLS;
        for item in block_statements(block) {
            let step = self.access(item);
            if step.read {
                return Paths::READ_FIRST;
            }

            paths = Paths {
                read: false,
                through: step.through,
                break_: paths.break_ || step.break_,
                continue_: paths.continue_ || step.continue_,
            };
            if !paths.through {
                break;
            }
        }

        paths
    }

    fn mentioned_in(&self, assign: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(assign).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == self.local)
        })
    }

    /// 块正常走完之后的去向。
    fn fall_off(&mut self, frame_id: usize) -> bool {
        let frame = &self.tree.frames[frame_id];
        let Some(parent) = frame.parent else {
            return false;
        };
        let owner = frame.owner;
        let index_in_parent = frame.index_in_parent;
        let block = frame.block;

        match owner {
            Some(
                StructuredStatement::While { .. }
                | StructuredStatement::DoWhile { .. }
                | StructuredStatement::For { .. }
                | StructuredStatement::ForEach { .. },
            ) => self.around_loop(frame_id),
            Some(guarded @ StructuredStatement::Try { .. })
                if effective_finally_ref(guarded).is_some_and(|fin| !std::ptr::eq(block, fin)) =>
            {
                let fin = effective_finally_ref(guarded).expect("guard");
                let fin_paths = if self.tree.mentions_fast(fin, self.local) {
                    self.sequence(fin)
                } else {
                    Paths::FALLS
                };
                if fin_paths.read {
                    return true;
                }

                if !fin_paths.through {
                    return false;
                }

                self.from(parent, index_in_parent + 1)
            }
            _ => self.from(parent, index_in_parent + 1),
        }
    }

    /// 循环体走完（或 continue）：先过步进、条件，再要么回到体首、要么出循环。
    /// 同一个循环在一次查询里只绕一圈（再绕不会多出新的读）。
    fn around_loop(&mut self, body_frame: usize) -> bool {
        if !self.visited_loops.insert(body_frame) {
            return false;
        }

        let owner = self.tree.frames[body_frame].owner;
        let reread = match owner {
            Some(StructuredStatement::While { condition, .. }) => reads(condition, self.local),
            Some(StructuredStatement::DoWhile { condition, .. }) => reads(condition, self.local),
            Some(StructuredStatement::For {
                condition,
                iterator,
                extra_iterators,
                ..
            }) => {
                reads(condition, self.local)
                    || self.mentioned_in(iterator)
                    || (!extra_iterators.is_empty()
                        && extra_iterators.iter().any(|extra| self.mentioned_in(extra)))
            }
            Some(StructuredStatement::ForEach { item, .. }) => {
                local_id_of_item(item) == Some(self.local)
            }
            _ => true,
        };
        let parent = self.tree.frames[body_frame]
            .parent
            .expect("loop frame has parent");
        let index_in_parent = self.tree.frames[body_frame].index_in_parent;
        reread || self.from(body_frame, 0) || self.from(parent, index_in_parent + 1)
    }

    fn from_continue(&mut self, frame_id: usize) -> bool {
        self.after_continue(frame_id)
    }

    fn from_break(&mut self, frame_id: usize) -> bool {
        self.after_break(frame_id)
    }

    fn after_break(&mut self, frame_id: usize) -> bool {
        let mut current = frame_id;
        while let Some(parent) = self.tree.frames[current].parent {
            let owner = self.tree.frames[current].owner;
            let block = self.tree.frames[current].block;
            let index_in_parent = self.tree.frames[current].index_in_parent;
            match owner {
                Some(
                    StructuredStatement::While { .. }
                    | StructuredStatement::DoWhile { .. }
                    | StructuredStatement::For { .. }
                    | StructuredStatement::ForEach { .. }
                    | StructuredStatement::Switch { .. },
                ) => {
                    return self.from(parent, index_in_parent + 1);
                }
                Some(guarded @ StructuredStatement::Try { .. })
                    if effective_finally_ref(guarded).is_some() =>
                {
                    let fin = effective_finally_ref(guarded).expect("guard");
                    if std::ptr::eq(block, fin) {
                        return true;
                    }

                    if self.tree.mentions_fast(fin, self.local) {
                        let fin_paths = self.sequence(fin);
                        if fin_paths.read {
                            return true;
                        }

                        if !fin_paths.through {
                            return false;
                        }
                    }

                    // break 只跳出 switch（C# 的 switch break），循环继续往外找。
                }
                _ => {}
            }
            current = parent;
        }

        true
    }

    fn after_continue(&mut self, frame_id: usize) -> bool {
        let mut current = frame_id;
        while self.tree.frames[current].parent.is_some() {
            let owner = self.tree.frames[current].owner;
            let block = self.tree.frames[current].block;
            match owner {
                Some(
                    StructuredStatement::While { .. }
                    | StructuredStatement::DoWhile { .. }
                    | StructuredStatement::For { .. }
                    | StructuredStatement::ForEach { .. },
                ) => {
                    return self.around_loop(current);
                }
                Some(guarded @ StructuredStatement::Try { .. })
                    if effective_finally_ref(guarded).is_some() =>
                {
                    let fin = effective_finally_ref(guarded).expect("guard");
                    if std::ptr::eq(block, fin) {
                        return true;
                    }

                    if self.tree.mentions_fast(fin, self.local) {
                        let fin_paths = self.sequence(fin);
                        if fin_paths.read {
                            return true;
                        }

                        if !fin_paths.through {
                            return false;
                        }
                    }
                }
                _ => {}
            }
            current = self.tree.frames[current].parent.expect("loop guard");
        }

        true
    }
}

fn assign_local_target<'x>(
    statement: &'x SemanticStatement,
    local: i32,
) -> Option<&'x Arc<SemanticExpression>> {
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
    {
        Some(value)
    } else {
        None
    }
}

fn ptr_addr(statement: &StructuredStatement) -> usize {
    statement as *const StructuredStatement as usize
}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

/// C# `Try.EffectiveFinally` 的按引用版（不克隆；引用比较才成立）。
fn effective_finally_ref(statement: &StructuredStatement) -> Option<&StructuredStatement> {
    let StructuredStatement::Try {
        handler,
        is_finally,
        finally,
        ..
    } = statement
    else {
        return None;
    };
    if let Some(finally_block) = finally {
        Some(finally_block.as_ref())
    } else if *is_finally {
        Some(handler.as_ref())
    } else {
        None
    }
}

struct CatchRef<'x> {
    body: &'x StructuredStatement,
    exception: Option<&'x SemanticExpression>,
    filter: Option<&'x SemanticExpression>,
}

/// C# `Try.AllCatches()` 的按引用版（`Catches` 非空用之；否则 `IsFinally` 时为空，
/// 否则单条合成子句由 Handler / Exception 构成）。
fn all_catches_ref<'x>(statement: &'x StructuredStatement) -> Vec<CatchRef<'x>> {
    let StructuredStatement::Try {
        handler,
        exception,
        is_finally,
        catches,
        ..
    } = statement
    else {
        return Vec::new();
    };
    if !catches.is_empty() {
        return catches
            .iter()
            .map(|clause| CatchRef {
                body: clause.body.as_ref(),
                exception: clause.exception.as_deref(),
                filter: clause.filter.as_deref(),
            })
            .collect();
    }
    if *is_finally {
        Vec::new()
    } else {
        vec![CatchRef {
            body: handler.as_ref(),
            exception: exception.as_deref(),
            filter: None,
        }]
    }
}

fn local_id_opt(expression: Option<&SemanticExpression>) -> Option<i32> {
    expression.and_then(local_id)
}

/// `StructuredBlocks::children` 的按引用版（原版返回克隆值；这里需要树内引用身份）。
fn children_ref<'a>(statement: &'a StructuredStatement) -> Vec<&'a StructuredStatement> {
    match statement {
        StructuredStatement::Block { .. } => vec![statement],
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children = vec![then.as_ref()];
            if let Some(otherwise) = otherwise {
                children.push(otherwise.as_ref());
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<&StructuredStatement> = cases
                .iter()
                .filter_map(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return None;
                    };
                    Some(body.as_ref())
                })
                .collect();
            children.push(default.as_ref());
            children
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            let mut children = vec![body.as_ref()];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    children.push(clause.body.as_ref());
                }
                if let Some(finally_block) = effective_finally_ref(statement) {
                    children.push(finally_block);
                }
                children
            } else {
                children.push(handler.as_ref());
                if let Some(finally_block) = finally
                    && !std::ptr::eq(finally_block.as_ref(), handler.as_ref())
                {
                    children.push(finally_block.as_ref());
                }
                children
            }
        }
        _ => Vec::new(),
    }
}

// ---- NOTE(port) 私有等价实现：FreeJumps.Of（作用域编码与本文件 Frame 身份纠缠，见头部注）----

/// C# `FreeJumps`（`StructuredJumpScopes.cs:116-171`）：一段代码里没被它自己的循环 / switch 接住的 break / continue。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FreeJumps {
    break_: bool,
    continue_: bool,
}

impl FreeJumps {
    fn union(self, other: FreeJumps) -> FreeJumps {
        FreeJumps {
            break_: self.break_ || other.break_,
            continue_: self.continue_ || other.continue_,
        }
    }
}

/// C# `JumpScope` 的地址版：`None` 对应 C# 的 null 标记（根归属）。
#[derive(Clone, Copy, Debug, Default)]
struct JumpScope {
    breakable: Option<usize>,
    loop_: Option<usize>,
}

impl JumpScope {
    fn enter(
        scope: JumpScope,
        statement: &StructuredStatement,
        child: &StructuredStatement,
    ) -> JumpScope {
        match statement {
            StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::For { .. }
            | StructuredStatement::ForEach { .. } => JumpScope {
                breakable: Some(ptr_addr(statement)),
                loop_: Some(ptr_addr(statement)),
            },
            StructuredStatement::Switch { .. } => JumpScope {
                breakable: Some(ptr_addr(statement)),
                ..scope
            },
            StructuredStatement::Try { .. }
                if effective_finally_ref(statement).is_some_and(|fin| std::ptr::eq(fin, child)) =>
            {
                JumpScope {
                    breakable: Some(ptr_addr(statement)),
                    loop_: Some(ptr_addr(statement)),
                }
            }
            _ => scope,
        }
    }
}

fn free_jumps_of(statement: &StructuredStatement) -> FreeJumps {
    scan_free(statement, JumpScope::default())
}

fn scan_free(statement: &StructuredStatement, scope: JumpScope) -> FreeJumps {
    match statement {
        StructuredStatement::Break { .. } => FreeJumps {
            break_: scope.breakable.is_none(),
            continue_: false,
        },
        StructuredStatement::Continue { .. } => FreeJumps {
            break_: false,
            continue_: scope.loop_.is_none(),
        },
        StructuredStatement::Block { statements, .. } => {
            statements.iter().fold(FreeJumps::default(), |free, item| {
                free.union(scan_free(item, scope))
            })
        }
        _ => children_ref(statement)
            .into_iter()
            .fold(FreeJumps::default(), |free, child| {
                free.union(scan_free(child, JumpScope::enter(scope, statement, child)))
            }),
    }
}
