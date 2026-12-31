//! Port of `Khymics.Decompiler/Semantics/IntegerStrengthFolding.cs`.
//!
//! 把 C# 编译器在 ARM64 上的整数强度削弱收回到源码里的 `/`、`*`、`%`：常数除法
//! （smull + 移位 + 符号修正、宽 64 位魔数除法）还原成除法，`x + (x << k)` 还原成
//! 乘法，`n - (n/d)*d` 还原成取余，两臂都是字面量的加减比较直接求值，符号位测试
//! （`x & 0x80000000`、`x >>u 31`、`~x >>u 31`）收回有符号比较。
//!
//! FLOAT ORDER: 本趟只做整数求值（`TryEvaluateInteger` 的 32/64 位截断与 C#
//! `unchecked` 语义逐项对应）与浮点恒等收写（`x + 0f`、`0f - x`、`x + x → x * 2f`，
//! 后者 IEEE 加倍精确），不改变任何浮点运算的顺序与宽度。
//!
//! NOTE(port): C# `BigInteger` 区间/魔数校验以 `i128` 本地镜像承担（溢出即
//! 返回 None，不折）；`StructuredLocalWrites` 用 semantic_substitution 里的
//! 本地镜像同款逻辑（见 `structured_writes`）。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticLocalRenumbering, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::by_ref_field_address_folding::ByRefFieldAddressFolding;
use super::inlined_accessors::InlinedAccessorPurity;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_forwarding::SemanticForwarding;
use super::semantic_reachability::SemanticReachability;
use super::semantic_substitution::SemanticSubstitution;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::ManagedArrayType;

const MIN_DIVISOR: i64 = 2;
const MIN_MAGIC_SHIFT: i32 = 32;
const MAX_MAGIC_SHIFT: i32 = 62;
const MAX_LEA_SHIFT: i64 = 4;

#[derive(Debug)]
pub struct IntegerStrengthFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct IntegerStrengthFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

/// 正在改写的那一句（块、下标、块里此刻的语句），以及证明「看穿局部定义之后值不变」要用的全局事实。
struct Scan {
    sites: HashMap<i32, (i32, i32)>,
    unstable: HashSet<i32>,
    captured: HashSet<i32>,
    block: Cell<i32>,
    index: Cell<i32>,
    statements: RefCell<Vec<SemanticStatement>>,
    lambda_depth: Cell<i32>,
}

struct Folding {
    assigns: HashMap<i32, Vec<Arc<SemanticExpression>>>,
    by_ref: HashSet<i32>,
    holders: RefCell<IndexMap<usize, Arc<SemanticExpression>>>,
    scan: Scan,
}

impl IntegerStrengthFolding {
    pub fn apply(method: SemanticMethod) -> IntegerStrengthFoldingResult {
        Folding::new(&method).apply_core(method)
    }

    /// 结构化之后整个除法都写在一个式子里时（积和移位在循环的两头，语义层隔着块看不穿）：
    /// 只按这个式子本身认，不看任何局部的定义。
    pub fn rewrite_constant_division(
        expression: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let empty: Definitions = IndexMap::new();
        let folding = Folding::empty();
        folding
            .try_signed_magic_div(expression, &empty)
            .or_else(|| folding.try_negative_magic_div(expression, &empty))
            .or_else(|| folding.try_negative_divisor_div(expression, &empty))
            .or_else(|| folding.try_unsigned_magic_div(expression, &empty))
            .or_else(|| folding.try_wide_unsigned_magic_div(expression, &empty))
            .or_else(|| folding.try_signed_wide_magic_div(expression, &empty, false))
            .or_else(|| folding.try_truncated_signed_wide_magic_div(expression, &empty))
            .unwrap_or_else(|| expression.clone())
    }

    /// 一个整数当 bool 用：真值就是「不为 0」；裸符号位提取收成有符号比较 0。
    pub fn as_boolean(
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        Folding::empty().as_boolean_core(value, definitions)
    }
}

impl Folding {
    fn empty() -> Self {
        Folding {
            assigns: HashMap::new(),
            by_ref: HashSet::new(),
            holders: RefCell::new(IndexMap::new()),
            scan: Scan {
                sites: HashMap::new(),
                unstable: HashSet::new(),
                captured: HashSet::new(),
                block: Cell::new(-1),
                index: Cell::new(-1),
                statements: RefCell::new(Vec::new()),
                lambda_depth: Cell::new(0),
            },
        }
    }

    fn new(method: &SemanticMethod) -> Self {
        let reachable = SemanticReachability::assignment_reachable(method);
        let definitions = SemanticDefinitions::collect(method);
        let mut assigns = Self::collect_assigns(method, &reachable);
        let by_ref: HashSet<i32> = SemanticDefinitions::by_ref_arguments(method, Some(&reachable))
            .into_iter()
            .collect();
        // ref / out 实参：调用也写它，不止那一次赋值。
        for id in &by_ref {
            if let Some(values) = assigns.get_mut(id)
                && let Some(first) = values.first().cloned()
            {
                values.push(first);
            }
        }
        let holders = SemanticForwarding::holders(method, &definitions);
        let captured = Self::captured(method, &reachable);
        let unstable = Self::unstable(&assigns, method, &reachable, &captured);
        let sites = Self::sites(method, &reachable);
        Folding {
            assigns,
            by_ref,
            holders: RefCell::new(holders),
            scan: Scan {
                sites,
                unstable,
                captured,
                block: Cell::new(-1),
                index: Cell::new(-1),
                statements: RefCell::new(Vec::new()),
                lambda_depth: Cell::new(0),
            },
        }
    }

    fn apply_core(&self, method: SemanticMethod) -> IntegerStrengthFoldingResult {
        let reachable = SemanticReachability::assignment_reachable(&method);
        let mut definitions = SemanticDefinitions::collect_reachable(&method, Some(&reachable));
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            self.scan.block.set(block.id);
            // `Scan::statements` 是「块里此刻的语句表」：与 C# 的 List 同口径，整块拷一次，
            // 之后每句改写完原位更新那一格；不再逐句克隆整块（O(块长²) → O(块长)）。
            *self.scan.statements.borrow_mut() = statements.clone();
            // 同一块里先前赋的常量对块尾分支是确切的到达定义，不管别处还写不写它。
            let mut block_constants: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
            for index in 0..statements.len() {
                self.scan.index.set(index as i32);
                let is_branch = matches!(
                    &statements[index].kind,
                    SemanticStatementKind::ConditionalBranch { .. }
                );
                let next = if is_branch && !block_constants.is_empty() {
                    // 块内常量优先、其余照全局定义表（DefinitionOverlay 的等价合并表）。
                    let mut merged: Definitions = definitions.clone();
                    for (id, value) in &block_constants {
                        merged.insert(*id, value.clone());
                    }
                    self.rewrite_statement(&statements[index], &merged, &folded)
                } else {
                    self.rewrite_statement(&statements[index], &definitions, &folded)
                };
                Self::track_block_constant(&next, &mut block_constants);
                if next == statements[index] {
                    continue;
                }
                statements[index] = next.clone();
                self.scan.statements.borrow_mut()[index] = next.clone();
                changed = true;
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    // 只让"整个方法里只赋过一次值"的局部进表，与 SemanticDefinitions.Collect 同一政策。
                    if self.is_single_assignment(*id) && !Self::mentions_local(value, *id) {
                        definitions.insert(*id, value.clone());
                        self.holders
                            .borrow_mut()
                            .entry(Arc::as_ptr(value) as usize)
                            .or_insert_with(|| target.clone());
                    }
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

        let current = if folded.get() == 0 {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let tail = self.fold_tail_merged_signed_wide_magic_div(&current, &definitions, &folded);
        if folded.get() == 0 {
            IntegerStrengthFoldingResult { method, folded: 0 }
        } else {
            IntegerStrengthFoldingResult {
                method: tail,
                folded: folded.get(),
            }
        }
    }

    fn sites(method: &SemanticMethod, reachable: &IndexSet<i32>) -> HashMap<i32, (i32, i32)> {
        let mut sites: HashMap<i32, (i32, i32)> = HashMap::new();
        for block in method
            .blocks
            .iter()
            .filter(|block| reachable.contains(&block.id))
        {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    sites.entry(*id).or_insert((block.id, index as i32));
                }
            }
        }
        sites
    }

    fn captured(method: &SemanticMethod, reachable: &IndexSet<i32>) -> HashSet<i32> {
        let mut captured: HashSet<i32> = HashSet::new();
        for block in method
            .blocks
            .iter()
            .filter(|block| reachable.contains(&block.id))
        {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if matches!(&expression.kind, SemanticExpressionKind::Lambda { .. }) {
                        for inner in expression.body_statements() {
                            if let SemanticStatementKind::Assign { target, .. } = &inner.kind
                                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                            {
                                captured.insert(*id);
                            }
                        }
                    }
                }
            }
        }
        captured
    }

    fn unstable(
        assigns: &HashMap<i32, Vec<Arc<SemanticExpression>>>,
        method: &SemanticMethod,
        reachable: &IndexSet<i32>,
        captured: &HashSet<i32>,
    ) -> HashSet<i32> {
        let mut unstable: HashSet<i32> = assigns
            .iter()
            .filter(|(_, values)| values.len() >= 2)
            .map(|(id, _)| *id)
            .collect();
        unstable.extend(SemanticDefinitions::by_ref_arguments(
            method,
            Some(reachable),
        ));
        unstable.extend(SemanticDefinitions::partially_written(
            method,
            Some(reachable),
        ));
        unstable.extend(captured.iter().copied());
        unstable
    }

    fn collect_assigns(
        method: &SemanticMethod,
        reachable: &IndexSet<i32>,
    ) -> HashMap<i32, Vec<Arc<SemanticExpression>>> {
        let mut assigns: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in method
            .blocks
            .iter()
            .filter(|block| reachable.contains(&block.id))
        {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigns.entry(*id).or_default().push(value.clone());
                }
            }
        }
        assigns
    }

    fn is_single_assignment(&self, id: i32) -> bool {
        match self.assigns.get(&id) {
            None => true,
            Some(values) => values.len() == 1,
        }
    }

    fn mentions_local(expression: &Arc<SemanticExpression>, id: i32) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id: local, .. } if *local == id))
    }

    fn track_block_constant(
        statement: &SemanticStatement,
        constants: &mut HashMap<i32, Arc<SemanticExpression>>,
    ) {
        let mut to_remove: Vec<i32> = Vec::new();
        for node in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Call { arguments, .. } = &node.kind {
                for argument in arguments.iter() {
                    for inner in SemanticExpressionWalk::all(Some(&Arc::new(argument.clone()))) {
                        if let SemanticExpressionKind::Local { id, .. } = &inner.kind
                            && constants.contains_key(id)
                        {
                            to_remove.push(*id);
                        }
                    }
                }
            }
        }
        for id in to_remove {
            constants.remove(&id);
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            if matches!(&value.kind, SemanticExpressionKind::Constant { .. }) {
                constants.insert(*id, value.clone());
            } else {
                constants.remove(id);
            }
        }
    }

    /// 顺着局部看穿成它的定义、当成正在改写的这一句里的值：得证明两点之间这个值没变。
    fn may_forward(&self, id: i32, definition: &Arc<SemanticExpression>) -> bool {
        let changing: HashSet<i32> = SemanticExpressionWalk::all(Some(definition))
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } if self.scan.unstable.contains(id) => {
                    Some(*id)
                }
                _ => None,
            })
            .collect();
        // 被 lambda 体改写的局部与内存一样：中间任何一次调用都可能执行那个体。
        let memory = !Self::is_register_pure(definition)
            || changing.iter().any(|id| self.scan.captured.contains(id));
        if changing.is_empty() && !memory {
            return true;
        }
        if self.scan.lambda_depth.get() > 0 {
            return false;
        }
        let Some(site) = self.scan.sites.get(&id) else {
            return false;
        };
        if site.0 != self.scan.block.get() || site.1 >= self.scan.index.get() {
            return false;
        }
        Self::unchanged_since(site.1, &changing, memory, &self.scan)
    }

    fn reaching_in_block(&self, id: i32) -> Option<Arc<SemanticExpression>> {
        if self.scan.lambda_depth.get() != 0 {
            return None;
        }
        let statements = self.scan.statements.borrow();
        let start = (self.scan.index.get().min(statements.len() as i32) - 1).max(-1);
        let mut index = start;
        while index >= 0 {
            let statement = &statements[index as usize];
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && *target_id == id
            {
                let read: HashSet<i32> = SemanticExpressionWalk::all(Some(value))
                    .iter()
                    .filter_map(|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .collect();
                let ok = !matches!(
                    &value.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) && !read.contains(&id)
                    && Self::is_register_pure(value)
                    && !read.iter().any(|local| self.scan.captured.contains(local))
                    && Self::unchanged_since(index, &read, false, &self.scan);
                return ok.then(|| value.clone());
            }
            if structured_writes::writes_statement(
                statement,
                &|expr: &SemanticExpression| matches!(&expr.kind, SemanticExpressionKind::Local { id: local, .. } if *local == id),
            ) {
                return None;
            }
            index -= 1;
        }
        None
    }

    fn unchanged_since(site: i32, changing: &HashSet<i32>, memory: bool, scan: &Scan) -> bool {
        let statements = scan.statements.borrow();
        let mut index = site + 1;
        while index < scan.index.get() {
            let statement = &statements[index as usize];
            let writes = changing.iter().any(|local| {
                structured_writes::writes_statement(statement, &|expr: &SemanticExpression| {
                    matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if id == local)
                })
            });
            if writes || (memory && Self::may_write_memory(statement)) {
                return false;
            }
            index += 1;
        }
        let use_statement = &statements[scan.index.get() as usize];
        let evaluated_owned;
        let evaluated = if let SemanticStatementKind::Assign { value, .. } = &use_statement.kind {
            evaluated_owned = SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: value.clone(),
                },
                evidence: use_statement.evidence.clone(),
            };
            &evaluated_owned
        } else {
            use_statement
        };
        let writes = changing.iter().any(|local| {
            structured_writes::writes_statement(evaluated, &|expr: &SemanticExpression| {
                matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if id == local)
            })
        });
        !writes && !(memory && Self::effect_before_operands_read(evaluated))
    }

    fn effect_before_operands_read(statement: &SemanticStatement) -> bool {
        let mut roots: Vec<Arc<SemanticExpression>> = Vec::new();
        for root in SemanticExpressionWalk::roots(statement) {
            if let SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } = &root.kind
            {
                if let Some(receiver) = receiver {
                    roots.push(receiver.clone());
                }
                roots.extend(arguments.iter().map(|argument| Arc::new(argument.clone())));
            } else {
                roots.push(root);
            }
        }
        roots.iter().any(|root| {
            SemanticExpressionWalk::all(Some(root))
                .iter()
                .any(|node| {
                    Self::has_effect(node)
                        && !matches!(&node.kind, SemanticExpressionKind::NewObject { .. } if matches!(&node.ty, TypeConstraint::ManagedValue { .. }))
                })
        })
    }

    fn is_register_pure(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression)).iter().all(|node| {
            matches!(
                &node.kind,
                SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Binary { .. }
                    | SemanticExpressionKind::Unary { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if Self::is_register_intrinsic(name))
        })
    }

    fn is_register_intrinsic(name: &str) -> bool {
        matches!(
            name,
            "ptr.add" | "ptr.subtract" | "ssa.select" | "cselect" | "abi.return_cast"
        ) || (name.starts_with("arm64.")
            && !matches!(
                name,
                "arm64.ld"
                    | "arm64.ldr"
                    | "arm64.st"
                    | "arm64.mrs"
                    | "arm64.load_writeback"
                    | "arm64.store_writeback"
                    | "arm64.address_writeback"
            ))
    }

    fn has_effect(node: &Arc<SemanticExpression>) -> bool {
        match &node.kind {
            SemanticExpressionKind::Call { .. } => !InlinedAccessorPurity::is_pure_load(node),
            SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Await { .. }
            | SemanticExpressionKind::Lambda { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                !Self::is_register_intrinsic(name) && !name.starts_with("load.")
            }
            _ => false,
        }
    }

    fn may_write_memory(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                SemanticExpressionWalk::all(Some(value))
                    .iter()
                    .any(|node| Self::has_effect(node))
            }
            _ => true,
        }
    }

    fn rewrite_statement(
        &self,
        statement: &SemanticStatement,
        definitions: &Definitions,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let frozen = match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                };
                let next_value = self.rewrite(value, definitions, folded, frozen);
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
                let next_value = self.rewrite(value, definitions, folded, None);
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
                let next_value = self.rewrite(value, definitions, folded, None);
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
                let next_value = self.rewrite(value, definitions, folded, None);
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
                let next_condition = self.rewrite(condition, definitions, folded, None);
                self.fold_constant_branch(
                    condition,
                    next_condition,
                    *true_block,
                    *false_block,
                    statement,
                    definitions,
                    folded,
                )
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let next_arguments = self.rewrite_all(arguments, definitions, folded);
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

    fn fold_constant_branch(
        &self,
        condition: &Arc<SemanticExpression>,
        rewritten: Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        statement: &SemanticStatement,
        definitions: &Definitions,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        let peeled = self.peel(&rewritten, definitions, None, false);
        if let Some(taken) = SemanticConstants::try_int64(&peeled) {
            folded.set(folded.get() + 1);
            return SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: if taken != 0 { true_block } else { false_block },
                },
                evidence: statement.evidence.clone(),
            };
        }
        if Arc::ptr_eq(&rewritten, condition) {
            statement.clone()
        } else {
            SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: rewritten,
                    true_block,
                    false_block,
                },
                evidence: statement.evidence.clone(),
            }
        }
    }

    fn rewrite_all(
        &self,
        expressions: &Arc<[SemanticExpression]>,
        definitions: &Definitions,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, expression) in expressions.iter().enumerate() {
            let next = self.rewrite(&Arc::new(expression.clone()), definitions, folded, None);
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
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        folded: &Cell<i32>,
        frozen: Option<i32>,
    ) -> Arc<SemanticExpression> {
        let rewritten = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = self.rewrite(left, definitions, folded, None);
                let new_right = self.rewrite(right, definitions, folded, None);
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
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = self.rewrite(operand, definitions, folded, None);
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
                    .map(|value| self.rewrite(value, definitions, folded, None));
                let new_arguments = self.rewrite_all(arguments, definitions, folded);
                let receiver_same = match (&new_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                let shared_generic_pointer_param_mask_value = *shared_generic_pointer_param_mask;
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
                            shared_generic_pointer_param_mask:
                                shared_generic_pointer_param_mask_value,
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
                    .map(|value| self.rewrite(value, definitions, folded, None));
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
                let new_arguments = self.rewrite_all(arguments, definitions, folded);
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
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments = self.rewrite_all(arguments, definitions, folded);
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
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = self.rewrite(array, definitions, folded, None);
                let new_index = self.rewrite(index, definitions, folded, None);
                let new_second = second
                    .as_ref()
                    .map(|value| self.rewrite(value, definitions, folded, None));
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
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => {
                let new_body = self.rewrite_lambda(body, definitions, folded);
                if new_body == *body {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Lambda {
                            delegate_type: delegate_type.clone(),
                            parameters: parameters.clone(),
                            body: new_body,
                            graph: graph.clone(),
                            type_parameters: type_parameters.clone(),
                            structured_body: structured_body.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression.clone(),
        };

        match self.try_fold(&rewritten, definitions, frozen) {
            Some(folded_value) => {
                folded.set(folded.get() + 1);
                SemanticForwarding::relocalize(&folded_value, &self.holders.borrow())
            }
            None => rewritten,
        }
    }

    fn rewrite_lambda(
        &self,
        body: &Arc<[SemanticStatement]>,
        definitions: &Definitions,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticStatement]> {
        if body.is_empty() {
            return body.clone();
        }
        self.scan.lambda_depth.set(self.scan.lambda_depth.get() + 1);
        let mut builder: Option<Vec<SemanticStatement>> = None;
        for (index, statement) in body.iter().enumerate() {
            let next = self.rewrite_statement(statement, definitions, folded);
            if next != *statement {
                let builder = builder.get_or_insert_with(|| body.to_vec());
                builder[index] = next;
            }
        }
        self.scan.lambda_depth.set(self.scan.lambda_depth.get() - 1);
        builder.map(Arc::from).unwrap_or_else(|| body.clone())
    }

    /// 顺着拷贝、宽度转换和局部定义看穿到值本身（证明见 `may_forward`）。
    fn peel(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        frozen: Option<i32>,
        anywhere: bool,
    ) -> Arc<SemanticExpression> {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = expression.clone();
        loop {
            if let Some(held) = frozen
                && let SemanticExpressionKind::Local { id, .. } = &current.kind
                && *id == held
            {
                return current;
            }
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(
                    operator.as_ref(),
                    "sign_extend"
                        | "zero_extend"
                        | "truncate"
                        | "copy"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                )
            {
                current = operand.clone();
                continue;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && visited.insert(*id)
                && let Some(next) = definitions.get(id)
                && (anywhere || self.may_forward(*id, next))
            {
                current = next.clone();
                continue;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && !definitions.contains_key(id)
                && visited.insert(*id)
                && let Some(reaching) = self.reaching_in_block(*id)
            {
                current = reaching;
                continue;
            }
            return current;
        }
    }

    fn same(
        &self,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let left = self.peel(left, definitions, None, false);
        let right = self.peel(right, definitions, None, false);
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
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
                ka == kb
                    && sa == sb
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(ra), Some(rb)) => self.same(ra, rb, definitions),
                        _ => false,
                    }
            }
            (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Constant { .. }) => {
                SemanticConstants::try_int64(&left).is_some()
                    && SemanticConstants::try_int64(&left) == SemanticConstants::try_int64(&right)
            }
            _ => left == right,
        }
    }

    fn meaningful(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        frozen: Option<i32>,
    ) -> Arc<SemanticExpression> {
        let peeled = self.peel(expression, definitions, frozen, false);
        let SemanticExpressionKind::Local { id, .. } = &peeled.kind else {
            return peeled;
        };
        let Some(values) = self.assigns.get(id) else {
            return peeled;
        };
        let mut meaningful: Option<Arc<SemanticExpression>> = None;
        for value in values {
            if let SemanticExpressionKind::Local { id: copy, .. } = &value.kind
                && *copy == *id
            {
                continue;
            }
            if meaningful.is_some() {
                return peeled;
            }
            meaningful = Some(value.clone());
        }
        match meaningful {
            None => peeled,
            Some(value) => self.peel(&value, definitions, frozen, false),
        }
    }

    fn materialize(
        &self,
        expression: &Arc<SemanticExpression>,
        width: i32,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = expression.clone();
        loop {
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(
                    operator.as_ref(),
                    "sign_extend"
                        | "zero_extend"
                        | "truncate"
                        | "copy"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                )
            {
                current = operand.clone();
                continue;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && visited.insert(*id)
                && let Some(next) = definitions.get(id)
                && Self::is_transparent(next)
                && self.may_forward(*id, next)
            {
                current = next.clone();
                continue;
            }
            break;
        }
        if let TypeConstraint::Integer { width: actual, .. } = &current.ty
            && *actual > width
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("truncate"),
                    operand: current.clone(),
                },
                ty: TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Signed,
                    evidence: current.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: current.evidence.clone(),
            });
        }
        current
    }

    fn is_transparent(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_transparent(receiver),
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "sign_extend"
                        | "zero_extend"
                        | "truncate"
                        | "copy"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                        | "~"
                        | "-"
                ) =>
            {
                Self::is_transparent(operand)
            }
            _ => false,
        }
    }

    fn as_boolean_core(
        &self,
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let boolean = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: value.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        if let Some(constant) = SemanticConstants::try_int64(value) {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(constant != 0),
                    written_to_register: false,
                },
                ty: boolean,
                evidence: value.evidence.clone(),
            });
        }
        let peeled = self.peel(value, definitions, None, false);
        match self.try_sign_bit(&peeled, definitions) {
            Some((tested, set_means_negative, sign_width))
                if Self::can_fold_sign_bit_as_integer(&tested, definitions) =>
            {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(if set_means_negative { "<" } else { ">=" }),
                        left: tested.clone(),
                        right: Arc::new(Self::integer(0, &tested, Some(sign_width))),
                    },
                    ty: boolean,
                    evidence: value.evidence.clone(),
                })
            }
            _ => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("!="),
                    left: value.clone(),
                    right: Arc::new(Self::integer(0, value, None)),
                },
                ty: boolean,
                evidence: value.evidence.clone(),
            }),
        }
    }

    fn try_fold(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        frozen: Option<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        self.try_constant_binary(expression, definitions, frozen)
            .or_else(|| Self::try_truncated_constant(expression))
            .or_else(|| self.try_truncated_masked_zero(expression, definitions))
            .or_else(|| self.try_truncated_register_pair(expression, definitions, frozen))
            .or_else(|| Self::try_low_bits_range(expression))
            .or_else(|| Self::try_last_element_byte_offset(expression))
            .or_else(|| Self::try_high_word_shift(expression))
            .or_else(|| Self::try_high_word_compare(expression))
            .or_else(|| Self::try_simd_dup(expression))
            .or_else(|| self.try_float_zero_identity(expression, definitions))
            .or_else(|| self.try_float_scale_shift(expression, definitions))
            .or_else(|| Self::try_float_doubling(expression))
            .or_else(|| Self::try_ubfiz_shift(expression))
            .or_else(|| Self::try_ubfx(expression))
            .or_else(|| Self::try_shifted_bit_test(expression))
            .or_else(|| Self::try_bfi(expression))
            .or_else(|| self.try_bit_clear(expression, definitions))
            .or_else(|| Self::try_algebraic_identity(expression))
            .or_else(|| self.try_covered_mask(expression, definitions))
            .or_else(|| self.try_sign_bit_compare(expression, definitions))
            .or_else(|| self.try_signed_magic_div(expression, definitions))
            .or_else(|| self.try_negative_magic_div(expression, definitions))
            .or_else(|| self.try_negative_divisor_div(expression, definitions))
            .or_else(|| self.try_unsigned_magic_div(expression, definitions))
            .or_else(|| self.try_wide_unsigned_magic_div(expression, definitions))
            .or_else(|| self.try_signed_wide_magic_div(expression, definitions, false))
            .or_else(|| self.try_truncated_signed_wide_magic_div(expression, definitions))
            .or_else(|| self.try_lea_multiply(expression, definitions))
            .or_else(|| self.try_power_of_two_quotient(expression, definitions))
            .or_else(|| self.try_sign_clamp(expression, definitions))
            .or_else(|| self.try_non_negative_zero_extension(expression, definitions))
            .or_else(|| self.try_remainder(expression, definitions))
            .or_else(|| self.try_negated_remainder(expression, definitions))
            .or_else(|| Self::try_merged_null_test(expression))
    }

    fn try_constant_binary(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        frozen: Option<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator: _,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if Self::is_float_like_binary(expression)
            || Self::is_address(left)
            || Self::is_address(right)
        {
            return None;
        }
        let left_value =
            SemanticConstants::try_int64(&self.peel(left, definitions, frozen, false))?;
        let right_value =
            SemanticConstants::try_int64(&self.peel(right, definitions, frozen, false))?;
        let value = Self::try_evaluate_integer(expression, left_value, right_value)?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(value),
                written_to_register: false,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn try_evaluate_integer(
        binary: &Arc<SemanticExpression>,
        left: i64,
        right: i64,
    ) -> Option<i64> {
        let SemanticExpressionKind::Binary {
            operator,
            left: left_expr,
            right: right_expr,
        } = &binary.kind
        else {
            return None;
        };
        let unsigned = matches!(
            &left_expr.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        ) || matches!(
            &right_expr.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        );
        let is_comparison = matches!(operator.as_ref(), "==" | "!=" | "<" | ">" | "<=" | ">=");
        let is_logical = matches!(operator.as_ref(), "&&" | "||");
        let operands_fit32 = (i32::MIN as i64..=u32::MAX as i64).contains(&left)
            && (i32::MIN as i64..=u32::MAX as i64).contains(&right);
        // 比较结果类型恒为 bool，绝不能用 binary.Type 决定比较宽度（否则 64 位常量比较会被截成 32 位）。
        let width32 = if is_comparison {
            !matches!(&left_expr.ty, TypeConstraint::Integer { width: 64, .. })
                && !matches!(&right_expr.ty, TypeConstraint::Integer { width: 64, .. })
                && (matches!(&left_expr.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
                    || matches!(&right_expr.ty, TypeConstraint::Integer { width, .. } if *width <= 32))
                && operands_fit32
        } else {
            !is_logical
                && matches!(&binary.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
        };
        let u_left: u64 = if width32 {
            left as u32 as u64
        } else {
            left as u64
        };
        let u_right: u64 = if width32 {
            right as u32 as u64
        } else {
            right as u64
        };
        let s_left: i64 = if width32 { left as i32 as i64 } else { left };
        let s_right: i64 = if width32 { right as i32 as i64 } else { right };
        let value: i64 = match operator.as_ref() {
            "+" => {
                if width32 {
                    if unsigned {
                        (left.wrapping_add(right) as u32) as i64
                    } else {
                        left.wrapping_add(right) as i32 as i64
                    }
                } else {
                    left.wrapping_add(right)
                }
            }
            "-" => {
                if width32 {
                    if unsigned {
                        (left.wrapping_sub(right) as u32) as i64
                    } else {
                        left.wrapping_sub(right) as i32 as i64
                    }
                } else {
                    left.wrapping_sub(right)
                }
            }
            "*" => {
                if width32 {
                    if unsigned {
                        (left.wrapping_mul(right) as u32) as i64
                    } else {
                        left.wrapping_mul(right) as i32 as i64
                    }
                } else {
                    left.wrapping_mul(right)
                }
            }
            "&" => {
                if width32 {
                    if unsigned {
                        ((left as u32) & (right as u32)) as i64
                    } else {
                        (left & right) as i32 as i64
                    }
                } else {
                    left & right
                }
            }
            "|" => {
                if width32 {
                    if unsigned {
                        ((left as u32) | (right as u32)) as i64
                    } else {
                        (left | right) as i32 as i64
                    }
                } else {
                    left | right
                }
            }
            "^" => {
                if width32 {
                    if unsigned {
                        ((left as u32) ^ (right as u32)) as i64
                    } else {
                        (left ^ right) as i32 as i64
                    }
                } else {
                    left ^ right
                }
            }
            "<<" => {
                if !(0..=63).contains(&right) || (width32 && right > 31) {
                    return None;
                }
                if width32 {
                    if unsigned {
                        ((left as u32) << (right as u32)) as i64
                    } else {
                        ((left as i32) << (right as i32)) as i64
                    }
                } else {
                    left << (right as u32)
                }
            }
            ">>" => {
                if !(0..=63).contains(&right) || (width32 && right > 31) {
                    return None;
                }
                if width32 {
                    ((left as i32) >> (right as i32)) as i64
                } else {
                    left >> (right as u32)
                }
            }
            ">>u" => {
                if !(0..=63).contains(&right) || (width32 && right > 31) {
                    return None;
                }
                if width32 {
                    ((left as u32) >> (right as u32)) as i64
                } else {
                    ((left as u64) >> (right as u32)) as i64
                }
            }
            "==" => {
                return Some(
                    (if unsigned {
                        u_left == u_right
                    } else {
                        s_left == s_right
                    }) as i64,
                );
            }
            "!=" => {
                return Some(
                    (if unsigned {
                        u_left != u_right
                    } else {
                        s_left != s_right
                    }) as i64,
                );
            }
            "<" => {
                return Some(
                    (if unsigned {
                        u_left < u_right
                    } else {
                        s_left < s_right
                    }) as i64,
                );
            }
            ">" => {
                return Some(
                    (if unsigned {
                        u_left > u_right
                    } else {
                        s_left > s_right
                    }) as i64,
                );
            }
            "<=" => {
                return Some(
                    (if unsigned {
                        u_left <= u_right
                    } else {
                        s_left <= s_right
                    }) as i64,
                );
            }
            ">=" => {
                return Some(
                    (if unsigned {
                        u_left >= u_right
                    } else {
                        s_left >= s_right
                    }) as i64,
                );
            }
            "&&" => {
                return Some(((left != 0) && (right != 0)) as i64);
            }
            "||" => {
                return Some(((left != 0) || (right != 0)) as i64);
            }
            _ => return None,
        };
        Some(value)
    }

    fn is_float_like_binary(binary: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return false;
        };
        matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
            || matches!(&binary.ty, TypeConstraint::Float { .. })
            || matches!(&left.ty, TypeConstraint::Float { .. })
            || matches!(&right.ty, TypeConstraint::Float { .. })
    }

    fn is_address(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::NativePointer { .. }
        )
    }

    fn try_truncated_constant(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            "truncate" | "sign_extend" | "zero_extend"
        ) {
            return None;
        }
        let SemanticExpressionKind::Constant { value, .. } = &operand.kind else {
            return None;
        };
        let TypeConstraint::Integer {
            width, signedness, ..
        } = &expression.ty
        else {
            return None;
        };
        if !(1..=64).contains(width) {
            return None;
        }
        let raw = SemanticConstants::try_int64_value(value)?;
        let signed = match operator.as_ref() {
            "zero_extend" => false,
            "sign_extend" => true,
            _ => *signedness != Signedness::Unsigned,
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(SemanticConstants::low_bits(raw, *width, signed)),
                written_to_register: false,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn try_truncated_masked_zero(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
            return None;
        };
        if operator.as_ref() != "truncate" {
            return None;
        }
        let TypeConstraint::Integer { width, .. } = &expression.ty else {
            return None;
        };
        if !(1..=64).contains(width) {
            return None;
        }
        let operand = SemanticDefinitions::deref(operand, definitions);
        let SemanticExpressionKind::Binary {
            operator: and_op,
            left,
            right,
        } = &operand.kind
        else {
            return None;
        };
        if and_op.as_ref() != "&" {
            return None;
        }
        let bits =
            SemanticConstants::try_int64(left).or_else(|| SemanticConstants::try_int64(right))?;
        let slice: u64 = if *width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        if (bits as u64) & slice != 0 {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(0),
                written_to_register: false,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn try_truncated_register_pair(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        frozen: Option<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
            return None;
        };
        if operator.as_ref() != "truncate" {
            return None;
        }
        let TypeConstraint::Integer { width, .. } = &expression.ty else {
            return None;
        };
        if *width > 32 {
            return None;
        }
        let target = expression.ty.clone();
        let operand = self.peel(operand, definitions, frozen, false);
        if let Some((low, _high)) = self.try_low_high_pair(&operand, definitions, frozen) {
            let peeled_low = self.peel(&low, definitions, frozen, false);
            return Some(Self::narrow_to_width(
                &peeled_low,
                &target,
                &expression.evidence,
            ));
        }
        if let SemanticExpressionKind::Binary {
            operator: shift_op,
            left,
            right,
        } = &operand.kind
            && matches!(shift_op.as_ref(), ">>" | ">>u")
            && SemanticConstants::try_int64(right) == Some(32)
            && let Some((low, high)) = self.try_low_high_pair(
                &self.peel(left, definitions, frozen, false),
                definitions,
                frozen,
            )
            && self.is_zero_extended32(&low, definitions, frozen)
        {
            let peeled_high = self.peel(&high, definitions, frozen, false);
            return Some(Self::narrow_to_width(
                &peeled_high,
                &target,
                &expression.evidence,
            ));
        }
        None
    }

    fn try_low_high_pair(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        frozen: Option<i32>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "|" {
            return None;
        }
        let left_meaningful = self.meaningful(left, definitions, frozen);
        let right_meaningful = self.meaningful(right, definitions, frozen);
        if let Some(shifted) = Self::shifted_by_32(&right_meaningful) {
            return Some((left_meaningful, shifted));
        }
        if let Some(shifted) = Self::shifted_by_32(&left_meaningful) {
            return Some((right_meaningful, shifted));
        }
        None
    }

    fn shifted_by_32(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if matches!(operator.as_ref(), "<<" | "<<u")
            && SemanticConstants::try_int64(right) == Some(32)
        {
            return Some(left.clone());
        }
        None
    }

    fn is_zero_extended32(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        frozen: Option<i32>,
    ) -> bool {
        let peeled = self.peel(expression, definitions, frozen, false);
        if matches!(&peeled.ty, TypeConstraint::Integer { width, .. } if *width <= 32) {
            return true;
        }
        if let SemanticExpressionKind::Unary { operator, .. } = &peeled.kind
            && matches!(operator.as_ref(), "truncate" | "zero_extend")
            && matches!(&peeled.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
        {
            return true;
        }
        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind {
            return self.stays_within32(*id, &mut HashSet::new());
        }
        false
    }

    fn stays_within32(&self, id: i32, seen: &mut HashSet<i32>) -> bool {
        if !seen.insert(id) {
            return false;
        }
        let Some(values) = self.assigns.get(&id) else {
            return false;
        };
        let mut any = false;
        for value in values {
            if let SemanticExpressionKind::Local { id: copy, .. } = &value.kind
                && *copy == id
            {
                continue;
            }
            any = true;
            if matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width <= 32) {
                continue;
            }
            if let SemanticExpressionKind::Local { id: other, .. } = &value.kind
                && self.stays_within32(*other, seen)
            {
                continue;
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &value.kind
                && matches!(operator.as_ref(), "+" | "+u")
                && self.is_self_or_narrow(left, id, seen)
                && self.is_self_or_narrow(right, id, seen)
            {
                continue;
            }
            return false;
        }
        any
    }

    fn is_self_or_narrow(
        &self,
        expression: &Arc<SemanticExpression>,
        id: i32,
        seen: &mut HashSet<i32>,
    ) -> bool {
        if matches!(&expression.kind, SemanticExpressionKind::Local { id: local, .. } if *local == id)
        {
            return true;
        }
        if matches!(&expression.kind, SemanticExpressionKind::Constant { .. }) {
            return true;
        }
        if matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width <= 32) {
            return true;
        }
        if let SemanticExpressionKind::Local { id: other, .. } = &expression.kind {
            return self.stays_within32(*other, seen);
        }
        false
    }

    fn narrow_to_width(
        value: &Arc<SemanticExpression>,
        target: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if let TypeConstraint::Integer { width, .. } = &value.ty
            && let TypeConstraint::Integer {
                width: target_width,
                ..
            } = target
            && width == target_width
        {
            return value.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("truncate"),
                operand: value.clone(),
            },
            ty: target.clone(),
            evidence: evidence.clone(),
        })
    }

    fn try_low_bits_range(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "==" {
            return None;
        }
        let masked = if let SemanticExpressionKind::Binary {
            operator: and_op, ..
        } = &left.kind
            && and_op.as_ref() == "&"
            && SemanticConstants::try_int64(right) == Some(0)
        {
            left.clone()
        } else if let SemanticExpressionKind::Binary {
            operator: and_op, ..
        } = &right.kind
            && and_op.as_ref() == "&"
            && SemanticConstants::try_int64(left) == Some(0)
        {
            right.clone()
        } else {
            return None;
        };
        let SemanticExpressionKind::Binary {
            left: and_left,
            right: and_right,
            ..
        } = &masked.kind
        else {
            return None;
        };
        let (operand, mask) = match (
            SemanticConstants::try_int64(and_right),
            SemanticConstants::try_int64(and_left),
        ) {
            (Some(mask), _) => (and_left.clone(), mask),
            (None, Some(mask)) => (and_right.clone(), mask),
            (None, None) => return None,
        };
        let bits = mask as u64;
        let cleared = bits.trailing_zeros() as i64;
        if cleared <= 0 || cleared >= 63 {
            return None;
        }
        let rest = bits >> cleared;
        if rest != (u64::MAX >> cleared) {
            return None;
        }
        let evidence = expression.evidence.clone();
        let limit = 1i64 << cleared;
        let uint32 = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("<"),
                left: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("uint_convert"),
                        operand: operand.clone(),
                    },
                    ty: uint32.clone(),
                    evidence: evidence.clone(),
                }),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(limit),
                        written_to_register: false,
                    },
                    ty: uint32,
                    evidence: evidence.clone(),
                }),
            },
            ty: expression.ty.clone(),
            evidence,
        }))
    }

    fn try_last_element_byte_offset(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">>" | ">>u") {
            return None;
        }
        let asr = SemanticConstants::try_int64(right)?;
        if !(28..=32).contains(&asr) {
            return None;
        }
        let SemanticExpressionKind::Binary {
            operator: sum_op,
            left: sum_left,
            right: sum_right,
        } = &left.kind
        else {
            return None;
        };
        if sum_op.as_ref() != "+" {
            return None;
        }
        let length = Self::try_high_word_minus_one(sum_left, sum_right)
            .or_else(|| Self::try_high_word_minus_one(sum_right, sum_left))?;
        let scale = 32 - asr as i32;
        let evidence = expression.evidence.clone();
        let int32_signed = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let decremented = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("-"),
                left: length.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(1),
                        written_to_register: false,
                    },
                    ty: int32_signed.clone(),
                    evidence: evidence.clone(),
                }),
            },
            ty: expression.ty.clone(),
            evidence: evidence.clone(),
        });
        if scale == 0 {
            return Some(decremented);
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("<<"),
                left: decremented,
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(scale as i64),
                        written_to_register: false,
                    },
                    ty: int32_signed,
                    evidence: evidence.clone(),
                }),
            },
            ty: expression.ty.clone(),
            evidence,
        }))
    }

    fn try_high_word_minus_one(
        constant_side: &Arc<SemanticExpression>,
        shifted_length: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        if SemanticConstants::try_int64(constant_side) != Some(-1i64 << 32) {
            return None;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &shifted_length.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<<" | "lsl")
            || SemanticConstants::try_int64(right) != Some(32)
        {
            return None;
        }
        Some(left.clone())
    }

    fn try_high_word_shift(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">>" | ">>u") {
            return None;
        }
        if !matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. }) {
            return None;
        }
        let amount = SemanticConstants::try_int64(right)?;
        if !(1..=32).contains(&amount) {
            return None;
        }
        let low = Self::high_word(&Self::peel_wide_cast(left))?;
        let evidence = expression.evidence.clone();
        let arithmetic = operator.as_ref() == ">>";
        let extended = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from(if arithmetic {
                    "sign_extend"
                } else {
                    "zero_extend"
                }),
                operand: low.clone(),
            },
            ty: TypeConstraint::Integer {
                width: 64,
                signedness: if arithmetic {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                },
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: evidence.clone(),
        });
        if amount == 32 {
            return Some(extended);
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("<<"),
                left: extended,
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(32 - amount),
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
                }),
            },
            ty: expression.ty.clone(),
            evidence,
        }))
    }

    fn try_high_word_compare(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!=") {
            return None;
        }
        if matches!(
            &left.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        ) || matches!(
            &right.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        ) {
            return None;
        }
        let low = Self::high_word(&Self::peel_wide_cast(left))?;
        if !matches!(&right.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let bound = SemanticConstants::try_int64(right)?;
        let floor = bound >> 32;
        let exact = (bound & 0xFFFF_FFFF) == 0;
        let scaled: Option<i64> = match operator.as_ref() {
            ">=" | "<" => Some(if exact { floor } else { floor + 1 }),
            ">" | "<=" => Some(floor),
            _ => exact.then_some(floor),
        };
        let limit = scaled?;
        if !(i32::MIN as i64..=i32::MAX as i64).contains(&limit) {
            return None;
        }
        let evidence = expression.evidence.clone();
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: low,
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I32(limit as i32),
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
                }),
            },
            ty: expression.ty.clone(),
            evidence,
        }))
    }

    fn high_word(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<<" | "lsl")
                && SemanticConstants::try_int64(right) == Some(32) =>
            {
                Some(Self::low32(left))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                let left_word = Self::high_word(&Self::peel_wide_cast(left))
                    .or_else(|| Self::high_constant(left));
                let right_word = Self::high_word(&Self::peel_wide_cast(right))
                    .or_else(|| Self::high_constant(right));
                let (left_word, right_word) = (left_word?, right_word?);
                if matches!(&left_word.kind, SemanticExpressionKind::Constant { .. })
                    && matches!(&right_word.kind, SemanticExpressionKind::Constant { .. })
                {
                    return None;
                }
                // `h + (-2 << 32)` 写成 `x - 2`。
                let negated_addend = if let SemanticExpressionKind::Constant {
                    value: ConstValue::I32(addend),
                    ..
                } = &right_word.kind
                {
                    *addend < 0 && *addend > i32::MIN
                } else {
                    false
                };
                let (out_operator, out_right) = if negated_addend {
                    let SemanticExpressionKind::Constant {
                        value: ConstValue::I32(addend),
                        ..
                    } = &right_word.kind
                    else {
                        unreachable!()
                    };
                    (
                        if operator.as_ref() == "+" { "-" } else { "+" },
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I32(-addend),
                                written_to_register: false,
                            },
                            ty: right_word.ty.clone(),
                            evidence: right_word.evidence.clone(),
                        }),
                    )
                } else {
                    (operator.as_ref(), right_word.clone())
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(out_operator),
                        left: left_word,
                        right: out_right,
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: expression.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: expression.evidence.clone(),
                }))
            }
            _ => None,
        }
    }

    fn high_constant(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        if !matches!(&expression.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let value = SemanticConstants::try_int64(expression)?;
        if value & 0xFFFF_FFFF != 0 {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I32((value >> 32) as i32),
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
        }))
    }

    fn low32(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width <= 32 && *width != 1)
        {
            return value.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("truncate"),
                operand: value.clone(),
            },
            ty: TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: value.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: value.evidence.clone(),
        })
    }

    fn peel_wide_cast(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(
                operator.as_ref(),
                "cast" | "int_convert" | "uint_convert" | "sign_extend" | "zero_extend"
            )
            && matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. })
            && matches!(&operand.ty, TypeConstraint::Integer { width: 64, .. })
        {
            return operand.clone();
        }
        expression.clone()
    }

    fn try_simd_dup(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() == "arm64.dup" && arguments.len() == 1 {
            return Some(Arc::new(arguments[0].clone()));
        }
        None
    }

    fn try_float_zero_identity(
        &self,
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
        if !matches!(operator.as_ref(), "+" | "+f" | "-" | "-f" | "/" | "/f")
            || !Self::is_float_like_binary(expression)
        {
            return None;
        }
        let left_peeled = self.peel(left, definitions, None, false);
        let right_peeled = self.peel(right, definitions, None, false);
        if matches!(operator.as_ref(), "/" | "/f") {
            return None;
        }
        if Self::is_float_zero(&right_peeled) {
            return Some(left.clone());
        }
        if matches!(operator.as_ref(), "+" | "+f") && Self::is_float_zero(&left_peeled) {
            return Some(right.clone());
        }
        if matches!(operator.as_ref(), "-" | "-f")
            && Self::is_float_zero(&left_peeled)
            && !Self::is_float_zero(&right_peeled)
        {
            let lane = if matches!(
                &right.ty,
                TypeConstraint::Float { .. } | TypeConstraint::ManagedValue { .. }
            ) {
                right.ty.clone()
            } else if matches!(&expression.ty, TypeConstraint::Float { .. }) {
                expression.ty.clone()
            } else {
                TypeConstraint::Float {
                    width: 32,
                    evidence: expression.evidence.clone(),
                }
            };
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("-"),
                    operand: right.clone(),
                },
                ty: lane,
                evidence: expression.evidence.clone(),
            }));
        }
        None
    }

    fn is_float_zero(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        match value {
            ConstValue::F32(v) => *v == 0.0,
            ConstValue::F64(v) => *v == 0.0,
            ConstValue::I32(v) => *v == 0,
            ConstValue::I64(v) => *v == 0,
            ConstValue::U32(v) => *v == 0,
            ConstValue::U64(v) => *v == 0,
            _ => false,
        }
    }

    fn try_float_scale_shift(
        &self,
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
        if !matches!(operator.as_ref(), "<<" | "lsl") {
            return None;
        }
        let peeled_left = self.peel(left, definitions, None, true);
        if !Self::is_float_value(&peeled_left) && !Self::is_float_value(left) {
            return None;
        }
        let peeled_right = self.peel(right, definitions, None, false);
        let bits = Self::try_shift_count(&peeled_right)?;
        if !(1..=8).contains(&bits) {
            return None;
        }
        let element = if matches!(&left.ty, TypeConstraint::Float { .. }) {
            left.ty.clone()
        } else if matches!(&peeled_left.ty, TypeConstraint::Float { .. }) {
            peeled_left.ty.clone()
        } else {
            TypeConstraint::Float {
                width: 32,
                evidence: expression.evidence.clone(),
            }
        };
        let scale_value = if matches!(&element, TypeConstraint::Float { width: 64, .. }) {
            ConstValue::F64((1i64 << bits) as f64)
        } else {
            ConstValue::F32((1i64 << bits) as f32)
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("*"),
                left: left.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: scale_value,
                        written_to_register: false,
                    },
                    ty: element.clone(),
                    evidence: expression.evidence.clone(),
                }),
            },
            ty: element,
            evidence: expression.evidence.clone(),
        }))
    }

    fn is_float_value(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.ty, TypeConstraint::Float { .. })
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(_) | ConstValue::F64(_),
                    ..
                }
            )
            || matches!(&expression.kind, SemanticExpressionKind::Field { .. } if matches!(&expression.ty, TypeConstraint::Float { .. }))
            || matches!(&expression.kind, SemanticExpressionKind::Call { .. } if matches!(&expression.ty, TypeConstraint::Float { .. }))
    }

    fn try_shift_count(expression: &Arc<SemanticExpression>) -> Option<i32> {
        if let Some(integer) = SemanticConstants::try_int64(expression)
            && (0..=31).contains(&integer)
        {
            return Some(integer as i32);
        }
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::F32(v) if *v >= 0.0 && *v <= 31.0 && *v == (*v as i32) as f32 => {
                Some(*v as i32)
            }
            ConstValue::F64(v) if *v >= 0.0 && *v <= 31.0 && *v == (*v as i32) as f64 => {
                Some(*v as i32)
            }
            _ => None,
        }
    }

    fn try_ubfiz_shift(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.ubfiz" || arguments.len() < 3 {
            return None;
        }
        if Self::is_address(&arguments[0]) {
            return None;
        }
        let lsb = SemanticConstants::try_int64(&arguments[1])?;
        let width = SemanticConstants::try_int64(&arguments[2])?;
        if !(1..=63).contains(&lsb) || !(1..=64).contains(&width) {
            return None;
        }
        let source_fits = matches!(&arguments[0].ty, TypeConstraint::Integer { width: src_width, .. } if width >= *src_width as i64);
        if !source_fits && (width < 32 || width + lsb < 64) {
            return None;
        }
        let result_type = if matches!(&expression.ty, TypeConstraint::Integer { .. }) {
            expression.ty.clone()
        } else {
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Unsigned,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("<<"),
                left: Arc::new(arguments[0].clone()),
                right: Arc::new(Self::integer(lsb, expression, None)),
            },
            ty: result_type.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn try_shifted_bit_test(
        expression: &Arc<SemanticExpression>,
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
        let SemanticExpressionKind::Binary {
            operator: and_op,
            left: masked_left,
            right: mask,
        } = &left.kind
        else {
            return None;
        };
        if and_op.as_ref() != "&" || SemanticConstants::try_int64(right) != Some(0) {
            return None;
        }
        let SemanticExpressionKind::Binary {
            operator: shift_op,
            left: source,
            right: count,
        } = &masked_left.kind
        else {
            return None;
        };
        if shift_op.as_ref() != ">>u" || SemanticConstants::try_int64(mask) != Some(1) {
            return None;
        }
        let bit = SemanticConstants::try_int64(count)?;
        if !(1..=62).contains(&bit) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("&"),
                        left: source.clone(),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(1i64 << bit),
                                written_to_register: false,
                            },
                            ty: left.ty.clone(),
                            evidence: left.evidence.clone(),
                        }),
                    },
                    ty: left.ty.clone(),
                    evidence: left.evidence.clone(),
                }),
                right: right.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn try_ubfx(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.ubfx" || arguments.len() < 3 {
            return None;
        }
        if Self::is_address(&arguments[0])
            || matches!(&arguments[0].ty, TypeConstraint::Float { .. })
        {
            return None;
        }
        let lsb = SemanticConstants::try_int64(&arguments[1])?;
        let width = SemanticConstants::try_int64(&arguments[2])?;
        if !(0..=63).contains(&lsb) || !(1..=64).contains(&width) || lsb + width > 64 {
            return None;
        }
        let source = &arguments[0];
        if let TypeConstraint::Integer {
            width: source_width,
            ..
        } = &source.ty
            && lsb == 0
            && width >= *source_width as i64
        {
            return Some(Arc::new(source.clone()));
        }
        let evidence = expression.evidence.clone();
        let result_type = if matches!(&expression.ty, TypeConstraint::Integer { .. }) {
            expression.ty.clone()
        } else {
            TypeConstraint::Integer {
                width: if lsb + width <= 32 { 32 } else { 64 },
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        let shifted = if lsb == 0 {
            Arc::new(source.clone())
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(">>u"),
                    left: Arc::new(source.clone()),
                    right: Arc::new(Self::integer(lsb, expression, None)),
                },
                ty: result_type.clone(),
                evidence: evidence.clone(),
            })
        };
        if width == 64 {
            return Some(shifted);
        }
        if width > 62 {
            return None;
        }
        let mask = (1i64 << width) - 1;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("&"),
                left: shifted,
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(mask),
                        written_to_register: false,
                    },
                    ty: result_type.clone(),
                    evidence: evidence.clone(),
                }),
            },
            ty: result_type,
            evidence,
        }))
    }

    fn try_bfi(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.bfi" || arguments.len() != 4 {
            return None;
        }
        let lsb = SemanticConstants::try_int64(&arguments[2])?;
        let width = SemanticConstants::try_int64(&arguments[3])?;
        if !(0..=63).contains(&lsb) || !(1..=64).contains(&width) || lsb + width > 64 {
            return None;
        }
        if lsb % 8 == 0 && width % 8 == 0 {
            return None;
        }
        let register = if lsb + width <= 32 { 32 } else { 64 };
        if lsb + width != register {
            return None;
        }
        let evidence = expression.evidence.clone();
        let result_type = if matches!(&expression.ty, TypeConstraint::Integer { .. }) {
            expression.ty.clone()
        } else {
            TypeConstraint::Integer {
                width: register as i32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        let source = Arc::new(arguments[1].clone());
        let shifted = if lsb == 0 {
            source.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("<<"),
                    left: source.clone(),
                    right: Arc::new(Self::integer(lsb, expression, None)),
                },
                ty: result_type.clone(),
                evidence: evidence.clone(),
            })
        };
        let old = &arguments[0];
        match SemanticConstants::try_int64(old) {
            None => {
                if lsb == 0 {
                    return Some(shifted);
                }
                let low_mask = (1i64 << lsb) - 1;
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("|"),
                        left: shifted,
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from("&"),
                                left: Arc::new(old.clone()),
                                right: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::I64(low_mask),
                                        written_to_register: false,
                                    },
                                    ty: result_type.clone(),
                                    evidence: evidence.clone(),
                                }),
                            },
                            ty: result_type.clone(),
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: result_type,
                    evidence,
                }))
            }
            Some(old_bits) => {
                let preserved = if lsb == 0 {
                    0
                } else {
                    old_bits & ((1i64 << lsb) - 1)
                };
                if preserved == 0 {
                    return Some(shifted);
                }
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("|"),
                        left: shifted,
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(preserved),
                                written_to_register: false,
                            },
                            ty: result_type.clone(),
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: result_type,
                    evidence,
                }))
            }
        }
    }

    fn try_bit_clear(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "arm64.bic"
            && arguments.len() == 2
        {
            let (left, right) = (
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
            );
            if self.same(&left, &right, definitions) {
                return Some(Arc::new(Self::integer(0, expression, None)));
            }
            let peeled_right = self.peel(&right, definitions, None, false);
            if let Some(mask) = SemanticConstants::try_int64(&peeled_right) {
                let bic_type = if matches!(&expression.ty, TypeConstraint::Integer { .. }) {
                    expression.ty.clone()
                } else {
                    TypeConstraint::Integer {
                        width: if (i32::MIN as i64..=u32::MAX as i64).contains(&mask) {
                            32
                        } else {
                            64
                        },
                        signedness: Signedness::Unsigned,
                        evidence: expression.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    }
                };
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("&"),
                        left: left.clone(),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unary {
                                operator: Arc::from("~"),
                                operand: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::I64(mask),
                                        written_to_register: false,
                                    },
                                    ty: bic_type.clone(),
                                    evidence: expression.evidence.clone(),
                                }),
                            },
                            ty: bic_type.clone(),
                            evidence: expression.evidence.clone(),
                        }),
                    },
                    ty: bic_type,
                    evidence: expression.evidence.clone(),
                }));
            }
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("&"),
                    left: left.clone(),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("~"),
                            operand: right.clone(),
                        },
                        ty: right.ty.clone(),
                        evidence: expression.evidence.clone(),
                    }),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }));
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "&"
        {
            if let Some(negated) = Self::try_bitwise_not(right)
                && self.same(left, &negated, definitions)
            {
                return Some(Arc::new(Self::integer(0, expression, None)));
            }
            if let Some(negated) = Self::try_bitwise_not(left)
                && self.same(right, &negated, definitions)
            {
                return Some(Arc::new(Self::integer(0, expression, None)));
            }
        }
        None
    }

    fn try_float_doubling(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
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
        let TypeConstraint::Float { width, .. } = &expression.ty else {
            return None;
        };
        if !matches!(width, 32 | 64) || !Self::is_plain_read(left) {
            return None;
        }
        if !SemanticDefinitions::structurally_equal(left, right) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if operator.as_ref() == "+f" { "*f" } else { "*" }),
                left: left.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: if *width == 32 {
                            ConstValue::F32(2.0)
                        } else {
                            ConstValue::F64(2.0)
                        },
                        written_to_register: false,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn is_plain_read(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_plain_read(receiver),
            _ => false,
        }
    }

    fn try_covered_mask(
        &self,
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
        let (operand, mask) = match (
            SemanticConstants::try_int64(right),
            SemanticConstants::try_int64(left),
        ) {
            (Some(mask), _) => (left.clone(), mask),
            (None, Some(mask)) => (right.clone(), mask),
            (None, None) => return None,
        };
        if let SemanticExpressionKind::Local { id, .. } = &operand.kind
            && self.by_ref.contains(id)
        {
            return None;
        }
        let values: Vec<Arc<SemanticExpression>> =
            if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                match self.assigns.get(id) {
                    Some(values) => values.clone(),
                    None => match definitions.get(id) {
                        Some(single) => vec![single.clone()],
                        None => Vec::new(),
                    },
                }
            } else {
                vec![operand.clone()]
            };
        let mut any = false;
        for assigned in &values {
            any = true;
            let value = SemanticDefinitions::deref(assigned, definitions);
            if !matches!(
                &value.kind,
                SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::Parameter { .. }
            ) {
                return None;
            }
            let bits: i64 = match &value.ty {
                TypeConstraint::Integer { width: 1, .. } => 8,
                TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Unsigned,
                    ..
                } if matches!(width, 8 | 16 | 32) => *width as i64,
                _ => 0,
            };
            let covered: u64 = if bits == 0 { 0 } else { (1u64 << bits) - 1 };
            if bits == 0 || ((mask as u64) & covered) != covered {
                return None;
            }
        }
        any.then(|| operand.clone())
    }

    fn try_algebraic_identity(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if Self::is_float_like_binary(expression)
            || Self::is_address(left)
            || Self::is_address(right)
        {
            return None;
        }
        let left_zero = SemanticConstants::try_int64(left) == Some(0);
        let right_zero = SemanticConstants::try_int64(right) == Some(0);
        let left_ones = SemanticConstants::try_int64(left) == Some(-1);
        let right_ones = SemanticConstants::try_int64(right) == Some(-1);
        match operator.as_ref() {
            "|" if left_zero => Some(right.clone()),
            "|" if right_zero => Some(left.clone()),
            "^" if left_zero => Some(right.clone()),
            "^" if right_zero => Some(left.clone()),
            "&" if left_zero || right_zero => Some(Arc::new(Self::integer(0, expression, None))),
            "&" if left_ones => Some(right.clone()),
            "&" if right_ones => Some(left.clone()),
            _ => None,
        }
    }

    fn try_sign_bit_compare(
        &self,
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
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }
        let equal = matches!(operator.as_ref(), "==" | "eq");
        let tested = if SemanticConstants::try_int64(&self.peel(right, definitions, None, false))
            == Some(0)
        {
            left.clone()
        } else if SemanticConstants::try_int64(&self.peel(left, definitions, None, false))
            == Some(0)
        {
            right.clone()
        } else {
            return None;
        };
        let peeled_tested = self.peel(&tested, definitions, None, false);
        let (value, set_means_negative, sign_width) =
            self.try_sign_bit(&peeled_tested, definitions)?;
        if !Self::can_fold_sign_bit_as_integer(&value, definitions) {
            return None;
        }
        let negative = if equal {
            !set_means_negative
        } else {
            set_means_negative
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if negative { "<" } else { ">=" }),
                left: value.clone(),
                right: Arc::new(Self::integer(0, &value, Some(sign_width))),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn can_fold_sign_bit_as_integer(
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        !Self::is_address(value)
            && (matches!(&value.ty, TypeConstraint::Integer { signedness, .. } if *signedness != Signedness::Unsigned)
                || matches!(&value.ty, TypeConstraint::Unknown { .. }))
            && !(match &value.kind {
                SemanticExpressionKind::Local { id, .. } => definitions.get(id),
                _ => None,
            }
            .is_some_and(|defined| {
                matches!(
                    &defined.ty,
                    TypeConstraint::ManagedValue { .. }
                        | TypeConstraint::Float { .. }
                        | TypeConstraint::Enum { .. }
                )
            }))
    }

    /// 符号位测试：返回 (被测值, 置位即负, 符号宽度)。
    fn try_sign_bit(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, bool, i32)> {
        let peeled = self.peel(expression, definitions, None, false);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && operator.as_ref() == "&"
        {
            if Self::is_sign_mask(right)
                && SemanticConstants::try_int64(&self.peel(left, definitions, None, false))
                    .is_none()
            {
                let width = Self::mask_width(right);
                return Some((self.materialize(left, width, definitions), true, width));
            }
            if Self::is_sign_mask(left)
                && SemanticConstants::try_int64(&self.peel(right, definitions, None, false))
                    .is_none()
            {
                let width = Self::mask_width(left);
                return Some((self.materialize(right, width, definitions), true, width));
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && matches!(operator.as_ref(), ">>u" | ">>")
        {
            let bits = SemanticConstants::try_int64(&self.peel(right, definitions, None, false))?;
            if !matches!(bits, 31 | 63) {
                return None;
            }
            let width = if bits == 31 { 32 } else { 64 };
            let operand = self.peel(left, definitions, None, false);
            if let Some(inverted) = Self::try_bitwise_not(&operand) {
                return Some((
                    self.materialize(&inverted, width, definitions),
                    false,
                    width,
                ));
            }
            return Some((self.materialize(left, width, definitions), true, width));
        }
        None
    }

    fn mask_width(mask: &Arc<SemanticExpression>) -> i32 {
        if SemanticConstants::try_int64(mask) == Some(1i64 << 31) {
            32
        } else {
            64
        }
    }

    fn is_sign_mask(expression: &Arc<SemanticExpression>) -> bool {
        matches!(
            SemanticConstants::try_int64(expression),
            Some(value) if value == (1i64 << 31) || value == (1u64 << 63) as i64
        )
    }

    fn try_bitwise_not(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "~" => {
                Some(operand.clone())
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.mvn" && arguments.len() == 1 => {
                Some(Arc::new(arguments[0].clone()))
            }
            _ => None,
        }
    }

    fn try_merged_null_test(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        fn is_zero_literal(value: &Arc<SemanticExpression>) -> bool {
            matches!(
                &value.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Null,
                    ..
                }
            ) || SemanticConstants::try_int64(value) == Some(0)
        }
        fn is_null_testable(value: &Arc<SemanticExpression>) -> bool {
            matches!(
                &value.ty,
                TypeConstraint::ManagedReference { ty: Some(_), .. }
            ) && matches!(
                &value.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
            )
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
        let or_side = if is_zero_literal(right) {
            left
        } else if is_zero_literal(left) {
            right
        } else {
            return None;
        };
        let SemanticExpressionKind::Binary {
            operator: or_op,
            left: first,
            right: second,
        } = &or_side.kind
        else {
            return None;
        };
        if or_op.as_ref() != "|" || !is_null_testable(first) || !is_null_testable(second) {
            return None;
        }
        let evidence = expression.evidence.clone();
        let boolean = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let null_constant = |reference: &Arc<SemanticExpression>| SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                written_to_register: false,
            },
            ty: reference.ty.clone(),
            evidence: evidence.clone(),
        };
        let test = |reference: &Arc<SemanticExpression>| SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: reference.clone(),
                right: Arc::new(null_constant(reference)),
            },
            ty: boolean.clone(),
            evidence: evidence.clone(),
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if operator.as_ref() == "==" {
                    "&&"
                } else {
                    "||"
                }),
                left: Arc::new(test(first)),
                right: Arc::new(test(second)),
            },
            ty: boolean,
            evidence,
        }))
    }

    fn try_non_negative_zero_extension(
        &self,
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
        if operator.as_ref() != "&" || Self::is_float_like_binary(expression) {
            return None;
        }
        for (value, constant) in [(left, right), (right, left)] {
            let peeled_constant = self.peel(constant, definitions, None, false);
            if SemanticConstants::try_int64(&peeled_constant) == Some(0xFFFF_FFFF)
                && self.is_array_length(value, definitions, 0)
            {
                return Some(value.clone());
            }
        }
        None
    }

    fn is_array_length(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        depth: i32,
    ) -> bool {
        if depth >= 4 {
            return false;
        }
        let peeled = self.peel(expression, definitions, None, true);
        match &peeled.kind {
            SemanticExpressionKind::Field {
                key,
                is_static: false,
                ..
            } => {
                key.name.as_ref() == "Length"
                    && (key.declaring_type.namespace.as_ref() == "System"
                        && key.declaring_type.name.as_ref() == "Array"
                        || ManagedArrayType::rank_of_name(&key.declaring_type.name) >= 1)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&" => {
                let right_peeled = self.peel(right, definitions, None, true);
                let left_peeled = self.peel(left, definitions, None, true);
                (SemanticConstants::try_int64(&right_peeled) == Some(0xFFFF_FFFF)
                    && self.is_array_length(left, definitions, depth + 1))
                    || (SemanticConstants::try_int64(&left_peeled) == Some(0xFFFF_FFFF)
                        && self.is_array_length(right, definitions, depth + 1))
            }
            _ => false,
        }
    }

    fn try_power_of_two_quotient(
        &self,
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
        if operator.as_ref() != ">>" || Self::is_float_like_binary(expression) {
            return None;
        }
        let amount = SemanticConstants::try_int64(&self.peel(right, definitions, None, false))?;
        if !(1..=30).contains(&amount) {
            return None;
        }
        let peeled_left = self.peel(left, definitions, None, false);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled_left.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
            return None;
        }
        let (condition, when_true, when_false) = (
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            Arc::new(arguments[2].clone()),
        );
        let peeled_condition = self.peel(&condition, definitions, None, false);
        let (negative, biased, plain) = match &peeled_condition.kind {
            SemanticExpressionKind::Binary {
                operator: cmp_op,
                left: tested,
                right: zero,
            } if cmp_op.as_ref() == "<"
                && SemanticConstants::try_int64(&self.peel(zero, definitions, None, false))
                    == Some(0) =>
            {
                (tested.clone(), when_true.clone(), when_false.clone())
            }
            SemanticExpressionKind::Binary {
                operator: cmp_op,
                left: tested,
                right: zero,
            } if cmp_op.as_ref() == ">="
                && SemanticConstants::try_int64(&self.peel(zero, definitions, None, false))
                    == Some(0) =>
            {
                (tested.clone(), when_false.clone(), when_true.clone())
            }
            _ => return None,
        };
        let peeled_biased = self.peel(&biased, definitions, None, false);
        let SemanticExpressionKind::Binary {
            operator: sum_op,
            left: sum_left,
            right: sum_right,
        } = &peeled_biased.kind
        else {
            return None;
        };
        if sum_op.as_ref() != "+" || !self.same(&plain, &negative, definitions) {
            return None;
        }
        let bias = (1i64 << amount) - 1;
        let biased_right =
            SemanticConstants::try_int64(&self.peel(sum_right, definitions, None, false))
                == Some(bias)
                && self.same(sum_left, &negative, definitions);
        let biased_left =
            SemanticConstants::try_int64(&self.peel(sum_left, definitions, None, false))
                == Some(bias)
                && self.same(sum_right, &negative, definitions);
        if !biased_right && !biased_left {
            return None;
        }
        let dividend = self.peel(&negative, definitions, None, false);
        let quotient_type = if matches!(
            &dividend.ty,
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                ..
            }
        ) {
            dividend.ty.clone()
        } else {
            expression.ty.clone()
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("/"),
                left: dividend.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(1i64 << amount),
                        written_to_register: false,
                    },
                    ty: quotient_type.clone(),
                    evidence: expression.evidence.clone(),
                }),
            },
            ty: quotient_type,
            evidence: expression.evidence.clone(),
        }))
    }

    fn try_sign_clamp(
        &self,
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
        if operator.as_ref() != "&" || Self::is_float_like_binary(expression) {
            return None;
        }
        for (value, sign) in [(left, right), (right, left)] {
            let peeled_sign = self.peel(sign, definitions, None, false);
            let inverted_operand = Self::try_bitwise_not(&peeled_sign);
            let (shift_source, inverted) = match &inverted_operand {
                Some(operand) => (operand.clone(), true),
                None => (peeled_sign.clone(), false),
            };
            let Some((shifted, amount, arithmetic)) = self.try_shift(&shift_source, definitions)
            else {
                continue;
            };
            if !arithmetic || !matches!(amount, 31 | 63) || !self.same(&shifted, value, definitions)
            {
                continue;
            }
            let clamped = self.peel(value, definitions, None, false);
            let want_width = if amount == 31 { 32 } else { 64 };
            let result_type = if matches!(&clamped.ty, TypeConstraint::Integer { width, signedness: Signedness::Signed, .. } if *width == want_width)
            {
                clamped.ty.clone()
            } else {
                TypeConstraint::Integer {
                    width: want_width,
                    signedness: Signedness::Signed,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                }
            };
            let name = if inverted { "Max" } else { "Min" };
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(MethodKey::new(
                        TypeKey::new("mscorlib.dll", "System", "Math"),
                        name,
                    )),
                    display_name: Arc::from(name),
                    receiver: None,
                    arguments: Arc::from(vec![
                        (*clamped).clone(),
                        SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(0),
                                written_to_register: false,
                            },
                            ty: result_type.clone(),
                            evidence: expression.evidence.clone(),
                        },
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
                ty: result_type,
                evidence: expression.evidence.clone(),
            }));
        }
        None
    }

    fn integer(
        value: i64,
        origin: &Arc<SemanticExpression>,
        fallback_width: Option<i32>,
    ) -> SemanticExpression {
        let ty = if matches!(&origin.ty, TypeConstraint::Integer { .. }) {
            origin.ty.clone()
        } else {
            TypeConstraint::Integer {
                width: fallback_width.unwrap_or(32),
                signedness: Signedness::Signed,
                evidence: origin.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(value),
                written_to_register: false,
            },
            ty,
            evidence: origin.evidence.clone(),
        }
    }

    fn divide(
        dividend: &Arc<SemanticExpression>,
        divisor: i32,
        signed: bool,
        origin: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if signed { "/" } else { "/u" }),
                left: dividend.clone(),
                right: Arc::new(Self::integer(divisor as i64, origin, None)),
            },
            ty: origin.ty.clone(),
            evidence: origin.evidence.clone(),
        })
    }

    /// `>>` / `>>u`（链式移位合并总移位）：返回 (值, 总移位, 算术?)。
    fn try_shift(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i32, bool)> {
        let peeled = self.peel(expression, definitions, None, false);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">>" | ">>u") {
            return None;
        }
        let bits = SemanticConstants::try_int64(&self.peel(right, definitions, None, false))?;
        if !(0..=63).contains(&bits) {
            return None;
        }
        let mut value = self.peel(left, definitions, None, false);
        let mut amount = bits as i32;
        let arithmetic = operator.as_ref() == ">>";
        while let SemanticExpressionKind::Binary {
            operator: inner_op,
            left: inner_left,
            right: inner_right,
        } = &value.kind
        {
            if !matches!(inner_op.as_ref(), ">>" | ">>u") {
                break;
            }
            let Some(more) =
                SemanticConstants::try_int64(&self.peel(inner_right, definitions, None, false))
            else {
                break;
            };
            if !(1..64).contains(&more) || amount + more as i32 > 63 {
                break;
            }
            value = self.peel(inner_left, definitions, None, false);
            amount += more as i32;
        }
        Some((value, amount, arithmetic))
    }

    fn try_magic_product(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        sign_extended: bool,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let peeled = self.peel(expression, definitions, None, false);
        match &peeled.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.smull" | "arm64.umull" | "arm64.smulh")
                && arguments.len() == 2 =>
            {
                self.try_magic_pair(
                    &Arc::new(arguments[0].clone()),
                    &Arc::new(arguments[1].clone()),
                    definitions,
                    sign_extended,
                )
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                self.try_magic_pair(left, right, definitions, sign_extended)
            }
            _ => None,
        }
    }

    fn try_magic_pair(
        &self,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
        sign_extended: bool,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let magic_of = |operand: &Arc<SemanticExpression>| -> Option<i64> {
            let peeled = self.peel(operand, definitions, None, false);
            let value = SemanticConstants::try_int64(&peeled)?;
            if Self::is_plausible_magic(value) {
                Some(value)
            } else if sign_extended && (i32::MIN as i64..0).contains(&value) {
                Some(value)
            } else {
                None
            }
        };
        if let Some(magic) = magic_of(right) {
            return Some((self.peel(left, definitions, None, false), magic));
        }
        if let Some(magic) = magic_of(left) {
            return Some((self.peel(right, definitions, None, false), magic));
        }
        None
    }

    fn is_plausible_magic(magic: i64) -> bool {
        magic > 1
    }

    fn high_product_shift(
        &self,
        product: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> i32 {
        let peeled = self.peel(product, definitions, None, false);
        if matches!(&peeled.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "arm64.smulh")
        {
            64
        } else {
            0
        }
    }

    fn is_unsigned_product(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let peeled = self.peel(expression, definitions, None, false);
        match &peeled.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() == "arm64.umull",
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*"
                && matches!(
                    &peeled.ty,
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Unsigned,
                        ..
                    }
                ) =>
            {
                Self::is_zero_extended_word(left) && Self::is_zero_extended_word(right)
            }
            _ => false,
        }
    }

    fn is_zero_extended_word(operand: &Arc<SemanticExpression>) -> bool {
        matches!(&operand.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "zero_extend")
            || SemanticConstants::try_int64(operand)
                .is_some_and(|value| (0..=u32::MAX as i64).contains(&value))
    }

    fn try_split_sign_and_quotient(
        &self,
        maybe_sign: &Arc<SemanticExpression>,
        maybe_quotient: &Arc<SemanticExpression>,
        definitions: &Definitions,
        sign_extended: bool,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, i32)> {
        let (product, shift, _arithmetic) = self.try_shift(maybe_quotient, definitions)?;
        let (dividend, _magic) = self.try_magic_product(&product, definitions, sign_extended)?;
        let is_sign = self.is_product_sign(maybe_sign, &product, definitions)
            || self.is_operand_sign(maybe_sign, &dividend, definitions);
        is_sign.then_some((product, dividend, shift))
    }

    fn is_product_sign(
        &self,
        expression: &Arc<SemanticExpression>,
        product: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        matches!(self.try_shift(expression, definitions), Some((value, 63, false)) if self.same(&value, product, definitions))
    }

    fn is_operand_sign(
        &self,
        expression: &Arc<SemanticExpression>,
        operand: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        matches!(self.try_shift(expression, definitions), Some((value, amount, _)) if matches!(amount, 31 | 63) && self.same(&value, operand, definitions))
    }

    fn try_signed_magic_div(
        &self,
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
        if operator.as_ref() != "+" {
            return None;
        }
        let (product, dividend, shift) = self
            .try_split_sign_and_quotient(left, right, definitions, false)
            .or_else(|| self.try_split_sign_and_quotient(right, left, definitions, false))?;
        let (from_product, magic) = self.try_magic_product(&product, definitions, false)?;
        if !self.same(&from_product, &dividend, definitions) {
            return None;
        }
        let divisor = Self::try_recover_divisor(
            magic,
            shift + self.high_product_shift(&product, definitions),
            true,
        )?;
        Some(Self::divide(&dividend, divisor, true, expression))
    }

    fn try_negative_magic_div(
        &self,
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
        if operator.as_ref() != "+" {
            return None;
        }
        let (sum, extra) = match self.try_adjusted_quotient(left, right, definitions) {
            Some(pair) => pair,
            None => self.try_adjusted_quotient(right, left, definitions)?,
        };
        let (dividend, magic) = self.try_added_high_half(&sum, definitions)?;
        let bits = magic & 0xFFFF_FFFF;
        if bits < 0x8000_0000 {
            return None;
        }
        let divisor = Self::try_recover_divisor(bits, 32 + extra, true)?;
        Some(Self::divide(&dividend, divisor, true, expression))
    }

    fn try_negative_divisor_div(
        &self,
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
        if operator.as_ref() != "+" {
            return None;
        }
        // 正魔数路：h = 高半(n·M) - n; q = (h >> s) + (h >>> 31)（经 TryAdjustedQuotient 或 s=0 自身符号）。
        let adjusted_or_self = self
            .try_adjusted_quotient(left, right, definitions)
            .map(|(sum, extra)| (sum, extra))
            .or_else(|| self.try_adjusted_quotient(right, left, definitions))
            .or_else(|| {
                self.is_self_sign(left, right, definitions)
                    .then(|| (self.peel(left, definitions, None, false), 0))
            })
            .or_else(|| {
                self.is_self_sign(right, left, definitions)
                    .then(|| (self.peel(right, definitions, None, false), 0))
            });
        if let Some((sum, extra)) = adjusted_or_self
            && let Some((dividend, magic)) = self.try_subtracted_high_half(&sum, definitions)
            && let Some(divisor) = Self::try_negative_divisor(magic, extra)
        {
            return Some(Self::divide(&dividend, divisor, true, expression));
        }
        // 负魔数路：p = n·M; q = (p >> 32+s) + (p >>> 63)。
        if let Some((product, dividend, shift)) = self
            .try_split_sign_and_quotient(left, right, definitions, true)
            .or_else(|| self.try_split_sign_and_quotient(right, left, definitions, true))
            && shift >= 32
            && let Some((from_product, magic)) = self.try_magic_product(&product, definitions, true)
            && magic < 0
            && self.same(&from_product, &dividend, definitions)
            && let Some(divisor) = Self::try_negative_divisor(magic, shift - 32)
        {
            return Some(Self::divide(&dividend, divisor, true, expression));
        }
        None
    }

    fn is_self_sign(
        &self,
        maybe_sum: &Arc<SemanticExpression>,
        maybe_sign: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let sum = self.peel(maybe_sum, definitions, None, false);
        matches!(self.try_shift(maybe_sign, definitions), Some((signed, 31, false)) if self.same(&sum, &signed, definitions))
    }

    fn try_subtracted_high_half(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let peeled = self.peel(expression, definitions, None, false);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if operator.as_ref() != "-" {
            return None;
        }
        self.try_high_half(left, right, definitions)
    }

    fn try_negative_divisor(magic: i64, shift: i32) -> Option<i32> {
        let bits = magic as u32;
        if !(0..=30).contains(&shift) || bits == 0 {
            return None;
        }
        // 负除数的魔数是 -(2^(32+s) / |d| + 1)（模 2^32）。
        let scale = 2f64.powi(32 + shift);
        let estimate = (scale / (4_294_967_296.0 - bits as f64)).round();
        if estimate < MIN_DIVISOR as f64 || estimate > i32::MAX as f64 {
            return None;
        }
        let candidate = -(estimate as i32);
        let (expected, expected_shift) = Self::signed_magic(candidate);
        if expected != bits as i32 || expected_shift != shift {
            return None;
        }
        Some(candidate)
    }

    /// Hacker's Delight 图 10-1：32 位有符号除以常数 d 的魔数和移位。
    fn signed_magic(d: i32) -> (i32, i32) {
        let two31: u32 = 0x8000_0000;
        let ad = (d as i64).unsigned_abs() as u32;
        let t = two31.wrapping_add((d as u32) >> 31);
        let anc = t.wrapping_sub(1).wrapping_sub(t % ad);
        let mut p = 31i32;
        let mut q1 = two31 / anc;
        let mut r1 = two31 - q1.wrapping_mul(anc);
        let mut q2 = two31 / ad;
        let mut r2 = two31 - q2.wrapping_mul(ad);
        loop {
            p += 1;
            q1 = q1.wrapping_mul(2);
            r1 = r1.wrapping_mul(2);
            if r1 >= anc {
                q1 = q1.wrapping_add(1);
                r1 -= anc;
            }
            q2 = q2.wrapping_mul(2);
            r2 = r2.wrapping_mul(2);
            if r2 >= ad {
                q2 = q2.wrapping_add(1);
                r2 -= ad;
            }
            let delta = ad - r2;
            if !(q1 < delta || (q1 == delta && r1 == 0)) {
                break;
            }
        }
        let magic = q2.wrapping_add(1) as i32;
        (if d < 0 { magic.wrapping_neg() } else { magic }, p - 32)
    }

    fn try_adjusted_quotient(
        &self,
        maybe_shift: &Arc<SemanticExpression>,
        maybe_sign: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i32)> {
        let (sum, extra, _shift_arithmetic) = self.try_shift(maybe_shift, definitions)?;
        if !(1..=30).contains(&extra) {
            return None;
        }
        let (sign_sum, sign_bits, sign_arithmetic) = self.try_shift(maybe_sign, definitions)?;
        if sign_arithmetic || sign_bits != 31 || !self.same(&sum, &sign_sum, definitions) {
            return None;
        }
        Some((sum, extra))
    }

    fn try_added_high_half(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let peeled = self.peel(expression, definitions, None, false);
        let (left, right) = if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && operator.as_ref() == "+"
        {
            (left.clone(), right.clone())
        } else if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
            && matches!(name.as_ref(), "arm64.add" | "ptr.add")
            && arguments.len() >= 2
        {
            (
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
            )
        } else {
            return None;
        };
        self.try_high_half(&left, &right, definitions)
            .or_else(|| self.try_high_half(&right, &left, definitions))
    }

    fn try_high_half(
        &self,
        maybe_high: &Arc<SemanticExpression>,
        maybe_dividend: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let (product, amount, arithmetic) = self.try_shift(maybe_high, definitions)?;
        if arithmetic || amount != 32 {
            return None;
        }
        let (dividend, magic) = self.try_magic_product(&product, definitions, true)?;
        self.same(&dividend, maybe_dividend, definitions)
            .then_some((dividend, magic))
    }

    fn try_unsigned_magic_div(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let (product, shift, arithmetic) = self.try_shift(expression, definitions)?;
        if arithmetic {
            return None;
        }
        let (dividend, magic) = self.try_magic_product(&product, definitions, false)?;
        if !self.is_unsigned_product(&product, definitions) {
            return None;
        }
        let divisor = Self::try_recover_divisor(magic, shift, false)?;
        Some(Self::divide(&dividend, divisor, false, expression))
    }

    fn try_wide_unsigned_magic_div(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut amount = 0i32;
        let mut value = self.peel(expression, definitions, None, false);
        if let Some((shifted, shift, arithmetic)) = self.try_shift(expression, definitions) {
            if arithmetic {
                return None;
            }
            value = shifted;
            amount = shift;
        }
        if let Some((dividend, magic)) = self.try_wide_magic_product(&value, definitions) {
            if let Some((unshifted, pre_shift, pre_arithmetic)) =
                self.try_shift(&dividend, definitions)
                && !pre_arithmetic
                && (1..64).contains(&pre_shift)
                && let Some(pre_shifted) = self.wide_quotient(
                    &unshifted,
                    magic,
                    64 + amount,
                    expression,
                    definitions,
                    pre_shift,
                )
            {
                return Some(pre_shifted);
            }
            return self.wide_quotient(&dividend, magic, 64 + amount, expression, definitions, 0);
        }
        // 加移修正：((n - t) >>u 1) + t，t = umulh(n, M)；有效魔数 2^64 + M，k = 65 + 移位。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
            && operator.as_ref() == "+"
        {
            let round_up = self
                .try_round_up_half(left, right, definitions)
                .or_else(|| self.try_round_up_half(right, left, definitions));
            if let Some((dividend, magic)) = round_up {
                let effective = (1i128 << 64) + magic as i128;
                return self.wide_quotient_magic(
                    &dividend,
                    effective,
                    65 + amount,
                    expression,
                    definitions,
                    0,
                );
            }
        }
        None
    }

    fn try_wide_magic_product(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i128)> {
        let peeled = self.peel(expression, definitions, None, false);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.umulh" || arguments.len() != 2 {
            return None;
        }
        let (dividend, bits) = if let Some(bits) = SemanticConstants::try_int64(&self.peel(
            &Arc::new(arguments[1].clone()),
            definitions,
            None,
            false,
        )) {
            (
                self.peel(&Arc::new(arguments[0].clone()), definitions, None, false),
                bits,
            )
        } else if let Some(bits) = SemanticConstants::try_int64(&self.peel(
            &Arc::new(arguments[0].clone()),
            definitions,
            None,
            false,
        )) {
            (
                self.peel(&Arc::new(arguments[1].clone()), definitions, None, false),
                bits,
            )
        } else {
            return None;
        };
        let magic = bits as u64 as i128;
        (magic > 1).then_some((dividend, magic))
    }

    fn try_round_up_half(
        &self,
        halved: &Arc<SemanticExpression>,
        high: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i128)> {
        let (difference, one, arithmetic) = self.try_shift(halved, definitions)?;
        if arithmetic || one != 1 {
            return None;
        }
        let peeled_diff = self.peel(&difference, definitions, None, false);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled_diff.kind
        else {
            return None;
        };
        if operator.as_ref() != "-" {
            return None;
        }
        let (dividend, magic) = self.try_wide_magic_product(high, definitions)?;
        let high_peeled = self.peel(high, definitions, None, false);
        if !self.same(
            &self.peel(right, definitions, None, false),
            &high_peeled,
            definitions,
        ) {
            return None;
        }
        if !self.same(
            &self.peel(left, definitions, None, false),
            &dividend,
            definitions,
        ) {
            return None;
        }
        Some((dividend, magic))
    }

    fn wide_quotient(
        &self,
        dividend: &Arc<SemanticExpression>,
        magic: i128,
        total_shift: i32,
        origin: &Arc<SemanticExpression>,
        definitions: &Definitions,
        pre_shift: i32,
    ) -> Option<Arc<SemanticExpression>> {
        self.wide_quotient_magic(dividend, magic, total_shift, origin, definitions, pre_shift)
    }

    fn wide_quotient_magic(
        &self,
        dividend: &Arc<SemanticExpression>,
        magic: i128,
        total_shift: i32,
        origin: &Arc<SemanticExpression>,
        definitions: &Definitions,
        pre_shift: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let raw_bits =
            if Self::is_zero_extended_word(&self.peel(dividend, definitions, None, false)) {
                32
            } else {
                64
            };
        let bits = raw_bits - pre_shift;
        if bits <= 0 || total_shift < bits || total_shift > 128 + bits {
            return None;
        }
        let power: i128 = 1i128.checked_shl(total_shift as u32)?;
        let odd_divisor = (power + magic - 1) / magic;
        let product = magic.checked_mul(odd_divisor)?;
        let divisor = odd_divisor.checked_shl(pre_shift as u32)?;
        let slack = 1i128.checked_shl((total_shift - bits) as u32)?;
        let bound = power.checked_add(slack)?;
        if odd_divisor < 2 || divisor > u64::MAX as i128 || product < power || product > bound {
            return None;
        }
        let result_type = TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Unsigned,
            evidence: origin.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("/u"),
                left: dividend.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(divisor as u64 as i64),
                        written_to_register: false,
                    },
                    ty: result_type.clone(),
                    evidence: origin.evidence.clone(),
                }),
            },
            ty: if matches!(&origin.ty, TypeConstraint::Integer { .. }) {
                origin.ty.clone()
            } else {
                result_type
            },
            evidence: origin.evidence.clone(),
        }))
    }

    fn try_signed_wide_magic_div(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        truncated: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let peeled = self.peel(expression, definitions, None, false);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if operator.as_ref() != "+" {
            return None;
        }
        for (quotient_side, sign_side) in [(left, right), (right, left)] {
            let Some((sign_of, sign_shift, sign_arithmetic)) =
                self.try_shift(sign_side, definitions)
            else {
                continue;
            };
            if sign_arithmetic || sign_shift != 63 {
                continue;
            }
            let effective_truncated = truncated
                || matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width <= 32);
            let mut high = self.peel(quotient_side, definitions, None, false);
            let mut shift = 0i32;
            if let Some((shifted, amount, arithmetic)) = self.try_shift(quotient_side, definitions)
            {
                let non_negative = self
                    .value_range(&shifted, definitions, 0)
                    .is_some_and(|range| range.0 >= 0);
                if !arithmetic && !(effective_truncated && amount <= 32) && !non_negative {
                    continue;
                }
                high = shifted;
                shift = amount;
            }
            let quotient_peeled = self.peel(quotient_side, definitions, None, false);
            if !self.same(&sign_of, &high, definitions)
                && !self.same(&sign_of, &quotient_peeled, definitions)
            {
                continue;
            }
            let Some((dividend, magic, adjustment)) = self.try_signed_high(&high, definitions)
            else {
                continue;
            };
            let Some(divisor) = Self::signed_wide_divisor(magic, shift, adjustment) else {
                continue;
            };
            let divisor_type = if matches!(&dividend.ty, TypeConstraint::Integer { width: 64, .. })
            {
                dividend.ty.clone()
            } else {
                TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Signed,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                }
            };
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("/"),
                    left: dividend.clone(),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(divisor),
                            written_to_register: false,
                        },
                        ty: divisor_type.clone(),
                        evidence: expression.evidence.clone(),
                    }),
                },
                ty: if matches!(&expression.ty, TypeConstraint::Integer { .. }) {
                    expression.ty.clone()
                } else {
                    divisor_type
                },
                evidence: expression.evidence.clone(),
            }));
        }
        None
    }

    fn try_truncated_signed_wide_magic_div(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &expression.kind
            && matches!(operator.as_ref(), "truncate" | "int_convert" | "cast")
            && matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
            && let Some(quotient) = self.try_signed_wide_magic_div(operand, definitions, true)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: quotient,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }));
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width: _,
            ..
        } = &expression.kind
            && name.as_ref() == "abi.return_cast"
            && arguments.len() == 1
            && matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
            && let Some(quotient) =
                self.try_signed_wide_magic_div(&Arc::new(arguments[0].clone()), definitions, true)
        {
            let mut kind = expression.kind.clone();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: args, ..
            } = &mut kind
            {
                *args = Arc::from(vec![(*quotient).clone()]);
            }
            return Some(Arc::new(SemanticExpression {
                kind,
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }));
        }
        None
    }

    fn try_signed_high(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64, SignedHighAdjustment)> {
        let peeled = self.peel(expression, definitions, None, false);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && operator.as_ref() == "+"
        {
            for (product, other) in [(left, right), (right, left)] {
                if let Some((dividend, magic)) = self.try_signed_high_product(product, definitions)
                    && self.same(
                        &self.peel(other, definitions, None, false),
                        &dividend,
                        definitions,
                    )
                {
                    return Some((dividend, magic, SignedHighAdjustment::AddDividend));
                }
            }
            return None;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && operator.as_ref() == "-"
            && let Some((dividend, magic)) = self.try_signed_high_product(left, definitions)
            && self.same(
                &self.peel(right, definitions, None, false),
                &dividend,
                definitions,
            )
        {
            return Some((dividend, magic, SignedHighAdjustment::SubtractDividend));
        }
        self.try_signed_high_product(&peeled, definitions)
            .map(|(dividend, magic)| (dividend, magic, SignedHighAdjustment::None))
    }

    fn try_signed_high_product(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let peeled = self.peel(expression, definitions, None, false);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.smulh" || arguments.len() != 2 {
            return None;
        }
        let right_peeled = self.peel(&Arc::new(arguments[1].clone()), definitions, None, false);
        if let Some(magic) = SemanticConstants::try_int64(&right_peeled) {
            return Some((
                self.peel(&Arc::new(arguments[0].clone()), definitions, None, false),
                magic,
            ));
        }
        let left_peeled = self.peel(&Arc::new(arguments[0].clone()), definitions, None, false);
        let magic = SemanticConstants::try_int64(&left_peeled)?;
        Some((
            self.peel(&Arc::new(arguments[1].clone()), definitions, None, false),
            magic,
        ))
    }

    fn signed_wide_divisor(
        magic: i64,
        shift: i32,
        adjustment: SignedHighAdjustment,
    ) -> Option<i64> {
        if !(0..=63).contains(&shift) || magic == 0 {
            return None;
        }
        let positive: bool = match adjustment {
            SignedHighAdjustment::None => magic > 0,
            SignedHighAdjustment::AddDividend if magic < 0 => true,
            SignedHighAdjustment::SubtractDividend if magic > 0 => false,
            _ => return None,
        };
        let two64: i128 = 1i128 << 64;
        let effective: i128 = match adjustment {
            SignedHighAdjustment::AddDividend => two64 + magic as i128,
            SignedHighAdjustment::SubtractDividend => two64 - magic as i128,
            SignedHighAdjustment::None => {
                if positive {
                    magic as i128
                } else {
                    -(magic as i128)
                }
            }
        };
        if effective <= 1 {
            return None;
        }
        let power: i128 = 1i128 << (64 + shift);
        let estimate = (power + effective / 2) / effective;
        for abs_candidate in estimate - 1..=estimate + 1 {
            if !(2..=i64::MAX as i128).contains(&abs_candidate) {
                continue;
            }
            let candidate = if positive {
                abs_candidate as i64
            } else {
                -(abs_candidate as i64)
            };
            let (expected, expected_shift) = Self::signed_magic64(candidate);
            if expected == magic && expected_shift == shift {
                return Some(candidate);
            }
        }
        None
    }

    /// Hacker's Delight 图 10-1 的 64 位版：有符号除以常数 d 的魔数和移位。
    fn signed_magic64(d: i64) -> (i64, i32) {
        let two63: u64 = 0x8000_0000_0000_0000;
        let ad: u64 = (d as i128).unsigned_abs() as u64;
        let t = two63.wrapping_add(if d < 0 { 1 } else { 0 });
        let anc = t.wrapping_sub(1).wrapping_sub(t % ad);
        let mut p = 63i32;
        let mut q1 = two63 / anc;
        let mut r1 = two63 - q1.wrapping_mul(anc);
        let mut q2 = two63 / ad;
        let mut r2 = two63 - q2.wrapping_mul(ad);
        loop {
            p += 1;
            q1 = q1.wrapping_mul(2);
            r1 = r1.wrapping_mul(2);
            if r1 >= anc {
                q1 = q1.wrapping_add(1);
                r1 -= anc;
            }
            q2 = q2.wrapping_mul(2);
            r2 = r2.wrapping_mul(2);
            if r2 >= ad {
                q2 = q2.wrapping_add(1);
                r2 -= ad;
            }
            let delta = ad - r2;
            if !(q1 < delta || (q1 == delta && r1 == 0)) {
                break;
            }
        }
        let raw = q2.wrapping_add(1) as i64;
        (if d < 0 { raw.wrapping_neg() } else { raw }, p - 64)
    }

    fn value_range(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        depth: i32,
    ) -> Option<(i128, i128)> {
        if depth > 12 {
            return None;
        }
        let peeled = self.peel(expression, definitions, None, true);
        let result: Option<(i128, i128)> = match &peeled.kind {
            SemanticExpressionKind::Constant { .. } => {
                let constant = SemanticConstants::try_int64(&peeled)?;
                Some((constant as i128, constant as i128))
            }
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                Self::type_range(&peeled.ty)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "sign_extend" | "cast" | "int_convert") =>
            {
                self.value_range(operand, definitions, depth + 1)
                    .or_else(|| Self::type_range(&operand.ty))
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "zero_extend" =>
            {
                match self.value_range(operand, definitions, depth + 1) {
                    Some(inner) if inner.0 >= 0 => Some(inner),
                    _ => Self::unsigned_range(&operand.ty),
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let Some((dividend, magic)) = self.high_product_of(&peeled, definitions) {
                    Self::monotone_high(
                        self.value_range(&dividend, definitions, depth + 1),
                        (1i128 << 64) + magic as i128,
                    )
                } else {
                    let l = self.value_range(left, definitions, depth + 1)?;
                    let r = self.value_range(right, definitions, depth + 1)?;
                    Some((l.0.checked_add(r.0)?, l.1.checked_add(r.1)?))
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                let l = self.value_range(left, definitions, depth + 1)?;
                let r = self.value_range(right, definitions, depth + 1)?;
                Some((l.0.checked_sub(r.1)?, l.1.checked_sub(r.0)?))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                let l = self.value_range(left, definitions, depth + 1)?;
                let r = self.value_range(right, definitions, depth + 1)?;
                let corners = [
                    l.0.checked_mul(r.0)?,
                    l.0.checked_mul(r.1)?,
                    l.1.checked_mul(r.0)?,
                    l.1.checked_mul(r.1)?,
                ];
                Some((
                    *corners.iter().min().expect("non-empty"),
                    *corners.iter().max().expect("non-empty"),
                ))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), ">>" | ">>u") => {
                let bits =
                    SemanticConstants::try_int64(&self.peel(right, definitions, None, false))?;
                if !(0..64).contains(&bits) {
                    return None;
                }
                let shifted = self.value_range(left, definitions, depth + 1)?;
                if operator.as_ref() == ">>u" && shifted.0 < 0 {
                    return None;
                }
                Some((
                    Self::floor_shift(shifted.0, bits as i32),
                    Self::floor_shift(shifted.1, bits as i32),
                ))
            }
            SemanticExpressionKind::Call {
                method,
                display_name,
                arguments,
                ..
            } if method.as_ref().is_some_and(|method| {
                method.declaring_type.namespace.as_ref() == "System"
                    && method.declaring_type.name.as_ref() == "Math"
            }) && matches!(display_name.as_ref(), "Max" | "Min")
                && arguments.len() == 2 =>
            {
                let a =
                    self.value_range(&Arc::new(arguments[0].clone()), definitions, depth + 1)?;
                let b =
                    self.value_range(&Arc::new(arguments[1].clone()), definitions, depth + 1)?;
                if display_name.as_ref() == "Max" {
                    Some((a.0.max(b.0), a.1.max(b.1)))
                } else {
                    Some((a.0.min(b.0), a.1.min(b.1)))
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "cselect" | "ssa.select") && arguments.len() == 3 => {
                let t =
                    self.value_range(&Arc::new(arguments[1].clone()), definitions, depth + 1)?;
                let f =
                    self.value_range(&Arc::new(arguments[2].clone()), definitions, depth + 1)?;
                Some((t.0.min(f.0), t.1.max(f.1)))
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "arm64.smulh" =>
            {
                let (factor, high) = self.try_signed_high_product(&peeled, definitions)?;
                Self::monotone_high(
                    self.value_range(&factor, definitions, depth + 1),
                    high as i128,
                )
            }
            _ => None,
        };
        result.filter(|range| range.0 >= i64::MIN as i128 && range.1 <= i64::MAX as i128)
    }

    fn high_product_of(
        &self,
        plus: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let (dividend, magic, adjustment) = self.try_signed_high(plus, definitions)?;
        (adjustment == SignedHighAdjustment::AddDividend && magic < 0).then_some((dividend, magic))
    }

    fn type_range(ty: &TypeConstraint) -> Option<(i128, i128)> {
        match ty {
            TypeConstraint::Integer {
                width,
                signedness: Signedness::Signed,
                ..
            } if (1..=64).contains(width) => {
                Some((-(1i128 << (width - 1)), (1i128 << (width - 1)) - 1))
            }
            TypeConstraint::Integer {
                width,
                signedness: Signedness::Unsigned,
                ..
            } if (1..64).contains(width) => Some((0, (1i128 << width) - 1)),
            _ => None,
        }
    }

    fn unsigned_range(ty: &TypeConstraint) -> Option<(i128, i128)> {
        match ty {
            TypeConstraint::Integer { width, .. } if (1..64).contains(width) => {
                Some((0, (1i128 << width) - 1))
            }
            _ => None,
        }
    }

    fn floor_shift(value: i128, bits: i32) -> i128 {
        if value >= 0 {
            value >> bits
        } else {
            -((-value + (1i128 << bits) - 1) >> bits)
        }
    }

    fn monotone_high(input: Option<(i128, i128)>, magic: i128) -> Option<(i128, i128)> {
        let (min, max) = input?;
        let a = Self::floor_divide(min.checked_mul(magic)?, 1i128 << 64);
        let b = Self::floor_divide(max.checked_mul(magic)?, 1i128 << 64);
        Some((a.min(b), a.max(b)))
    }

    fn floor_divide(value: i128, by: i128) -> i128 {
        if value >= 0 {
            value / by
        } else {
            -((-value + by - 1) / by)
        }
    }

    fn try_lea_multiply(
        &self,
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
        if operator.as_ref() != "+" || Self::is_float_like_binary(expression) {
            return None;
        }
        if Self::is_address(left) || Self::is_address(right) {
            return None;
        }
        let (value, shift) = self
            .try_shifted_addend(left, right, definitions)
            .or_else(|| self.try_shifted_addend(right, left, definitions))?;
        let factor = 1 + (1i64 << shift);
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("*"),
                left: value.clone(),
                right: Arc::new(Self::integer(factor, expression, None)),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn try_shifted_addend(
        &self,
        maybe_shift: &Arc<SemanticExpression>,
        maybe_base: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i32)> {
        let peeled = self.peel(maybe_shift, definitions, None, false);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if operator.as_ref() != "<<" {
            return None;
        }
        let bits = SemanticConstants::try_int64(&self.peel(right, definitions, None, false))?;
        if !(1..=MAX_LEA_SHIFT).contains(&bits) {
            return None;
        }
        if !self.same(left, maybe_base, definitions) {
            return None;
        }
        Some((self.peel(maybe_base, definitions, None, false), bits as i32))
    }

    fn try_remainder(
        &self,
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
        if operator.as_ref() != "-" || Self::is_float_like_binary(expression) {
            return None;
        }
        let (quotient, divisor) = self.try_scaled_quotient(right, definitions)?;
        let (dividend, divided_by) = self.try_division(&quotient, definitions)?;
        if divided_by != divisor {
            return None;
        }
        if !self.same(left, &dividend, definitions)
            && !self.is_low_word_of(expression, &quotient, &dividend, definitions)
        {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("%"),
                left: self.peel(left, definitions, None, false),
                right: Arc::new(Self::integer(divisor as i64, expression, None)),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn try_negated_remainder(
        &self,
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
        if operator.as_ref() != "+" || Self::is_float_like_binary(expression) {
            return None;
        }
        for (value, scaled) in [(left, right), (right, left)] {
            if let Some((quotient, divisor)) =
                self.try_negatively_scaled_quotient(scaled, definitions)
                && let Some((dividend, divided_by)) = self.try_division(&quotient, definitions)
                && divided_by == divisor
                && self.same(value, &dividend, definitions)
            {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("%"),
                        left: self.peel(value, definitions, None, false),
                        right: Arc::new(Self::integer(divisor as i64, expression, None)),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }));
            }
        }
        None
    }

    fn try_negatively_scaled_quotient(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i32)> {
        let peeled = self.peel(expression, definitions, None, false);
        match &peeled.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                let shifted_right = self.peel(right, definitions, None, false);
                let SemanticExpressionKind::Binary {
                    operator: shift_op,
                    left: shifted_left,
                    right: shifted_right_amt,
                } = &shifted_right.kind
                else {
                    return None;
                };
                if shift_op.as_ref() != "<<" {
                    return None;
                }
                let bits = SemanticConstants::try_int64(&self.peel(
                    shifted_right_amt,
                    definitions,
                    None,
                    false,
                ))?;
                if !(2..=30).contains(&bits) || !self.same(shifted_left, left, definitions) {
                    return None;
                }
                Some((
                    self.peel(left, definitions, None, false),
                    (1i32 << bits) - 1,
                ))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                let factor =
                    SemanticConstants::try_int64(&self.peel(right, definitions, None, false))?;
                if factor > -MIN_DIVISOR || factor < i32::MIN as i64 + 1 {
                    return None;
                }
                Some((self.peel(left, definitions, None, false), (-factor) as i32))
            }
            _ => None,
        }
    }

    fn try_scaled_quotient(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i32)> {
        let peeled = self.peel(expression, definitions, None, false);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && operator.as_ref() == "*"
        {
            if let Some(factor) =
                SemanticConstants::try_int64(&self.peel(right, definitions, None, false))
                && (MIN_DIVISOR..=i32::MAX as i64).contains(&factor)
            {
                return Some((self.peel(left, definitions, None, false), factor as i32));
            }
            if let Some(factor) =
                SemanticConstants::try_int64(&self.peel(left, definitions, None, false))
                && (MIN_DIVISOR..=i32::MAX as i64).contains(&factor)
            {
                return Some((self.peel(right, definitions, None, false), factor as i32));
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && operator.as_ref() == "+"
        {
            if let Some((quotient, shift)) = self.try_shifted_addend(left, right, definitions) {
                return Some((quotient, 1 + (1i32 << shift)));
            }
            if let Some((quotient, shift)) = self.try_shifted_addend(right, left, definitions) {
                return Some((quotient, 1 + (1i32 << shift)));
            }
        }
        None
    }

    fn try_division(
        &self,
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i32)> {
        let peeled = self.peel(expression, definitions, None, false);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "/" | "/u") {
            return None;
        }
        let bits = SemanticConstants::try_int64(&self.peel(right, definitions, None, false))?;
        if bits < MIN_DIVISOR || bits > i32::MAX as i64 {
            return None;
        }
        Some((self.peel(left, definitions, None, false), bits as i32))
    }

    fn is_low_word_of(
        &self,
        remainder: &Arc<SemanticExpression>,
        quotient: &Arc<SemanticExpression>,
        dividend: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let remainder_peeled = self.peel(remainder, definitions, None, false);
        if !matches!(
            &remainder_peeled.ty,
            TypeConstraint::Integer { width: 32, .. }
        ) {
            return false;
        }
        let quotient_peeled = self.peel(quotient, definitions, None, false);
        if !matches!(&quotient_peeled.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "/u")
        {
            return false;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &dividend.kind
        else {
            return false;
        };
        if operator.as_ref() != "&" {
            return false;
        }
        let remainder_left = match &remainder.kind {
            SemanticExpressionKind::Binary { left, .. } => left.clone(),
            _ => return false,
        };
        (Self::is_low_word_mask(right) && self.same(&remainder_left, left, definitions))
            || (Self::is_low_word_mask(left) && self.same(&remainder_left, right, definitions))
    }

    fn is_low_word_mask(operand: &Arc<SemanticExpression>) -> bool {
        SemanticConstants::try_int64(operand) == Some(u32::MAX as i64)
    }

    fn try_recover_divisor(magic: i64, shift: i32, signed: bool) -> Option<i32> {
        if !Self::is_plausible_magic(magic) {
            return None;
        }
        if shift < MIN_MAGIC_SHIFT || (shift > MAX_MAGIC_SHIFT && shift < 64) || shift > 127 {
            return None;
        }
        let two_pow: i128 = 1i128.checked_shl(shift as u32)?;
        let big_magic = magic as i128;
        let floor_div = two_pow / big_magic;
        let operand_bits = if signed {
            if shift >= 64 { 63 } else { 31 }
        } else if shift >= 64 {
            64
        } else {
            32
        };
        let slack: i128 = 1i128.checked_shl((shift - operand_bits).max(0) as u32)?;
        for delta in 0..=1 {
            let candidate = floor_div + delta;
            if candidate < MIN_DIVISOR as i128 || candidate > i32::MAX as i128 {
                continue;
            }
            let exact_quotient = two_pow / candidate;
            let rem = two_pow % candidate;
            let expected_ceil = if rem == 0 {
                exact_quotient
            } else {
                exact_quotient + 1
            };
            if big_magic == expected_ceil
                && (rem == 0 || big_magic.checked_mul(candidate)? - two_pow <= slack)
            {
                return Some(candidate as i32);
            }
        }
        None
    }

    fn fold_tail_merged_signed_wide_magic_div(
        &self,
        method: &SemanticMethod,
        single_definitions: &Definitions,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let has_smulh = method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|expr| {
                        matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "arm64.smulh")
                    })
            })
        });
        if !has_smulh {
            return method.clone();
        }

        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }
        let dominators = SemanticDominators::compute(method);
        let next_local = Cell::new(
            method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .flat_map(SemanticExpressionWalk::all_statement)
                .filter_map(|expr| match &expr.kind {
                    SemanticExpressionKind::Local { id, .. }
                        if *id < SemanticLocalRenumbering::NESTED_BASE =>
                    {
                        Some(*id)
                    }
                    _ => None,
                })
                .max()
                .unwrap_or(0)
                + 1,
        );
        let return_truncates =
            matches!(&method.return_type, TypeConstraint::Integer { width, .. } if *width <= 32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let insertions: RefCell<HashMap<i32, Vec<SemanticStatement>>> =
            RefCell::new(HashMap::new());
        let local_folded = Cell::new(0i32);

        for block in &method.blocks {
            let Some(raw_incoming) = predecessors.get(&block.id) else {
                continue;
            };
            let incoming: Vec<i32> = {
                let mut seen: HashSet<i32> = HashSet::new();
                raw_incoming
                    .iter()
                    .copied()
                    .filter(|id| seen.insert(*id))
                    .collect()
            };
            if !(2..=8).contains(&incoming.len())
                || incoming.contains(&block.id)
                || incoming
                    .iter()
                    .any(|pred| !blocks.contains_key(pred) || dominators.dominates(block.id, *pred))
            {
                continue;
            }

            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut block_changed = false;
            for index in 0..statements.len() {
                let statement = statements[index].clone();
                let stmt_truncates =
                    matches!(&statement.kind, SemanticStatementKind::Return { .. })
                        && return_truncates;
                let next = SemanticExpressionMap::map_statement(&statement, &|expr| {
                    // 候选：截断/返回截断/裸的 q + sign 求和（两臂都是多处赋值局部）。
                    let (candidate_sum, truncated, narrowing) =
                        Self::tail_candidate(&expr, stmt_truncates);
                    let Some(sum) = candidate_sum else {
                        return expr.clone();
                    };
                    let SemanticExpressionKind::Binary { left, right, .. } = &sum.kind else {
                        return expr.clone();
                    };
                    let (left_local, right_local) = match (&left.kind, &right.kind) {
                        (
                            SemanticExpressionKind::Local { id: a, .. },
                            SemanticExpressionKind::Local { id: b, .. },
                        ) => (*a, *b),
                        _ => return expr.clone(),
                    };
                    if left_local == right_local
                        || single_definitions.contains_key(&left_local)
                        || single_definitions.contains_key(&right_local)
                    {
                        return expr.clone();
                    }
                    let mut per_pred: Vec<(i32, Arc<SemanticExpression>)> = Vec::new();
                    for pred_id in &incoming {
                        let Some(pred_block) = blocks.get(pred_id) else {
                            return expr.clone();
                        };
                        match self.try_find_tail_div_in_predecessor(
                            pred_block,
                            left_local,
                            right_local,
                            &sum,
                            single_definitions,
                            truncated,
                        ) {
                            Some(quotient) => per_pred.push((*pred_id, quotient)),
                            None => return expr.clone(),
                        }
                    }
                    let quotient_type =
                        if matches!(&per_pred[0].1.ty, TypeConstraint::Integer { .. }) {
                            per_pred[0].1.ty.clone()
                        } else {
                            TypeConstraint::Integer {
                                width: 64,
                                signedness: Signedness::Signed,
                                evidence: sum.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            }
                        };
                    let phi_local = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: next_local.get(),
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: quotient_type,
                        evidence: sum.evidence.clone(),
                    });
                    next_local.set(next_local.get() + 1);
                    for (pred_id, quotient) in per_pred {
                        insertions.borrow_mut().entry(pred_id).or_default().push(
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: phi_local.clone(),
                                    value: quotient,
                                },
                                evidence: sum.evidence.clone(),
                            },
                        );
                    }
                    local_folded.set(local_folded.get() + 1);
                    match narrowing {
                        TailWrap::None => phi_local.clone(),
                        TailWrap::Unary(operator) => Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unary {
                                operator,
                                operand: phi_local.clone(),
                            },
                            ty: expr.ty.clone(),
                            evidence: expr.evidence.clone(),
                        }),
                        TailWrap::ReturnCast => {
                            let mut kind = expr.kind.clone();
                            if let SemanticExpressionKind::RuntimeIntrinsic {
                                arguments: args,
                                ..
                            } = &mut kind
                            {
                                *args = Arc::from(vec![(*phi_local).clone()]);
                            }
                            Arc::new(SemanticExpression {
                                kind,
                                ty: expr.ty.clone(),
                                evidence: expr.evidence.clone(),
                            })
                        }
                    }
                });
                if next != statement {
                    statements[index] = next;
                    block_changed = true;
                }
            }
            if block_changed {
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

        if local_folded.get() == 0 {
            return method.clone();
        }

        for (pred_id, assigns) in insertions.into_inner() {
            let source = rewritten
                .get(&pred_id)
                .cloned()
                .unwrap_or_else(|| blocks[&pred_id].clone());
            let mut builder: Vec<SemanticStatement> = source.statements.to_vec();
            let mut insert_at = if !builder.is_empty()
                && matches!(
                    &builder[builder.len() - 1].kind,
                    SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                        | SemanticStatementKind::IndirectBranch { .. }
                        | SemanticStatementKind::Return { .. }
                        | SemanticStatementKind::Throw { .. }
                ) {
                builder.len() - 1
            } else {
                builder.len()
            };
            for assign in assigns {
                builder.insert(insert_at, assign);
                insert_at += 1;
            }
            rewritten.insert(
                pred_id,
                SemanticBlock {
                    id: pred_id,
                    statements: Arc::from(builder),
                    exception_successors: source.exception_successors.clone(),
                },
            );
        }

        folded.set(folded.get() + local_folded.get());
        SemanticReachability::keep_reachable(method, &rewritten)
    }

    fn tail_candidate(
        expr: &Arc<SemanticExpression>,
        stmt_truncates: bool,
    ) -> (Option<Arc<SemanticExpression>>, bool, TailWrap) {
        match &expr.kind {
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "truncate" | "int_convert" | "cast")
                && matches!(&expr.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
                && matches!(&operand.kind, SemanticExpressionKind::Binary { operator: op, .. } if op.as_ref() == "+") =>
            {
                (
                    Some(operand.clone()),
                    true,
                    TailWrap::Unary(operator.clone()),
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast"
                && arguments.len() == 1
                && matches!(&arguments[0].kind, SemanticExpressionKind::Binary { operator: op, .. } if op.as_ref() == "+") =>
            {
                (
                    Some(Arc::new(arguments[0].clone())),
                    stmt_truncates
                        || matches!(&expr.ty, TypeConstraint::Integer { width, .. } if *width <= 32),
                    TailWrap::ReturnCast,
                )
            }
            SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "+" => {
                (Some(expr.clone()), stmt_truncates, TailWrap::None)
            }
            _ => (None, stmt_truncates, TailWrap::None),
        }
    }

    fn try_find_tail_div_in_predecessor(
        &self,
        pred_block: &SemanticBlock,
        left_local_id: i32,
        right_local_id: i32,
        join_sum: &Arc<SemanticExpression>,
        single_definitions: &Definitions,
        truncated: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let mut local_defs: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut last_site: HashMap<i32, i32> = HashMap::new();
        for (i, statement) in pred_block.statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                local_defs.insert(*id, value.clone());
                last_site.insert(*id, i as i32);
            }
        }
        let left_expr = local_defs.get(&left_local_id)?.clone();
        let right_expr = local_defs.get(&right_local_id)?.clone();

        let mut overlay: Definitions = single_definitions.clone();
        for (id, value) in &local_defs {
            overlay.insert(*id, value.clone());
        }
        let synthetic = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: left_expr,
                right: right_expr,
            },
            ty: join_sum.ty.clone(),
            evidence: join_sum.evidence.clone(),
        });
        let division = self.try_signed_wide_magic_div(&synthetic, &overlay, truncated)?;
        let SemanticExpressionKind::Binary {
            operator,
            left: div_left,
            ..
        } = &division.kind
        else {
            return None;
        };
        if operator.as_ref() != "/" {
            return None;
        }

        let earliest_site = (*last_site.get(&left_local_id)?).min(*last_site.get(&right_local_id)?);
        let dividend_locals: HashSet<i32> = SemanticExpressionWalk::all(Some(div_left))
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        for statement in pred_block
            .statements
            .iter()
            .skip((earliest_site + 1) as usize)
        {
            if dividend_locals.iter().any(|id| {
                structured_writes::writes_statement(statement, &|expr: &SemanticExpression| {
                    matches!(&expr.kind, SemanticExpressionKind::Local { id: local, .. } if local == id)
                })
            }) {
                return None;
            }
        }
        Some(division)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SignedHighAdjustment {
    None,
    AddDividend,
    SubtractDividend,
}

enum TailWrap {
    None,
    Unary(Arc<str>),
    ReturnCast,
}

/// `StructuredLocalWrites` 的本地镜像（逻辑同 semantic_substitution 的镜像）。
mod structured_writes {
    use std::sync::Arc;

    use khymics_core::ir::{
        SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
        SemanticStatementKind, TypeConstraint,
    };

    use super::{ByRefFieldAddressFolding, SemanticSubstitution};

    pub fn writes_statement(
        statement: &SemanticStatement,
        same: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                rooted(target, same) || passes(target, same) || passes(value, same)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                arguments.iter().any(|argument| {
                    rooted(argument, same) || passes(&Arc::new(argument.clone()), same)
                })
            }
            _ => SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|expression| mutates_or_passes_by_address(expression, same)),
        }
    }

    fn rooted(target: &SemanticExpression, same: &dyn Fn(&SemanticExpression) -> bool) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                same(target)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if matches!(
                receiver.ty,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedByRef { .. }
            ) =>
            {
                rooted(receiver, same)
            }
            SemanticExpressionKind::Dereference { pointer } => match &pointer.kind {
                SemanticExpressionKind::AddressOf { target: inner } => rooted(inner, same),
                _ => false,
            },
            _ => false,
        }
    }

    fn passes(
        expression: &Arc<SemanticExpression>,
        same: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|item| mutates_or_passes_by_address(item, same))
    }

    fn mutates_or_passes_by_address(
        expression: &Arc<SemanticExpression>,
        same: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ) && rooted(operand, same) =>
            {
                return true;
            }
            SemanticExpressionKind::AddressOf { target } if rooted(target, same) => {
                return true;
            }
            SemanticExpressionKind::Lambda { .. } => {
                for inner in expression.body_statements() {
                    if writes_statement(inner, same) {
                        return true;
                    }
                }
            }
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } if matches!(
                receiver.ty,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::Unknown { .. }
            ) && rooted(receiver, same)
                && !ByRefFieldAddressFolding::is_read_only_instance_method(expression) =>
            {
                return true;
            }
            _ => {}
        }
        passed_by_address(expression, same)
    }

    fn passed_by_address(
        expression: &Arc<SemanticExpression>,
        same: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && (SemanticSubstitution::is_select(name)
                || matches!(
                    name.as_ref(),
                    "int_convert"
                        | "uint_convert"
                        | "float_convert"
                        | "abi.return_cast"
                        | "Default"
                ))
        {
            return false;
        }

        let (arguments_empty, arguments, parameters): (
            bool,
            Vec<Arc<SemanticExpression>>,
            Arc<[TypeConstraint]>,
        ) = match &expression.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => (
                arguments.is_empty(),
                arguments
                    .iter()
                    .map(|argument| Arc::new(argument.clone()))
                    .collect(),
                parameter_types.clone(),
            ),
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => (
                arguments.is_empty(),
                arguments
                    .iter()
                    .map(|argument| Arc::new(argument.clone()))
                    .collect(),
                parameter_types.clone(),
            ),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => (
                arguments.is_empty(),
                arguments
                    .iter()
                    .map(|argument| Arc::new(argument.clone()))
                    .collect(),
                Arc::from(Vec::<TypeConstraint>::new()),
            ),
            _ => (true, Vec::new(), Arc::from(Vec::<TypeConstraint>::new())),
        };
        if arguments_empty {
            return false;
        }

        for (index, argument) in arguments.iter().enumerate() {
            if !rooted(argument, same) {
                continue;
            }
            let known = !parameters.is_empty()
                && index < parameters.len()
                && !matches!(parameters[index], TypeConstraint::Unknown { .. });
            if if known {
                matches!(parameters[index], TypeConstraint::ManagedByRef { .. })
            } else {
                matches!(
                    argument.ty,
                    TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedByRef { .. }
                )
            } {
                return true;
            }
        }
        false
    }
}
