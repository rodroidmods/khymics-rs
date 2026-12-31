//! Port of `Khymics.Decompiler/Structuring/StructuredExclusiveArmLocalSplitPass.cs` (791 lines):
//! 把只在互斥 switch / if-else 臂里活着的局部拆成每臂一个。
//!
//! il2cpp / clang 让各 case 或 if 两臂共用同一个寄存器槽。结构化之后仍是
//! 同一个编号，`LocalScopeNormalizer` 只能提到分支前面写成 `T x = default`。源码里各臂自己声明。
//!
//! 只拆「至少两臂用到、方法里别处不再出现、且该臂先赋后读」的局部。汇合尾下标、选择子、条件不动。不绑脚本或 Unity 版本。
//!
//! 臂里有跳出臂的 goto、或臂里的标签有臂外跳进来的 goto 时，那条路径两头用的是不同编号：
//! 落点处该局部还活着就整个不拆（抄尾巴额度留下的共享尾巴就是这种形状——
//! JSONNode.Parse 的 '[' 臂 goto 到 '{' 臂里读 phi 局部的 B131）。
//!
//! NOTE(port): C# `Pending.Site` 与 `Apply` / `CollectOutside` 的 `ReferenceEquals`
//! 在 Rust 以语句指针身份（`usize` 地址）镜像：`FindExclusive` 在根树引用上行走，
//! `Site` 的地址与 `Apply` 时的子树引用同源。`Tree` 的惰性 `Liveness` 同 C# 一样
//! 绑根树引用（`StructuredLiveness<'a>`）。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_liveness::StructuredLiveness;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredExclusiveArmLocalSplitPass : IStructuredResugaringPass`。
pub struct StructuredExclusiveArmLocalSplitPass;

/// C# `Pending(Site, Maps)`：`Site` 以根树内引用地址记（见文件头 NOTE）。
struct Pending {
    site_ptr: usize,
    maps: Vec<HashMap<i32, i32>>,
}

/// C# `Tree(root)`：整棵树上要用到时才算的事实：goto 次数、跨臂边界处的活跃性。
struct Tree<'a> {
    root: &'a StructuredStatement,
    gotos: RefCell<Option<IndexMap<Arc<str>, i32>>>,
    liveness: RefCell<Option<StructuredLiveness<'a>>>,
}

impl<'a> Tree<'a> {
    fn new(root: &'a StructuredStatement) -> Self {
        Self {
            root,
            gotos: RefCell::new(None),
            liveness: RefCell::new(None),
        }
    }

    fn goto_total(&self) -> usize {
        let mut slot = self.gotos.borrow_mut();
        if slot.is_none() {
            let mut counts: IndexMap<Arc<str>, i32> = IndexMap::new();
            StructuredLabels::count_gotos(self.root, &mut counts);
            *slot = Some(counts);
        }
        slot.as_ref()
            .expect("goto counts just initialised")
            .values()
            .map(|count| *count as usize)
            .sum()
    }

    fn goto_for(&self, label: &str) -> i32 {
        let mut slot = self.gotos.borrow_mut();
        if slot.is_none() {
            let mut counts: IndexMap<Arc<str>, i32> = IndexMap::new();
            StructuredLabels::count_gotos(self.root, &mut counts);
            *slot = Some(counts);
        }
        slot.as_ref()
            .expect("goto counts just initialised")
            .get(label)
            .copied()
            .unwrap_or(0)
    }

    fn live_at_label(&self, label: &str, local: i32) -> bool {
        self.with_liveness(|liveness| liveness.live_at_label(label, local))
    }

    fn live_on_arm_exit(
        &self,
        arm: &StructuredStatement,
        site: &StructuredStatement,
        local: i32,
    ) -> bool {
        self.with_liveness(|liveness| liveness.live_on_arm_exit(arm, site, local))
    }

    fn with_liveness<R>(&self, run: impl FnOnce(&StructuredLiveness<'a>) -> R) -> R {
        {
            let mut slot = self.liveness.borrow_mut();
            if slot.is_none() {
                *slot = Some(StructuredLiveness::new(self.root));
            }
        }
        run(self
            .liveness
            .borrow()
            .as_ref()
            .expect("liveness just initialised"))
    }
}

fn ptr_id(statement: &StructuredStatement) -> usize {
    statement as *const StructuredStatement as usize
}

fn block_statements(statement: &StructuredStatement) -> Vec<&StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().collect(),
        _ => vec![statement],
    }
}

impl IStructuredResugaringPass for StructuredExclusiveArmLocalSplitPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut current = *body;
        let mut next_id = Self::max_id(&current) + 1;
        for _round in 0..32 {
            match Self::try_split_one(&current, &mut next_id) {
                Some(rewritten) => current = rewritten,
                None => return Box::new(current),
            }
        }
        Box::new(current)
    }
}

impl StructuredExclusiveArmLocalSplitPass {
    fn try_split_one(root: &StructuredStatement, next_id: &mut i32) -> Option<StructuredStatement> {
        let tree = Tree::new(root);
        let pending = Self::find_exclusive(root, &tree, next_id)?;
        Some(Self::apply(root, pending.site_ptr, &pending.maps))
    }

    fn find_exclusive(
        statement: &StructuredStatement,
        root: &Tree,
        next_id: &mut i32,
    ) -> Option<Pending> {
        match statement {
            StructuredStatement::Block { .. } => {
                for child in block_statements(statement) {
                    if let Some(inner) = Self::find_exclusive(child, root, next_id) {
                        return Some(inner);
                    }
                }
                None
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => Self::find_exclusive(then, root, next_id)
                .or_else(|| {
                    otherwise
                        .as_ref()
                        .and_then(|otherwise| Self::find_exclusive(otherwise, root, next_id))
                })
                .or_else(|| Self::try_pending_if(statement, root, next_id)),
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => Self::find_exclusive(body, root, next_id),
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        continue;
                    };
                    if let Some(nested) = Self::find_exclusive(body, root, next_id) {
                        return Some(nested);
                    }
                }
                if let Some(in_default) = Self::find_exclusive(default, root, next_id) {
                    return Some(in_default);
                }
                let arms: Vec<&StructuredStatement> = cases
                    .iter()
                    .filter_map(|item| match item {
                        StructuredStatement::SwitchCase { body, .. } => Some(body.as_ref()),
                        _ => None,
                    })
                    .chain(std::iter::once(default.as_ref()))
                    .collect();
                Self::try_pending(&arms, statement, root, next_id)
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::find_exclusive(body, root, next_id)
                    .or_else(|| Self::find_exclusive(handler, root, next_id))
            }
            _ => None,
        }
    }

    fn try_pending_if(
        conditional: &StructuredStatement,
        root: &Tree,
        next_id: &mut i32,
    ) -> Option<Pending> {
        let StructuredStatement::If {
            then,
            otherwise: Some(otherwise),
            ..
        } = conditional
        else {
            return None;
        };
        Self::try_pending(
            &[then.as_ref(), otherwise.as_ref()],
            conditional,
            root,
            next_id,
        )
    }

    fn try_pending(
        arms: &[&StructuredStatement],
        site: &StructuredStatement,
        root: &Tree,
        next_id: &mut i32,
    ) -> Option<Pending> {
        let per_arm: Vec<HashSet<i32>> = arms.iter().map(|arm| Self::local_set(arm)).collect();
        let elsewhere = Self::outside(root.root, site);
        // lambda 体里的出现改不了名（表达式重写不进 lambda 体），而且 lambda 捕获的是变量本身：不拆。
        let mut captured: HashSet<i32> = HashSet::new();
        for arm in arms {
            for node in StructuredExpressionWalk::all(arm) {
                if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                    for inner in SemanticExpressionWalk::all(Some(&node)) {
                        if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                            captured.insert(*id);
                        }
                    }
                }
            }
        }
        let mut maps: Vec<HashMap<i32, i32>> = Vec::with_capacity(per_arm.len());
        let mut any = false;
        let mut crossing: HashMap<i32, bool> = HashMap::new();
        for (arm, set) in arms.iter().zip(per_arm.iter()) {
            let mut remap: HashMap<i32, i32> = HashMap::new();
            for local in set {
                let local = *local;
                if elsewhere.contains(&local)
                    || captured.contains(&local)
                    || per_arm.iter().filter(|item| item.contains(&local)).count() < 2
                    || !Self::assigned_before_read(arm, local)
                    || root.live_on_arm_exit(arm, site, local)
                {
                    continue;
                }
                let live = match crossing.get(&local) {
                    Some(live) => *live,
                    None => {
                        let live = Self::live_across_arm_boundary(arms, local, root);
                        crossing.insert(local, live);
                        live
                    }
                };
                if live {
                    continue;
                }
                remap.insert(local, *next_id);
                *next_id += 1;
                any = true;
            }
            maps.push(remap);
        }
        if any {
            Some(Pending {
                site_ptr: ptr_id(site),
                maps,
            })
        } else {
            None
        }
    }

    /// 有 goto 跨过某一臂的边界（跳出臂、或从臂外跳进臂里的标签），且落点处该局部可能还活着。
    /// 那条路径一头写的是改名后的编号、另一头读旧编号（或别的臂的新编号）。
    fn live_across_arm_boundary(arms: &[&StructuredStatement], local: i32, root: &Tree) -> bool {
        if root.goto_total() == 0 {
            return false;
        }
        for arm in arms {
            let mut defined: Vec<Arc<str>> = Vec::new();
            StructuredLabels::collect_labels(arm, &mut defined);
            let mut inside: IndexMap<Arc<str>, i32> = IndexMap::new();
            StructuredLabels::count_gotos(arm, &mut inside);
            for label in &defined {
                if inside.get(&**label).copied().unwrap_or(0) != root.goto_for(label)
                    && root.live_at_label(label, local)
                {
                    return true;
                }
            }
            for target in inside.keys() {
                if !defined.contains(target) && root.live_at_label(target, local) {
                    return true;
                }
            }
        }
        false
    }

    fn arms_of(selection: &StructuredStatement) -> Vec<&StructuredStatement> {
        let StructuredStatement::Switch { cases, default, .. } = selection else {
            return Vec::new();
        };
        let mut arms: Vec<&StructuredStatement> = cases
            .iter()
            .filter_map(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => Some(body.as_ref()),
                _ => None,
            })
            .collect();
        arms.push(default.as_ref());
        arms
    }

    /// 这棵树里、当前 switch 各臂之外出现过的局部。
    /// 臂里也用、臂外还用的（选择子、汇合尾、外层语句）不能拆。
    /// 不能先收集整棵树再减掉臂内集合——臂外出现会被减掉。
    fn outside(root: &StructuredStatement, target: &StructuredStatement) -> HashSet<i32> {
        let mut ids: HashSet<i32> = HashSet::new();
        Self::collect_outside(root, target, &mut ids);
        ids
    }

    fn collect_outside(
        statement: &StructuredStatement,
        target: &StructuredStatement,
        ids: &mut HashSet<i32>,
    ) {
        if ptr_id(statement) == ptr_id(target) {
            match target {
                StructuredStatement::Switch {
                    selector, cases, ..
                } => {
                    Self::collect_expression(selector, ids);
                    for item in cases.iter() {
                        let StructuredStatement::SwitchCase { matches, .. } = item else {
                            continue;
                        };
                        for matched in matches.iter() {
                            Self::collect_expression(&Arc::new(matched.clone()), ids);
                        }
                    }
                }
                StructuredStatement::If { condition, .. } => {
                    Self::collect_expression(condition, ids);
                }
                _ => {}
            }
            return;
        }

        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                for expression in SemanticExpressionWalk::all_statement(semantic) {
                    Self::collect_expression(&expression, ids);
                }
            }
            StructuredStatement::Block { .. } => {
                for child in block_statements(statement) {
                    Self::collect_outside(child, target, ids);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::collect_expression(condition, ids);
                Self::collect_outside(then, target, ids);
                if let Some(otherwise) = otherwise {
                    Self::collect_outside(otherwise, target, ids);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            }
            | StructuredStatement::DoWhile {
                condition, body, ..
            } => {
                Self::collect_expression(condition, ids);
                Self::collect_outside(body, target, ids);
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                if let SemanticStatementKind::Assign {
                    target: init_target,
                    value,
                } = &initializer.kind
                {
                    Self::collect_expression(value, ids);
                    if let SemanticExpressionKind::Local { id, .. } = &init_target.kind {
                        ids.insert(*id);
                    }
                }
                Self::collect_expression(condition, ids);
                if let SemanticStatementKind::Assign {
                    target: step_target,
                    value,
                } = &iterator.kind
                {
                    Self::collect_expression(value, ids);
                    if let SemanticExpressionKind::Local { id, .. } = &step_target.kind {
                        ids.insert(*id);
                    }
                }
                Self::collect_outside(body, target, ids);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::collect_expression(selector, ids);
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = item else {
                        continue;
                    };
                    for matched in matches.iter() {
                        Self::collect_expression(&Arc::new(matched.clone()), ids);
                    }
                    Self::collect_outside(body, target, ids);
                }
                Self::collect_outside(default, target, ids);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                ..
            } => {
                Self::collect_outside(body, target, ids);
                if let Some(caught) = exception
                    && let SemanticExpressionKind::Local { id, .. } = &caught.kind
                {
                    ids.insert(*id);
                }
                Self::collect_outside(handler, target, ids);
            }
            StructuredStatement::ForEach { .. } | StructuredStatement::Using { .. } => {
                // 拆分点不会在它们里面（FindExclusive 不进去），整条都是「别处」。
                Self::collect_statement(statement, ids);
            }
            _ => {}
        }
    }

    fn apply(
        statement: &StructuredStatement,
        target_ptr: usize,
        maps: &[HashMap<i32, i32>],
    ) -> StructuredStatement {
        if ptr_id(statement) == target_ptr {
            return match statement {
                StructuredStatement::Switch { cases, default, .. } => {
                    let new_cases: Vec<StructuredStatement> = cases
                        .iter()
                        .enumerate()
                        .map(|(index, item)| match item {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::remap(body, &maps[index])),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect();
                    let mut rebuilt = statement.clone();
                    if let StructuredStatement::Switch {
                        cases: slots,
                        default: slot,
                        ..
                    } = &mut rebuilt
                    {
                        *slots = Arc::from(new_cases);
                        *slot = Box::new(Self::remap(default, &maps[maps.len() - 1]));
                    }
                    rebuilt
                }
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(Self::remap(then, &maps[0])),
                    otherwise: Some(Box::new(Self::remap(
                        otherwise.as_ref().expect("if site has else arm"),
                        &maps[1],
                    ))),
                    evidence: evidence.clone(),
                },
                _ => statement.clone(),
            };
        }

        match statement {
            StructuredStatement::Block { .. } => StructuredStatementFactory::block(
                block_statements(statement)
                    .iter()
                    .map(|item| Self::apply(item, target_ptr, maps)),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::apply(then, target_ptr, maps)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::apply(otherwise, target_ptr, maps))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::apply(body, target_ptr, maps)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::apply(body, target_ptr, maps)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::apply(body, target_ptr, maps)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let new_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::apply(body, target_ptr, maps)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(new_cases),
                    default: Box::new(Self::apply(default, target_ptr, maps)),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::apply(body, target_ptr, maps)),
                handler: Box::new(Self::apply(handler, target_ptr, maps)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn remap(block: &StructuredStatement, map: &HashMap<i32, i32>) -> StructuredStatement {
        if map.is_empty() {
            block.clone()
        } else {
            Self::rewrite_structured(block, map)
        }
    }

    fn rewrite_structured(
        statement: &StructuredStatement,
        map: &HashMap<i32, i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::rewrite_semantic(semantic, map),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => StructuredStatementFactory::block(
                block_statements(statement)
                    .iter()
                    .map(|item| Self::rewrite_structured(item, map)),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Self::rewrite_expression(condition, map),
                then: Box::new(Self::rewrite_structured(then, map)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_structured(otherwise, map))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Self::rewrite_expression(condition, map),
                body: Box::new(Self::rewrite_structured(body, map)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_structured(body, map)),
                condition: Self::rewrite_expression(condition, map),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: Self::rewrite_semantic_assign(initializer, map),
                condition: Self::rewrite_expression(condition, map),
                iterator: Self::rewrite_semantic_assign(iterator, map),
                body: Box::new(Self::rewrite_structured(body, map)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let new_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: Arc::from(
                                matches
                                    .iter()
                                    .map(|matched| {
                                        (*Self::rewrite_expression(&Arc::new(matched.clone()), map))
                                            .clone()
                                    })
                                    .collect::<Vec<_>>(),
                            ),
                            body: Box::new(Self::rewrite_structured(body, map)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: Self::rewrite_expression(selector, map),
                    cases: Arc::from(new_cases),
                    default: Box::new(Self::rewrite_structured(default, map)),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item
                    .as_ref()
                    .map(|item| Self::rewrite_expression(item, map)),
                collection: Self::rewrite_expression(collection, map),
                body: Box::new(Self::rewrite_structured(body, map)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: Self::rewrite_expression(resource, map),
                initializer: Self::rewrite_expression(initializer, map),
                body: Box::new(Self::rewrite_structured(body, map)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::rewrite_structured(body, map)),
                handler: Box::new(Self::rewrite_structured(handler, map)),
                evidence: evidence.clone(),
                exception: exception
                    .as_ref()
                    .map(|caught| Self::rewrite_expression(caught, map)),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// 改名走通用的表达式重写：手写的分支漏过 `await x`、sret 槽、数组初值这些子表达式时，定义改了名、
    /// 使用还读旧编号（`T x2 = new T(); await x;`，x 是提到外面的 `default`）。
    fn rewrite_semantic(
        statement: &SemanticStatement,
        map: &HashMap<i32, i32>,
    ) -> SemanticStatement {
        SemanticExpressionRewrite::statement(statement, &|node| Self::renamed(node, map), false)
    }

    /// C# 的 `(SemanticStatement.Assign)Rewrite(...)` 强转：非 Assign 时按原样回落。
    fn rewrite_semantic_assign(
        statement: &SemanticStatement,
        map: &HashMap<i32, i32>,
    ) -> SemanticStatement {
        Self::rewrite_semantic(statement, map)
    }

    fn rewrite_expression(
        expression: &Arc<SemanticExpression>,
        map: &HashMap<i32, i32>,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionRewrite::expression(
            expression.clone(),
            &|node| Self::renamed(node, map),
            false,
        )
    }

    fn renamed(node: Arc<SemanticExpression>, map: &HashMap<i32, i32>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind
            && let Some(new_id) = map.get(id)
        {
            let mut rebuilt = (*node).clone();
            if let SemanticExpressionKind::Local { id: slot, .. } = &mut rebuilt.kind {
                *slot = *new_id;
            }
            return Arc::new(rebuilt);
        }
        node
    }

    fn local_set(statement: &StructuredStatement) -> HashSet<i32> {
        let mut ids: HashSet<i32> = HashSet::new();
        Self::collect_statement(statement, &mut ids);
        ids
    }

    fn collect_statement(statement: &StructuredStatement, ids: &mut HashSet<i32>) {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                for expression in SemanticExpressionWalk::all_statement(semantic) {
                    Self::collect_expression(&expression, ids);
                }
            }
            StructuredStatement::Block { .. } => {
                for child in block_statements(statement) {
                    Self::collect_statement(child, ids);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::collect_expression(condition, ids);
                Self::collect_statement(then, ids);
                if let Some(otherwise) = otherwise {
                    Self::collect_statement(otherwise, ids);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            }
            | StructuredStatement::DoWhile {
                condition, body, ..
            } => {
                Self::collect_expression(condition, ids);
                Self::collect_statement(body, ids);
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                if let SemanticStatementKind::Assign { target, value } = &initializer.kind {
                    Self::collect_expression(value, ids);
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        ids.insert(*id);
                    }
                }
                Self::collect_expression(condition, ids);
                if let SemanticStatementKind::Assign { target, value } = &iterator.kind {
                    Self::collect_expression(value, ids);
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        ids.insert(*id);
                    }
                }
                Self::collect_statement(body, ids);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::collect_expression(selector, ids);
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = item else {
                        continue;
                    };
                    for matched in matches.iter() {
                        Self::collect_expression(&Arc::new(matched.clone()), ids);
                    }
                    Self::collect_statement(body, ids);
                }
                Self::collect_statement(default, ids);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                if let Some(iterated) = item
                    && let SemanticExpressionKind::Local { id, .. } = &iterated.kind
                {
                    ids.insert(*id);
                }
                Self::collect_expression(collection, ids);
                Self::collect_statement(body, ids);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                    ids.insert(*id);
                }
                Self::collect_expression(initializer, ids);
                Self::collect_statement(body, ids);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                ..
            } => {
                Self::collect_statement(body, ids);
                if let Some(caught) = exception
                    && let SemanticExpressionKind::Local { id, .. } = &caught.kind
                {
                    ids.insert(*id);
                }
                Self::collect_statement(handler, ids);
            }
            _ => {}
        }
    }

    fn collect_expression(expression: &Arc<SemanticExpression>, ids: &mut HashSet<i32>) {
        for node in SemanticExpressionWalk::all(Some(expression)) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                ids.insert(*id);
            }
        }
    }

    fn assigned_before_read(block: &StructuredStatement, local_id: i32) -> bool {
        Self::scan(block, local_id, false).0
    }

    fn scan(statement: &StructuredStatement, local_id: i32, mut assigned: bool) -> (bool, bool) {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                if let SemanticStatementKind::Assign { target, value } = &semantic.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && *id == local_id
                {
                    return if Self::reads_expression(value, local_id) && !assigned {
                        (false, assigned)
                    } else {
                        (true, true)
                    };
                }
                if Self::reads_statement(semantic, local_id) && !assigned {
                    (false, assigned)
                } else {
                    (true, assigned)
                }
            }
            StructuredStatement::Block { .. } => {
                let mut ok = true;
                for child in block_statements(statement) {
                    let step = Self::scan(child, local_id, assigned);
                    if !step.0 {
                        return (false, assigned);
                    }
                    assigned = step.1;
                    ok = true;
                }
                (ok, assigned)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                if Self::reads_expression(condition, local_id) && !assigned {
                    return (false, assigned);
                }
                let then_result = Self::scan(then, local_id, assigned);
                if !then_result.0 {
                    return then_result;
                }
                let Some(otherwise) = otherwise else {
                    return (true, assigned);
                };
                let other = Self::scan(otherwise, local_id, assigned);
                if other.0 {
                    (true, assigned || (then_result.1 && other.1))
                } else {
                    other
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                if (Self::reads_expression(condition, local_id) && !assigned)
                    || !Self::scan(body, local_id, assigned).0
                {
                    (false, assigned)
                } else {
                    (true, assigned)
                }
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                let body_result = Self::scan(body, local_id, assigned);
                if !body_result.0 || (Self::reads_expression(condition, local_id) && !body_result.1)
                {
                    (false, assigned)
                } else {
                    (true, assigned)
                }
            }
            StructuredStatement::For {
                condition, body, ..
            } => {
                if (Self::reads_expression(condition, local_id) && !assigned)
                    || !Self::scan(body, local_id, assigned).0
                {
                    (false, assigned)
                } else {
                    (true, assigned)
                }
            }
            StructuredStatement::Switch { selector, .. } => {
                if Self::reads_expression(selector, local_id) && !assigned {
                    return (false, assigned);
                }
                let mut all_assigned = true;
                for arm in Self::arms_of(statement) {
                    let inner = Self::scan(arm, local_id, assigned);
                    if !inner.0 {
                        return inner;
                    }
                    all_assigned &= inner.1;
                }
                (true, assigned || all_assigned)
            }
            StructuredStatement::ForEach { .. } | StructuredStatement::Using { .. } => {
                // 头部或体里读到它而此前没赋过：值从臂外来。体里的赋值不算定值（foreach 可能一次都不跑）。
                if !assigned
                    && StructuredExpressionWalk::all(statement).iter().any(|item| {
                        matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    })
                {
                    (false, assigned)
                } else {
                    (true, assigned)
                }
            }
            StructuredStatement::Try { body, handler, .. } => {
                let tried = Self::scan(body, local_id, assigned);
                if !tried.0 {
                    return tried;
                }
                let handler_result = Self::scan(handler, local_id, assigned);
                if handler_result.0 {
                    (true, assigned)
                } else {
                    handler_result
                }
            }
            _ => (true, assigned),
        }
    }

    fn reads_statement(statement: &SemanticStatement, local_id: i32) -> bool {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if Self::reads_expression(value, local_id) {
                return true;
            }
            return match &target.kind {
                SemanticExpressionKind::Local { id, .. } if *id == local_id => false,
                _ => Self::reads_expression(target, local_id),
            };
        }
        SemanticExpressionWalk::all_statement(statement).iter().any(|item| {
            matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
        })
    }

    fn reads_expression(expression: &Arc<SemanticExpression>, local_id: i32) -> bool {
        SemanticExpressionWalk::all(Some(expression)).iter().any(|item| {
            matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
        })
    }

    fn max_id(statement: &StructuredStatement) -> i32 {
        Self::local_set(statement).into_iter().max().unwrap_or(0)
    }
}
