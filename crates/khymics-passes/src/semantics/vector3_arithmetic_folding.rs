//! Port of `Khymics.Decompiler/Semantics/Vector3ArithmeticFolding.cs`.
//!
//! 把按分量写回的 `v.x = a.x + b.x * t` / `v.y = …` / `v.z = …` 收成一次 `v = a + b * t`。
//! 字段名必须是 `x`/`y`/`z`——这是 Vector3 的布局约定。
//!
//! NOTE(port): `ReceiverId` 对非 Local/Parameter 接收者的回退是 C# 的 `GetHashCode()`；
//! Rust 用表达式结构哈希（`SemanticExpression: Hash`）代替，仅作分组键，不影响相等判定。

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

pub struct Vector3ArithmeticFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct Vector3ArithmeticFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

impl Vector3ArithmeticFolding {
    pub fn apply(method: SemanticMethod) -> Vector3ArithmeticFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::MATH_VECTOR) {
            return Vector3ArithmeticFoldingResult {
                method,
                folded: 0,
            };
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let next = Self::rewrite_block(block, &definitions, &mut folded);
            if next != *block {
                rewritten.insert(block.id, next);
            }
        }
        if folded == 0 {
            Vector3ArithmeticFoldingResult { method, folded: 0 }
        } else {
            Vector3ArithmeticFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn rewrite_block(
        block: &SemanticBlock,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> SemanticBlock {
        let mut reachable: Definitions = definitions.clone();
        let mut groups: IndexMap<i32, ComponentWrites> = IndexMap::new();
        let mut redundant: IndexSet<usize> = IndexSet::new();
        let mut wholes: IndexMap<i32, (usize, Arc<SemanticExpression>)> = IndexMap::new();
        for (index, statement) in block.statements.iter().enumerate() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                reachable.insert(*id, value.clone());
            }

            if !matches!(target.kind, SemanticExpressionKind::Field { .. }) {
                wholes.insert(Self::receiver_id(target), (index, value.clone()));
            }

            // 刚整颗赋过又按分量写回同值：冗余。
            if let SemanticExpressionKind::Field {
                key,
                receiver: Some(stored),
                ..
            } = &target.kind
                && let Some((_, prior_value)) = wholes.get(&Self::receiver_id(stored))
                && Self::try_component(value, &key.name, &reachable).is_some_and(|source| {
                    Self::same(
                        &SemanticDefinitions::deref(prior_value, &reachable),
                        &Arc::new(source),
                    )
                })
            {
                redundant.insert(index);
                continue;
            }

            let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } = &target.kind
            else {
                continue;
            };
            let component = key.name.clone();
            if !matches!(component.as_ref(), "x" | "y" | "z") {
                continue;
            }
            let Some((left, right, scale)) = Self::try_scale_add(value, &component, &reachable)
            else {
                continue;
            };

            let group_key = Self::receiver_id(receiver);
            let group = groups.entry(group_key).or_insert_with(|| ComponentWrites {
                receiver: receiver.clone(),
                ty: key.declaring_type.clone(),
                evidence: statement.evidence.clone(),
                writes: IndexMap::new(),
            });
            if !group.try_add(&component, index, left, right, scale) {
                groups.shift_remove(&group_key);
            }
        }

        let mut replacements: Vec<(usize, IndexSet<usize>, SemanticStatement)> = Vec::new();
        for group in groups.values() {
            if let Some((target_expr, value_expr, drop)) = group.try_build() {
                let first = *drop.iter().min().expect("drop non-empty");
                replacements.push((
                    first,
                    drop,
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target_expr,
                            value: value_expr,
                        },
                        evidence: group.evidence.clone(),
                    },
                ));
            }
        }

        if replacements.is_empty() && redundant.is_empty() {
            return block.clone();
        }

        let mut dropped: IndexSet<usize> = IndexSet::new();
        for (_, drop, _) in &replacements {
            dropped.extend(drop.iter().copied());
        }
        dropped.extend(redundant.iter().copied());
        let by_first: IndexMap<usize, SemanticStatement> = replacements
            .into_iter()
            .map(|(first, _, assign)| (first, assign))
            .collect();

        let mut rebuilt: Vec<SemanticStatement> = Vec::new();
        for (index, statement) in block.statements.iter().enumerate() {
            if let Some(replacement) = by_first.get(&index) {
                rebuilt.push(replacement.clone());
                *folded += 1;
                continue;
            }
            if dropped.contains(&index) {
                if redundant.contains(&index) && !by_first.contains_key(&index) {
                    *folded += 1;
                }
                continue;
            }
            rebuilt.push(statement.clone());
        }

        SemanticBlock {
            id: block.id,
            statements: Arc::from(rebuilt),
            exception_successors: block.exception_successors.clone(),
        }
    }

    fn try_scale_add(
        expression: &Arc<SemanticExpression>,
        component: &Arc<str>,
        definitions: &Definitions,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        let current = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "+f") {
            return None;
        }
        if let Some(left_expr) = Self::try_component(left, component, definitions)
            && let Some((right_expr, scale)) =
                Self::try_scaled_component(right, component, definitions)
        {
            return Some((Arc::new(left_expr), right_expr, scale));
        }
        if let Some(left_expr) = Self::try_component(right, component, definitions)
            && let Some((right_expr, scale)) =
                Self::try_scaled_component(left, component, definitions)
        {
            return Some((Arc::new(left_expr), right_expr, scale));
        }
        None
    }

    fn try_scaled_component(
        expression: &Arc<SemanticExpression>,
        component: &Arc<str>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let current = SemanticDefinitions::deref(expression, definitions);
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
        if let Some(vector) = Self::try_component(left, component, definitions)
            && Self::is_scalar(right, definitions)
        {
            // 不要 Deref 成定义式：enter 常常是多块共用的局部。
            return Some((Arc::new(vector), right.clone()));
        }
        if let Some(vector) = Self::try_component(right, component, definitions)
            && Self::is_scalar(left, definitions)
        {
            return Some((Arc::new(vector), left.clone()));
        }
        None
    }

    fn try_component(
        expression: &Arc<SemanticExpression>,
        component: &Arc<str>,
        definitions: &Definitions,
    ) -> Option<SemanticExpression> {
        let current = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Field { key, receiver, .. } = &current.kind else {
            return None;
        };
        if &key.name != component {
            return None;
        }
        let receiver = receiver.as_ref()?;
        Some((*SemanticDefinitions::deref(receiver, definitions)).clone())
    }

    fn is_scalar(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        matches!(
            current.ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        ) || matches!(
            current.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
        )
    }

    fn receiver_id(receiver: &Arc<SemanticExpression>) -> i32 {
        match &receiver.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            SemanticExpressionKind::Parameter { index, .. } => -2 - index,
            _ => {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                receiver.hash(&mut hasher);
                hasher.finish() as i32
            }
        }
    }

    fn same(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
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
                ka.name == kb.name
                    && sa == sb
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Call {
                    display_name: da,
                    receiver: ra,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: db,
                    receiver: rb,
                    arguments: ab,
                    ..
                },
            ) => {
                da == db
                    && aa.len() == ab.len()
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
                    && aa
                        .iter()
                        .zip(ab.iter())
                        .all(|(a, b)| Self::same(&Arc::new(a.clone()), &Arc::new(b.clone())))
            }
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
            ) => oa == ob && Self::same(la, lb) && Self::same(ra, rb),
            (
                SemanticExpressionKind::Unary {
                    operator: oa,
                    operand: pa,
                },
                SemanticExpressionKind::Unary {
                    operator: ob,
                    operand: pb,
                },
            ) => oa == ob && Self::same(pa, pb),
            (
                SemanticExpressionKind::Call {
                    display_name,
                    receiver,
                    ..
                },
                SemanticExpressionKind::Field {
                    key,
                    receiver: fr,
                    is_static,
                },
            ) if Self::is_getter(display_name, &key.name) => {
                (receiver.is_some()
                    && fr.is_some()
                    && Self::same(receiver.as_ref().unwrap(), fr.as_ref().unwrap()))
                    || (receiver.is_none() && fr.is_none() && *is_static)
            }
            (
                SemanticExpressionKind::Field {
                    key,
                    receiver: fr,
                    is_static,
                },
                SemanticExpressionKind::Call {
                    display_name,
                    receiver,
                    ..
                },
            ) if Self::is_getter(display_name, &key.name) => {
                (receiver.is_some()
                    && fr.is_some()
                    && Self::same(receiver.as_ref().unwrap(), fr.as_ref().unwrap()))
                    || (receiver.is_none() && fr.is_none() && *is_static)
            }
            _ => false,
        }
    }

    fn is_getter(display_name: &Arc<str>, field: &Arc<str>) -> bool {
        display_name.as_ref() == field.as_ref() || display_name.as_ref() == format!("get_{}", field)
    }
}

struct ComponentWrites {
    receiver: Arc<SemanticExpression>,
    ty: TypeKey,
    evidence: EvidenceSet,
    writes: IndexMap<
        String,
        (
            usize,
            Arc<SemanticExpression>,
            Arc<SemanticExpression>,
            Arc<SemanticExpression>,
        ),
    >,
}

impl ComponentWrites {
    fn try_add(
        &mut self,
        component: &Arc<str>,
        index: usize,
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
        scale: Arc<SemanticExpression>,
    ) -> bool {
        if self.writes.contains_key(component.as_ref())
            || self.writes.values().any(|(_, l, r, s)| {
                !Vector3ArithmeticFolding::same(l, &left)
                    || !Vector3ArithmeticFolding::same(r, &right)
                    || !Vector3ArithmeticFolding::same(s, &scale)
            })
        {
            return false;
        }
        self.writes
            .insert(component.to_string(), (index, left, right, scale));
        true
    }

    fn try_build(
        &self,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        IndexSet<usize>,
    )> {
        if !self.writes.contains_key("x")
            || !self.writes.contains_key("y")
            || !self.writes.contains_key("z")
        {
            return None;
        }
        let sample = self.writes.get("x").unwrap();
        if self.writes.values().any(|(_, l, r, s)| {
            !Vector3ArithmeticFolding::same(l, &sample.1)
                || !Vector3ArithmeticFolding::same(r, &sample.2)
                || !Vector3ArithmeticFolding::same(s, &sample.3)
        }) {
            return None;
        }
        let vector = TypeConstraint::ManagedValue {
            ty: self.ty.clone(),
            evidence: self.evidence.clone(),
        };
        let value = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("+f"),
                left: sample.1.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("*f"),
                        left: sample.2.clone(),
                        right: sample.3.clone(),
                    },
                    ty: vector.clone(),
                    evidence: self.evidence.clone(),
                }),
            },
            ty: vector,
            evidence: self.evidence.clone(),
        });
        let drop: IndexSet<usize> = self
            .writes
            .values()
            .map(|(index, _, _, _)| *index)
            .collect();
        Some((self.receiver.clone(), value, drop))
    }
}
