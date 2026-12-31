//! Port of `Khymics.Decompiler/Semantics/SinCosFolding.cs`.
//!
//! 把 libc `sincosf` 收成 `MathF.Cos` / `MathF.Sin`。
//! il2cpp / Unity 的 `Mathf.Cos`+`Sin` 常编成一次 `sincosf(x, &sin, &cos)`。
//! helper 对上时是 `call.sincosf`，对不上时是 `call.unknown(sp+12, sp+8, angle)`，随后
//! `load.compound(sp, 8)` 两路就是 cos、sin。整段被当成标量用时低 32 位是 cos。源码里没有这次调用。
//! 低地址是 cos、高地址是 sin——和 ARM64 上 `x0=sin, x1=cos` 的实参顺序一致。
//! 角度若是 `step * i` 这种表达式，先在 sincos 调用前收成局部，两边用同一个值。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

fn mathf_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "MathF")
}

/// C# `record SinCosFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct SinCosFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

#[derive(Clone)]
struct Site {
    base: Arc<SemanticExpression>,
    cos_offset: i64,
    sin_offset: i64,
    angle: Arc<SemanticExpression>,
    evidence: EvidenceSet,
    vector: Option<Arc<SemanticExpression>>,
}

pub struct SinCosFolding;

impl SinCosFolding {
    pub fn apply(method: SemanticMethod, drop_resolved_calls: bool) -> SinCosFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::UNKNOWN_CALL | super::pass_relevance::MATH_VECTOR) {
            return SinCosFoldingResult {
                method,
                folded: 0,
            };
        }
        let definitions = SemanticDefinitions::collect(&method);
        let frame = Self::frame_pointer(&method);
        let mut sites = Self::find_sites(&method, &definitions, frame.as_ref());
        // 角度若是 `step * i` 这种表达式，cos/sin 分落在 `i++` 两侧时会各算一次。
        // 先在 sincos 调用前收成局部，两边用同一个值。
        let method = Self::bind_angles(method, &mut sites);
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let Some(site) =
                    Self::is_sin_cos_call(statement, &method, &definitions, &sites, frame.as_ref())
                {
                    if let Some(vector) = &site.vector {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: vector.clone(),
                                value: Self::vector2(&site),
                            },
                            evidence: site.evidence.clone(),
                        });
                        folded.set(folded.get() + 1);
                        changed = true;
                        continue;
                    }
                    statements.push(statement.clone());
                    continue;
                }

                if Self::is_unused_scratch(statement, &definitions, &sites, frame.as_ref()) {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::rewrite(expression, &definitions, &sites, frame.as_ref(), &folded)
                });
                if Self::is_unused_trig(statement, &next) {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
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

        let current = if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let dropped = if drop_resolved_calls {
            Self::drop_resolved_calls(current, &sites, frame.as_ref(), &folded)
        } else {
            current
        };
        let paired = Self::fold_missing_trig_stores(dropped, &sites, &folded);
        if folded.get() == 0 {
            SinCosFoldingResult { method, folded: 0 }
        } else {
            SinCosFoldingResult {
                method: paired,
                folded: folded.get(),
            }
        }
    }

    /// 非局部角度在调用点收成一颗 float。
    fn bind_angles(method: SemanticMethod, sites: &mut [Site]) -> SemanticMethod {
        let mut next = 0i32;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        next = next.max(*id + 1);
                    }
                }
            }
        }

        // bindings 按结构相等键（C# 按节点引用相等；角度表达式在调用实参里以值存储，结构相等等价）。
        let mut bindings: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
        for site in sites.iter_mut() {
            if matches!(
                &site.angle.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
            ) {
                continue;
            }
            let local = match bindings
                .iter()
                .find(|(angle, _)| SemanticDefinitions::structurally_equal(angle, &site.angle))
            {
                Some((_, local)) => local.clone(),
                None => {
                    let local = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: next,
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: TypeConstraint::Float {
                            width: 32,
                            evidence: site.evidence.clone(),
                        },
                        evidence: site.evidence.clone(),
                    });
                    next += 1;
                    bindings.push((site.angle.clone(), local.clone()));
                    local
                }
            };
            site.angle = local;
        }

        if bindings.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let Some(call) = Self::unknown_call(statement) {
                    for (angle, local) in &bindings {
                        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind
                        else {
                            continue;
                        };
                        if arguments.iter().any(|argument| {
                            SemanticDefinitions::structurally_equal(
                                &Arc::new(argument.clone()),
                                angle,
                            )
                        }) {
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: local.clone(),
                                    value: angle.clone(),
                                },
                                evidence: local.evidence.clone(),
                            });
                            changed = true;
                            break;
                        }
                    }
                }
                statements.push(statement.clone());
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

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn find_sites(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> Vec<Site> {
        let mut sites: Vec<Site> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let Some(call) = Self::unknown_call(statement) else {
                    continue;
                };
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
                    continue;
                };
                let Some((basis, first, second, angle, vector)) =
                    Self::try_sin_cos_arguments(arguments, method, definitions, frame)
                else {
                    continue;
                };
                if let Some(vector_field) = vector {
                    sites.push(Site {
                        base: basis,
                        cos_offset: 0,
                        sin_offset: 4,
                        angle,
                        evidence: call.evidence.clone(),
                        vector: Some(vector_field),
                    });
                    continue;
                }
                let cos = first.min(second);
                let sin = first.max(second);
                if sin - cos != 4 {
                    continue;
                }
                sites.push(Site {
                    base: basis,
                    cos_offset: cos,
                    sin_offset: sin,
                    angle,
                    evidence: call.evidence.clone(),
                    vector: None,
                });
            }
        }
        sites
    }

    /// 栈上的 load 还没收成 Cos/Sin 时先留着 sincos 调用。
    fn drop_resolved_calls(
        method: SemanticMethod,
        sites: &[Site],
        frame: Option<&Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let drop_it = Self::unknown_call(statement).is_some_and(|call| {
                    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind
                    else {
                        return false;
                    };
                    Self::try_sin_cos_arguments(arguments, &method, &definitions, frame)
                        .is_some_and(|(basis, _, _, _, vector)| {
                            vector.is_none()
                                && Self::site_on_base(sites, &basis, &definitions, frame)
                                    .is_some_and(|site| {
                                        !Self::has_remaining_load(
                                            &method,
                                            &site,
                                            &definitions,
                                            frame,
                                        )
                                    })
                        })
                });
                if drop_it {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }
                statements.push(statement.clone());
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn has_remaining_load(
        method: &SemanticMethod,
        site: &Site,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if !matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
                        || Self::is_whole_pair_load(&expression)
                    {
                        continue;
                    }
                    if let Some((basis, offset)) =
                        Self::try_load_part(&expression, definitions, frame, 0)
                        && Self::matches_load(site, &basis, offset, definitions, frame)
                    {
                        return true;
                    }
                    // 嵌套 load.compound_part(load.compound(sp, 8), 0) 对不上时也要留着 sincos。
                    if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
                        && Self::is_stack_load_at(&expression, site, definitions, frame, 0)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn is_stack_load_at(
        expression: &Arc<SemanticExpression>,
        site: &Site,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() >= 2
            && Self::same_base(
                &site.base,
                &Arc::new(arguments[0].clone()),
                frame,
                Some(definitions),
            )
            && SemanticConstants::try_int64(&arguments[1])
                .is_some_and(|extra| extra == site.cos_offset || extra == site.sin_offset)
        {
            return true;
        }
        // 位移 0 的 load.compound(fp) 没有第二实参。cos 槽就在帧基址上时仍是这次 sincos。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() == 1
            && site.cos_offset == 0
            && Self::same_base(
                &site.base,
                &Arc::new(arguments[0].clone()),
                frame,
                Some(definitions),
            )
        {
            return true;
        }
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if name.as_ref() == "load.compound_part"
            && !arguments.is_empty()
            && Self::is_stack_load_at(
                &SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions),
                site,
                definitions,
                frame,
                depth + 1,
            ))
    }

    fn is_sin_cos_call(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        sites: &[Site],
        frame: Option<&Arc<SemanticExpression>>,
    ) -> Option<Site> {
        let call = Self::unknown_call(statement)?;
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return None;
        };
        let (basis, first, second, _, vector) =
            Self::try_sin_cos_arguments(arguments, method, definitions, frame)?;

        for candidate in sites {
            if let Some(vector_field) = &vector {
                if let Some(candidate_vector) = &candidate.vector
                    && Self::same_vector(candidate_vector, vector_field)
                {
                    return Some(candidate.clone());
                }
            }
            if vector.is_none()
                && Self::same_base(&candidate.base, &basis, frame, Some(definitions))
                && Self::matches_pair(candidate, first, second)
            {
                return Some(candidate.clone());
            }
        }
        None
    }

    /// 栈上那对 sincos 输出只被当成 scratch 读了一下，没有变成 Cos/Sin 使用。源码里没有这次 load。
    fn is_unused_scratch(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        sites: &[Site],
        frame: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        for site in sites {
            if Self::is_stack_load_at(value, site, definitions, frame, 0)
                || Self::try_load_part(value, definitions, frame, 0).is_some_and(
                    |(basis, offset)| Self::matches_load(site, &basis, offset, definitions, frame),
                )
            {
                return true;
            }
        }
        false
    }

    /// sincos 输出槽上的裸 load 会被收成 Sin/Cos。若它只是语句而不是赋值，丢掉。
    fn is_unused_trig(original: &SemanticStatement, rewritten: &SemanticStatement) -> bool {
        matches!(&original.kind, SemanticStatementKind::Expression { .. })
            && matches!(&rewritten.kind, SemanticStatementKind::Expression { value }
                if matches!(&value.kind, SemanticExpressionKind::Call { display_name, .. }
                    if matches!(display_name.as_ref(), "Sin" | "Cos")))
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        sites: &[Site],
        frame: Option<&Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let Some((basis, offset)) = Self::try_load_part(&expression, definitions, frame, 0)
            && let Some(site) = Self::match_site(sites, &basis, offset, definitions, frame)
            && (!Self::is_whole_pair_load(&expression)
                || (offset == site.cos_offset && !Self::is_vector_value(&expression.ty)))
        {
            // ldp 一次读出 cos、sin。类型不是向量时，整段的低 32 位就是 cos。
            folded.set(folded.get() + 1);
            return Self::trig(
                if offset == site.cos_offset {
                    "Cos"
                } else {
                    "Sin"
                },
                &site,
            );
        }
        expression
    }

    fn try_load_part(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        // `x = load.compound_part(x, 0)` 会写进 Collect；Deref 之后还是同一棵，再递归就把栈涨死。
        if depth > 8 {
            return None;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let Some(lane) = SemanticConstants::try_int64(&arguments[1])
        {
            let inner = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
            if matches!(&inner.kind, SemanticExpressionKind::RuntimeIntrinsic { name: inner_name, .. }
                if matches!(inner_name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
                && let Some((basis, from_load)) =
                    Self::try_load_part(&inner, definitions, frame, depth + 1)
                && from_load % 4 == 0
            {
                return Some((basis, from_load + lane * 4));
            }
            if let Some((basis, from_pointer)) =
                Self::try_pointer(&inner, definitions, frame, true, depth)
                && from_pointer % 4 == 0
            {
                return Some((basis, from_pointer + lane * 4));
            }
        }

        // load.compound(sp, 8) 整段是 cos/sin 那一对。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() >= 2
        {
            let (basis, base_offset) = Self::try_pointer(
                &Arc::new(arguments[0].clone()),
                definitions,
                frame,
                true,
                depth,
            )?;
            let extra = SemanticConstants::try_int64(&arguments[1])?;
            return Some((basis, base_offset + extra));
        }

        // `ldr d0, [fp]`：位移是 0 时降层不带立即数。低 32 位仍是 cos 槽。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() == 1
        {
            let (basis, bare_offset) = Self::try_pointer(
                &Arc::new(arguments[0].clone()),
                definitions,
                frame,
                true,
                depth,
            )?;
            if bare_offset % 4 == 0 {
                return Some((basis, bare_offset));
            }
        }
        None
    }

    fn is_whole_pair_load(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == "load.compound")
            && !matches!(&expression.ty, TypeConstraint::Float { .. })
    }

    fn is_vector_value(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty, .. }
            if matches!(ty.name.as_ref(), "Vector2" | "Vector3" | "Vector4"))
    }

    fn match_site(
        sites: &[Site],
        basis: &Arc<SemanticExpression>,
        offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> Option<Site> {
        sites
            .iter()
            .find(|site| Self::matches_load(site, basis, offset, definitions, frame))
            .cloned()
    }

    /// 站点的基址可能是 sp+8 那个槽局部，load 却写在 load.compound(sp, 8) 上。两边都折成「帧 + 绝对位移」再比。
    fn matches_load(
        site: &Site,
        basis: &Arc<SemanticExpression>,
        offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        if Self::same_base(&site.base, basis, frame, Some(definitions))
            && (offset == site.cos_offset || offset == site.sin_offset)
        {
            return true;
        }

        let (site_owner, site_off) = Self::try_pointer(&site.base, definitions, frame, true, 0)
            .unwrap_or_else(|| (site.base.clone(), 0));
        let (load_owner, load_off) = Self::try_pointer(basis, definitions, frame, true, 0)
            .unwrap_or_else(|| (basis.clone(), 0));

        if !Self::same_base(&site_owner, &load_owner, frame, Some(definitions)) {
            return false;
        }
        let absolute = load_off + offset;
        absolute == site_off + site.cos_offset || absolute == site_off + site.sin_offset
    }

    fn matches_pair(site: &Site, first: i64, second: i64) -> bool {
        first.min(second) == site.cos_offset && first.max(second) == site.sin_offset
    }

    fn try_sin_cos_arguments(
        arguments: &[SemanticExpression],
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> Option<(
        Arc<SemanticExpression>,
        i64,
        i64,
        Arc<SemanticExpression>,
        Option<Arc<SemanticExpression>>,
    )> {
        if arguments.len() < 3 {
            return None;
        }
        if let Some((vector, found_angle)) = Self::try_vector2_pair(arguments, definitions, frame) {
            let basis = match &vector.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => receiver.clone(),
                _ => vector.clone(),
            };
            return Some((basis, 0, 0, found_angle, Some(vector)));
        }

        let mut found_angle: Option<Arc<SemanticExpression>> = None;
        let mut found_base: Option<Arc<SemanticExpression>> = None;
        let mut offsets: Vec<i64> = Vec::new();
        for argument in arguments {
            let argument_arc = Arc::new(argument.clone());
            if Self::is_float(&argument_arc, definitions) {
                if found_angle.is_none() {
                    found_angle = Some(argument_arc);
                }
                continue;
            }
            let Some((owner, offset)) =
                Self::try_pointer(&argument_arc, definitions, frame, false, 0)
            else {
                continue;
            };
            if found_base.is_none() {
                found_base = Some(owner);
            } else if !Self::same_base(
                found_base.as_ref().unwrap(),
                &owner,
                frame,
                Some(definitions),
            ) {
                continue;
            }
            offsets.push(offset);
        }

        let found_angle = found_angle?;
        let found_base = found_base?;
        if offsets.len() < 2 {
            return None;
        }

        let loaded = Self::loaded_offsets(method, &found_base, definitions, frame);
        let (mut first, mut second) = Self::try_sin_cos_pair(&offsets, &loaded)?;

        // 调用实参上的 4 字节对经常是结构体字段残值。真正的 cos/sin 在帧上更低处。
        if Self::pair_score(first, &loaded) == 0
            && let Some((loaded_first, loaded_second)) = Self::try_lowest_loaded_pair(&loaded)
            && loaded_first < first
        {
            first = loaded_first;
            second = loaded_second;
        }

        Some((found_base, first, second, found_angle, None))
    }

    /// sincosf 的两个 out 指针相隔 4 字节。多对时优先选后面真正被 load 的那对。
    fn try_sin_cos_pair(offsets: &[i64], loaded: &HashSet<i64>) -> Option<(i64, i64)> {
        let mut ordered: Vec<i64> = offsets.to_vec();
        ordered.sort();
        ordered.dedup();
        let mut best: Option<i64> = None;
        let mut best_score: i32 = -1;
        let mut result: Option<(i64, i64)> = None;
        for index in 0..ordered.len().saturating_sub(1) {
            if ordered[index + 1] - ordered[index] != 4 {
                continue;
            }
            let score = (if loaded.contains(&ordered[index]) {
                1
            } else {
                0
            }) + (if loaded.contains(&ordered[index + 1]) {
                1
            } else {
                0
            });
            if score < best_score {
                continue;
            }
            if score == best_score
                && let Some(current) = best
                && current < ordered[index]
            {
                continue;
            }
            best_score = score;
            best = Some(ordered[index]);
            result = Some((ordered[index], ordered[index + 1]));
        }
        result
    }

    fn pair_score(first: i64, loaded: &HashSet<i64>) -> i32 {
        (if loaded.contains(&first) { 1 } else { 0 })
            + (if loaded.contains(&(first + 4)) { 1 } else { 0 })
    }

    fn try_lowest_loaded_pair(loaded: &HashSet<i64>) -> Option<(i64, i64)> {
        let mut ordered: Vec<i64> = loaded.iter().copied().collect();
        ordered.sort();
        for offset in ordered {
            if loaded.contains(&(offset + 4)) {
                return Some((offset, offset + 4));
            }
        }
        None
    }

    fn loaded_offsets(
        method: &SemanticMethod,
        basis: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> HashSet<i64> {
        let mut found: HashSet<i64> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if !matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
                    {
                        continue;
                    }
                    let Some((owner, offset)) =
                        Self::try_load_part(&expression, definitions, frame, 0)
                    else {
                        continue;
                    };
                    if !Self::same_base(basis, &owner, frame, Some(definitions)) {
                        continue;
                    }
                    found.insert(offset);
                    if Self::is_whole_pair_load(&expression) {
                        found.insert(offset + 4);
                    }
                }
            }
        }
        found
    }

    /// `sincosf` 直接打进 `Vector2` 字段：一个实参是那颗字段，另一个是同一对象上相邻字段的地址。
    fn try_vector2_pair(
        arguments: &[SemanticExpression],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        if arguments.is_empty() {
            return None;
        }
        let mut found_angle: Option<Arc<SemanticExpression>> = None;
        let mut found_vector: Option<Arc<SemanticExpression>> = None;
        let mut other: Option<Arc<SemanticExpression>> = None;
        for argument in arguments {
            let argument_arc = Arc::new(argument.clone());
            if Self::is_float(&argument_arc, definitions) {
                if found_angle.is_none() {
                    found_angle = Some(argument_arc);
                }
                continue;
            }
            let peeled = Self::peel(&SemanticDefinitions::deref(&argument_arc, definitions));
            if let Some(field) = Self::is_vector2_field(&peeled) {
                if found_vector.is_some() {
                    return None;
                }
                found_vector = Some(field);
                continue;
            }
            if other.is_some() {
                return None;
            }
            other = Some(peeled);
        }

        let found_angle = found_angle?;
        let found_vector = found_vector?;
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &found_vector.kind
        else {
            return None;
        };
        let other = other?;

        let peeled_other = Self::peel(&SemanticDefinitions::deref(&other, definitions));
        if let Some(sibling) = Self::try_field(&peeled_other)
            && let SemanticExpressionKind::Field {
                receiver: Some(sibling_receiver),
                ..
            } = &sibling.kind
            && Self::same_base(receiver, sibling_receiver, frame, Some(definitions))
        {
            return Some((found_vector, found_angle));
        }

        // `12 + transform` / `ptr.add(orbitDir, 4)`：另一实参是同一接收者上的地址。
        if let Some((owner, _)) = Self::try_pointer(&peeled_other, definitions, None, true, 0)
            && (Self::same_base(&owner, receiver, frame, Some(definitions))
                || Self::try_field(&owner).is_some_and(|basis| {
                    matches!(&basis.kind, SemanticExpressionKind::Field { receiver: Some(basis_receiver), .. }
                        if Self::same_base(receiver, basis_receiver, frame, Some(definitions)))
                }))
        {
            return Some((found_vector, found_angle));
        }
        None
    }

    fn is_vector2_field(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Field { .. } = &expression.kind else {
            return None;
        };
        // 降层时 Vector2 经常还是 Unknown；引用 / 已定成别的值类型不当 Vector2。
        if matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() != "Vector2")
            && !matches!(&expression.ty, TypeConstraint::Unknown { .. })
        {
            return None;
        }
        Some(expression.clone())
    }

    fn try_field(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let expression = Self::peel(expression);
        match &expression.kind {
            SemanticExpressionKind::Field { .. } => Some(expression.clone()),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                if matches!(&left.kind, SemanticExpressionKind::Field { .. }) {
                    Some(left.clone())
                } else if matches!(&right.kind, SemanticExpressionKind::Field { .. }) {
                    Some(right.clone())
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
            ) && arguments.len() >= 2 =>
            {
                if matches!(&arguments[0].kind, SemanticExpressionKind::Field { .. }) {
                    Some(Arc::new(arguments[0].clone()))
                } else if matches!(&arguments[1].kind, SemanticExpressionKind::Field { .. }) {
                    Some(Arc::new(arguments[1].clone()))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn same_vector(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        let (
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
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        ka.name == kb.name
            && sa == sb
            && match (ra, rb) {
                (None, None) => true,
                (Some(a), Some(b)) => Self::same_base(a, b, None, None),
                _ => false,
            }
    }

    fn try_pointer(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
        allow_field: bool,
        depth: i32,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        if depth > 8 {
            return None;
        }
        let raw = Self::peel(expression);
        if let SemanticExpressionKind::Local { id, .. } = &raw.kind
            && let Some(defined) = definitions.get(id)
            && Self::is_frame_derivation(defined)
        {
            let owner = Self::bind_frame(&raw, frame);
            return Some((owner, 0));
        }
        if matches!(&raw.kind, SemanticExpressionKind::Parameter { .. }) {
            let owner = Self::bind_frame(&raw, frame);
            return Some((owner, 0));
        }

        let derefed = SemanticDefinitions::deref(expression, definitions);
        match &derefed.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(offset) = SemanticConstants::try_int64(right) {
                    let mut owner = Self::peel(left);
                    let mut total_offset = offset;
                    Self::flatten_pointer(
                        definitions,
                        allow_field,
                        &mut owner,
                        &mut total_offset,
                        depth,
                        frame,
                    );
                    let owner = Self::bind_frame(&owner, frame);
                    return Some((owner, total_offset));
                }
                if let Some(offset) = SemanticConstants::try_int64(left) {
                    let mut owner = Self::peel(right);
                    let mut total_offset = offset;
                    Self::flatten_pointer(
                        definitions,
                        allow_field,
                        &mut owner,
                        &mut total_offset,
                        depth,
                        frame,
                    );
                    let owner = Self::bind_frame(&owner, frame);
                    return Some((owner, total_offset));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() >= 2 => {
                if let Some(offset) = SemanticConstants::try_int64(&arguments[1]) {
                    let mut owner = Self::peel(&Arc::new(arguments[0].clone()));
                    let mut total_offset = offset;
                    Self::flatten_pointer(
                        definitions,
                        allow_field,
                        &mut owner,
                        &mut total_offset,
                        depth,
                        frame,
                    );
                    let owner = Self::bind_frame(&owner, frame);
                    return Some((owner, total_offset));
                }
                if let Some(offset) = SemanticConstants::try_int64(&arguments[0]) {
                    let mut owner = Self::peel(&Arc::new(arguments[1].clone()));
                    let mut total_offset = offset;
                    Self::flatten_pointer(
                        definitions,
                        allow_field,
                        &mut owner,
                        &mut total_offset,
                        depth,
                        frame,
                    );
                    let owner = Self::bind_frame(&owner, frame);
                    return Some((owner, total_offset));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.store_writeback" | "arm64.address_writeback"
            ) && arguments.len() >= 2 =>
            {
                if let Some(displacement) = SemanticConstants::try_int64(&arguments[1])
                    && let Some((owner, inner)) = Self::try_pointer(
                        &Arc::new(arguments[0].clone()),
                        definitions,
                        frame,
                        allow_field,
                        depth + 1,
                    )
                {
                    return Some((owner, inner + displacement));
                }
                if let Some(offset) = SemanticConstants::try_int64(&arguments[1]) {
                    let owner = Self::peel(&SemanticDefinitions::deref(
                        &Arc::new(arguments[0].clone()),
                        definitions,
                    ));
                    let owner = Self::bind_frame(&owner, frame);
                    return Some((owner, offset));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.compound" | "load.unknown")
                && arguments.len() >= 2 =>
            {
                if let Some(extra) = SemanticConstants::try_int64(&arguments[1])
                    && let Some((owner, nested)) = Self::try_pointer(
                        &Arc::new(arguments[0].clone()),
                        definitions,
                        frame,
                        allow_field,
                        depth + 1,
                    )
                {
                    return Some((owner, nested + extra));
                }
                if let Some(offset) = SemanticConstants::try_int64(&arguments[1]) {
                    let inner = Self::peel(&SemanticDefinitions::deref(
                        &Arc::new(arguments[0].clone()),
                        definitions,
                    ));
                    if matches!(
                        &inner.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) {
                        let owner = Self::bind_frame(&inner, frame);
                        return Some((owner, offset));
                    }
                }
                None
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if allow_field => Some((Self::bind_frame(receiver, frame), 0)),
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                let owner = Self::bind_frame(&derefed, frame);
                Some((owner, 0))
            }
            _ => None,
        }
    }

    fn flatten_pointer(
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        allow_field: bool,
        owner: &mut Arc<SemanticExpression>,
        offset: &mut i64,
        depth: i32,
        frame: Option<&Arc<SemanticExpression>>,
    ) {
        let Some((inner, extra)) =
            Self::try_pointer(owner, definitions, frame, allow_field, depth + 1)
        else {
            return;
        };
        if extra == 0 && Self::same_base(&inner, owner, frame, Some(definitions)) {
            return;
        }
        *owner = inner;
        *offset += extra;
    }

    fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..4 {
            if let SemanticExpressionKind::Unary { operand, .. } = &current.kind {
                current = operand.clone();
                continue;
            }
            break;
        }
        current
    }

    fn frame_pointer(method: &SemanticMethod) -> Option<Arc<SemanticExpression>> {
        let mut named: Option<Arc<SemanticExpression>> = None;
        let mut derived: Option<Arc<SemanticExpression>> = None;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local {
                    id: _,
                    preferred_name,
                    ..
                } = &target.kind
                else {
                    continue;
                };
                if matches!(preferred_name.as_deref(), Some("sp") | Some("wsp"))
                    && !matches!(
                        &target.ty,
                        TypeConstraint::ManagedValue { .. }
                            | TypeConstraint::ManagedReference { .. }
                    )
                {
                    named = Some(target.clone());
                }
                if Self::is_frame_derivation(value) && derived.is_none() {
                    derived = Some(target.clone());
                }
            }
        }
        named.or(derived)
    }

    fn is_frame_derivation(expression: &Arc<SemanticExpression>) -> bool {
        if FramePointerAddressFolding::is_lost_stack_allocation(expression) {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Unknown { reason, .. } => {
                reason.starts_with("未绑定的 SSA live-in ")
                    && (reason.contains("sp#")
                        || reason.contains("wsp#")
                        || reason.ends_with(" sp")
                        || reason.ends_with(" wsp"))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                (Self::is_frame_derivation(left)
                    && matches!(&right.kind, SemanticExpressionKind::Constant { .. }))
                    || (Self::is_frame_derivation(right)
                        && matches!(&left.kind, SemanticExpressionKind::Constant { .. }))
            }
            _ => false,
        }
    }

    fn bind_frame(
        owner: &Arc<SemanticExpression>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        match frame {
            None => owner.clone(),
            Some(frame) => {
                if Self::is_frame_pointer_expression(owner)
                    || (matches!(&owner.ty, TypeConstraint::Float { .. })
                        && matches!(
                            &owner.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        ))
                {
                    frame.clone()
                } else {
                    owner.clone()
                }
            }
        }
    }

    fn alias_frame(
        expression: &Arc<SemanticExpression>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        Self::bind_frame(expression, frame)
    }

    fn is_frame_pointer_expression(expression: &Arc<SemanticExpression>) -> bool {
        Self::is_frame_derivation(expression)
            || (matches!(&expression.kind, SemanticExpressionKind::Local { preferred_name, .. }
                if matches!(preferred_name.as_deref(), Some("sp") | Some("wsp")))
                && !matches!(
                    &expression.ty,
                    TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedReference { .. }
                ))
    }

    fn same_base(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        frame: Option<&Arc<SemanticExpression>>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> bool {
        let left = Self::alias_frame(left, frame);
        let right = Self::alias_frame(right, frame);
        if let (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) = (&left.kind, &right.kind)
            && a == b
        {
            return true;
        }
        if let (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) = (&left.kind, &right.kind)
            && a == b
        {
            return true;
        }
        if let Some(definitions) = definitions
            && Self::is_frame_like(&left, definitions)
            && Self::is_frame_like(&right, definitions)
        {
            return true;
        }
        left == right
    }

    fn is_frame_like(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if Self::is_frame_pointer_expression(expression) || Self::is_frame_derivation(expression) {
            return true;
        }
        matches!(&expression.kind, SemanticExpressionKind::Local { id, .. }
            if definitions.get(id).is_some_and(|defined| Self::is_frame_derivation(defined)))
    }

    fn is_float(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        matches!(&current.ty, TypeConstraint::Float { .. })
            || matches!(&current.kind, SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f" | "fadd" | "fsub" | "fmul" | "fdiv"))
            || matches!(&current.kind, SemanticExpressionKind::Call { .. }
                if matches!(&current.ty, TypeConstraint::Float { .. }))
    }

    fn unknown_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
            _ => None,
        }?;
        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "call.unknown" | "call.indirect" | "call.sincosf"))
        .then_some(value)
    }

    fn site_on_base(
        sites: &[Site],
        basis: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame: Option<&Arc<SemanticExpression>>,
    ) -> Option<Site> {
        sites
            .iter()
            .find(|site| {
                site.vector.is_none()
                    && Self::same_base(&site.base, basis, frame, Some(definitions))
            })
            .cloned()
    }

    /// sincos 两个 out 写进同一接收者上相邻字段时，另一路常停在角度寄存器上：补齐为 Sin/Cos。
    fn fold_missing_trig_stores(
        method: SemanticMethod,
        sites: &[Site],
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        if sites.is_empty() {
            return method;
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let pairs = Self::missing_trig_stores(block, sites, &definitions);
            if pairs.is_empty() {
                continue;
            }
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    let key = format!("{:p}", target.as_ref());
                    let _ = key;
                    // 用 (target identity 结构) 查 pairs：pairs 按语句索引存。
                    if let Some(replacement) = pairs.get(&(Arc::as_ptr(target) as usize)) {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: replacement.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        folded.set(folded.get() + 1);
                        changed = true;
                        continue;
                    }
                    let _ = value;
                }
                statements.push(statement.clone());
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// 返回 (statement ptr addr → replacement)。NOTE(port): 语句身份按 Arc 分配键（同一块内稳定）。
    fn missing_trig_stores(
        block: &SemanticBlock,
        sites: &[Site],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashMap<usize, Arc<SemanticExpression>> {
        let mut found: HashMap<usize, Arc<SemanticExpression>> = HashMap::new();
        for site in sites {
            let mut cos_field: Option<Arc<SemanticExpression>> = None;
            let mut sin_field: Option<Arc<SemanticExpression>> = None;
            let mut leftovers: Vec<usize> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Field { .. } = &target.kind else {
                    continue;
                };
                if !matches!(&target.ty, TypeConstraint::Float { .. }) {
                    continue;
                }
                if Self::is_trig(value, "Cos", &site.angle, definitions) {
                    cos_field = Some(target.clone());
                    continue;
                }
                if Self::is_trig(value, "Sin", &site.angle, definitions) {
                    sin_field = Some(target.clone());
                    continue;
                }
                if Self::is_identity_field_write(target, value, definitions)
                    || !Self::is_ancestor(value, &site.angle, definitions, 0)
                {
                    continue;
                }
                leftovers.push(index);
            }
            if leftovers.len() != 1 {
                continue;
            }
            let leftover_index = leftovers[0];
            let leftover_statement = &block.statements[leftover_index];
            let SemanticStatementKind::Assign {
                target: leftover_target,
                ..
            } = &leftover_statement.kind
            else {
                continue;
            };
            let SemanticExpressionKind::Field {
                key: leftover_key,
                receiver: leftover_receiver,
                ..
            } = &leftover_target.kind
            else {
                continue;
            };
            if let Some(cos) = &cos_field
                && sin_field.is_none()
                && let SemanticExpressionKind::Field {
                    key: cos_key,
                    receiver: cos_receiver,
                    ..
                } = &cos.kind
                && Self::same_receiver_loose(leftover_receiver.as_ref(), cos_receiver.as_ref())
                && leftover_key.name != cos_key.name
            {
                found.insert(
                    Arc::as_ptr(leftover_target) as usize,
                    Self::trig("Sin", site),
                );
            } else if let Some(sin) = &sin_field
                && cos_field.is_none()
                && let SemanticExpressionKind::Field {
                    key: sin_key,
                    receiver: sin_receiver,
                    ..
                } = &sin.kind
                && Self::same_receiver_loose(leftover_receiver.as_ref(), sin_receiver.as_ref())
                && leftover_key.name != sin_key.name
            {
                found.insert(
                    Arc::as_ptr(leftover_target) as usize,
                    Self::trig("Cos", site),
                );
            }
        }
        found
    }

    fn is_trig(
        expression: &Arc<SemanticExpression>,
        name: &str,
        angle: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        matches!(&derefed.kind, SemanticExpressionKind::Call { display_name, arguments, .. }
            if display_name.as_ref() == name
                && arguments.len() == 1
                && Self::same_base(&Arc::new(arguments[0].clone()), angle, None, None))
    }

    fn is_identity_field_write(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let derefed = SemanticDefinitions::deref(value, definitions);
        let (
            SemanticExpressionKind::Field {
                key: target_key, ..
            },
            SemanticExpressionKind::Field {
                key: source_key, ..
            },
        ) = (&target.kind, &derefed.kind)
        else {
            return false;
        };
        source_key.name == target_key.name
            && source_key.declaring_type.name == target_key.declaring_type.name
    }

    fn is_ancestor(
        value: &Arc<SemanticExpression>,
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        if Self::same_base(value, expression, None, Some(definitions))
            || Self::same_base(
                value,
                &SemanticDefinitions::deref(expression, definitions),
                None,
                Some(definitions),
            )
        {
            return true;
        }
        match &SemanticDefinitions::deref(expression, definitions).kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_ancestor(value, left, definitions, depth + 1)
                    || Self::is_ancestor(value, right, definitions, depth + 1)
            }
            SemanticExpressionKind::Call { arguments, .. } => arguments.iter().any(|argument| {
                Self::is_ancestor(value, &Arc::new(argument.clone()), definitions, depth + 1)
            }),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                arguments.iter().any(|argument| {
                    Self::is_ancestor(value, &Arc::new(argument.clone()), definitions, depth + 1)
                })
            }
            _ => false,
        }
    }

    fn same_receiver_loose(
        left: Option<&Arc<SemanticExpression>>,
        right: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (None, _) | (_, None) => false,
            (Some(left), Some(right)) => match (&left.kind, &right.kind) {
                (
                    SemanticExpressionKind::Local { id: a, .. },
                    SemanticExpressionKind::Local { id: b, .. },
                ) => a == b,
                (
                    SemanticExpressionKind::ArrayElement { array: aa, .. },
                    SemanticExpressionKind::ArrayElement { array: ab, .. },
                ) => Self::same_receiver_loose(Some(aa), Some(ab)),
                _ => left == right,
            },
        }
    }

    fn vector2(site: &Site) -> Arc<SemanticExpression> {
        let vector = site.vector.as_ref().expect("vector site");
        let type_key = match &vector.ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Vector2"),
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: type_key,
                arguments: Arc::from([
                    (*Self::trig("Cos", site)).clone(),
                    (*Self::trig("Sin", site)).clone(),
                ]),
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            ty: vector.ty.clone(),
            evidence: site.evidence.clone(),
        })
    }

    fn trig(name: &str, site: &Site) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(mathf_type(), name)),
                display_name: Arc::from(name),
                receiver: None,
                arguments: Arc::from([(*site.angle).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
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
            ty: TypeConstraint::Float {
                width: 32,
                evidence: site.evidence.clone(),
            },
            evidence: site.evidence.clone(),
        })
    }
}
