//! Port of `Khymics.Decompiler/Semantics/HfaCarrierPhiSplitting.cs`.
//!
//! HFA 值的降层约定是「首个 lane 的寄存器代表整颗值」：同一个寄存器在另一条路上只装一个分量时，
//! 出 SSA 后两处并进同一个局部，类型互相冲突。寄存器里实际只有首个分量，按标量那一侧为准：
//! 整值那一处拆成新的整值局部加首个分量（`t = get_normal(); v11 = t.x`），
//! 同一块里随后读它别的分量 / 整颗值的地方改读 t，直到它再被赋值。拆完之后仍按整值读的原局部不能拆（Stranded 检查，至多 4 轮）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

use super::semantic_constants::SemanticConstants;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{AbiLayoutClassifier, IInstanceFieldLookup, ValueTypeField};

/// C# `record HfaCarrierPhiSplittingResult(SemanticMethod Method, int Split)`.
#[derive(Debug)]
pub struct HfaCarrierPhiSplittingResult {
    pub method: SemanticMethod,
    pub split: i32,
}

type Site = (i32, usize, Arc<SemanticExpression>);
type Carrier = (TypeConstraint, Arc<[ValueTypeField]>);

pub struct HfaCarrierPhiSplitting;

impl HfaCarrierPhiSplitting {
    pub fn apply(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HfaCarrierPhiSplittingResult {
        let (Some(abi), Some(lookup)) = (abi, lookup) else {
            return HfaCarrierPhiSplittingResult { method, split: 0 };
        };

        let mut sites: HashMap<i32, Vec<Site>> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                {
                    let target_id = match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!(),
                    };
                    sites
                        .entry(target_id)
                        .or_default()
                        .push((block.id, index, target.clone()));
                }
            }
        }

        // 局部号 → (整值那几处, 分量的字段)。分量那一侧的宽度要正好是 HFA 的元素宽。
        let blocks: HashMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut carriers: HashMap<i32, Carrier> = HashMap::new();
        for (id, list) in &sites {
            let wholes: Vec<&TypeConstraint> = list
                .iter()
                .filter_map(|site| match &site.2.ty {
                    TypeConstraint::ManagedValue { .. } => Some(&site.2.ty),
                    _ => None,
                })
                .collect();
            if list.len() < 2 || wholes.is_empty() {
                continue;
            }
            let first_whole_ty = match wholes[0] {
                TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                _ => unreachable!(),
            };
            let first_whole_args = match wholes[0] {
                TypeConstraint::ManagedValue { ty, .. } => ty.generic_arguments.clone(),
                _ => unreachable!(),
            };
            let wholes_agree = wholes.iter().all(|other| {
                matches!(other, TypeConstraint::ManagedValue { ty, .. } if TypeKey::same_definition(ty, &first_whole_ty) && ty.generic_arguments == first_whole_args)
            });
            if !wholes_agree {
                continue;
            }
            let whole = wholes[0].clone();
            let layout = abi.classify(&whole);
            if !layout.is_homogeneous_floating_aggregate() {
                continue;
            }
            let Some(fields) = lookup
                .value_type_instance_fields(&first_whole_ty, Some(&method.method.declaring_type))
            else {
                continue;
            };
            if fields.len() as i32 != layout.homogeneous_element_count {
                continue;
            }
            let element = if layout.homogeneous_element_kind == Some(Aapcs64TypeKind::Float64) {
                64
            } else {
                32
            };
            let has_element_side = list.iter().any(|site| {
                matches!(&site.2.ty, TypeConstraint::Float { width, .. } if *width == element)
                    || Self::is_element_sized_load(&blocks[&site.0].statements[site.1], element / 8)
                    || Self::copies_element(
                        &blocks[&site.0].statements[site.1],
                        element,
                        &sites,
                        &blocks,
                        0,
                    )
            });
            if !has_element_side {
                continue;
            }
            let mut sorted: Vec<ValueTypeField> = fields.to_vec();
            sorted.sort_by_key(|f| f.offset);
            carriers.insert(*id, (whole, Arc::from(sorted)));
        }

        if carriers.is_empty() {
            return HfaCarrierPhiSplittingResult { method, split: 0 };
        }

        // 拆过之后原局部在整值那几处装的是首分量：还有整值视角的读没改到（读点在汇合块里，前驱不唯一、整值局部传不过去）的，
        // 这颗就不能拆。至多 4 轮：每轮 Split 后删掉 Stranded 的 carrier 重试。
        for _attempt in 0..4 {
            let carriers_snapshot = carriers.clone();
            let sites_ref = &sites;
            let blocks_ref = &blocks;
            let result = Self::split(&method, &carriers_snapshot, |statement| {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(carrier) = carriers_snapshot.get(id)
                {
                    let bits = match &carrier.1[0].ty {
                        TypeConstraint::Float { width, .. } => *width,
                        _ => 32,
                    };
                    return Self::copies_element(statement, bits, sites_ref, blocks_ref, 0);
                }
                false
            });
            let stranded = Self::stranded(&result.method, &carriers_snapshot);
            if stranded.is_empty() || result.split == 0 {
                return result;
            }
            for id in stranded {
                carriers.remove(&id);
            }
            if carriers.is_empty() {
                return HfaCarrierPhiSplittingResult { method, split: 0 };
            }
        }
        HfaCarrierPhiSplittingResult { method, split: 0 }
    }

    /// 分量那一侧的定义还没定型：降层给 ldp / ldr 的每一路都记了指令宽度，一路正好是 HFA 的元素宽就是一个 float 分量。
    fn is_element_sized_load(statement: &SemanticStatement, element_bytes: i32) -> bool {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(&target.ty, TypeConstraint::Unknown { .. })
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name, access_width, ..
            } = &value.kind
        {
            return matches!(name.as_ref(), "load.compound_part" | "load.unknown")
                && *access_width == element_bytes;
        }
        false
    }

    /// 分量那一侧只是拷贝（φ 边上的拷贝）：这次赋值的两边都因为并在 φ 里被定成了整值，定义才说了实话。
    fn copies_element(
        statement: &SemanticStatement,
        element: i32,
        sites: &HashMap<i32, Vec<Site>>,
        blocks: &HashMap<i32, &SemanticBlock>,
        depth: i32,
    ) -> bool {
        let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind else {
            return false;
        };
        if depth >= 4 {
            return false;
        }
        let Some(definitions) = sites.get(source_id) else {
            return false;
        };
        definitions.iter().all(|site| {
            matches!(&site.2.ty, TypeConstraint::Float { width, .. } if *width == element)
                || Self::is_element_sized_load(&blocks[&site.0].statements[site.1], element / 8)
                || Self::copies_element(
                    &blocks[&site.0].statements[site.1],
                    element,
                    sites,
                    blocks,
                    depth + 1,
                )
        })
    }

    /// 拆完之后仍按整值读的原局部：整颗值本身、取首分量以外的字段、取第 0 条以外的 lane。
    fn stranded(method: &SemanticMethod, carriers: &HashMap<i32, Carrier>) -> HashSet<i32> {
        let mut stranded: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let mut first_lane_bases: HashSet<usize> = HashSet::new();
                let expressions = SemanticExpressionWalk::all_statement(statement);
                for expression in &expressions {
                    match &expression.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "load.compound_part"
                            && arguments.len() == 2
                            && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if carriers.contains_key(id)) =>
                        {
                            first_lane_bases
                                .insert(Arc::as_ptr(&Arc::new(arguments[0].clone())) as usize);
                            // NOTE(port): 引用集按 Arc 分配键在 Walk 输出内保持（同一语句的两次遍历同分配）。
                            first_lane_bases.insert(Arc::as_ptr(expression) as usize);
                            let stranded_id = match &arguments[0].kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => unreachable!(),
                            };
                            if SemanticConstants::try_int64(&arguments[1]) != Some(0) {
                                stranded.insert(stranded_id);
                            }
                        }
                        SemanticExpressionKind::Field {
                            key,
                            receiver: Some(receiver),
                            is_static: false,
                        } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if carriers.contains_key(id)) =>
                        {
                            let receiver_id = match &receiver.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => unreachable!(),
                            };
                            first_lane_bases.insert(Arc::as_ptr(receiver) as usize);
                            if key.name != carriers[&receiver_id].1[0].key.name {
                                stranded.insert(receiver_id);
                            }
                        }
                        // 标量 float 运算的操作数按 s 寄存器读，就是首分量。
                        SemanticExpressionKind::Binary { left, right, .. }
                            if matches!(
                                &expression.ty,
                                TypeConstraint::Float { width: 32, .. }
                            ) =>
                        {
                            for operand in [left, right] {
                                if matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if carriers.contains_key(id))
                                {
                                    first_lane_bases.insert(Arc::as_ptr(operand) as usize);
                                }
                            }
                        }
                        _ => {}
                    }
                }

                for expression in &expressions {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
                        && carriers.contains_key(id)
                        && !first_lane_bases.contains(&(Arc::as_ptr(expression) as usize))
                    {
                        let is_target = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if Arc::ptr_eq(target, expression));
                        if !is_target
                            && !Self::is_head_of_lane_stores(statement, expression, &carriers[id].0)
                        {
                            stranded.insert(*id);
                        }
                    }
                }
            }
        }
        stranded
    }

    /// 整颗写进同型的值类型槽（字段 / 数组元素）：拆过之后首寄存器装首分量，这一句还是对的。
    fn is_head_of_lane_stores(
        statement: &SemanticStatement,
        carrier: &Arc<SemanticExpression>,
        whole: &TypeConstraint,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if !matches!(
            &target.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return false;
        }
        let TypeConstraint::ManagedValue { ty: slot, .. } = &target.ty else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: whole_ty, .. } = whole else {
            return false;
        };
        Arc::ptr_eq(value, carrier) && TypeKey::same_definition(slot, whole_ty)
    }

    fn split<F: Fn(&SemanticStatement) -> bool>(
        method: &SemanticMethod,
        carriers: &HashMap<i32, Carrier>,
        is_copies_element: F,
    ) -> HfaCarrierPhiSplittingResult {
        let mut next = method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|expr| match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        let mut split_count = 0i32;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let blocks: HashMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let predecessors = SemanticFlow::predecessors(method, true, None);
        // 读别的分量的地方常在后面的块里：只有唯一前驱的块接着前驱出口处生效的整值局部。
        let mut exits: HashMap<
            i32,
            HashMap<i32, (Arc<SemanticExpression>, Arc<[ValueTypeField]>)>,
        > = HashMap::new();
        for id in SemanticFlow::reverse_post_order(method, None) {
            let Some(block) = blocks.get(&id).copied() else {
                continue;
            };
            let mut statements: Vec<SemanticStatement> = Vec::new();
            // 本块里此刻生效的整值局部：原局部号 → 新的整值局部。
            let mut live: HashMap<i32, (Arc<SemanticExpression>, Arc<[ValueTypeField]>)> =
                match predecessors.get(&id).map(|p| p.as_slice()) {
                    Some([single]) if *single != id => {
                        exits.get(single).cloned().unwrap_or_default()
                    }
                    _ => HashMap::new(),
                };
            let mut changed = false;
            for statement in block.statements.iter() {
                // 赋值只改右值：目标就是这颗局部本身，不能换成整值局部。
                let current = if live.is_empty() {
                    statement.clone()
                } else if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: SemanticExpressionMap::map(value.clone(), &|expression| {
                                Self::redirect(expression, &live)
                            }),
                        },
                        evidence: statement.evidence.clone(),
                    }
                } else {
                    SemanticExpressionMap::map_statement(statement, &|expression| {
                        Self::redirect(expression, &live)
                    })
                };

                let mut handled = false;
                if let SemanticStatementKind::Assign { target, value } = &current.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                {
                    live.remove(target_id);
                    if matches!(&target.ty, TypeConstraint::ManagedValue { .. })
                        && let Some(carrier) = carriers.get(target_id).cloned()
                    {
                        let lane = carrier.1[0].clone();
                        let scalar = Arc::new(SemanticExpression {
                            kind: target.kind.clone(),
                            ty: lane.ty.clone(),
                            evidence: target.evidence.clone(),
                        });
                        if is_copies_element(statement) {
                            let mut new_value = SemanticExpression {
                                kind: value.kind.clone(),
                                ty: value.ty.clone(),
                                evidence: value.evidence.clone(),
                            };
                            // assign 的 Value 是 Local source：转成 lane 类型。
                            if let SemanticExpressionKind::Local { .. } = &value.kind {
                                new_value.ty = lane.ty.clone();
                            }
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: scalar,
                                    value: Arc::new(new_value),
                                },
                                evidence: statement.evidence.clone(),
                            });
                            changed = true;
                            split_count += 1;
                            handled = true;
                        } else {
                            let whole = Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Local {
                                    id: next,
                                    preferred_name: match &target.kind {
                                        SemanticExpressionKind::Local {
                                            preferred_name, ..
                                        } => preferred_name.clone(),
                                        _ => None,
                                    },
                                    ssa_identity: 0,
                                },
                                ty: carrier.0.clone(),
                                evidence: statement.evidence.clone(),
                            });
                            next += 1;
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: whole.clone(),
                                    value: value.clone(),
                                },
                                evidence: statement.evidence.clone(),
                            });
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: scalar,
                                    value: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Field {
                                            key: lane.key.clone(),
                                            receiver: Some(whole.clone()),
                                            is_static: false,
                                        },
                                        ty: lane.ty.clone(),
                                        evidence: statement.evidence.clone(),
                                    }),
                                },
                                evidence: statement.evidence.clone(),
                            });
                            live.insert(*target_id, (whole, carrier.1.clone()));
                            changed = true;
                            split_count += 1;
                            handled = true;
                        }
                    }
                }
                if handled {
                    continue;
                }
                if current != *statement {
                    changed = true;
                }
                statements.push(current);
            }

            exits.insert(id, live);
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

        if split_count == 0 {
            HfaCarrierPhiSplittingResult {
                method: method.clone(),
                split: 0,
            }
        } else {
            HfaCarrierPhiSplittingResult {
                method: SemanticReachability::keep_reachable(method, &rewritten),
                split: split_count,
            }
        }
    }

    /// 整值视角下读这颗局部（分量字段、按 lane 取、整颗值本身）改读新的整值局部；按 float 读的照旧。
    fn redirect(
        expression: Arc<SemanticExpression>,
        live: &HashMap<i32, (Arc<SemanticExpression>, Arc<[ValueTypeField]>)>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if live.contains_key(id)) =>
            {
                let id = match &receiver.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!(),
                };
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::Field { receiver: r, .. } = &mut kind {
                    *r = Some(live[&id].0.clone());
                }
                Arc::new(SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if live.contains_key(id))
                && SemanticConstants::try_int64(&arguments[1]).is_some_and(|lane| lane >= 0) =>
            {
                let id = match &arguments[0].kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!(),
                };
                let lane = SemanticConstants::try_int64(&arguments[1]).unwrap_or(0) as usize;
                let carrier = &live[&id];
                if lane >= carrier.1.len() {
                    return expression.clone();
                }
                let field = &carrier.1[lane];
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: field.key.clone(),
                        receiver: Some(carrier.0.clone()),
                        is_static: false,
                    },
                    ty: field.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Local { id, .. }
                if matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
                    && live.contains_key(id) =>
            {
                live[id].0.clone()
            }
            _ => expression.clone(),
        }
    }
}
