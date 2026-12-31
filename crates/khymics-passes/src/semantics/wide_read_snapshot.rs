//! Port of `Khymics.Decompiler/Semantics/WideReadSnapshot.cs` (408 lines).
//!
//! 一次宽读（`ldr q` / `ldur q` / `ldr d`）从值类型局部 S 读出几个相邻的 float 字段装进一颗寄存器，S 随后又被改写
//! （整颗赋值、写字段、交给调用）：那颗寄存器的每条 lane 是 S 在读的那一刻的字段。命名时宽读只写成首字段（`X = S.m10`），
//! 后面的 lane 再按「下一个字段」在使用点重读 S，读到的就成了改写之后的值。
//! g2 Car.GetWorldInverseInertia：identity 拷进帧上一块，错位的 `ldur q` 把非对角元存档，随后那块当 Internal_Transpose 的 sret，
//! 非对角元成了转置结果的字段（**错码**）。
//! 在读的那一刻按 lane 拍下快照（`X_k = load(S, off + 4k)`），X 拼成这几条 lane（`insert.compound_part` 链），
//! 之后按 lane 取的都是快照。只拆每条 lane 都恰是 S 的一个 float 字段、X 只被按 lane 取或整颗写出去的那种。
//! S 在读之后没有可能的改写时照样按 lane 拼，只是不用临时量：首字段那个名字丢了读宽，X 整颗溢出到栈上、再按 lane 从栈上读回时
//! 后几条 lane 无处可接（同一个 Car.GetWorldInverseInertia：S 的后一次整颗赋值被值类型局部的寿命拆分分给了别的变量之后，
//! 新矩阵的 m30、m01、m02、m12 四次写整个丢了）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `record WideReadSnapshotResult(SemanticMethod Method, int Split)`.
#[derive(Debug)]
pub struct WideReadSnapshotResult {
    pub method: SemanticMethod,
    pub split: i32,
}

fn int_type(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn const_expr(value: ConstValue, ty: TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value,
            written_to_register: false,
        },
        ty,
        evidence.clone(),
    )
}

fn local_expr(id: i32, ty: TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Local {
            id,
            preferred_name: None,
            ssa_identity: 0,
        },
        ty,
        evidence.clone(),
    )
}

fn intrinsic_expr(
    name: &str,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
    access_width: i32,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(name),
            arguments: Arc::from(arguments),
            access: None,
            is_slot_address: false,
            access_width,
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
            usage_method: None,
            usage_field: None,
        },
        ty,
        evidence.clone(),
    )
}

pub struct WideReadSnapshot;

impl WideReadSnapshot {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> WideReadSnapshotResult {
        let Some(lookup) = lookup else {
            return WideReadSnapshotResult { method, split: 0 };
        };

        let writes = Self::write_positions(&method);
        let successors: HashMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, SemanticReachability::successors(block)))
            .collect();
        let lane_used = Self::lane_only_locals(&method);
        let mut next_id: i32 = 0;
        let mut seen_local = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        if !seen_local || *id > next_id {
                            next_id = *id;
                        }
                        seen_local = true;
                    }
                }
            }
        }
        next_id += 1;

        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        let mut split = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for index in 0..block.statements.len() {
                let statement = &block.statements[index];
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && lane_used.contains(target_id)
                    && let Some((source, offset, lanes, lane_bytes)) =
                        Self::try_wide_read(value, lookup)
                {
                    let pinned = Self::mutated_after(
                        &writes,
                        &successors,
                        Self::local_id(&source),
                        block.id,
                        index as i32,
                    );
                    statements.extend(Self::snapshot(
                        target,
                        &source,
                        offset,
                        lanes,
                        lane_bytes,
                        value,
                        pinned,
                        &mut next_id,
                    ));
                    changed = true;
                    split += 1;
                    continue;
                }

                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    value_count,
                    zero_from,
                } = &statement.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                {
                    let count = Self::stored_value_count(arguments);
                    if count > 0 {
                        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                        let mut hoisted = false;
                        for argument in 0..count as usize {
                            if let Some((read, read_offset, read_lanes, read_lane_bytes)) =
                                Self::try_wide_read(&arguments[argument], lookup)
                            {
                                let holder = local_expr(
                                    next_id,
                                    arguments[argument].ty.clone(),
                                    &arguments[argument].evidence,
                                );
                                next_id += 1;
                                let pinned_read = Self::mutated_after(
                                    &writes,
                                    &successors,
                                    Self::local_id(&read),
                                    block.id,
                                    index as i32,
                                );
                                statements.extend(Self::snapshot(
                                    &holder,
                                    &read,
                                    read_offset,
                                    read_lanes,
                                    read_lane_bytes,
                                    &arguments[argument],
                                    pinned_read,
                                    &mut next_id,
                                ));
                                new_arguments[argument] = holder;
                                hoisted = true;
                                split += 1;
                            }
                        }

                        if hoisted {
                            statements.push(SemanticStatement::new(
                                SemanticStatementKind::StoreIntrinsic {
                                    name: name.clone(),
                                    arguments: Arc::from(new_arguments),
                                    access_width: *access_width,
                                    value_count: *value_count,
                                    zero_from: *zero_from,
                                },
                                statement.evidence.clone(),
                            ));
                            changed = true;
                            continue;
                        }
                    }
                }

                statements.push(statement.clone());
            }

            if changed {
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

        if split == 0 {
            WideReadSnapshotResult { method, split: 0 }
        } else {
            WideReadSnapshotResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                split,
            }
        }
    }

    /// `load.compound / load.unknown(S, off)`，读宽 8 或 16，S 是值类型局部，按 4 字节恰好全为 float 字段、
    /// 或读宽 16 且按 8 字节恰好全为 double 字段的起点。
    fn try_wide_read(
        expression: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<(SemanticExpression, i64, i32, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width: width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.compound" | "load.unknown") {
            return None;
        }
        if !matches!(*width, 8 | 16) {
            return None;
        }
        if arguments.is_empty() {
            return None;
        }
        let first = &arguments[0];
        if !matches!(first.kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &first.ty else {
            return None;
        };
        let rest = &arguments[1..];
        if rest.len() > 1 {
            return None;
        }
        let offset = if rest.is_empty() {
            0
        } else {
            SemanticConstants::try_int64(&rest[0])?
        };

        if Self::matches_homogeneous_float_lanes(lookup, owner, offset, *width, 4) {
            return Some((first.clone(), offset, width / 4, 4));
        }

        if *width == 16 && Self::matches_homogeneous_float_lanes(lookup, owner, offset, *width, 8) {
            return Some((first.clone(), offset, 2, 8));
        }

        None
    }

    fn matches_homogeneous_float_lanes(
        lookup: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        offset: i64,
        width: i32,
        lane_bytes: i32,
    ) -> bool {
        let expected_bits = lane_bytes * 8;
        let mut previous: Option<FieldKey> = if offset >= lane_bytes as i64 {
            lookup
                .find_instance_field(owner, offset - lane_bytes as i64, Some(owner))
                .map(|binding| binding.key)
        } else {
            None
        };
        for lane in 0..(width / lane_bytes) {
            let Some(field) = lookup.find_instance_field(
                owner,
                offset + lane as i64 * lane_bytes as i64,
                Some(owner),
            ) else {
                return false;
            };
            let TypeConstraint::Float { width: bits, .. } = &field.ty else {
                return false;
            };
            if *bits != expected_bits {
                return false;
            }
            if previous.as_ref() == Some(&field.key) {
                return false;
            }
            previous = Some(field.key);
        }

        true
    }

    /// 按 lane 拼回宽读：每条 lane 是 S 在那个位移上的 4 / 8 字节读。`pinned`（S 之后可能被改写）时每条 lane 先落进一颗临时量，
    /// 否则直接拼读本身——拆不拆只看读宽：宽读是几条 lane，不是首字段。
    fn snapshot(
        holder: &SemanticExpression,
        source: &SemanticExpression,
        offset: i64,
        lanes: i32,
        lane_bytes: i32,
        read: &SemanticExpression,
        pinned: bool,
        next_id: &mut i32,
    ) -> Vec<SemanticStatement> {
        let evidence = &read.evidence;
        let mut snapshots: Vec<SemanticStatement> = Vec::with_capacity((lanes + 1) as usize);
        let lane_type = int_type(32, Signedness::Signed, evidence);
        let mut packed = const_expr(ConstValue::I64(0), holder.ty.clone(), evidence);
        for lane in 0..lanes {
            let mut taken = intrinsic_expr(
                "load.unknown",
                vec![
                    source.clone(),
                    const_expr(
                        ConstValue::I64(offset + lane as i64 * lane_bytes as i64),
                        int_type(64, Signedness::Unknown, evidence),
                        evidence,
                    ),
                ],
                TypeConstraint::Unknown {
                    evidence: evidence.clone(),
                },
                evidence,
                lane_bytes,
            );
            if pinned {
                let snapshot_local = local_expr(
                    *next_id,
                    TypeConstraint::Unknown {
                        evidence: evidence.clone(),
                    },
                    evidence,
                );
                *next_id += 1;
                snapshots.push(SemanticStatement::new(
                    SemanticStatementKind::Assign {
                        target: Arc::new(snapshot_local.clone()),
                        value: Arc::new(taken),
                    },
                    evidence.clone(),
                ));
                taken = snapshot_local;
            }

            packed = intrinsic_expr(
                "insert.compound_part",
                vec![
                    packed,
                    const_expr(ConstValue::I64(lane as i64), lane_type.clone(), evidence),
                    taken,
                ],
                holder.ty.clone(),
                evidence,
                if lane_bytes == 8 { 8 } else { 0 },
            );
        }

        snapshots.push(SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: Arc::new(holder.clone()),
                value: Arc::new(packed),
            },
            evidence.clone(),
        ));
        snapshots
    }

    /// 写进值类型局部的位置（块、语句序号）：整颗赋值、写它的字段、经它的地址写、把它交给调用。
    fn write_positions(method: &SemanticMethod) -> HashMap<i32, Vec<(i32, i32)>> {
        let mut writes: HashMap<i32, Vec<(i32, i32)>> = HashMap::new();
        for block in &method.blocks {
            for index in 0..block.statements.len() {
                let statement = &block.statements[index];
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    let mut root: &SemanticExpression = target;
                    while let SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        is_static: false,
                        ..
                    } = &root.kind
                    {
                        root = &**receiver;
                    }

                    if matches!(root.kind, SemanticExpressionKind::Local { .. })
                        && matches!(root.ty, TypeConstraint::ManagedValue { .. })
                    {
                        Self::add_write(&mut writes, Self::local_id(root), block.id, index as i32);
                    }
                }

                if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
                    let count = Self::stored_value_count(arguments);
                    if count > 0 && (count as usize) < arguments.len() {
                        let based = &arguments[count as usize];
                        if matches!(based.kind, SemanticExpressionKind::Local { .. })
                            && matches!(based.ty, TypeConstraint::ManagedValue { .. })
                        {
                            Self::add_write(
                                &mut writes,
                                Self::local_id(based),
                                block.id,
                                index as i32,
                            );
                        }
                    }
                }

                for node in SemanticExpressionWalk::all_statement(statement) {
                    let mut passed: Vec<SemanticExpression> = Vec::new();
                    match &node.kind {
                        SemanticExpressionKind::Call {
                            arguments,
                            receiver,
                            ..
                        } => {
                            passed.extend(arguments.iter().cloned());
                            if let Some(receiver) = receiver {
                                passed.push((**receiver).clone());
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref().starts_with("call.") => {
                            passed.extend(arguments.iter().cloned());
                        }
                        _ => {}
                    }
                    for argument in &passed {
                        if matches!(argument.kind, SemanticExpressionKind::Local { .. })
                            && matches!(argument.ty, TypeConstraint::ManagedValue { .. })
                        {
                            Self::add_write(
                                &mut writes,
                                Self::local_id(argument),
                                block.id,
                                index as i32,
                            );
                        }
                    }
                }
            }
        }

        writes
    }

    fn add_write(writes: &mut HashMap<i32, Vec<(i32, i32)>>, local: i32, block: i32, index: i32) {
        writes.entry(local).or_default().push((block, index));
    }

    /// 从 (块, 序号) 之后（同块后面的语句，或沿后继走得到的块）有没有可能写到这颗局部。
    fn mutated_after(
        writes: &HashMap<i32, Vec<(i32, i32)>>,
        successors: &HashMap<i32, Vec<i32>>,
        local: i32,
        block: i32,
        index: i32,
    ) -> bool {
        let Some(positions) = writes.get(&local) else {
            return false;
        };

        if positions
            .iter()
            .any(|position| position.0 == block && position.1 > index)
        {
            return true;
        }

        let mut reached: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = successors.get(&block).cloned().unwrap_or_default();
        while let Some(current) = pending.pop() {
            if !reached.insert(current) {
                continue;
            }

            if positions.iter().any(|position| position.0 == current) {
                return true;
            }

            if let Some(more) = successors.get(&current) {
                pending.extend(more.iter().copied());
            }
        }

        false
    }

    /// 只被按 lane 取（`load.compound_part(X, k)`）或整颗当写入值写出去的局部；当标量用的不拆（那是首 lane 的约定）。
    fn lane_only_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut good: HashSet<i32> = HashSet::new();
        let mut bad: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                            Self::visit(target, &mut good, &mut bad);
                        }
                        Self::visit(value, &mut good, &mut bad);
                    }
                    SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                        let count = Self::stored_value_count(arguments);
                        if count > 0 {
                            for (index, argument) in arguments.iter().enumerate() {
                                if (index as i32) < count
                                    && let SemanticExpressionKind::Local { id, .. } = &argument.kind
                                {
                                    good.insert(*id);
                                    continue;
                                }
                                Self::visit(argument, &mut good, &mut bad);
                            }
                        } else {
                            for node in SemanticExpressionWalk::roots(statement) {
                                Self::visit(&node, &mut good, &mut bad);
                            }
                        }
                    }
                    _ => {
                        for node in SemanticExpressionWalk::roots(statement) {
                            Self::visit(&node, &mut good, &mut bad);
                        }
                    }
                }
            }
        }

        good.retain(|id| !bad.contains(id));
        good
    }

    fn visit(expression: &SemanticExpression, good: &mut HashSet<i32>, bad: &mut HashSet<i32>) {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            bad.insert(*id);
            return;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && !arguments.is_empty()
            && let SemanticExpressionKind::Local { id: part_id, .. } = &arguments[0].kind
        {
            good.insert(*part_id);
            for item in &arguments[1..] {
                Self::visit(item, good, bad);
            }
            return;
        }

        for child in SemanticExpressionWalk::children(expression) {
            Self::visit(&child, good, bad);
        }
    }

    /// 写入值的个数：地址（和末尾的常数位移）之前那几个。
    fn stored_value_count(arguments: &Arc<[SemanticExpression]>) -> i32 {
        let address_count = if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            2
        } else {
            1
        };
        arguments.len() as i32 - address_count
    }

    fn local_id(expression: &SemanticExpression) -> i32 {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => -1,
        }
    }
}
