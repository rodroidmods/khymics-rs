//! Port of `Khymics.Decompiler/Semantics/StackSlotForwarding.FramePhis.cs` (300 lines).
//!
//! 在不同路径上指着不同帧格的地址局部（φ 帧地址）：每次赋值都是同一帧基址加常数、
//! 且它在各条路径上指着的那几段帧字节只经它自己访问时，把它当帧局部。
//!
//! NOTE(port): `StoreBaseIndex` / `TryConstant` 是 StackSlotForwarding 主文件的私有助手，
//! 主文件尚未移植，这里放同名本地副本，待主文件移植后去重。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatementKind,
};

use super::register_lanes::LOAD as REGISTER_LANE_LOAD;
use super::semantic_constants::SemanticConstants;
use super::stack_slot_forwarding::StackSlotForwarding;

impl StackSlotForwarding {
    /// 在不同路径上指着不同帧格的地址局部里，只经它自己访问那几段帧字节的那些。
    pub(crate) fn exclusive_frame_phis(
        method: &SemanticMethod,
        frame: &HashMap<i32, bool>,
    ) -> Vec<i32> {
        let mut assignments: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assignments.entry(*id).or_default().push(value.clone());
            }
        }

        let definitions: HashMap<i32, Arc<SemanticExpression>> = assignments
            .iter()
            .filter(|(_, values)| values.len() == 1)
            .map(|(id, values)| (*id, values[0].clone()))
            .collect();

        // 每个局部可能装着的帧地址（单赋值的顺着定义；多赋值的逐次）。认不出的赋值记 None。
        let mut candidates: HashMap<i32, Option<Vec<(i32, i64)>>> = HashMap::new();
        fn candidates_of(
            id: i32,
            assignments: &HashMap<i32, Vec<Arc<SemanticExpression>>>,
            definitions: &HashMap<i32, Arc<SemanticExpression>>,
            frame: &HashMap<i32, bool>,
            candidates: &mut HashMap<i32, Option<Vec<(i32, i64)>>>,
        ) -> Option<Vec<(i32, i64)>> {
            if let Some(known) = candidates.get(&id) {
                return known.clone();
            }
            if frame.get(&id).copied().unwrap_or(false) {
                let value = Some(vec![(id, 0)]);
                candidates.insert(id, value.clone());
                return value;
            }
            candidates.insert(id, None);
            let values = assignments.get(&id)?;
            let mut found = Vec::new();
            for value in values {
                let Some(address) =
                    StackSlotForwarding::frame_address_of(value, definitions, frame, 0)
                else {
                    candidates.insert(id, None);
                    return None;
                };
                found.push(address);
            }
            candidates.insert(id, Some(found.clone()));
            Some(found)
        }

        let phis: HashSet<i32> = assignments
            .iter()
            .filter(|(id, values)| values.len() >= 2 && !frame.get(id).copied().unwrap_or(false))
            .map(|(id, _)| *id)
            .filter(|id| {
                candidates_of(*id, &assignments, &definitions, frame, &mut candidates).is_some_and(
                    |found| {
                        found.len() >= 2
                            && found.iter().map(|a| a.0).collect::<HashSet<_>>().len() == 1
                    },
                )
            })
            .collect();
        if phis.is_empty() {
            return Vec::new();
        }

        // 方法里的每一次访存与每一次把地址交出去。
        let mut accesses: Vec<(SemanticExpression, i64, i64)> = Vec::new();
        let mut handouts: Vec<SemanticExpression> = Vec::new();
        let mut receivers: Vec<SemanticExpression> = Vec::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::StoreIntrinsic {
                arguments,
                access_width,
                ..
            } = &statement.kind
                && arguments.len() >= 2
            {
                let at = Self::store_base_index_phis(arguments);
                let offset = if at + 1 < arguments.len() {
                    SemanticConstants::try_int64(&arguments[at + 1]).unwrap_or(0)
                } else {
                    0
                };
                accesses.push((
                    arguments[at].clone(),
                    offset,
                    if *access_width > 0 {
                        *access_width as i64
                    } else {
                        16
                    },
                ));
            }

            for expression in SemanticExpressionWalk::roots(statement)
                .iter()
                .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
            {
                match &expression.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } if name.starts_with("load.")
                        && name.as_ref() != "load.compound_part"
                        && name.as_ref() != REGISTER_LANE_LOAD
                        && !arguments.is_empty() =>
                    {
                        let loaded = if arguments.len() >= 2 {
                            SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                        } else {
                            0
                        };
                        accesses.push((
                            arguments[0].clone(),
                            loaded,
                            if *access_width > 0 {
                                *access_width as i64
                            } else {
                                16
                            },
                        ));
                    }
                    SemanticExpressionKind::Call {
                        arguments,
                        receiver,
                        ..
                    } => {
                        handouts.extend(arguments.iter().cloned());
                        if let Some(receiver) = receiver {
                            handouts.push((**receiver).clone());
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.starts_with("call.") => {
                        handouts.extend(arguments.iter().cloned());
                    }
                    SemanticExpressionKind::Field {
                        receiver: Some(owner),
                        is_static: false,
                        ..
                    } => receivers.push((**owner).clone()),
                    SemanticExpressionKind::ArrayElement { array, .. } => {
                        receivers.push((**array).clone())
                    }
                    _ => {}
                }
            }
        }

        let mut exclusive = Vec::new();
        for phi in &phis {
            let phi = *phi;
            let bases = candidates_of(phi, &assignments, &definitions, frame, &mut candidates)
                .expect("phi candidates");
            let frame_base = bases[0].0;
            // 它自己访问到的字节区间（相对它装着的地址）。
            let own: Vec<(i64, i64)> = accesses
                .iter()
                .filter_map(|(address, offset, width)| {
                    Self::relative_to(address, phi).map(|relative| (relative + offset, *width))
                })
                .collect();
            if own.is_empty() {
                continue;
            }
            let start = own.iter().map(|o| o.0).min().unwrap();
            let end = own.iter().map(|o| o.0 + o.1).max().unwrap();
            let overlaps = |offset: i64, width: i64| {
                bases
                    .iter()
                    .any(|address| offset < address.1 + end && address.1 + start < offset + width)
            };

            // 别的地址落在同一帧基址上、与这几段相交，或可能落到这个帧基址。
            let conflicts = |address: &SemanticExpression,
                             offset: i64,
                             width: i64,
                             candidates: &mut HashMap<i32, Option<Vec<(i32, i64)>>>|
             -> bool {
                if Self::relative_to(address, phi).is_some() {
                    return false;
                }
                if let Some(resolved) = Self::frame_address_of(address, &definitions, frame, 0) {
                    return resolved.0 == frame_base && overlaps(resolved.1 + offset, width);
                }
                Self::address_operands(address).iter().any(|local| {
                    match candidates_of(*local, &assignments, &definitions, frame, candidates) {
                        Some(some) => some.iter().any(|address| {
                            address.0 == frame_base && overlaps(address.1 + offset, width)
                        }),
                        None => {
                            Self::may_reach(*local, frame_base, &assignments, &definitions, frame)
                        }
                    }
                })
            };

            // 交给被调方的帧地址：落在这几段末尾之前就不独占。
            let handed_over = |argument: &SemanticExpression,
                               candidates: &mut HashMap<i32, Option<Vec<(i32, i64)>>>|
             -> bool {
                if Self::relative_to(argument, phi).is_some() {
                    return false;
                }
                if let Some(resolved) = Self::frame_address_of(argument, &definitions, frame, 0) {
                    return resolved.0 == frame_base
                        && bases.iter().any(|address| resolved.1 < address.1 + end);
                }
                Self::address_operands(argument).iter().any(|local| {
                    match candidates_of(*local, &assignments, &definitions, frame, candidates) {
                        Some(some) => some.iter().any(|address| {
                            address.0 == frame_base
                                && bases.iter().any(|own_addr| address.1 < own_addr.1 + end)
                        }),
                        None => {
                            Self::may_reach(*local, frame_base, &assignments, &definitions, frame)
                        }
                    }
                })
            };

            let any_conflict = accesses.iter().any(|(address, offset, width)| {
                conflicts(address, *offset, *width, &mut candidates)
            });
            let any_handed = handouts
                .iter()
                .any(|argument| handed_over(argument, &mut candidates));
            let any_receiver = receivers.iter().any(|receiver| {
                Self::relative_to(receiver, phi).is_some() || handed_over(receiver, &mut candidates)
            });
            if !any_conflict && !any_handed && !any_receiver {
                exclusive.push(phi);
            }
        }

        exclusive
    }

    /// 地址相对 `phi` 的常数位移：`phi`、`phi ± c`、`c + phi`、`ptr.add(phi, c)`。
    fn relative_to(address: &SemanticExpression, phi: i32) -> Option<i64> {
        match &address.kind {
            SemanticExpressionKind::Local { id, .. } if *id == phi => Some(0),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == phi) {
                    SemanticConstants::try_int64(right)
                } else if matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if *id == phi)
                {
                    SemanticConstants::try_int64(left)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                if matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == phi) {
                    SemanticConstants::try_int64(right).map(|s| -s)
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                if matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == phi)
                {
                    SemanticConstants::try_int64(&arguments[1])
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 这个局部的某次赋值经地址运算可能落到帧基址 `frame_base` 上。
    fn may_reach(
        id: i32,
        frame_base: i32,
        assignments: &HashMap<i32, Vec<Arc<SemanticExpression>>>,
        definitions: &HashMap<i32, Arc<SemanticExpression>>,
        frame: &HashMap<i32, bool>,
    ) -> bool {
        let _ = definitions;
        let _ = frame;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![id];
        while let Some(current) = pending.pop() {
            if current == frame_base {
                return true;
            }
            if !seen.insert(current) || seen.len() > 32 {
                continue;
            }
            let Some(values) = assignments.get(&current) else {
                continue;
            };
            for value in values {
                for local in Self::address_operands(value) {
                    pending.push(local);
                }
            }
        }
        false
    }

    /// 地址运算里作为基址参与的局部：拷贝、加减、`ptr.add / ptr.subtract`、选择的各臂。
    fn address_operands(value: &SemanticExpression) -> Vec<i32> {
        match &value.kind {
            SemanticExpressionKind::Local { id, .. } => vec![*id],
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                let mut result = Self::address_operands(left);
                result.extend(Self::address_operands(right));
                result
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "ptr.subtract" | "ssa.select") => {
                arguments.iter().flat_map(Self::address_operands).collect()
            }
            _ => Vec::new(),
        }
    }

    /// 值是不是「帧基址局部 + 常数」。
    fn frame_address_of(
        value: &SemanticExpression,
        definitions: &HashMap<i32, Arc<SemanticExpression>>,
        frame: &HashMap<i32, bool>,
        depth: i32,
    ) -> Option<(i32, i64)> {
        if depth > 8 {
            return None;
        }
        match &value.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if frame.get(id).copied().unwrap_or(false) {
                    Some((*id, 0))
                } else if let Some(defined) = definitions.get(id) {
                    Self::frame_address_of(defined, definitions, frame, depth + 1)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let Some(right_const) = SemanticConstants::try_int64(right) {
                    Self::frame_address_of(left, definitions, frame, depth + 1)
                        .map(|base| (base.0, base.1 + right_const))
                } else if let Some(left_const) = SemanticConstants::try_int64(left) {
                    Self::frame_address_of(right, definitions, frame, depth + 1)
                        .map(|base| (base.0, base.1 + left_const))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                let subtracted = SemanticConstants::try_int64(right)?;
                Self::frame_address_of(left, definitions, frame, depth + 1)
                    .map(|base| (base.0, base.1 - subtracted))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                let added = SemanticConstants::try_int64(&arguments[1])?;
                Self::frame_address_of(&arguments[0], definitions, frame, depth + 1)
                    .map(|base| (base.0, base.1 + added))
            }
            _ => None,
        }
    }

    /// 基址局部被重新赋值：以它为键的槽作废。
    pub(crate) fn drop_slots_keyed_by(
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        inherited: &mut HashSet<(i32, i64)>,
        local: i32,
    ) {
        let keys: Vec<(i32, i64)> = slots
            .keys()
            .filter(|slot| slot.0 == local)
            .copied()
            .collect();
        for key in keys {
            slots.remove(&key);
            inherited.remove(&key);
        }
    }

    // NOTE(port): StackSlotForwarding 主文件的私有助手，待主文件移植后去重。
    fn store_base_index_phis(arguments: &[SemanticExpression]) -> usize {
        let displaced = arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some();
        arguments.len() - if displaced { 2 } else { 1 }
    }
}
