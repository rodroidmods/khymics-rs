//! Port of `Khymics.Decompiler/Semantics/AccessPaths/FrameSlotPromotion.Plan.cs`.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};

use super::frame_slot_promotion::{Access, FrameSlotPromotion};

#[derive(Clone, Debug)]
pub(crate) struct Slot {
    pub(crate) width: i32,
    pub(crate) ty: TypeConstraint,
    pub(crate) evidence: EvidenceSet,
}

/// `[from, to)` 是死字节：没有读与非零写落在里面，外泄指针也够不着。
/// C# 的 `Func<int, long, long, bool>`。
pub(crate) struct DeadBytes<'a> {
    accesses: &'a [Access],
    escapes: &'a IndexMap<i32, Vec<(i64, i64)>>,
}

impl<'a> DeadBytes<'a> {
    pub(crate) fn new(accesses: &'a [Access], escapes: &'a IndexMap<i32, Vec<(i64, i64)>>) -> Self {
        Self { accesses, escapes }
    }

    pub(crate) fn contains(&self, frame: i32, from: i64, to: i64) -> bool {
        !FrameSlotPromotion::escaped(self.escapes, frame, from, to)
            && !self.accesses.iter().any(|access| {
                access.base == frame
                    && !access.is_zero_store
                    && access.offset < to
                    && access.offset + (access.width.unwrap_or(8) as i64) > from
            })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotKind {
    Integer,
    Float,
    Reference,
}

impl FrameSlotPromotion {
    /// 选可提升的槽：同偏移所有访问宽度一致、种类一致、至少读过一次；与之重叠的别的访问只允许是
    /// 能恰好按候选槽拆开的清零写；整个槽在最小外泄偏移之前。迭代到稳定。
    pub(crate) fn plan(
        accesses: &[Access],
        escapes: &IndexMap<i32, Vec<(i64, i64)>>,
        derived_ceiling: &IndexMap<i32, i64>,
    ) -> IndexMap<(i32, i64), Slot> {
        let dead = DeadBytes::new(accesses, escapes);
        // 按 (base, offset) 分组，保持首次出现顺序（C# GroupBy 顺序）。
        let mut groups: IndexMap<(i32, i64), Vec<Access>> = IndexMap::new();
        for access in accesses {
            groups
                .entry((access.base, access.offset))
                .or_default()
                .push(access.clone());
        }
        let mut candidates: IndexMap<(i32, i64), Slot> = IndexMap::new();
        for (key, items) in &groups {
            let loads: Vec<&Access> = items.iter().filter(|i| i.is_load).collect();
            // 槽宽取自读（指令宽度）；同偏移上更宽的清零写交给铺满检查。
            let width0 = if loads.is_empty() {
                None
            } else {
                loads[0].width
            };
            let typed: Option<&Access> = width0.and_then(|exact| {
                items.iter().find(|item| {
                    !item.is_zero_store
                        && Self::kind_of(&item.ty).is_some()
                        && FrameSlotPromotion::width(&item.ty) == Some(exact)
                })
            });
            let typed = typed.or_else(|| {
                items
                    .iter()
                    .find(|item| !item.is_zero_store && Self::kind_of(&item.ty).is_some())
            });
            let typed = typed.or_else(|| {
                width0.and_then(|fallback| {
                    items.iter().find(|item| {
                        item.is_zero_store
                            && item.width == Some(fallback)
                            && Self::kind_of(&item.ty).is_some()
                    })
                })
            });
            // 只有读、没有任何写碰到这一格：留着访存。
            let slot_end = key.1 + (width0.unwrap_or(8) as i64);
            let has_write = accesses.iter().any(|access| {
                access.base == key.0
                    && !access.is_load
                    && access.offset < slot_end
                    && access.offset + (access.width.unwrap_or(8) as i64) > key.1
            });
            if !has_write {
                continue;
            }
            let Some(typed) = typed else {
                continue;
            };
            if loads.is_empty() {
                continue;
            }
            let Some(width) = loads[0].width else {
                continue;
            };
            if items.iter().any(|item| !item.can_rewrite) {
                continue;
            }
            if items.iter().any(|item| {
                item.width != Some(width)
                    && !(item.is_zero_store && item.width.is_some_and(|w| w > width))
            }) {
                continue;
            }
            if let Some(ceiling) = derived_ceiling.get(&key.0)
                && key.1 < *ceiling
            {
                continue;
            }
            let Some(kind) = Self::kind_of(&typed.ty) else {
                continue;
            };
            if let Some(typed_width) = FrameSlotPromotion::width(&typed.ty)
                && typed_width != width
                && kind != SlotKind::Integer
            {
                continue;
            }
            if items.iter().any(|item| {
                !item.is_zero_store && Self::kind_of(&item.ty).is_some_and(|other| other != kind)
            }) {
                continue;
            }
            // 整数槽按指令宽度定型：16 字节 q 寄存器槽不能被较窄的 i64 写降宽成 8 字节。
            let slot_type = if kind == SlotKind::Integer
                && let Some(narrowed) = FrameSlotPromotion::width(&typed.ty)
                && narrowed < width
            {
                TypeConstraint::Integer {
                    width: width * 8,
                    signedness: Signedness::Unknown,
                    evidence: typed.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                }
            } else {
                typed.ty.clone()
            };
            candidates.insert(
                *key,
                Slot {
                    width,
                    ty: slot_type,
                    evidence: typed.evidence.clone(),
                },
            );
        }

        loop {
            let mut changed = false;
            for key in candidates.keys().copied().collect::<Vec<_>>() {
                let slot = candidates[&key].clone();
                let end = key.1 + slot.width as i64;
                let mut blocked = FrameSlotPromotion::escaped(escapes, key.0, key.1, end);
                for access in accesses {
                    if blocked {
                        break;
                    }
                    if access.base != key.0
                        || (access.offset == key.1 && access.width == Some(slot.width))
                    {
                        continue;
                    }
                    let access_end = access.offset + (access.width.unwrap_or(8) as i64);
                    let overlaps = access.offset < end && access_end > key.1;
                    blocked = overlaps
                        && !(access.is_zero_store
                            && access.width.is_some_and(|zero_width| {
                                Self::tile(&candidates, key.0, access.offset, zero_width, &dead)
                                    .is_some()
                            }));
                }
                if blocked {
                    candidates.shift_remove(&key);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        candidates
    }

    /// 清零写 `[start, start+width)` 按候选槽拆开：候选槽首尾相接；槽之间的空隙必须是死字节。
    pub(crate) fn tile(
        candidates: &IndexMap<(i32, i64), Slot>,
        frame: i32,
        start: i64,
        width: i32,
        dead: &DeadBytes,
    ) -> Option<Vec<(i32, i64)>> {
        let end = start + width as i64;
        let mut tiles = Vec::new();
        let mut cursor = start;
        while cursor < end {
            if let Some(slot) = candidates.get(&(frame, cursor)) {
                tiles.push((frame, cursor));
                cursor += slot.width as i64;
                if cursor > end {
                    return None;
                }
                continue;
            }
            let next = candidates
                .keys()
                .filter(|k| k.0 == frame && k.1 > cursor && k.1 < end)
                .map(|k| k.1)
                .min()
                .unwrap_or(end);
            if !dead.contains(frame, cursor, next) {
                return None;
            }
            cursor = next;
        }
        Some(tiles)
    }

    pub(crate) fn zero(ty: &TypeConstraint, evidence: EvidenceSet) -> Arc<SemanticExpression> {
        let value = match ty {
            TypeConstraint::Float { width: 64, .. } => ConstValue::F64(0.0),
            TypeConstraint::Float { .. } => ConstValue::F32(0.0),
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => ConstValue::Null,
            _ => ConstValue::I64(0),
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value,
                written_to_register: false,
            },
            ty: ty.clone(),
            evidence,
        })
    }

    pub(crate) fn kind_of(ty: &TypeConstraint) -> Option<SlotKind> {
        match ty {
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => Some(SlotKind::Integer),
            TypeConstraint::Float { .. } => Some(SlotKind::Float),
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => Some(SlotKind::Reference),
            _ => None,
        }
    }
}
