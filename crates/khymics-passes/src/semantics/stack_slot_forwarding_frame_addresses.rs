//! Port of `Khymics.Decompiler/Semantics/StackSlotForwarding.FrameAddresses.cs` (49 lines).
//!
//! NOTE(port): C# 用 `ConditionalWeakTable` 按定义表实例缓存每张表；Rust 每次
//! `of` 克隆定义表自带缓存（语义相同，只是没有跨调用的弱表复用）。

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;
use khymics_core::ir::SemanticExpression;

use super::address_form::AddressForm;
use super::stack_slot_forwarding::StackSlotForwarding;

/// `IL2CPP_NO_LINEAR_FRAME_ALLOCATION=1`：帧分配局部只按定义链头几步的写法认，
/// 不问地址的线性形。C# `DisabledLinearFrameAllocation`。
pub(crate) fn disabled_linear_frame_allocation() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED
        .get_or_init(|| crate::cached_env!("IL2CPP_NO_LINEAR_FRAME_ALLOCATION") == Some("1"))
}

/// 一张定义表上哪些局部是入口 `sp` 线性派生出来的地址。
pub struct LinearFrameAddresses {
    definitions: IndexMap<i32, Arc<SemanticExpression>>,
    forms: RefCell<IndexMap<i32, AddressForm>>,
    derived: RefCell<HashMap<i32, bool>>,
}

impl LinearFrameAddresses {
    pub fn of(definitions: &IndexMap<i32, Arc<SemanticExpression>>) -> Self {
        Self {
            definitions: definitions.clone(),
            forms: RefCell::new(IndexMap::new()),
            derived: RefCell::new(HashMap::new()),
        }
    }

    pub fn is_frame_derived(&self, local: &SemanticExpression) -> bool {
        let Some(id) = (match &local.kind {
            khymics_core::ir::SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }) else {
            return false;
        };
        if let Some(derived) = self.derived.borrow().get(&id) {
            return *derived;
        }
        let form = AddressForm::of_with_memo(
            &Arc::new(local.clone()),
            &self.definitions,
            &mut self.forms.borrow_mut(),
        );
        let derived = form.terms.get(AddressForm::FRAME_ATOM).copied() == Some(1);
        self.derived.borrow_mut().insert(id, derived);
        derived
    }
}

impl StackSlotForwarding {
    // NOTE(port): 本 partial 在 C# 里只有 LinearFrameAddresses 嵌套类与
    // DisabledLinearFrameAllocation 静态字段（见上方模块级定义）。
}
