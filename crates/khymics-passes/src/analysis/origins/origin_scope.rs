//! Port of `Khymics.Decompiler/Analysis/Origins/OriginScope.cs`.
//!
//! 当前正在分析的方法的来源事实：语义阶段进入一个方法时压栈、离开时弹出。
//! NOTE(port): C# 用 `AsyncLocal<Method?>`；Rust 用 thread_local 栈（与本项目
//! 其它环境量一致的迁移桥做法）。`Current` 返回事实的句柄克隆（共享同一份
//! `SsaMethod` 分配），`FramesOf` 的弱表用指针键的表近似，离开环境时清空。

use std::cell::RefCell;
use std::rc::Rc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSourceKind;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticMethod, SsaMethod, SsaValueId,
    TypeConstraint,
};

use super::call_result_roles::CallResultRoles;
use super::linear_form::LinearForm;
use super::origin_analysis::{AddressKind, OriginFacts};
use super::origin_types::{OriginTypes, RootType, RuntimeKind};
use crate::semantics::SemanticParameterModel;

struct Method {
    facts: OriginFacts,
    types: Option<OriginTypes>,
    parent: Option<Rc<Method>>,
    entries: RefCell<IndexMap<SsaValueId, SemanticExpression>>,
    /// NOTE(port): `ConditionalWeakTable<SemanticMethod, FrameContents>` 近似；
    /// 键是语义方法的地址，表归这一次进入环境所有，离开时清空。
    frames: RefCell<
        Option<IndexMap<usize, Rc<super::frame_contents::FrameContents<'static>>>>,
    >,
}

thread_local! {
    static CURRENT: RefCell<Option<Rc<Method>>> = RefCell::new(None);
}

/// 离开环境时弹出。`Dispose` 幂等：Rust 里析构只跑一次。
pub struct OriginScopeExit {
    entered: Rc<Method>,
}

impl Drop for OriginScopeExit {
    fn drop(&mut self) {
        // 弱表的每一项是一枚依赖句柄：表不清，键还活着时值就一直活着。
        self.entered.frames.borrow_mut().take();
        CURRENT.with(|current| {
            let mut current = current.borrow_mut();
            if current
                .as_ref()
                .is_some_and(|active| Rc::ptr_eq(active, &self.entered))
            {
                *current = self.entered.parent.clone();
            }
        });
    }
}

fn with_current<R>(f: impl FnOnce(Option<&Method>) -> R) -> R {
    CURRENT.with(|current| {
        let current = current.borrow();
        f(current.as_deref())
    })
}

pub struct OriginScope;

impl OriginScope {
    pub fn current() -> Option<OriginFacts> {
        with_current(|method| method.map(|method| method.facts.clone_for_frame()))
    }

    /// 当前方法的根的定性（没有布局查询时为空）。
    pub fn current_types() -> Option<OriginTypes> {
        with_current(|method| method.and_then(|method| method.types.clone()))
    }

    /// 进入一个方法：事实现算（测试与没有管线的调用方用）。
    pub fn enter_method(method: &SsaMethod) -> OriginScopeExit {
        let facts = OriginFacts::run(method);
        Self::enter_facts(facts, None)
    }

    /// 进入一个方法，事实已备好、`types` 由回调按事实造（C# 的 `Func<OriginFacts, OriginTypes?>`）。
    pub fn enter_method_with(
        method: &SsaMethod,
        types: impl FnOnce(&OriginFacts) -> Option<OriginTypes>,
    ) -> OriginScopeExit {
        let facts = OriginFacts::run(method);
        let types = types(&facts);
        Self::enter_facts(facts, types)
    }

    /// 进入一个方法，事实与定性已经备好。
    pub fn enter_facts(facts: OriginFacts, types: Option<OriginTypes>) -> OriginScopeExit {
        let entered = CURRENT.with(|current| {
            let mut current = current.borrow_mut();
            let entered = Rc::new(Method {
                facts,
                types,
                parent: current.clone(),
                entries: RefCell::new(IndexMap::new()),
                frames: RefCell::new(None),
            });
            *current = Some(entered.clone());
            entered
        });
        OriginScopeExit { entered }
    }

    fn facts_and_types() -> Option<(OriginFacts, Option<OriginTypes>)> {
        with_current(|method| {
            method.map(|method| (method.facts.clone_for_frame(), method.types.clone()))
        })
    }

    /// 当前方法各版语义方法的帧内容：只在 `facts` 正是当前环境的那份事实时给出。
    /// NOTE(port): `FrameContents` 不可克隆，故以闭包借出（C# 返回弱表里的引用）。
    /// 事实同一性按记号认：`clone_for_frame` 出来的份与环境里那份是不同对象，
    /// 但同记号（同一次 `Run`）。回调可能再进 `OriginScope`，故先在守卫内浅拷贝出
    /// 帧内容、放掉守卫，再调回调——守卫跨回调持有会在回调里再借时 panic。
    pub fn with_frame<R>(
        facts: &OriginFacts,
        method: &SemanticMethod,
        f: impl FnOnce(&Rc<super::frame_contents::FrameContents<'static>>) -> R,
    ) -> Option<R> {
        let contents: Rc<super::frame_contents::FrameContents<'static>> =
            with_current(|active| {
                let active = active?;
                if active.facts.token() != facts.token() {
                    return None;
                }
                let frames = active.frames.borrow();
                Some(frames.as_ref()?.get(&semantic_method_key(method))?.clone())
            })?;
        Some(f(&contents))
    }

    /// 把一版语义方法的帧内容登记进当前环境的表（只在 `facts` 正是当前环境的那份事实时）。
    pub fn put_frame(
        facts: &OriginFacts,
        method: &SemanticMethod,
        contents: Rc<super::frame_contents::FrameContents<'static>>,
    ) {
        with_current(|active| {
            if let Some(active) = active
                && active.facts.token() == facts.token()
            {
                active
                    .frames
                    .borrow_mut()
                    .get_or_insert_with(IndexMap::new)
                    .insert(semantic_method_key(method), contents);
            }
        });
    }

    /// 降层公布：入口时这颗寄存器里的值在语义层叫什么。
    pub fn bind_entry(method: &SsaMethod, value: SsaValueId, expression: SemanticExpression) {
        with_current(|active| {
            if let Some(current) = active
                && current.facts.is_method(method)
            {
                current
                    .entries
                    .borrow_mut()
                    .entry(value)
                    .or_insert(expression);
            }
        });
    }

    /// 入口值 `value` 在语义层的结点；没公布过为空。
    pub fn entry_expression(value: SsaValueId) -> Option<SemanticExpression> {
        with_current(|active| {
            active.and_then(|current| current.entries.borrow().get(&value).cloned())
        })
    }

    /// 语义层的一颗表达式按来源是什么。
    pub fn kind_of(expression: &SemanticExpression) -> Option<RootType> {
        let (facts, types) = Self::facts_and_types()?;
        let types = types?;
        let form = Self::kind_form(&facts, expression)?;
        let (root, offset) = form.try_single_root()?;
        if offset == 0 {
            Some(types.type_of(root))
        } else {
            None
        }
    }

    fn kind_form(facts: &OriginFacts, expression: &SemanticExpression) -> Option<LinearForm> {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => {
                let (_, value) = Self::try_value_in(facts, expression)?;
                Some(facts.form_of(value))
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "load.unknown" || name.as_ref() == "load.compound" =>
            {
                Self::loaded_form(facts, expression)
            }
            _ => None,
        }
    }

    /// 一颗地址表达式指进去的那个结构按来源是什么：线性形唯一的根的定性，位移不论。
    pub fn container_of(address: &SemanticExpression) -> Option<RootType> {
        let (facts, types) = Self::facts_and_types()?;
        let types = types?;
        let form = Self::form_of_in(&facts, Some(&types), address)?;
        let (root, _) = form.try_single_root()?;
        Some(types.type_of(root))
    }

    /// 这颗表达式就是某个形参入口时的值：给出那个形参。
    pub fn parameter_of(expression: &SemanticExpression) -> Option<SemanticParameterModel> {
        let (facts, types) = Self::facts_and_types()?;
        let types = types?;
        let form = Self::form_of_in(&facts, Some(&types), expression)?;
        let (root, offset) = form.try_single_root()?;
        if offset == 0 {
            types.parameter_of(root)
        } else {
            None
        }
    }

    /// 语义层的一颗地址表达式的线性形。
    pub fn form_of(expression: &SemanticExpression) -> Option<LinearForm> {
        let (facts, types) = Self::facts_and_types()?;
        Self::form_of_in(&facts, types.as_ref(), expression)
    }

    fn form_of_in(
        facts: &OriginFacts,
        types: Option<&OriginTypes>,
        expression: &SemanticExpression,
    ) -> Option<LinearForm> {
        let pointer_bits = if khymics_frontend::disasm::call_abi::is_arm32() {
            32
        } else {
            64
        };
        let wide = |form: LinearForm| -> Option<LinearForm> {
            if form.width() == pointer_bits { Some(form) } else { None }
        };
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => {
                let (_, value) = Self::try_value_in(facts, expression)?;
                wide(facts.form_of(value))
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                let entry = types?.entry_value_of(*index)?;
                wide(facts.form_of(entry))
            }
            SemanticExpressionKind::Constant { value, .. } => {
                let bits =
                    crate::semantics::semantic_constants::SemanticConstants::try_int64_value(
                        value,
                    )?;
                Some(LinearForm::const_value(bits, pointer_bits))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" || operator.as_ref() == "-" => {
                let left = Self::form_of_in(facts, types, left)?;
                let right = Self::form_of_in(facts, types, right)?;
                Some(if operator.as_ref() == "+" {
                    left.plus(&right)
                } else {
                    left.minus(&right)
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ptr.add" || name.as_ref() == "ptr.subtract")
                && arguments.len() == 2 =>
            {
                let left = Self::form_of_in(facts, types, &arguments[0])?;
                let right = Self::form_of_in(facts, types, &arguments[1])?;
                Some(if name.as_ref() == "ptr.add" {
                    left.plus(&right)
                } else {
                    left.minus(&right)
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "load.unknown" || name.as_ref() == "load.compound" =>
            {
                Self::loaded_form(facts, expression).and_then(wide)
            }
            _ => None,
        }
    }

    /// 一个读结点读出来的值：证据里的指令地址上正好有一个读访存点、读出一颗值时，就是那颗值的线性形。
    fn loaded_form(facts: &OriginFacts, load: &SemanticExpression) -> Option<LinearForm> {
        let mut found: Option<super::origin_analysis::MemorySite> = None;
        for item in load.evidence.items() {
            if item.source_kind != EvidenceSourceKind::Instruction {
                continue;
            }
            let Some(address) = item.address_start else {
                continue;
            };
            for site in facts.sites_at(address) {
                if site.is_store {
                    continue;
                }
                if let Some(existing) = &found
                    && (existing.block != site.block
                        || existing.operation.address != site.operation.address
                        || existing.operation.source_operation != site.operation.source_operation)
                {
                    return None;
                }
                found = Some(site);
            }
        }
        let site = found?;
        if site.values.len() == 1 {
            Some(facts.form_of(site.values[0]))
        } else {
            None
        }
    }

    fn identity(token: i32, id: i32) -> i64 {
        ((token as i64) << 32) | ((id + 1) as u32 as i64)
    }

    /// 当前方法里 SSA 值 `value` 的身份记号；问不出为 0。
    pub fn identity_of(method: &SsaMethod, value: SsaValueId) -> i64 {
        match Self::facts_and_types() {
            Some((facts, _)) if facts.is_method(method) => Self::identity(facts.token(), value.0),
            _ => 0,
        }
    }

    fn try_value_in(
        facts: &OriginFacts,
        local: &SemanticExpression,
    ) -> Option<(OriginFacts, SsaValueId)> {
        let SemanticExpressionKind::Local {
            id,
            preferred_name,
            ssa_identity,
        } = &local.kind
        else {
            return None;
        };
        if *ssa_identity == 0 || *ssa_identity != Self::identity(facts.token(), *id) {
            return None;
        }
        let value = SsaValueId(*id);
        let described = facts.method().values.get(&value)?;
        if preferred_name.as_deref() == Some(&*described.variable) {
            Some((facts.clone_for_frame(), value))
        } else {
            None
        }
    }

    /// 这颗语义局部是不是当前方法里那颗 SSA 值。
    pub fn try_value(local: &SemanticExpression) -> Option<(OriginFacts, SsaValueId)> {
        let (facts, _) = Self::facts_and_types()?;
        Self::try_value_in(&facts, local)
    }

    /// 这颗局部是不是一枚通用寄存器的值。
    pub fn is_general_register_word(local: &SemanticExpression) -> Option<bool> {
        let (facts, value) = Self::try_value(local)?;
        let described = facts.method().values.get(&value)?;
        if described.width == 64 {
            Some(matches!(
                CallResultRoles::register(&described.variable),
                Some((false, _))
            ))
        } else {
            Some(false)
        }
    }

    /// 这颗局部是不是装在通用寄存器里的值类型。
    pub fn is_register_held_value(expression: &SemanticExpression) -> bool {
        let Some((facts, types)) = Self::facts_and_types() else {
            return false;
        };
        let Some(types) = types else {
            return false;
        };

        // 非 this 的值类型形参：按寄存器里的第 0 个字解。
        if let SemanticExpressionKind::Parameter { index, .. } = &expression.kind
            && *index >= 0
            && let Some(entry_value) = types.entry_value_of(*index)
        {
            let entry_address = types.classify(&facts.form_of(entry_value));
            if entry_address.kind == AddressKind::Rooted && entry_address.offset == 0 {
                let entry_kind = types.type_of(entry_address.base);
                return entry_kind.runtime.is_none()
                    && matches!(entry_kind.ty, Some(TypeConstraint::ManagedValue { .. }));
            }
        }

        if Self::is_general_register_word(expression) != Some(true) {
            return false;
        }
        let Some((_, value)) = Self::try_value_in(&facts, expression) else {
            return false;
        };

        let address = types.classify(&facts.form_of(value));
        if address.kind != AddressKind::Rooted || address.offset != 0 {
            return false;
        }
        let kind = types.type_of(address.base);
        kind.runtime.is_none() && matches!(kind.ty, Some(TypeConstraint::ManagedValue { .. }))
    }

    /// 这颗局部是不是「入口 sp + 常数」。
    pub fn is_frame_address(local: &SemanticExpression) -> Option<(bool, i64)> {
        let (facts, value) = Self::try_value(local)?;
        let address = facts.classify(&facts.form_of(value));
        if address.kind != AddressKind::Frame {
            Some((false, 0))
        } else {
            Some((true, address.offset))
        }
    }

    /// 这颗局部是不是「指向一块存储的根 + 非零常数」。
    pub fn is_interior_address(local: &SemanticExpression) -> Option<(bool, i64)> {
        let (facts, types) = Self::facts_and_types()?;
        let types = types?;
        let (_, value) = Self::try_value_in(&facts, local)?;
        let address = types.classify(&facts.form_of(value));
        if address.kind != AddressKind::Rooted || address.offset == 0 {
            return Some((false, 0));
        }
        let pointed = types.type_of(address.base);
        if pointed.object().is_none()
            && !matches!(pointed.ty, Some(TypeConstraint::ManagedByRef { .. }))
            && !matches!(
                pointed.runtime,
                Some(RuntimeKind::ValuePointer | RuntimeKind::StaticStorage)
            )
        {
            return Some((false, 0));
        }
        Some((true, address.offset))
    }

    /// 诊断用：这颗局部的地址分类与根的定性；不是 SSA 值为空。
    pub fn describe_address(local: &SemanticExpression) -> Option<String> {
        let (facts, types) = Self::facts_and_types()?;
        let (_, value) = Self::try_value_in(&facts, local)?;
        let form = facts.form_of(value);
        let through = types.as_ref().map(|types| types.through(&form));
        let address = facts.classify(through.as_ref().unwrap_or(&form));
        let kind_text = types
            .as_ref()
            .map(|types| types.type_of(address.base).to_string())
            .unwrap_or_else(|| "没有定性层".to_string());
        Some(format!(
            "{}+{} 根={:?}#{} 定性={}",
            address.kind, address.offset, address.base.kind, address.base.value.0, kind_text
        ))
    }
}

/// 供 `frames_of` 的键：语义方法的实例地址。
pub fn semantic_method_key(method: &SemanticMethod) -> usize {
    method as *const SemanticMethod as usize
}
