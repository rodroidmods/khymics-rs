//! Port of `Khymics.Decompiler/Semantics/DelegateTypes.cs`.

use std::cell::RefCell;
use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind};
use khymics_core::model::{MethodKey, TypeKey};

use super::runtime_operations::RuntimeOperation;

/// 委托类型的元数据事实（ECMA-335 II.14.6：委托派生自 System.MulticastDelegate，调用签名就是它的 `Invoke` 方法）。
pub trait IDelegateTypeLookup: Send + Sync {
    /// 是不是委托类型；元数据里查不到这个类型时为 null。
    fn is_delegate(&self, ty: &TypeKey) -> Option<bool>;

    /// `Invoke` 的形参个数；不是委托或查不到时为 null。
    fn invoke_parameter_count(&self, ty: &TypeKey) -> Option<i32>;
}

thread_local! {
    // NOTE(port): C# uses AsyncLocal; Rust has no async-local here, thread_local is the agreed stand-in.
    static CURRENT: RefCell<Option<Arc<dyn IDelegateTypeLookup>>> = const { RefCell::new(None) };
}

/// 判断委托类型的唯一入口（见 C# 文件头注释）。
pub struct DelegateTypes;

impl DelegateTypes {
    pub fn enter(
        lookup: Option<Arc<dyn IDelegateTypeLookup>>,
    ) -> Option<Arc<dyn IDelegateTypeLookup>> {
        CURRENT.with(|current| {
            let mut current = current.borrow_mut();
            std::mem::replace(&mut *current, lookup)
        })
    }

    pub fn leave(previous: Option<Arc<dyn IDelegateTypeLookup>>) {
        CURRENT.with(|current| *current.borrow_mut() = previous);
    }

    fn current() -> Option<Arc<dyn IDelegateTypeLookup>> {
        CURRENT.with(|current| current.borrow().clone())
    }

    pub fn is_delegate(ty: &TypeKey, facts: Option<&dyn IDelegateTypeLookup>) -> bool {
        let borrowed;
        let lookup = match facts {
            Some(facts) => Some(facts),
            None => {
                borrowed = Self::current();
                borrowed.as_deref()
            }
        };
        // C#: `(facts ?? current)?.IsDelegate(type) ?? FrameworkInvokeParameterCount(type) is not null`
        lookup
            .and_then(|lookup| lookup.is_delegate(ty))
            .unwrap_or_else(|| Self::framework_invoke_parameter_count(ty).is_some())
    }

    pub fn invoke_parameter_count(
        ty: &TypeKey,
        facts: Option<&dyn IDelegateTypeLookup>,
    ) -> Option<i32> {
        let borrowed;
        let lookup = match facts {
            Some(facts) => Some(facts),
            None => {
                borrowed = Self::current();
                borrowed.as_deref()
            }
        };
        match lookup.and_then(|lookup| lookup.is_delegate(ty)) {
            Some(true) => lookup.and_then(|lookup| lookup.invoke_parameter_count(ty)),
            Some(false) => None,
            None => Self::framework_invoke_parameter_count(ty),
        }
    }

    /// 框架里定义死的委托（命名空间 + 名字 + 元数）的 `Invoke` 形参个数。
    fn framework_invoke_parameter_count(ty: &TypeKey) -> Option<i32> {
        let tick = ty.name.find('`');
        let name = tick.map_or(ty.name.as_ref(), |tick| &ty.name[..tick]);
        let arity = if !ty.generic_arguments.is_empty() {
            ty.generic_arguments.len() as i32
        } else if let Some(tick) = tick {
            ty.name[tick + 1..].parse::<i32>().unwrap_or(0)
        } else {
            0
        };
        match (ty.namespace.as_ref(), name) {
            ("System", "Action") | ("UnityEngine.Events", "UnityAction") => Some(arity),
            ("System", "Func") if arity >= 1 => Some(arity - 1),
            ("System", "Predicate") | ("System", "Converter") | ("System", "AsyncCallback") => {
                Some(1)
            }
            ("System", "Comparison") | ("System", "EventHandler") => Some(2),
            ("System.Threading", "ThreadStart") => Some(0),
            (
                "System.Threading",
                "ParameterizedThreadStart"
                | "WaitCallback"
                | "TimerCallback"
                | "SendOrPostCallback",
            ) => Some(1),
            ("DG.Tweening", "TweenCallback") => Some(arity),
            ("DG.Tweening.Core", "DOGetter") => Some(0),
            ("DG.Tweening.Core", "DOSetter") => Some(1),
            _ => None,
        }
    }
}

/// 仅为取得可信元数据及编译布局的运行时委托提供 ABI 事实。
pub trait IRuntimeDelegateLookup: IDelegateTypeLookup {
    fn is_runtime_delegate_method(&self, method: &MethodKey) -> bool;
    fn method_info_member(&self, offset: i64, bytes: i32) -> Option<Arc<str>>;
}

/// `DelegateBeginInvoke` / `DelegateEndInvoke` 的运行时调用点识别。
///
/// NOTE(port): Rust 的 `RuntimeOperation` 目前没有这两个变体，绑定器把这两个
/// helper 归到 `Delegate`（名字 `il2cpp.delegate`）；这里同时认操作与名字，
/// 保持 C# `Operation: null or DelegateBeginInvoke/DelegateEndInvoke` 的门控语义。
pub struct DelegateAsyncCall;

impl DelegateAsyncCall {
    pub fn is_begin_invoke(expression: &SemanticExpression) -> bool {
        Self::matches(expression, "delegate_begin_invoke", "DelegateBeginInvoke")
    }

    pub fn is_end_invoke(expression: &SemanticExpression) -> bool {
        Self::matches(expression, "delegate_end_invoke", "DelegateEndInvoke")
    }

    pub fn matches(expression: &SemanticExpression, canonical: &str, display: &str) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, operation, ..
        } = &expression.kind
        else {
            return false;
        };
        Self::matches_parts(*operation, name.as_ref(), canonical, display)
    }

    pub fn matches_parts(
        operation: Option<RuntimeOperation>,
        name: &str,
        canonical: &str,
        display: &str,
    ) -> bool {
        if canonical.contains("begin_invoke") && name.contains("end_invoke") {
            return false;
        }
        if canonical.contains("end_invoke") && name.contains("begin_invoke") {
            return false;
        }
        if name.contains(canonical) || name.contains(display) {
            return true;
        }
        match operation {
            None => name == "call.unknown",
            Some(RuntimeOperation::Delegate) => name == "il2cpp.delegate",
            Some(operation) => operation.canonical_name() == canonical,
        }
    }
}
