//! Port of `Khymics.Decompiler/Semantics/IStateMachineAttributeLookup.cs`.
//!
//! 元数据驱动的状态机宿主↔状态机类型绑定契约（读取 `[AsyncStateMachine]`、
//! `[IteratorStateMachine]` 与 `[AsyncIteratorStateMachine]` 特性中的 `typeof(StateMachine)`），
//! 彻底消除启动方法启发式猜错闭包或被 Unity 6 `FakeBoxBuffer` / UniTask 内联阻断的问题。

use khymics_core::model::{MethodKey, TypeKey};

/// C# `StateMachineAttributeKind : byte`（Async=1, Iterator=2, AsyncIterator=3）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StateMachineAttributeKind {
    #[default]
    Unknown = 0,
    Async = 1,
    Iterator = 2,
    AsyncIterator = 3,
}

/// 元数据驱动的状态机宿主↔状态机类型绑定契约。
/// C# 的 `out` 参数在 Rust 里是 `Option<(kind, type)>` 返回值。
pub trait IStateMachineAttributeLookup {
    fn try_get_state_machine(
        &self,
        host_method: &MethodKey,
    ) -> Option<(StateMachineAttributeKind, TypeKey)>;
}
