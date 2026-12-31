//! Port of `Khymics.Decompiler/Analysis/Origins`.
//!
//! Ported (complete): `LinearForm`, `SsaDominance`, `CallSlots`,
//! `CallResultRoles` (+ `AbiLayoutClassifier` trait), `OriginFacts`
//! (`OriginAnalysis.cs`), `FrameContents`, `OriginTypes`
//! (+ `OriginTypes.InterfaceDispatch` partial), `StaticJoinPlanner`,
//! `MethodOriginState`, `OriginScope`, `OriginTrace`.
//! All 12 C# files in `Analysis/Origins` have Rust counterparts.

pub mod call_result_roles;
pub mod call_slots;
pub mod frame_contents;
pub mod linear_form;
pub mod method_origin_state;
pub mod origin_analysis;
pub mod origin_scope;
pub mod origin_trace;
pub mod origin_types;
pub mod origin_types_interface_dispatch;
pub mod ssa_dominance;
pub mod static_join_planner;

pub use call_result_roles::{AbiLayoutClassifier, CallResultRoles, ResultRole, ResultRoleKind};
pub use call_slots::CallSlots;
pub use frame_contents::{
    FrameCallEffect, FrameCallbacks, FrameContents, FrameDefinition, FrameDefinitionKind,
    FrameMemoryCall, OutgoingStore,
};
pub use linear_form::{LinearForm, OriginRoot, OriginRootKind};
pub use method_origin_state::MethodOriginState;
pub use origin_analysis::{AddressClass, AddressKind, MemorySite, OriginFacts};
pub use origin_scope::OriginScope;
pub use origin_trace::OriginTrace;
pub use origin_types::{OriginTypes, RootType, RuntimeKind, SiteTarget};
pub use ssa_dominance::SsaDominance;
pub use static_join_planner::StaticJoinPlanner;
