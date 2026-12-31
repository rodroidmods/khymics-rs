//! Port of `Khymics.Decompiler/Analysis/Specialization`.
//!
//! 按运行时事实特化：`RuntimeClassImage`（Il2CppClass 的「像」）、
//! `FrameCellPromotion`（帧格 mem2reg）、`RuntimeSpecializer`（部分求值）。

pub mod frame_cell_promotion;
pub mod runtime_class_image;
pub mod runtime_specializer;

pub use frame_cell_promotion::FrameCellPromotion;
pub use runtime_class_image::{ClassShape, KnownBits, RuntimeClassImage};
pub use runtime_specializer::{ReturnBufferPlan, RuntimeSpecializer, SpecializationModel};
