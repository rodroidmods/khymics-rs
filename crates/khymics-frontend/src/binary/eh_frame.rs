//! Facade matching the C# `EhFrameReader` surface.
//!
//! The C# `EhFrameReader` is a `static partial class` spread over
//! `EhFrameReader.cs`, `EhFrameCieReader.cs`, `EhFrameEncoding.cs` and
//! `LsdaReader.cs`. In Rust the pieces live in separate modules; this module
//! re-exports the public surface so consumers can keep using
//! `binary::eh_frame::…`.

pub use super::eh_frame_models::{EhFrameCie, EhFrameFde, EhFrameParseResult};
pub use super::eh_frame_reader::EhFrameReader;
pub use super::lsda_reader::{LsdaAction, LsdaCallSite, LsdaTable};
