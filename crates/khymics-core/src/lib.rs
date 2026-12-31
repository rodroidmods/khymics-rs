//! Foundational types shared by every layer of the port.
//!
//! Mirrors `Khymics.Decompiler/Evidence`, `Model`, and `Ir`. These three folders
//! are mutually recursive in C# and therefore live in a single crate.

pub mod evidence;
pub mod ir;
pub mod model;
pub mod prof;

/// `IndexMap`/`IndexSet` with the fast non-cryptographic hasher used for the hot
/// IR and metadata tables (integer and short-string keys; SipHash dominated the
/// flat profile).
pub type FxIndexMap<K, V> = indexmap::IndexMap<K, V, rustc_hash::FxBuildHasher>;
pub type FxIndexSet<V> = indexmap::IndexSet<V, rustc_hash::FxBuildHasher>;
