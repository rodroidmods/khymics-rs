//! Port of `Khymics.Decompiler/Ir/InlinedAccessorKind.cs`.

/// Whether a call node was folded back from an inlined accessor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InlinedAccessorKind {
    #[default]
    None,
    /// The binary contains one instance field read.
    Getter,
    /// The binary contains one instance field write.
    Setter,
}
