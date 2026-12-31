//! Port of `Khymics.Decompiler/Emit/CSharpResidueProbe.cs` (106 lines).
//!
//! 判定直接借发射器试发一次最外层，不维护另一份名单：构造时按
//! `CSharpSymbolNames(parameters, allowThis: !isStatic, Block([], Empty))`
//! 与 `CSharpExpressionEmitter(names, declaringType, ownerMethod)` 并置
//! `IsProbe = true`；`IsResidue` 试发该 `RuntimeIntrinsic`，发出的是
//! `Il2CppIntrinsics.Invoke` / `InvokeVoid` 调用即残留，抛
//! `NotSupportedException` / `InvalidOperationException` 也算残留。
//!
//! Roslyn→token mapping: the C# pattern-matches
//! `InvocationExpressionSyntax { Expression: MemberAccessExpressionSyntax
//! { Expression: IdentifierNameSyntax "Il2CppIntrinsics", Name } }` and
//! checks the member name is `Invoke` / `InvokeVoid`. Over a token stream
//! the same test is: the stream begins `Il2CppIntrinsics . <name>` with
//! `<name>` ∈ {`Invoke`, `InvokeVoid`} and the name is followed by `(` or
//! `<` (the generic form `Invoke<T>(…)` is a `GenericNameSyntax` member in
//! C#, whose identifier is still `Invoke` — `emit_generic_intrinsic` builds
//! exactly that token shape). See `is_intrinsics_invoke` below.
//!
//! The C# try/catch maps to
//! `std::panic::catch_unwind`: the Rust expression emitter signals its
//! `NotSupportedException` / `InvalidOperationException` cases by *panic*
//! (there are no exception types in the Rust port), so a panicking trial
//! emit is residue, exactly as the C# catch arms are. The emitter is
//! `&self` (its state is behind `Mutex`es in the port), so the probe
//! holds it in an `Arc` and the trial emit runs under `catch_unwind`
//! with `AssertUnwindSafe`. A `todo!()` panic pre-wave would likewise be
//! caught as residue — but the emitter has landed, so trial emits are
//! real.
//!
//! `Count` ports line-for-line: `SemanticLeaves` walks the structured
//! tree collecting the semantic statements; `StoreIntrinsic` leaves count
//! directly; `yield.return` / `yield.break` intrinsics appearing as an
//! `Expression` statement's value or a `Return`'s value, and
//! `Uninitialized` intrinsics as an `Assign` to a `Local`, are recorded in
//! `statementForms` (a reference-identity set in C# — `HashSet` with
//! `ReferenceEqualityComparer`) and excluded from the expression residue
//! count; intrinsic *arguments* inside those forms still count (only the
//! form node itself is excluded). Identity is `Arc::ptr_eq` in Rust: the
//! walk yields `Arc<SemanticExpression>` clones of the same allocations,
//! so pointer equality is the exact equivalent.
//!
//! Lead wiring (structuring shim swap): the structuring crate's
//! `CSharpResidueProbeShim` at
//! `crates/khymics-passes/src/structuring/control_flow_structurer.rs:4791-4807`
//! (`struct CSharpResidueProbeShim` + `new`/`count` impl) is replaced by
//! uses of this type: `use khymics_emit::csharp_residue_probe::CSharpResidueProbe;`
//! with `CSharpResidueProbe::new(&semantic_method)` and
//! `probe.count(statement) as i32` at the former shim call site
//! (`control_flow_structurer.rs:1004`). The shim counts *every*
//! `RuntimeIntrinsic` node; this probe counts only trial-emit residues
//! plus store statements, so pass-hit counts will drop to the C# numbers
//! when the swap lands — that is the intended behavioural fix (E7).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind,
};
use khymics_cst::TokenStream;
use khymics_passes::structuring::structured_ast::StructuredStatement;
use khymics_passes::structuring::structured_expression_walk::StructuredExpressionWalk;

use super::csharp_expression_emitter::CSharpExpressionEmitter;
use super::csharp_symbol_names::CSharpSymbolNames;

/// C# `internal sealed class CSharpResidueProbe`.
pub struct CSharpResidueProbe {
    emitter: Arc<CSharpExpressionEmitter>,
}

impl CSharpResidueProbe {
    /// C# `new CSharpResidueProbe(SemanticMethod method)`.
    pub fn new(method: &SemanticMethod) -> Self {
        let body = StructuredStatement::Block {
            statements: Arc::from(Vec::new()),
            evidence: EvidenceSet::empty(),
        };
        let names = Arc::new(CSharpSymbolNames::new(
            &method.parameters,
            !method.is_static,
            &body,
            Default::default(),
        ));
        let mut emitter = CSharpExpressionEmitter::new(
            names,
            None,
            Some(method.method.declaring_type.clone()),
            Some(method.method.name.to_string()),
            None,
            None,
        );
        emitter.set_is_probe(true);
        Self {
            emitter: Arc::new(emitter),
        }
    }

    /// C# `bool IsResidue(SemanticExpression.RuntimeIntrinsic intrinsic)`:
    /// 试发最外层——发出 `Il2CppIntrinsics.Invoke` / `InvokeVoid` 调用，或
    /// 发射抛错（`NotSupportedException` / `InvalidOperationException`，
    /// Rust 侧为 panic），都算残留。
    pub fn is_residue(&self, intrinsic: &SemanticExpression) -> bool {
        let emitter = self.emitter.clone();
        let intrinsic = intrinsic.clone();
        let emitted = catch_unwind(AssertUnwindSafe(move || emitter.emit(&intrinsic)));
        match emitted {
            Err(_) => true,
            Ok(stream) => is_intrinsics_invoke(&stream),
        }
    }

    /// C# `int Count(StructuredStatement statement)`。
    pub fn count(&self, statement: &StructuredStatement) -> i32 {
        // `statementForms`: reference-identity set of the yield/uninitialized
        // intrinsic nodes the statement emitter writes in statement form.
        let mut statement_forms: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut stores: i32 = 0;

        for leaf in semantic_leaves(statement) {
            match &leaf.kind {
                SemanticStatementKind::StoreIntrinsic { .. } => {
                    stores += 1;
                }
                SemanticStatementKind::Expression { value } if is_yield_intrinsic(value) => {
                    statement_forms.push(value.clone());
                }
                SemanticStatementKind::Return { value: Some(value) }
                    if is_yield_intrinsic(value) =>
                {
                    statement_forms.push(value.clone());
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && is_named_intrinsic(value, "Uninitialized") =>
                {
                    statement_forms.push(value.clone());
                }
                _ => {}
            }
        }

        let residue_expressions = StructuredExpressionWalk::all(statement)
            .into_iter()
            .filter(|item| {
                matches!(item.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                    && !statement_forms.iter().any(|form| Arc::ptr_eq(form, item))
                    && self.is_residue(item)
            })
            .count() as i32;

        stores + residue_expressions
    }
}

/// The C# invocation pattern over tokens: `Il2CppIntrinsics . Invoke` /
/// `InvokeVoid`, optionally generic (`Invoke<T>(…)`), used as the outermost
/// call. Leading parentheses are not produced by the emitter for these
/// forms, so no unwrapping is needed; a token stream that does not start
/// with the prefix is not this invocation.
fn is_intrinsics_invoke(stream: &TokenStream) -> bool {
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    if texts.len() < 3 || texts[0] != "Il2CppIntrinsics" || texts[1] != "." {
        return false;
    }
    // C# checks the member-access `Name`'s identifier text; in the generic
    // form the name token is followed by `<`.
    matches!(texts[2], "Invoke" | "InvokeVoid")
        && matches!(texts.get(3).copied(), Some("(") | Some("<"))
}

fn is_yield_intrinsic(value: &SemanticExpression) -> bool {
    is_named_intrinsic(value, "yield.return") || is_named_intrinsic(value, "yield.break")
}

fn is_named_intrinsic(value: &SemanticExpression, name: &str) -> bool {
    matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, .. } if n.as_ref() == name)
}

/// C# `SemanticLeaves`: the semantic statements held by leaves of the
/// structured tree (for 的初值与步进 included via the arms below; the C#
/// `For` arm prepends the initializer and appends the iterator).
fn semantic_leaves(statement: &StructuredStatement) -> Vec<SemanticStatement> {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            vec![statement.clone()]
        }
        StructuredStatement::Block { statements, .. } => {
            let mut out = Vec::new();
            for item in statements.iter() {
                out.extend(semantic_leaves(item));
            }
            out
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut out = semantic_leaves(then);
            if let Some(otherwise) = otherwise {
                out.extend(semantic_leaves(otherwise));
            }
            out
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => semantic_leaves(body),
        StructuredStatement::For {
            initializer,
            extra_initializers,
            iterator,
            extra_iterators,
            body,
            ..
        } => {
            // C# `.Prepend(loop.Initializer).Append(loop.Iterator)` — the
            // `ExtraInitializers` / `ExtraIterators` init faces ride along.
            let mut out = vec![initializer.clone()];
            out.extend(extra_initializers.iter().cloned());
            out.extend(semantic_leaves(body));
            out.push(iterator.clone());
            out.extend(extra_iterators.iter().cloned());
            out
        }
        StructuredStatement::Switch { cases, default, .. } => {
            let mut out = Vec::new();
            for case in cases.iter() {
                let StructuredStatement::SwitchCase { body, .. } = case else {
                    continue;
                };
                out.extend(semantic_leaves(body));
            }
            out.extend(semantic_leaves(default));
            out
        }
        StructuredStatement::Try { .. } => {
            let StructuredStatement::Try { body, .. } = statement else {
                unreachable!("matched Try above")
            };
            let mut out = semantic_leaves(body);
            for clause in statement.try_all_catches().iter() {
                out.extend(semantic_leaves(&clause.body));
            }
            if let Some(finally_block) = statement.try_effective_finally() {
                out.extend(semantic_leaves(&finally_block));
            }
            out
        }
        _ => Vec::new(),
    }
}
