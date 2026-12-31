//! Port of `Khymics.Decompiler/Benchmarking/LibmMathBindings.cs` (136 lines):
//! C-runtime `libm` float/double entries bind to BCL `MathF`/`Math` (or the
//! Unity `Mathf` wrapper layer of the same names), so a direct `bl sinf@PLT`
//! that IL2CPP inlined out of `Mathf.Sin` still resolves.
//!
//! NOTE(port): two sibling faces are used at their canonical paths.
//! `ScriptMethodRecord` comes from `crate::benchmarking::script_method_catalog`
//! (the `ScriptMethodCatalog.cs` port — assumed shape documented in
//! `script_branch_thunks.rs`); `ElfPltSymbols::strip_version` and the
//! `CallTargetBinding`/`TypeConstraint`/`TypeKey`/`MethodKey` models are the
//! already-ported `khymics-frontend` / `khymics-passes` / `khymics-core`
//! surfaces. C# `out CallTargetBinding` becomes `Option<CallTargetBinding>`.

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{CallDispatch, Signedness, TypeConstraint};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::binary::elf_plt_symbols::ElfPltSymbols;
use khymics_passes::semantics::semantic_resolvers::CallTargetBinding;

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

/// C# `public static class LibmMathBindings`.
pub struct LibmMathBindings;

/// C# `private readonly record struct LibmFunction(string Name, int Arity, bool IsFloat)`.
struct LibmFunction {
    name: &'static str,
    arity: i32,
    is_float: bool,
}

fn math_f_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "MathF")
}

fn math_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Math")
}

impl LibmMathBindings {
    /// C# `UnityMathfFrom(IEnumerable<ScriptMethodRecord> records)`: the
    /// declaring type of the first `UnityEngine.Mathf$$…` record, if any.
    pub fn unity_mathf_from(records: &[ScriptMethodRecord]) -> Option<TypeKey> {
        for record in records {
            if record.name.starts_with("UnityEngine.Mathf$$") {
                return Some(record.method().declaring_type);
            }
        }
        None
    }

    /// C# `TryBind(string symbol, TypeKey? unityMathf, EvidenceSet evidence,
    /// out CallTargetBinding binding)`.
    pub fn try_bind(
        symbol: &str,
        unity_mathf: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<CallTargetBinding> {
        let name = ElfPltSymbols::strip_version(Some(symbol));
        // ldexpf(x, n) = x·2ⁿ：x 在 s0 / d0、n 在 w0，结果在 s0 / d0。clang 把整数次幂的 powf(2, (float)n)（Mathf.Pow(2, n)、
        // Math.Pow(2, n)）规范成 ldexpf(1, n)；没绑上时结果那颗 v0 被当成调用破坏，`Invoke(name, (float)Math.Pow(2, k))` 的实参就丢了。
        // BCL 里一一对应的是 ScaleB(x, n)。
        let arm32 = khymics_frontend::disasm::call_abi::is_arm32();
        if name == "ldexpf" || name == "ldexp" {
            let single = name == "ldexpf";
            let real = TypeConstraint::Float {
                width: if single { 32 } else { 64 },
                evidence: evidence.clone(),
            };
            let ldexp_arguments = if arm32 {
                if single { vec![0, 1] } else { vec![0, 2] }
            } else {
                vec![8, 0]
            };
            return Some(CallTargetBinding {
                method: Some(MethodKey::new(
                    if single { math_f_type() } else { math_type() },
                    "ScaleB",
                )),
                display_name: Arc::from("ScaleB"),
                dispatch: CallDispatch::Direct,
                receiver_input_index: None,
                argument_input_indices: Arc::from(ldexp_arguments),
                return_type: Some(real.clone()),
                parameter_types: Arc::from(vec![
                    real,
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                ]),
                runtime_method_stack_offset: None,
                shared_generic_return_input_index: None,
                shared_generic_return_stack_offset: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            });
        }

        let function = lookup_function(&name)?;
        let owner = if function.is_float {
            match unity_mathf {
                Some(unity) => unity.clone(),
                None => math_f_type(),
            }
        } else {
            math_type()
        };
        let scalar = TypeConstraint::Float {
            width: if function.is_float { 32 } else { 64 },
            evidence: evidence.clone(),
        };
        let parameters: Vec<TypeConstraint> = (0..function.arity).map(|_| scalar.clone()).collect();
        let arguments: Vec<i32> = if arm32 {
            let mut indices = Vec::new();
            let mut core = 0i32;
            for _ in 0..function.arity {
                if !function.is_float {
                    core = (core + 1) & !1;
                }
                if core >= 4 {
                    return None;
                }
                indices.push(core);
                core += if function.is_float { 1 } else { 2 };
            }
            indices
        } else {
            (0..function.arity).map(|index| 8 + index).collect()
        };
        Some(CallTargetBinding {
            method: Some(MethodKey::new(owner, function.name)),
            display_name: Arc::from(function.name),
            dispatch: CallDispatch::Direct,
            receiver_input_index: None,
            argument_input_indices: Arc::from(arguments),
            return_type: Some(scalar),
            parameter_types: Arc::from(parameters),
            runtime_method_stack_offset: None,
            shared_generic_return_input_index: None,
            shared_generic_return_stack_offset: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        })
    }
}

/// C# `Functions` dictionary (ordinal): libm entry name → BCL/Unity name.
fn lookup_function(name: &str) -> Option<LibmFunction> {
    let f = |n: &'static str, arity: i32, is_float: bool| LibmFunction {
        name: n,
        arity,
        is_float,
    };
    Some(match name {
        "sinf" => f("Sin", 1, true),
        "cosf" => f("Cos", 1, true),
        "tanf" => f("Tan", 1, true),
        "asinf" => f("Asin", 1, true),
        "acosf" => f("Acos", 1, true),
        "atanf" => f("Atan", 1, true),
        "atan2f" => f("Atan2", 2, true),
        "sinhf" => f("Sinh", 1, true),
        "coshf" => f("Cosh", 1, true),
        "tanhf" => f("Tanh", 1, true),
        "expf" => f("Exp", 1, true),
        "exp2f" => f("Exp2", 1, true),
        "logf" => f("Log", 1, true),
        "log10f" => f("Log10", 1, true),
        "powf" => f("Pow", 2, true),
        "sqrtf" => f("Sqrt", 1, true),
        "floorf" => f("Floor", 1, true),
        "ceilf" => f("Ceil", 1, true),
        "roundf" => f("Round", 1, true),
        "fabsf" => f("Abs", 1, true),
        "fminf" => f("Min", 2, true),
        "fmaxf" => f("Max", 2, true),
        "fmodf" => f("fmod", 2, true),
        "sin" => f("Sin", 1, false),
        "cos" => f("Cos", 1, false),
        "tan" => f("Tan", 1, false),
        "asin" => f("Asin", 1, false),
        "acos" => f("Acos", 1, false),
        "atan" => f("Atan", 1, false),
        "atan2" => f("Atan2", 2, false),
        "sinh" => f("Sinh", 1, false),
        "cosh" => f("Cosh", 1, false),
        "tanh" => f("Tanh", 1, false),
        "exp" => f("Exp", 1, false),
        "exp2" => f("Exp2", 1, false),
        "log" => f("Log", 1, false),
        "log10" => f("Log10", 1, false),
        "pow" => f("Pow", 2, false),
        "sqrt" => f("Sqrt", 1, false),
        "floor" => f("Floor", 1, false),
        "ceil" => f("Ceil", 1, false),
        "round" => f("Round", 1, false),
        "fabs" => f("Abs", 1, false),
        "fmin" => f("Min", 2, false),
        "fmax" => f("Max", 2, false),
        "fmod" => f("fmod", 2, false),
        _ => return None,
    })
}
