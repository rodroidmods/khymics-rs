//! Port of `Khymics.Decompiler/Semantics/MathFToMathfFolding.cs`.
//!
//! 把 Unity 方法里残留的 `System.MathF` 收成 `UnityEngine.Mathf`。
//! `Mathf.Sqrt` 在 il2cpp 里经常被内联成 `fsqrt`，语义层先收成 `MathF.Sqrt`（BCL 名字）。游戏源码写的是 `Mathf`；
//! 方法体已经在用 `UnityEngine.*` 时，同名包装就是那一层，不是另一个算法。只改 Unity `Mathf` 确实有的那几个（`Sign` 返回类型不同，不改）。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::float_bit_pattern_folding::IMethodDeclarationLookup;
use super::semantic_reachability::SemanticReachability;

const SHARED_NAMES: &[&str] = &[
    "Abs", "Acos", "Asin", "Atan", "Atan2", "Ceil", "Cos", "Exp", "Floor", "Log", "Log10", "Max",
    "Min", "Pow", "Sin", "Sqrt", "Tan",
];

fn math_f_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "MathF")
}

fn mathf_type() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Mathf")
}

/// C# `record MathFToMathfFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct MathFToMathfFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct MathFToMathfFolding;

impl MathFToMathfFolding {
    pub fn apply(
        method: SemanticMethod,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> MathFToMathfFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::MATH_VECTOR) {
            return MathFToMathfFoldingResult {
                method,
                folded: 0,
            };
        }
        if !Self::uses_unity_engine(&method) {
            return MathFToMathfFoldingResult { method, folded: 0 };
        }
        Self::apply_core(method, methods)
    }

    /// 写成 Mathf 的哪个方法，本游戏 metadata 里就得有它（实参都是 float）：裁剪过的游戏里没有的方法源码没调过，
    /// 按游戏自己的程序集编也不存在，留着 MathF。查不了 metadata 时照旧。
    fn declared(methods: Option<&dyn IMethodDeclarationLookup>, name: &str, arity: usize) -> bool {
        match methods {
            None => true,
            Some(methods) => {
                let params: Vec<Option<TypeConstraint>> = (0..arity)
                    .map(|_| {
                        Some(TypeConstraint::Float {
                            width: 32,
                            evidence: EvidenceSet::empty(),
                        })
                    })
                    .collect();
                methods.declares_method(&mathf_type(), name, true, &params)
            }
        }
    }

    fn apply_core(
        method: SemanticMethod,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> MathFToMathfFoldingResult {
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::rewrite_call(expression, methods, &folded)
                });
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if folded.get() == 0 {
            MathFToMathfFoldingResult { method, folded: 0 }
        } else {
            MathFToMathfFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    fn rewrite_call(
        expression: Arc<SemanticExpression>,
        methods: Option<&dyn IMethodDeclarationLookup>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            ..
        } = &expression.kind
        else {
            return expression;
        };

        if Self::is_libm_exp2(&expression)
            && !arguments.is_empty()
            && Self::declared(methods, "Pow", 2)
        {
            folded.set(folded.get() + 1);
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(MethodKey::new(mathf_type(), "Pow")),
                    display_name: Arc::from("Pow"),
                    receiver: None,
                    arguments: Arc::from([
                        SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::F32(2.0),
                                written_to_register: false,
                            },
                            ty: arguments[0].ty.clone(),
                            evidence: expression.evidence.clone(),
                        },
                        arguments[0].clone(),
                    ]),
                    dispatch: CallDispatch::Direct,
                    parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                    structure_return: None,
                    inlined_accessor: InlinedAccessorKind::None,
                    inlined_field: None,
                    hidden_method_info: None,
                    runtime_method_stack_offset: None,
                    generic_arguments_proven: false,
                    instance_value_return: None,
                    usage_instance: None,
                    receiver_read: None,
                    limited_argument: None,
                    is_fully_shared_callee: false,
                    shared_generic_pointer_param_mask: 0,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }

        if !Self::is_mathf_wrapper(&expression) {
            return expression;
        }
        let name = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or(display_name.as_ref());
        if !Self::declared(methods, name, arguments.len()) {
            return expression;
        }
        folded.set(folded.get() + 1);
        let mut kind = expression.kind.clone();
        if let SemanticExpressionKind::Call { method: m, .. } = &mut kind {
            *m = Some(match method {
                Some(key) => MethodKey {
                    declaring_type: mathf_type(),
                    name: key.name.clone(),
                    token: key.token,
                    generic_arity: key.generic_arity,
                    generic_arguments: key.generic_arguments.clone(),
                },
                None => MethodKey::new(mathf_type(), display_name.clone()),
            });
        }
        Arc::new(SemanticExpression {
            kind,
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn is_libm_exp2(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &expression.kind
        else {
            return false;
        };
        if !matches!(
            display_name.as_ref(),
            "Exp2" | "exp2" | "exp2f" | "call.exp2f"
        ) {
            return false;
        }
        match method {
            None => true,
            Some(method) => matches!(
                method.declaring_type.name.as_ref(),
                "MathF" | "Mathf" | "Math"
            ),
        }
    }

    fn is_mathf_wrapper(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &expression.kind
        else {
            return false;
        };
        let math_f = math_f_type();
        method.declaring_type.name == math_f.name
            && method.declaring_type.namespace == math_f.namespace
            && SHARED_NAMES.contains(&method.name.as_ref())
    }

    fn uses_unity_engine(method: &SemanticMethod) -> bool {
        if Self::is_unity_engine(Some(&method.method.declaring_type)) {
            return true;
        }
        for parameter in method.parameters.iter() {
            if Self::is_unity_engine(Self::managed_type(&parameter.ty).as_ref()) {
                return true;
            }
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if Self::is_unity_engine(Self::managed_type(&expression.ty).as_ref()) {
                        return true;
                    }
                    match &expression.kind {
                        SemanticExpressionKind::Call {
                            method: Some(callee),
                            ..
                        } if Self::is_unity_engine(Some(&callee.declaring_type)) => {
                            return true;
                        }
                        SemanticExpressionKind::Field { key, .. }
                            if Self::is_unity_engine(Some(&key.declaring_type)) =>
                        {
                            return true;
                        }
                        SemanticExpressionKind::NewObject { object_type, .. }
                            if Self::is_unity_engine(Some(object_type)) =>
                        {
                            return true;
                        }
                        _ => {}
                    }
                }
            }
        }
        false
    }

    fn is_unity_engine(type_key: Option<&TypeKey>) -> bool {
        match type_key {
            Some(key) => {
                key.namespace.as_ref() == "UnityEngine" || key.namespace.starts_with("UnityEngine.")
            }
            None => false,
        }
    }

    fn managed_type(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }
}

// SHARED_NAMES 命中判断用 HashSet 语义（包含判定）；保留集合常量供调用方查阅。
#[allow(dead_code)]
fn _shared_names_set() -> HashSet<&'static str> {
    SHARED_NAMES.iter().copied().collect()
}
