//! Port of `Khymics.Decompiler/Semantics/SinCosOutPointerLowering.cs`.
//!
//! libc 的 `sincosf(x, &s, &c)` 就是两次写：往第一个指针写 sin(x)，往第二个写 cos(x)（clang 把相邻的 Mathf.Sin / Mathf.Cos 合成了这一次调用）。
//! 趁地址还是地址，把调用换成这两次写，之后就和源码里的 `c = Mathf.Cos(x); s = Mathf.Sin(x);` 没有区别。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::frame_addresses::FrameAddresses;
use super::semantic_definitions::SemanticDefinitions;

pub struct SinCosOutPointerLowering;

impl SinCosOutPointerLowering {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        if !super::pass_relevance::has(&method, super::pass_relevance::UNKNOWN_CALL | super::pass_relevance::MATH_VECTOR) {
            return method;
        }
        let has_sin_cos = method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|s| Self::is_sin_cos(s).is_some())
        });
        if !has_sin_cos {
            return method;
        }

        let definitions = SemanticDefinitions::collect(&method);
        let mut mentions: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        *mentions.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut next = mentions.keys().max().copied().unwrap_or(0) + 1;
        let mut changed = false;
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let mut statements: Vec<SemanticStatement> = Vec::new();
                for statement in block.statements.iter() {
                    let lowered = (|| -> Option<Vec<SemanticStatement>> {
                        let call = Self::is_sin_cos(statement)?;
                        // 结果还有人用就不是这个函数（它没有返回值）：target 在 All 里也算一次。
                        let target_ok = match &statement.kind {
                            SemanticStatementKind::Assign { target, .. } => {
                                matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if mentions.get(id).copied().unwrap_or(0) == 1)
                            }
                            _ => true,
                        };
                        if !target_ok {
                            return None;
                        }
                        let (sine, cosine, mut angle) = Self::operands(&call, &definitions)?;
                        let is_double = call_name(&call) == "call.sincos";
                        let bits = if is_double { 64 } else { 32 };
                        let width = if is_double { 8 } else { 4 };
                        let math_type = if is_double {
                            TypeKey::new("mscorlib.dll", "System", "Math")
                        } else {
                            TypeKey::new("mscorlib.dll", "System", "MathF")
                        };
                        let evidence = statement.evidence.clone();
                        let mut out: Vec<SemanticStatement> = Vec::new();
                        if !matches!(
                            &angle.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                                | SemanticExpressionKind::Constant { .. }
                        ) {
                            let bound = local_expr(next, bits, &evidence);
                            next += 1;
                            out.push(assign(bound.clone(), angle.clone(), &evidence));
                            angle = bound;
                        }
                        for (name, pointer) in [("Cos", cosine), ("Sin", sine)] {
                            let value = local_expr(next, bits, &evidence);
                            next += 1;
                            out.push(assign(
                                value.clone(),
                                Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Call {
                                        method: Some(MethodKey::new(math_type.clone(), name)),
                                        display_name: Arc::from(name),
                                        receiver: None,
                                        arguments: Arc::from([(*angle).clone()]),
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
                                    ty: value.ty.clone(),
                                    evidence: evidence.clone(),
                                }),
                                &evidence,
                            ));
                            // 把指针规整为 (帧基局部, 常量位移)，与常规 store.unknown(v, sp, off) 同形。
                            let (ptr_root, ptr_offset) =
                                FrameAddresses::try_flatten(&pointer, &definitions, None, false);
                            let store_args: Vec<SemanticExpression> = if ptr_offset == 0 {
                                vec![(*value).clone(), ptr_root]
                            } else {
                                vec![
                                    (*value).clone(),
                                    ptr_root,
                                    const_expr(ptr_offset, &evidence),
                                ]
                            };
                            out.push(SemanticStatement {
                                kind: SemanticStatementKind::StoreIntrinsic {
                                    name: Arc::from("store.unknown"),
                                    arguments: Arc::from(store_args),
                                    access_width: width,
                                    value_count: 1,
                                    zero_from: 0,
                                },
                                evidence: evidence.clone(),
                            });
                        }
                        Some(out)
                    })();
                    match lowered {
                        Some(mut new_statements) => {
                            changed = true;
                            statements.append(&mut new_statements);
                        }
                        None => statements.push(statement.clone()),
                    }
                }
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        if changed {
            AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    fn is_sin_cos(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
            _ => None,
        }?;
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
            && matches!(name.as_ref(), "call.sincos" | "call.sincosf")
        {
            Some(value)
        } else {
            None
        }
    }

    /// 实参表按调用约定列着活的寄存器：整数类的前两个是 x0、x1，浮点类的第一个是 s0。
    fn operands(
        call: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(
        SemanticExpression,
        SemanticExpression,
        Arc<SemanticExpression>,
    )> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return None;
        };
        let angle = arguments
            .iter()
            .find(|argument| Self::is_float(argument, definitions))
            .map(|a| Arc::new(a.clone()))?;
        let pointers: Vec<SemanticExpression> = arguments
            .iter()
            .filter(|argument| !Self::is_float(argument, definitions))
            .cloned()
            .collect();
        if pointers.len() < 2 {
            return None;
        }
        Some((pointers[0].clone(), pointers[1].clone(), angle))
    }

    fn is_float(
        expression: &SemanticExpression,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        matches!(&expression.ty, TypeConstraint::Float { .. })
            || matches!(&expression.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if is_vector_register(name))
            || matches!(
                &SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions).ty,
                TypeConstraint::Float { .. }
            )
    }
}

fn call_name(call: &Arc<SemanticExpression>) -> String {
    match &call.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.to_string(),
        _ => String::new(),
    }
}

fn is_vector_register(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() >= 2 && bytes[0] == b'v' && bytes[1].is_ascii_digit()
}

fn local_expr(id: i32, bits: i32, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id,
            preferred_name: None,
            ssa_identity: 0,
        },
        ty: TypeConstraint::Float {
            width: bits,
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    })
}

fn const_expr(value: i64, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::I64(value),
            written_to_register: false,
        },
        ty: TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        evidence: evidence.clone(),
    }
}

fn assign(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}
