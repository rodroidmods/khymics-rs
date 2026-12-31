//! Port of `Khymics.Decompiler/Semantics/FloatBitViewFolding.cs`.
//!
//! 按位读浮点：`ldr x8, [x0, #0x10]` 把 double 字段读进通用寄存器，接着做整数运算（内联的 `Double.GetHashCode`：`neg x9, x8; and x10, x8, #0x7ff0…`）。
//! 局部按字段定成了 f64，发射出来是 `(long)m_Data & …`，C# 里那是数值转换，不是按位读（错码）。
//! 通用寄存器里的浮点局部只要当整数运算的操作数，它就是位模式：局部改成同宽的整数，定义处写成 `BitConverter.DoubleToInt64Bits`。
//! 还有浮点方式的读（当实参、参加浮点运算、赋给浮点目标）的不动：那是普通的值搬运。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::float_bit_pattern_folding::IMethodDeclarationLookup;
use super::semantic_constants::SemanticConstants;

pub struct FloatBitViewFolding;

impl FloatBitViewFolding {
    pub fn apply(
        method: SemanticMethod,
        method_lookup: Option<&dyn IMethodDeclarationLookup>,
    ) -> SemanticMethod {
        let bit_converter = TypeKey::new("mscorlib.dll", "System", "BitConverter");
        let mut views: HashSet<i32> = HashSet::new();
        let mut float_defined_gprs: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value: rhs } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local {
                    id: target_id,
                    preferred_name,
                    ..
                } = &target.kind
                else {
                    continue;
                };
                if Self::is_simd_register_name(preferred_name.as_deref()) {
                    continue;
                }
                let TypeConstraint::Float {
                    width: float_width, ..
                } = &rhs.ty
                else {
                    continue;
                };
                if !matches!(float_width, 32 | 64) {
                    continue;
                }
                let matches = match &target.ty {
                    TypeConstraint::Float {
                        width: target_float,
                        ..
                    } => target_float == float_width,
                    TypeConstraint::Integer {
                        width: target_int, ..
                    } => target_int == float_width,
                    _ => false,
                };
                if matches {
                    float_defined_gprs.insert(*target_id, *float_width);
                }
            }
        }

        let all: Vec<Arc<SemanticExpression>> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .collect();

        fn seed(
            operand: &Arc<SemanticExpression>,
            views: &mut HashSet<i32>,
            float_defined_gprs: &HashMap<i32, i32>,
        ) {
            if let SemanticExpressionKind::Local {
                id, preferred_name, ..
            } = &operand.kind
                && !FloatBitViewFolding::is_simd_register_name(preferred_name.as_deref())
                && (matches!(&operand.ty, TypeConstraint::Float { width: 32 | 64, .. })
                    || float_defined_gprs.contains_key(id))
            {
                views.insert(*id);
            }
        }

        for expr in &all {
            match &expr.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(
                    operator.as_ref(),
                    "&" | "|" | "^" | "<<" | ">>" | ">>u" | "+" | "-"
                ) && matches!(&expr.ty, TypeConstraint::Integer { .. }) =>
                {
                    seed(left, &mut views, &float_defined_gprs);
                    seed(right, &mut views, &float_defined_gprs);
                }
                SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "~" => {
                    seed(operand, &mut views, &float_defined_gprs);
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(
                    operator.as_ref(),
                    "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
                ) =>
                {
                    // 仅当另一侧是明确的位掩码整数常数或同款位视图时，才把浮点局部视作整数位模式，避免把普通 `f == 0` 误判成位比较。
                    if Self::is_bit_pattern_integer_constant(right) {
                        seed(left, &mut views, &float_defined_gprs);
                    }
                    if Self::is_bit_pattern_integer_constant(left) {
                        seed(right, &mut views, &float_defined_gprs);
                    }
                }
                _ => {}
            }
        }

        if views.is_empty() {
            return method;
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if views.contains(id))
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &value.kind
                    && name.as_ref() == "ssa.select"
                    && arguments.len() == 3
                {
                    seed(
                        &Arc::new(arguments[1].clone()),
                        &mut views,
                        &float_defined_gprs,
                    );
                    seed(
                        &Arc::new(arguments[2].clone()),
                        &mut views,
                        &float_defined_gprs,
                    );
                }
            }
        }

        // 向量 lane 搬进通用寄存器（`fmov w9, s2`）：浮点定型只是按寄存器名猜的，lane 上常是比较掩码（`fcmle` / `mvn`），交给折掩码的那几层。
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
                {
                    views.remove(id);
                }
            }
        }

        for expression in &all {
            let reads: Vec<Arc<SemanticExpression>> = match &expression.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    receiver,
                    ..
                } => {
                    let mut v: Vec<Arc<SemanticExpression>> =
                        arguments.iter().map(|a| Arc::new(a.clone())).collect();
                    if let Some(receiver) = receiver {
                        v.push(receiver.clone());
                    }
                    v
                }
                SemanticExpressionKind::NewObject { arguments, .. } => {
                    arguments.iter().map(|a| Arc::new(a.clone())).collect()
                }
                SemanticExpressionKind::Binary { left, right, .. }
                    if matches!(&expression.ty, TypeConstraint::Float { .. }) =>
                {
                    vec![left.clone(), right.clone()]
                }
                _ => Vec::new(),
            };
            for operand in reads {
                if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                    views.remove(id);
                }
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: copied_id, .. } = &value.kind
                    && !matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if views.contains(id))
                {
                    views.remove(&copied_id.clone());
                }
            }
        }

        if views.is_empty() {
            return method;
        }

        let mut updated_blocks: Vec<SemanticBlock> = Vec::new();
        let mut changed = false;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let mut replaced = false;
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && views.contains(id)
                {
                    let converted = Self::bits(value, &views, &bit_converter, method_lookup);
                    if !Arc::ptr_eq(&converted, value) {
                        changed = true;
                        replaced = true;
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: converted,
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                }
                if !replaced {
                    statements.push(statement.clone());
                }
            }
            updated_blocks.push(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }

        let rewritten = if changed {
            AccessPathFolding::with_blocks(&method, updated_blocks)
        } else {
            method
        };
        SemanticExpressionMap::map_method(&rewritten, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let TypeConstraint::Float { width, .. } = &expression.ty
                && views.contains(id)
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: TypeConstraint::Integer {
                        width: *width,
                        signedness: Signedness::Signed,
                        evidence: expression.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }

    fn bits(
        value: &Arc<SemanticExpression>,
        views: &HashSet<i32>,
        bit_converter: &TypeKey,
        method_lookup: Option<&dyn IMethodDeclarationLookup>,
    ) -> Arc<SemanticExpression> {
        match &value.kind {
            SemanticExpressionKind::Local { id, .. } if views.contains(id) => value.clone(),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                let yes = Self::bits(
                    &Arc::new(arguments[1].clone()),
                    views,
                    bit_converter,
                    method_lookup,
                );
                let no = Self::bits(
                    &Arc::new(arguments[2].clone()),
                    views,
                    bit_converter,
                    method_lookup,
                );
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut kind
                {
                    *args = Arc::from([arguments[0].clone(), (*yes).clone(), (*no).clone()]);
                }
                Arc::new(SemanticExpression {
                    kind,
                    ty: TypeConstraint::Integer {
                        width: Self::width_of(&yes, &no),
                        signedness: Signedness::Signed,
                        evidence: value.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: value.evidence.clone(),
                })
            }
            _ if matches!(&value.ty, TypeConstraint::Float { width: 64, .. }) => {
                Arc::new(call_expr(
                    MethodKey::new(bit_converter.clone(), "DoubleToInt64Bits"),
                    "DoubleToInt64Bits",
                    vec![(**value).clone()],
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Signed,
                        evidence: value.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    &value.evidence,
                    vec![],
                ))
            }
            _ if matches!(&value.ty, TypeConstraint::Float { width: 32, .. }) => {
                Self::emit_single_to_int32_bits(value, bit_converter, method_lookup)
            }
            _ => value.clone(),
        }
    }

    fn emit_single_to_int32_bits(
        value: &Arc<SemanticExpression>,
        bit_converter: &TypeKey,
        method_lookup: Option<&dyn IMethodDeclarationLookup>,
    ) -> Arc<SemanticExpression> {
        let ev = &value.evidence;
        let int32 = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: ev.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let float32 = TypeConstraint::Float {
            width: 32,
            evidence: ev.clone(),
        };
        if method_lookup.is_none()
            || method_lookup.is_some_and(|lookup| {
                lookup.declares_method(
                    bit_converter,
                    "SingleToInt32Bits",
                    true,
                    &[Some(float32.clone())],
                )
            })
        {
            return Arc::new(call_expr(
                MethodKey::new(bit_converter.clone(), "SingleToInt32Bits"),
                "SingleToInt32Bits",
                vec![(**value).clone()],
                int32,
                ev,
                vec![float32],
            ));
        }

        // Unity .NET Standard 2.0 / .NET 4.x 缺少 BitConverter.SingleToInt32Bits，回退到全版本通用的 BitConverter.ToInt32(BitConverter.GetBytes(value), 0)。
        let byte_array = TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("mscorlib.dll", "System", "Byte[]")),
            evidence: ev.clone(),
        };
        let bytes_call = call_expr(
            MethodKey::new(bit_converter.clone(), "GetBytes"),
            "GetBytes",
            vec![(**value).clone()],
            byte_array.clone(),
            ev,
            vec![float32],
        );
        Arc::new(call_expr(
            MethodKey::new(bit_converter.clone(), "ToInt32"),
            "ToInt32",
            vec![
                bytes_call.clone(),
                SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(0),
                        written_to_register: false,
                    },
                    ty: int32.clone(),
                    evidence: ev.clone(),
                },
            ],
            int32.clone(),
            ev,
            vec![byte_array, int32],
        ))
    }

    fn is_simd_register_name(name: Option<&str>) -> bool {
        let Some(name) = name else {
            return false;
        };
        let bytes = name.as_bytes();
        bytes.len() >= 2
            && matches!(bytes[0], b'v' | b'q' | b'd' | b's' | b'h' | b'b')
            && bytes[1..].iter().all(|b| b.is_ascii_digit())
    }

    fn is_bit_pattern_integer_constant(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { .. })
            && matches!(&expression.ty, TypeConstraint::Integer { .. })
            && SemanticConstants::try_int64(expression).is_some_and(|bits| {
                bits >= 0x0080_0000 || bits <= -0x0080_0000 || bits == 0x007F_FFFF
            })
    }

    fn width_of(yes: &Arc<SemanticExpression>, no: &Arc<SemanticExpression>) -> i32 {
        if let TypeConstraint::Float { width, .. } = &yes.ty {
            *width
        } else if let TypeConstraint::Float { width, .. } = &no.ty {
            *width
        } else if let TypeConstraint::Integer { width, .. } = &yes.ty {
            *width
        } else {
            64
        }
    }
}

fn call_expr(
    method: MethodKey,
    display_name: &str,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &khymics_core::evidence::EvidenceSet,
    parameter_types: Vec<TypeConstraint>,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: Some(method),
            display_name: Arc::from(display_name),
            receiver: None,
            arguments: Arc::from(arguments),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(parameter_types),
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
        ty,
        evidence: evidence.clone(),
    }
}
