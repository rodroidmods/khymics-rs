//! Port of `Khymics.Decompiler/Semantics/SimdMaskTestFolding.cs`.
//!
//! `if (v.x < 0f || v.y < 0f)` 的 NEON 写法：每条 lane 的比较结果是全 1 / 全 0 的掩码，
//! 掩码按位或、与之后只测最低位，就是这几个比较的或、与。掩码局部只赋值一次、只被测最低位时，
//! 定义改成布尔值（还在原处求值），测试改成读它。
//! 按位掩码择零：`(~cmp(a, b)) & mask` 等价于 `cond ? mask : 0`。
//! NEON 条件符号位掩码测试收成 cond 本身。标量化 Clang 尾折叠向量循环（LV）：
//! 整数向量比较 → 截窄 → 取 lane → 位 0 测试，操作数是标量广播 / 只读段常量向量 /
//! 向量归纳变量时，按 lane 标量化为普通整数归纳变量与逐条标量比较。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::async_state_machine_graph::AsyncStateMachineGraph;
use super::inlined_accessors::InlinedAccessorPurity;
use super::known_pure_calls::KnownPureCalls;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IConstantMemoryReader;
use super::simd_byte_shuffle_folding::VectorFormatEvidence;

pub struct SimdMaskTestFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

struct VectorInductionPlan {
    local_id: i32,
    #[allow(dead_code)]
    element_bytes: i32,
    lane_count: usize,
    init_block: i32,
    init_index: usize,
    init_lanes: Vec<Arc<SemanticExpression>>,
    step_temp: Option<(i32, usize)>,
    update_block: i32,
    update_index: usize,
    step_lanes: Vec<Arc<SemanticExpression>>,
    step_operator: String,
    scalar_locals: Vec<Arc<SemanticExpression>>,
    init_evidence: EvidenceSet,
    update_evidence: EvidenceSet,
}

impl SimdMaskTestFolding {
    pub fn apply(
        method: SemanticMethod,
        memory: Option<&dyn IConstantMemoryReader>,
    ) -> SemanticMethod {
        let method = Self::scalarize_integer_compare_masks(method, memory);
        let definitions = SemanticDefinitions::collect(&method);
        let mut candidates: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut counts: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *counts.entry(*id).or_insert(0) += 1;
                    if let Some(condition) = Self::condition(value, &definitions, 0) {
                        candidates.insert(*id, condition);
                    }
                }
            }
        }
        for (id, count) in &counts {
            if *count != 1 {
                candidates.remove(id);
            }
        }

        // 还有别的读法（整颗当值用）就不是布尔。
        if !candidates.is_empty() {
            for block in &method.blocks {
                for statement in block.statements.iter() {
                    for root in SemanticExpressionWalk::roots(statement) {
                        let is_target_assign = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                            if Arc::ptr_eq(target, &root));
                        if !is_target_assign {
                            Self::visit(&root, &mut candidates);
                        }
                    }
                }
            }
        }

        let mut locals: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        if !candidates.is_empty() {
            for block in &method.blocks {
                let mut statements: Option<Vec<SemanticStatement>> = None;
                for (index, statement) in block.statements.iter().enumerate() {
                    if let SemanticStatementKind::Assign { target, value: _ } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && let Some(condition) = candidates.get(id)
                    {
                        let typed = Arc::new(SemanticExpression {
                            kind: target.kind.clone(),
                            ty: condition.ty.clone(),
                            evidence: target.evidence.clone(),
                        });
                        locals.insert(*id, typed.clone());
                        let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                        builder[index] = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: typed,
                                value: condition.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        };
                    }
                }
                if let Some(statements) = statements {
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
        }

        let intermediate = if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let current_definitions = if rewritten.is_empty() {
            definitions.clone()
        } else {
            SemanticDefinitions::collect(&intermediate)
        };
        let folded_inline = Cell::new(false);
        let mapped = SemanticExpressionMap::map_method(&intermediate, &|expression| {
            if let Some((id, positive)) = Self::tested_bit(&expression)
                && let Some(local) = locals.get(&id)
            {
                return if positive {
                    local.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("!"),
                            operand: local.clone(),
                        },
                        ty: local.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                };
            }

            if let Some(SemanticExpressionKind::Local { id, .. }) =
                Self::masked_bit(&expression).map(|masked| masked.kind.clone())
                && let Some(bool_local) = locals.get(&id)
            {
                return bool_local.clone();
            }

            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
                && matches!(operator.as_ref(), "==" | "!=")
                && SemanticConstants::try_int64(right) == Some(0)
                && let Some(inline_mask) = Self::masked_bit(left)
                && let Some(inline_bit_cond) = Self::boolean(&inline_mask, &current_definitions, 0)
            {
                folded_inline.set(true);
                return if operator.as_ref() == "!=" {
                    inline_bit_cond
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("!"),
                            operand: inline_bit_cond.clone(),
                        },
                        ty: inline_bit_cond.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                };
            }

            if let SemanticExpressionKind::RuntimeIntrinsic { .. } = &expression.kind
                && Self::masked_bit(&expression).is_some()
            {
                // NOTE(port): C# `MaskedBit(expression) is {} rawMask && Boolean(rawMask, ...) is {} inlineCondition`
                if let Some(raw_mask) = Self::masked_bit(&expression)
                    && let Some(inline_condition) =
                        Self::boolean(&raw_mask, &current_definitions, 0)
                {
                    folded_inline.set(true);
                    return inline_condition;
                }
            }

            if let Some(splat_cond) =
                Self::try_sign_bit_splat_test(&expression, &current_definitions)
            {
                folded_inline.set(true);
                return splat_cond;
            }

            if let Some(masked_select) =
                Self::try_masked_compare_select(&expression, &current_definitions)
            {
                folded_inline.set(true);
                return masked_select;
            }

            expression.clone()
        });

        let standalone_folded = Cell::new(false);
        let after_standalone = Self::fold_standalone_scalar_compares(mapped, &standalone_folded);
        if rewritten.is_empty() && !folded_inline.get() && !standalone_folded.get() {
            method
        } else {
            after_standalone
        }
    }

    fn visit(
        expression: &Arc<SemanticExpression>,
        candidates: &mut HashMap<i32, Arc<SemanticExpression>>,
    ) {
        if Self::tested_bit(expression).is_some()
            || matches!(
                Self::masked_bit(expression).map(|m| m.kind.clone()),
                Some(SemanticExpressionKind::Local { .. })
            )
        {
            return;
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            candidates.remove(id);
        }
        for child in SemanticExpressionWalk::children(expression) {
            Self::visit(&child, candidates);
        }
    }

    /// 按位掩码择零：`(~cmp(a, b)) & mask` 等价于 `cond ? mask : 0`。
    fn try_masked_compare_select(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        let mut cond = Self::try_scalar_compare_condition(left, definitions, false, 0);
        let mut mask = right.clone();
        if cond.is_none() {
            cond = Self::try_scalar_compare_condition(right, definitions, false, 0);
            mask = left.clone();
        }
        let cond = cond?;
        if !Self::is_pure_mask_operand(&mask) {
            return None;
        }

        let result_type = if matches!(
            &expression.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) {
            expression.ty.clone()
        } else if matches!(
            &mask.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) {
            mask.ty.clone()
        } else {
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        let mut typed_mask = mask.clone();
        if let SemanticExpressionKind::Constant {
            value: ConstValue::F32(_) | ConstValue::F64(_),
            ..
        } = &typed_mask.kind
            && let Some(int_mask) = SemanticConstants::try_int64(&typed_mask)
        {
            typed_mask = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I32(int_mask as i32),
                    written_to_register: false,
                },
                ty: result_type.clone(),
                evidence: typed_mask.evidence.clone(),
            });
        } else if matches!(&typed_mask.ty, TypeConstraint::Float { .. }) {
            typed_mask = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: typed_mask.clone(),
                },
                ty: result_type.clone(),
                evidence: typed_mask.evidence.clone(),
            });
        }

        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("cselect"),
                arguments: Arc::from([
                    (*cond).clone(),
                    (*typed_mask).clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I32(0),
                            written_to_register: false,
                        },
                        ty: result_type.clone(),
                        evidence: expression.evidence.clone(),
                    },
                ]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: result_type,
            evidence: expression.evidence.clone(),
        }))
    }

    fn try_scalar_compare_condition(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        negated: bool,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 8 {
            return None;
        }
        let peeled = Self::peel_mask_casts(expression);
        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind
            && let Some(defined) = definitions.get(id)
        {
            return Self::try_scalar_compare_condition(defined, definitions, negated, depth + 1);
        }
        if matches!(&peeled.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "~")
        {
            if let SemanticExpressionKind::Unary { operand, .. } = &peeled.kind {
                return Self::try_scalar_compare_condition(
                    operand,
                    definitions,
                    !negated,
                    depth + 1,
                );
            }
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
        else {
            return None;
        };
        let evidence = &peeled.evidence;

        let mut cond: Option<Arc<SemanticExpression>> = None;
        if let Some(float_rel) = Self::relation(name) {
            if arguments.len() == 1 && Self::is_scalar_compare_operand(&arguments[0]) {
                cond = Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(float_rel),
                        left: Arc::new(arguments[0].clone()),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::F32(0.0),
                                written_to_register: false,
                            },
                            ty: TypeConstraint::Float {
                                width: 32,
                                evidence: evidence.clone(),
                            },
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: Self::bool_type(evidence),
                    evidence: evidence.clone(),
                }));
            } else if arguments.len() == 2
                && Self::is_scalar_compare_operand(&arguments[0])
                && Self::is_scalar_compare_operand(&arguments[1])
            {
                cond = Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(float_rel),
                        left: Self::decode_float_constant(
                            &Arc::new(arguments[0].clone()),
                            &arguments[1].ty,
                        ),
                        right: Self::decode_float_constant(
                            &Arc::new(arguments[1].clone()),
                            &arguments[0].ty,
                        ),
                    },
                    ty: Self::bool_type(evidence),
                    evidence: evidence.clone(),
                }));
            }
        } else if let Some((int_op, unsigned, compare_zero)) = Self::integer_vector_relation(name) {
            if arguments.len() == 1
                && (compare_zero || matches!(int_op, ">=" | ">" | "=="))
                && Self::is_scalar_compare_operand(&arguments[0])
            {
                let lhs = Arc::new(arguments[0].clone());
                if int_op == "==" && matches!(&lhs.ty, TypeConstraint::Integer { width: 1, .. }) {
                    cond = Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("!"),
                            operand: lhs,
                        },
                        ty: Self::bool_type(evidence),
                        evidence: evidence.clone(),
                    }));
                } else {
                    let zero_ty = if matches!(&lhs.ty, TypeConstraint::Integer { .. }) {
                        lhs.ty.clone()
                    } else {
                        TypeConstraint::Integer {
                            width: 32,
                            signedness: if unsigned {
                                Signedness::Unsigned
                            } else {
                                Signedness::Signed
                            },
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        }
                    };
                    cond = Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from(int_op),
                            left: lhs,
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I32(0),
                                    written_to_register: false,
                                },
                                ty: zero_ty,
                                evidence: evidence.clone(),
                            }),
                        },
                        ty: Self::bool_type(evidence),
                        evidence: evidence.clone(),
                    }));
                }
            } else if arguments.len() >= 2
                && Self::is_scalar_compare_operand(&arguments[0])
                && Self::is_scalar_compare_operand(&arguments[1])
            {
                let mut lhs = Arc::new(arguments[0].clone());
                let mut rhs = Arc::new(arguments[1].clone());
                if int_op == "=="
                    && matches!(&lhs.ty, TypeConstraint::Integer { width: 1, .. })
                    && Self::is_numeric_zero(&rhs)
                {
                    cond = Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("!"),
                            operand: lhs.clone(),
                        },
                        ty: Self::bool_type(evidence),
                        evidence: evidence.clone(),
                    }));
                } else if int_op == "=="
                    && matches!(&rhs.ty, TypeConstraint::Integer { width: 1, .. })
                    && Self::is_numeric_zero(&lhs)
                {
                    cond = Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("!"),
                            operand: rhs.clone(),
                        },
                        ty: Self::bool_type(evidence),
                        evidence: evidence.clone(),
                    }));
                } else if int_op == "&!=0" {
                    let masked = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("&"),
                            left: lhs.clone(),
                            right: rhs.clone(),
                        },
                        ty: lhs.ty.clone(),
                        evidence: evidence.clone(),
                    });
                    cond = Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("!="),
                            left: masked,
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I32(0),
                                    written_to_register: false,
                                },
                                ty: lhs.ty.clone(),
                                evidence: evidence.clone(),
                            }),
                        },
                        ty: Self::bool_type(evidence),
                        evidence: evidence.clone(),
                    }));
                } else {
                    if unsigned && matches!(int_op, ">" | ">=" | "<" | "<=") {
                        let width = if matches!(&lhs.ty, TypeConstraint::Integer { width: 64, .. })
                            || matches!(&rhs.ty, TypeConstraint::Integer { width: 64, .. })
                        {
                            64
                        } else {
                            32
                        };
                        let unsigned_type = TypeConstraint::Integer {
                            width,
                            signedness: Signedness::Unsigned,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        };
                        lhs = Self::ensure_unsigned_compare_operand(&lhs, &unsigned_type);
                        rhs = Self::ensure_unsigned_compare_operand(&rhs, &unsigned_type);
                    }
                    cond = Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from(int_op),
                            left: lhs,
                            right: rhs,
                        },
                        ty: Self::bool_type(evidence),
                        evidence: evidence.clone(),
                    }));
                }
            }
        }

        let cond = cond?;
        Some(if negated {
            Self::negate_boolean(&cond, evidence)
        } else {
            cond
        })
    }

    fn ensure_unsigned_compare_operand(
        operand: &Arc<SemanticExpression>,
        unsigned_type: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        if matches!(&operand.ty, TypeConstraint::Integer { signedness: Signedness::Unsigned, width, .. }
            if *width == match unsigned_type { TypeConstraint::Integer { width, .. } => *width, _ => 0 })
        {
            return operand.clone();
        }
        if matches!(&operand.kind, SemanticExpressionKind::Constant { .. })
            && let Some(raw) = SemanticConstants::try_int64(operand)
        {
            let unsigned_width = match unsigned_type {
                TypeConstraint::Integer { width, .. } => *width,
                _ => 32,
            };
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: if unsigned_width <= 32 {
                        ConstValue::U32(raw as u32)
                    } else {
                        ConstValue::U64(raw as u64)
                    },
                    written_to_register: false,
                },
                ty: unsigned_type.clone(),
                evidence: operand.evidence.clone(),
            });
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: operand.clone(),
            },
            ty: unsigned_type.clone(),
            evidence: operand.evidence.clone(),
        })
    }

    fn is_scalar_compare_operand(operand: &SemanticExpression) -> bool {
        let type_ok = matches!(&operand.ty, TypeConstraint::Float { width: 32 | 64, .. })
            || matches!(&operand.ty, TypeConstraint::Integer { width, .. } if *width <= 64)
            || matches!(&operand.ty, TypeConstraint::Enum { .. });
        type_ok
            && !matches!(&operand.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.compound_part" | "insert.compound_part" | "arm64.ushll" | "arm64.sshll" | "arm64.xtn" | "arm64.xtn2"))
            && Self::is_pure_mask_operand(&Arc::new(operand.clone()))
    }

    /// 独立标量比较掩码：未被向量归约消费且操作数均为精确标量的比较，按架构语义等价于 `(a <op> b) ? -1 : 0`。
    fn fold_standalone_scalar_compares(
        method: SemanticMethod,
        folded: &Cell<bool>,
    ) -> SemanticMethod {
        let mut vector_consumed: Vec<Arc<SemanticExpression>> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if matches!(name.as_ref(), "arm64.uminv" | "arm64.umaxv" | "arm64.xtn" | "arm64.xtn2" | "arm64.cmlt" | "arm64.shl" | "insert.compound_part" | "load.compound_part"))
                    {
                        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expr.kind
                        else {
                            unreachable!()
                        };
                        for argument in arguments.iter() {
                            for child in
                                SemanticExpressionWalk::all(Some(&Arc::new(argument.clone())))
                            {
                                vector_consumed.push(child);
                            }
                        }
                    }
                }
            }
        }

        let defs = SemanticDefinitions::collect(&method);
        let changed = Cell::new(false);
        let mapped = SemanticExpressionMap::map_method(&method, &|expr| {
            let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expr.kind else {
                return expr.clone();
            };
            let ty = &expr.ty;
            let evidence = &expr.evidence;
            if vector_consumed
                .iter()
                .any(|consumed| Arc::ptr_eq(consumed, &expr))
                || (Self::relation(name).is_none() && Self::integer_vector_relation(name).is_none())
            {
                return expr.clone();
            }
            let type_ok = match ty {
                TypeConstraint::Integer { width, .. } => *width <= 64,
                TypeConstraint::Unknown { .. } => true,
                _ => false,
            };
            if !type_ok {
                return expr.clone();
            }
            let Some(cond) = Self::try_scalar_compare_condition(&expr, &defs, false, 0) else {
                return expr.clone();
            };
            changed.set(true);
            let out_type = match ty {
                TypeConstraint::Integer { .. } => ty.clone(),
                _ => TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
            };
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("cselect"),
                    arguments: Arc::from([
                        (*cond).clone(),
                        SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(-1),
                                written_to_register: false,
                            },
                            ty: out_type.clone(),
                            evidence: evidence.clone(),
                        },
                        SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I32(0),
                                written_to_register: false,
                            },
                            ty: out_type.clone(),
                            evidence: evidence.clone(),
                        },
                    ]),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                    argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: out_type,
                evidence: evidence.clone(),
            })
        });
        if changed.get() {
            folded.set(true);
            mapped
        } else {
            method
        }
    }

    fn peel_mask_casts(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        while matches!(&current.kind, SemanticExpressionKind::Unary { operator, .. }
            if matches!(operator.as_ref(), "cast" | "zero_extend" | "sign_extend" | "truncate" | "uint_convert" | "int_convert" | "float_convert" | "bit_cast"))
        {
            current = match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                _ => unreachable!(),
            };
        }
        current
    }

    /// NEON 条件符号位掩码测试：布尔值广播并左移到 lane 最高位后，其 `< 0` / `!= 0` 等价于 cond。
    fn try_sign_bit_splat_test(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | ">=" | ">" | "<=" | "==" | "!=") {
            return None;
        }
        let (part_expr, positive) = if SemanticConstants::try_int64(right) == Some(0) {
            let positive = match operator.as_ref() {
                "<" | "!=" => true,
                ">=" | "==" => false,
                _ => return None,
            };
            (Self::peel_mask_casts(left), positive)
        } else if SemanticConstants::try_int64(left) == Some(0) {
            let positive = match operator.as_ref() {
                ">" | "!=" => true,
                "<=" | "==" => false,
                _ => return None,
            };
            (Self::peel_mask_casts(right), positive)
        } else {
            return None;
        };

        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &part_expr.kind
        else {
            return None;
        };
        let part_ty = &part_expr.ty;
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return None;
        }
        let lane = SemanticConstants::try_int64(&arguments[1])?;
        if lane < 0 {
            return None;
        }
        if matches!(operator.as_ref(), "<" | ">=" | ">" | "<=")
            && matches!(
                part_ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            )
        {
            return None;
        }
        let lane_bits = if *access_width > 0 {
            *access_width * 8
        } else if matches!(
            part_ty,
            TypeConstraint::Integer {
                width: 8 | 16 | 32 | 64,
                ..
            }
        ) {
            match part_ty {
                TypeConstraint::Integer { width, .. } => *width,
                _ => unreachable!(),
            }
        } else {
            32
        };

        let chase_local = |node: &Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            let mut cur = Self::peel_mask_casts(node);
            for _step in 0..4 {
                if let SemanticExpressionKind::Local { id, .. } = &cur.kind
                    && let Some(def) = definitions.get(id)
                {
                    cur = Self::peel_mask_casts(def);
                    continue;
                }
                break;
            }
            cur
        };

        let shifted = chase_local(&Arc::new(arguments[0].clone()));
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: shift_name,
            arguments: shift_args,
            ..
        } = &shifted.kind
        else {
            return None;
        };
        if shift_name.as_ref() != "arm64.shl"
            || shift_args.len() != 2
            || SemanticConstants::try_int64(&shift_args[1]) != Some((lane_bits - 1) as i64)
        {
            return None;
        }
        let splat = chase_local(&Arc::new(shift_args[0].clone()));
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: splat_name,
            arguments: splat_args,
            ..
        } = &splat.kind
        else {
            return None;
        };
        if !matches!(splat_name.as_ref(), "arm64.lane_splat" | "arm64.dup") || splat_args.len() != 1
        {
            return None;
        }
        let scalar = chase_local(&Arc::new(splat_args[0].clone()));
        let is_bool = matches!(&scalar.ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(&scalar.kind, SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"))
            || matches!(&scalar.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!");
        if !is_bool || !Self::is_pure_mask_operand(&scalar) {
            return None;
        }
        Some(if positive {
            scalar
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: scalar,
                },
                ty: Self::bool_type(&expression.evidence),
                evidence: expression.evidence.clone(),
            })
        })
    }

    /// `(x & 1)` 或 `(1 & x)`：提取被测最低位的掩码表达式。
    fn masked_bit(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let peeled = Self::peel_mask_casts(expression);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        if SemanticConstants::try_int64(right) == Some(1) {
            return Some(Self::peel_mask_casts(left));
        }
        if SemanticConstants::try_int64(left) == Some(1) {
            return Some(Self::peel_mask_casts(right));
        }
        None
    }

    /// `(x & 1) != 0` / `(1 & x) == 0`：x 和测到 1 是真还是假。
    fn tested_bit(expression: &Arc<SemanticExpression>) -> Option<(i32, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let masked = Self::masked_bit(left)?;
        let SemanticExpressionKind::Local { id, .. } = &masked.kind else {
            return None;
        };
        (SemanticConstants::try_int64(right) == Some(0)).then_some((*id, operator.as_ref() == "!="))
    }

    /// 掩码式子对应的布尔式子：比较，以及比较之间的按位或、与，或 NEON 跨 lane 规约。
    fn condition(
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let peeled = Self::peel_mask_casts(value);
        if (matches!(&peeled.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "|" | "&"))
            || matches!(&peeled.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "arm64.uminv" | "arm64.umaxv" | "insert.compound_part")))
            && Self::boolean(value, definitions, depth).is_some()
        {
            return Self::boolean(value, definitions, depth);
        }
        None
    }

    fn boolean(
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 24 {
            return None;
        }
        let peeled = Self::peel_mask_casts(value);
        let evidence = peeled.evidence.clone();

        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind
            && let Some(defined) = definitions.get(id)
            && Self::is_pure_mask_source(defined)
        {
            return Self::boolean(defined, definitions, depth + 1);
        }

        if let SemanticExpressionKind::Unary { operator, operand } = &peeled.kind
            && operator.as_ref() == "~"
        {
            let inner = Self::boolean(operand, definitions, depth + 1)?;
            return Some(Self::negate_boolean(&inner, &evidence));
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && operator.as_ref() == "|"
        {
            if Self::is_numeric_zero(right)
                && let Some(non_zero_left) = Self::boolean(left, definitions, depth + 1)
            {
                return Some(non_zero_left);
            }
            if Self::is_numeric_zero(left)
                && let Some(non_zero_right) = Self::boolean(right, definitions, depth + 1)
            {
                return Some(non_zero_right);
            }
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && matches!(operator.as_ref(), "|" | "&")
        {
            let left_bool = Self::boolean(left, definitions, depth + 1)?;
            let right_bool = Self::boolean(right, definitions, depth + 1)?;
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(if operator.as_ref() == "|" { "||" } else { "&&" }),
                    left: left_bool,
                    right: right_bool,
                },
                ty: Self::bool_type(&evidence),
                evidence: evidence.clone(),
            }));
        }

        // 按 lane 写入向量后只测试最低位：写非 0 lane 绝不影响 bit 0，写 lane 0 则 bit 0 完全等于被写入的比较掩码。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
            && name.as_ref() == "insert.compound_part"
            && arguments.len() == 3
        {
            let lane = SemanticConstants::try_int64(&arguments[1])?;
            if lane < 0 {
                return None;
            }
            let source = if lane == 0 {
                &arguments[2]
            } else {
                &arguments[0]
            };
            return Self::boolean(&Arc::new(source.clone()), definitions, depth + 1);
        }

        // ARM64 NEON 跨 lane 布尔规约：uminv 是逻辑与，umaxv 是逻辑或。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
            && matches!(name.as_ref(), "arm64.uminv" | "arm64.umaxv")
            && !arguments.is_empty()
        {
            let lanes = Self::extract_vector_mask_lanes(
                &Arc::new(arguments[0].clone()),
                definitions,
                depth + 1,
            )?;
            if lanes.len() < 2 {
                return None;
            }
            let op = if name.as_ref() == "arm64.uminv" {
                "&&"
            } else {
                "||"
            };
            let mut combined = lanes[0].clone();
            for lane_bool in lanes.iter().skip(1) {
                combined = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(op),
                        left: combined,
                        right: lane_bool.clone(),
                    },
                    ty: Self::bool_type(&evidence),
                    evidence: evidence.clone(),
                });
            }
            return Some(combined);
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
            && let Some(relation) = Self::relation(name)
        {
            if arguments.len() == 1 && Self::is_pure_mask_operand(&Arc::new(arguments[0].clone())) {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(relation),
                        left: Arc::new(arguments[0].clone()),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::F32(0.0),
                                written_to_register: false,
                            },
                            ty: TypeConstraint::Float {
                                width: 32,
                                evidence: evidence.clone(),
                            },
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: Self::bool_type(&evidence),
                    evidence: evidence.clone(),
                }));
            }
            if arguments.len() == 2
                && Self::is_pure_mask_operand(&Arc::new(arguments[0].clone()))
                && Self::is_pure_mask_operand(&Arc::new(arguments[1].clone()))
            {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(relation),
                        left: Self::decode_float_constant(
                            &Arc::new(arguments[0].clone()),
                            &arguments[1].ty,
                        ),
                        right: Self::decode_float_constant(
                            &Arc::new(arguments[1].clone()),
                            &arguments[0].ty,
                        ),
                    },
                    ty: Self::bool_type(&evidence),
                    evidence: evidence.clone(),
                }));
            }
        }
        None
    }

    /// 从 NEON 掩码向量表达式中按 lane 提取各标量布尔比较。
    fn extract_vector_mask_lanes(
        vector: &Arc<SemanticExpression>,
        definitions: &Definitions,
        depth: i32,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        if depth > 24 {
            return None;
        }
        let current = Self::peel_mask_casts(vector);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(defined) = definitions.get(id)
        {
            return Self::extract_vector_mask_lanes(defined, definitions, depth + 1);
        }

        // `cmlt(shl(x, k), 0)` 是把掩码符号扩展为全 1 / 全 0 lane 的标准降层形。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "arm64.cmlt"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
        {
            let mut inner_shifted = Self::peel_mask_casts(&Arc::new(arguments[0].clone()));
            if let SemanticExpressionKind::Local { id, .. } = &inner_shifted.kind
                && let Some(shift_def) = definitions.get(id)
            {
                inner_shifted = Self::peel_mask_casts(shift_def);
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name: shift_name,
                arguments: shift_args,
                ..
            } = &inner_shifted.kind
                && shift_name.as_ref() == "arm64.shl"
                && !shift_args.is_empty()
            {
                return Self::extract_vector_mask_lanes(
                    &Arc::new(shift_args[0].clone()),
                    definitions,
                    depth + 1,
                );
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "arm64.xtn"
            && !arguments.is_empty()
        {
            return Self::extract_vector_mask_lanes(
                &Arc::new(arguments[0].clone()),
                definitions,
                depth + 1,
            );
        }

        let mut by_lane: std::collections::BTreeMap<i32, Arc<SemanticExpression>> =
            std::collections::BTreeMap::new();
        let mut cursor = current.clone();
        for _step in 0..16 {
            cursor = Self::peel_mask_casts(&cursor);
            if let SemanticExpressionKind::Local { id, .. } = &cursor.kind
                && let Some(cur_def) = definitions.get(id)
            {
                cursor = Self::peel_mask_casts(cur_def);
            }
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &cursor.kind
            else {
                break;
            };
            if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
                break;
            }
            let Some(lane_index) = SemanticConstants::try_int64(&arguments[1]) else {
                break;
            };
            if !(0..16).contains(&lane_index) {
                break;
            }
            if !by_lane.contains_key(&(lane_index as i32)) {
                let lane_bool =
                    Self::boolean(&Arc::new(arguments[2].clone()), definitions, depth + 1)?;
                by_lane.insert(lane_index as i32, lane_bool);
            }
            cursor = Arc::new(arguments[0].clone());
        }

        if by_lane.len() < 2 {
            return None;
        }

        // 基底必须是零常量（0 / 0.0 / 0f）或 Default，并且槽位是完整连续的 0..N-1。
        let is_zero_seed = matches!(&cursor.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
            || matches!(&cursor.kind, SemanticExpressionKind::Constant { value, .. }
                if matches!(value, ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U64(0) | ConstValue::F32(0.0) | ConstValue::F64(0.0)));
        if !is_zero_seed {
            return None;
        }

        let mut result: Vec<Arc<SemanticExpression>> = Vec::new();
        for i in 0..by_lane.len() as i32 {
            result.push(by_lane.get(&i)?.clone());
        }
        Some(result)
    }

    fn is_pure_mask_operand(expression: &Arc<SemanticExpression>) -> bool {
        if AsyncStateMachineGraph::is_side_effect_free(expression) {
            return true;
        }
        let SemanticExpressionKind::Call {
            arguments,
            receiver: Some(receiver),
            ..
        } = &expression.kind
        else {
            return false;
        };
        arguments.is_empty()
            && (KnownPureCalls::is_pure_value_getter(expression)
                || InlinedAccessorPurity::is_pure_load(expression))
            && Self::is_pure_mask_operand(receiver)
    }

    fn is_pure_mask_source(expression: &Arc<SemanticExpression>) -> bool {
        let peeled = Self::peel_mask_casts(expression);
        match &peeled.kind {
            SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "~" => {
                Self::is_pure_mask_source(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "|" | "&") => {
                Self::is_pure_mask_source(left) && Self::is_pure_mask_source(right)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.uminv"
                    | "arm64.umaxv"
                    | "arm64.cmlt"
                    | "arm64.shl"
                    | "arm64.xtn"
                    | "insert.compound_part"
            ) =>
            {
                arguments
                    .iter()
                    .all(|arg| Self::is_pure_mask_source(&Arc::new(arg.clone())))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::relation(name).is_some() => arguments
                .iter()
                .all(|arg| Self::is_pure_mask_operand(&Arc::new(arg.clone()))),
            _ => Self::is_pure_mask_operand(&peeled),
        }
    }

    /// 按位取反的全 1 / 全 0 掩码的 IEEE-754 NaN 精确逻辑取反。
    fn negate_boolean(
        condition: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                operand.clone()
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "==" => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("!="),
                    left: left.clone(),
                    right: right.clone(),
                },
                ty: condition.ty.clone(),
                evidence: condition.evidence.clone(),
            }),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "!=" => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("=="),
                    left: left.clone(),
                    right: right.clone(),
                },
                ty: condition.ty.clone(),
                evidence: condition.evidence.clone(),
            }),
            _ => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: condition.clone(),
                },
                ty: Self::bool_type(evidence),
                evidence: evidence.clone(),
            }),
        }
    }

    fn is_numeric_zero(expression: &Arc<SemanticExpression>) -> bool {
        let peeled = Self::peel_mask_casts(expression);
        match &peeled.kind {
            SemanticExpressionKind::Constant { value, .. } => matches!(
                value,
                ConstValue::I32(0)
                    | ConstValue::U32(0)
                    | ConstValue::I64(0)
                    | ConstValue::U64(0)
                    | ConstValue::F32(0.0)
                    | ConstValue::F64(0.0)
            ),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && !arguments.is_empty() => {
                Self::is_numeric_zero(&Arc::new(arguments[0].clone()))
            }
            _ => false,
        }
    }

    /// NEON 浮点比较里由常量池 / mov 传入的整数位型常数按对侧浮点宽度还原为 IEEE-754 浮点字面量。
    fn decode_float_constant(
        operand: &Arc<SemanticExpression>,
        peer_type: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Constant { value, .. } = &operand.kind else {
            return operand.clone();
        };
        if matches!(value, ConstValue::F32(_) | ConstValue::F64(_)) {
            return operand.clone();
        }
        let Some(raw) = SemanticConstants::try_int64_value(value) else {
            return operand.clone();
        };
        if let TypeConstraint::Float { width: 32, .. } = peer_type {
            let single = f32::from_bits(raw as u32);
            if single.is_finite() {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::F32(single),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Float {
                        width: 32,
                        evidence: operand.evidence.clone(),
                    },
                    evidence: operand.evidence.clone(),
                });
            }
        } else if let TypeConstraint::Float { width: 64, .. } = peer_type {
            let wide = f64::from_bits(raw as u64);
            if wide.is_finite() {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::F64(wide),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Float {
                        width: 64,
                        evidence: operand.evidence.clone(),
                    },
                    evidence: operand.evidence.clone(),
                });
            }
        }
        operand.clone()
    }

    fn bool_type(evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    fn relation(name: &str) -> Option<&'static str> {
        match name {
            "arm64.fcmgt" => Some(">"),
            "arm64.fcmge" => Some(">="),
            "arm64.fcmlt" => Some("<"),
            "arm64.fcmle" => Some("<="),
            "arm64.fcmeq" => Some("=="),
            _ => None,
        }
    }

    fn integer_vector_relation(name: &str) -> Option<(&'static str, bool, bool)> {
        match name {
            "arm64.cmhs" => Some((">=", true, false)),
            "arm64.cmhi" => Some((">", true, false)),
            "arm64.cmge" => Some((">=", false, false)),
            "arm64.cmgt" => Some((">", false, false)),
            "arm64.cmle" => Some(("<=", false, true)),
            "arm64.cmlt" => Some(("<", false, true)),
            "arm64.cmeq" => Some(("==", false, false)),
            "arm64.cmtst" => Some(("&!=0", true, false)),
            _ => None,
        }
    }

    /// 标量化 Clang 尾折叠向量循环（AArch64 LV）。
    fn scalarize_integer_compare_masks(
        method: SemanticMethod,
        memory: Option<&dyn IConstantMemoryReader>,
    ) -> SemanticMethod {
        let has_int_compare =
            method.blocks.iter().any(|block| {
                block.statements.iter().any(|statement| {
                    SemanticExpressionWalk::all_statement(statement).iter().any(|expr| {
                    matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if Self::integer_vector_relation(name).is_some())
                })
                })
            });
        if !has_int_compare {
            return method;
        }

        let definitions = SemanticDefinitions::collect(&method);
        // writes: local id -> Vec<(block, index, statement)>
        let mut writes: HashMap<i32, Vec<(i32, usize, SemanticStatement)>> = HashMap::new();
        let mut max_local: i32 = -1;
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    writes
                        .entry(*id)
                        .or_default()
                        .push((block.id, index, statement.clone()));
                }
                for local in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                        max_local = max_local.max(*id);
                    }
                }
            }
        }
        let mut next_local = max_local + 1;

        // 1. 找出所有位 0 掩码测试，追穿 xtn/xtn2/load.compound_part 找到对应比较与 lane。
        struct MaskTest {
            target: Arc<SemanticExpression>,
            negate: bool,
            compare: Arc<SemanticExpression>,
            lane: i32,
            element_bytes: i32,
            lane_count: i32,
        }
        let mut mask_tests: Vec<MaskTest> = Vec::new();
        let mut compare_exprs: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut required_inductions: HashMap<i32, (i32, i32, bool)> = HashMap::new();

        fn note_operand_inductions(
            compare: &Arc<SemanticExpression>,
            element_bytes: i32,
            lane_count: i32,
            writes: &HashMap<i32, Vec<(i32, usize, SemanticStatement)>>,
            required: &mut HashMap<i32, (i32, i32, bool)>,
        ) {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &compare.kind
            else {
                return;
            };
            let Some((_, unsigned, _)) = SimdMaskTestFolding::integer_vector_relation(name) else {
                return;
            };
            for argument in arguments.iter() {
                let candidate_id: Option<i32> = match &argument.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(id.clone()),
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name: part_name,
                        arguments: part_args,
                        ..
                    } if part_name.as_ref() == "load.compound_part"
                        && !part_args.is_empty()
                        && matches!(
                            &part_args[0].kind,
                            SemanticExpressionKind::Local { id: _, .. }
                        ) =>
                    {
                        match &part_args[0].kind {
                            SemanticExpressionKind::Local { id, .. } => Some(*id),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(candidate_id) = candidate_id
                    && writes
                        .get(&candidate_id)
                        .is_some_and(|list| list.len() == 2)
                {
                    required
                        .entry(candidate_id)
                        .or_insert((element_bytes, lane_count, unsigned));
                }
            }
        }

        fn scan_expr(
            expression: &Arc<SemanticExpression>,
            definitions: &Definitions,
            writes: &HashMap<i32, Vec<(i32, usize, SemanticStatement)>>,
            mask_tests: &mut Vec<MaskTest>,
            compare_exprs: &mut Vec<Arc<SemanticExpression>>,
            required: &mut HashMap<i32, (i32, i32, bool)>,
        ) {
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
                && matches!(operator.as_ref(), "==" | "!=")
                && SemanticConstants::try_int64(right) == Some(0)
                && let Some(masked) = SimdMaskTestFolding::masked_bit(left)
                && let Some((found_compare, lane, elem_bytes, lane_count)) =
                    SimdMaskTestFolding::try_trace_compare_lane(&masked, 0, definitions, 0)
            {
                mask_tests.push(MaskTest {
                    target: expression.clone(),
                    negate: operator.as_ref() == "==",
                    compare: found_compare.clone(),
                    lane,
                    element_bytes: elem_bytes,
                    lane_count,
                });
                compare_exprs.push(found_compare);
                note_operand_inductions(
                    &mask_tests.last().expect("just pushed").compare.clone(),
                    elem_bytes,
                    lane_count,
                    writes,
                    required,
                );
                return;
            }

            if let Some(bare_masked) = SimdMaskTestFolding::masked_bit(expression)
                && let Some((bare_compare, bare_lane, bare_elem, bare_count)) =
                    SimdMaskTestFolding::try_trace_compare_lane(&bare_masked, 0, definitions, 0)
            {
                mask_tests.push(MaskTest {
                    target: expression.clone(),
                    negate: false,
                    compare: bare_compare.clone(),
                    lane: bare_lane,
                    element_bytes: bare_elem,
                    lane_count: bare_count,
                });
                compare_exprs.push(bare_compare);
                note_operand_inductions(
                    &mask_tests.last().expect("just pushed").compare.clone(),
                    bare_elem,
                    bare_count,
                    writes,
                    required,
                );
                return;
            }

            for child in SemanticExpressionWalk::children(expression) {
                scan_expr(
                    &child,
                    definitions,
                    writes,
                    mask_tests,
                    compare_exprs,
                    required,
                );
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                for root in SemanticExpressionWalk::roots(statement) {
                    scan_expr(
                        &root,
                        &definitions,
                        &writes,
                        &mut mask_tests,
                        &mut compare_exprs,
                        &mut required_inductions,
                    );
                }
            }
        }

        if mask_tests.is_empty() {
            return method;
        }

        // 2. 为需要的向量归纳局部建标量化方案，并验证每个归纳局部除初始化、步进与已解析比较外没有其它用法。
        let mut induction_plans: HashMap<i32, VectorInductionPlan> = HashMap::new();
        for (local_id, (elem_bytes, lane_count, unsigned)) in &required_inductions {
            let Some(plan) = Self::build_induction_plan(
                *local_id,
                *elem_bytes,
                *lane_count,
                *unsigned,
                &writes,
                &definitions,
                memory,
                &mut next_local,
            ) else {
                continue;
            };
            if Self::induction_used_only_by_compares(&method, &plan, &compare_exprs) {
                induction_plans.insert(*local_id, plan);
            }
        }

        // 3. 把每个可解的掩码测试改写成精确的标量布尔比较。
        let mut expr_replacements: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> =
            Vec::new();
        let mut used_induction_ids: HashSet<i32> = HashSet::new();
        for test in &mask_tests {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name: compare_name,
                arguments: compare_args,
                ..
            } = &test.compare.kind
            else {
                continue;
            };
            let compare_evidence = &test.compare.evidence;
            let Some((op, unsigned, compare_zero)) = Self::integer_vector_relation(compare_name)
            else {
                continue;
            };
            let elem_type = TypeConstraint::Integer {
                width: test.element_bytes * 8,
                signedness: if unsigned {
                    Signedness::Unsigned
                } else {
                    Signedness::Signed
                },
                evidence: compare_evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            };
            let mut touched: Vec<i32> = Vec::new();
            let mut condition: Option<Arc<SemanticExpression>> = None;
            if compare_args.len() == 1 && (compare_zero || matches!(op, ">=" | ">" | "==")) {
                if let Some(lhs) = Self::evaluate_vector_lane(
                    &Arc::new(compare_args[0].clone()),
                    test.lane,
                    test.element_bytes,
                    test.lane_count,
                    &elem_type,
                    &definitions,
                    memory,
                    &induction_plans,
                    &mut touched,
                    0,
                ) {
                    condition = Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from(op),
                            left: Self::cast_lane(&lhs, &elem_type),
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(0),
                                    written_to_register: false,
                                },
                                ty: elem_type.clone(),
                                evidence: compare_evidence.clone(),
                            }),
                        },
                        ty: Self::bool_type(compare_evidence),
                        evidence: compare_evidence.clone(),
                    }));
                }
            } else if compare_args.len() >= 2 {
                if let (Some(lhs), Some(rhs)) = (
                    Self::evaluate_vector_lane(
                        &Arc::new(compare_args[0].clone()),
                        test.lane,
                        test.element_bytes,
                        test.lane_count,
                        &elem_type,
                        &definitions,
                        memory,
                        &induction_plans,
                        &mut touched,
                        0,
                    ),
                    Self::evaluate_vector_lane(
                        &Arc::new(compare_args[1].clone()),
                        test.lane,
                        test.element_bytes,
                        test.lane_count,
                        &elem_type,
                        &definitions,
                        memory,
                        &induction_plans,
                        &mut touched,
                        0,
                    ),
                ) {
                    if op == "&!=0" {
                        let masked = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from("&"),
                                left: Self::cast_lane(&lhs, &elem_type),
                                right: Self::cast_lane(&rhs, &elem_type),
                            },
                            ty: elem_type.clone(),
                            evidence: compare_evidence.clone(),
                        });
                        condition = Some(Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from("!="),
                                left: masked,
                                right: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::I64(0),
                                        written_to_register: false,
                                    },
                                    ty: elem_type.clone(),
                                    evidence: compare_evidence.clone(),
                                }),
                            },
                            ty: Self::bool_type(compare_evidence),
                            evidence: compare_evidence.clone(),
                        }));
                    } else {
                        condition = Some(Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from(op),
                                left: Self::cast_lane(&lhs, &elem_type),
                                right: Self::cast_lane(&rhs, &elem_type),
                            },
                            ty: Self::bool_type(compare_evidence),
                            evidence: compare_evidence.clone(),
                        }));
                    }
                }
            }

            let mut condition = match condition {
                Some(condition) => condition,
                None => continue,
            };
            if test.negate {
                condition = Self::negate_condition(&condition);
            }
            expr_replacements.push((test.target.clone(), condition));
            used_induction_ids.extend(touched.iter().copied());
        }

        if expr_replacements.is_empty() {
            return method;
        }

        // 4. 应用归纳变量拆分与条件改写。
        let mut statement_replacements: HashMap<(i32, usize), Vec<SemanticStatement>> =
            HashMap::new();
        for id in &used_induction_ids {
            let Some(plan) = induction_plans.get(id) else {
                continue;
            };
            statement_replacements.insert(
                (plan.init_block, plan.init_index),
                (0..plan.lane_count)
                    .map(|i| SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: plan.scalar_locals[i].clone(),
                            value: plan.init_lanes[i].clone(),
                        },
                        evidence: plan.init_evidence.clone(),
                    })
                    .collect(),
            );
            if let Some((step_block, step_index)) = plan.step_temp {
                statement_replacements.insert((step_block, step_index), Vec::new());
            }
            statement_replacements.insert(
                (plan.update_block, plan.update_index),
                (0..plan.lane_count)
                    .map(|i| SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: plan.scalar_locals[i].clone(),
                            value: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from(plan.step_operator.as_str()),
                                    left: plan.scalar_locals[i].clone(),
                                    right: plan.step_lanes[i].clone(),
                                },
                                ty: plan.scalar_locals[i].ty.clone(),
                                evidence: plan.update_evidence.clone(),
                            }),
                        },
                        evidence: plan.update_evidence.clone(),
                    })
                    .collect(),
            );
        }

        let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some(replaced) = statement_replacements.get(&(block.id, index)) {
                    changed = true;
                    statements.extend(replaced.iter().cloned());
                    continue;
                }
                let mapped =
                    SemanticExpressionMap::map_statement(
                        statement,
                        &|expr| match expr_replacements.iter().find(|(target, _)| {
                            SemanticDefinitions::structurally_equal(target, &expr)
                        }) {
                            Some((_, replacement)) => replacement.clone(),
                            None => expr.clone(),
                        },
                    );
                if mapped != *statement {
                    changed = true;
                }
                statements.push(mapped);
            }
            if changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        let result = if rewritten_blocks.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten_blocks)
        };
        Self::drop_dead_vector_temps(result)
    }

    fn drop_dead_vector_temps(mut current: SemanticMethod) -> SemanticMethod {
        for _round in 0..6 {
            let mut read_ids: HashSet<i32> = HashSet::new();
            for block in &current.blocks {
                for stmt in block.statements.iter() {
                    let nodes: Vec<Arc<SemanticExpression>> = match &stmt.kind {
                        SemanticStatementKind::Assign { target, value }
                            if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                        {
                            SemanticExpressionWalk::all(Some(value))
                        }
                        _ => SemanticExpressionWalk::all_statement(stmt),
                    };
                    for local in nodes.iter().filter_map(|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    }) {
                        read_ids.insert(local);
                    }
                }
            }

            let mut cleaned: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in &current.blocks {
                let mut kept: Vec<SemanticStatement> = Vec::new();
                let mut changed = false;
                for stmt in block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && !read_ids.contains(id)
                        && Self::is_pure_vector_temp(value)
                    {
                        changed = true;
                        continue;
                    }
                    kept.push(stmt.clone());
                }
                if changed {
                    cleaned.insert(
                        block.id,
                        SemanticBlock {
                            id: block.id,
                            statements: Arc::from(kept),
                            exception_successors: block.exception_successors.clone(),
                        },
                    );
                }
            }
            if cleaned.is_empty() {
                return current;
            }
            current = SemanticReachability::keep_reachable(&current, &cleaned);
        }
        current
    }

    fn is_pure_vector_temp(value: &Arc<SemanticExpression>) -> bool {
        match &value.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                if matches!(
                    name.as_ref(),
                    "arm64.lane_splat"
                        | "arm64.dup"
                        | "arm64.xtn"
                        | "arm64.xtn2"
                        | "load.compound_part"
                        | "insert.compound_part"
                ) {
                    arguments
                        .iter()
                        .all(|arg| Self::is_pure_vector_temp(&Arc::new(arg.clone())))
                } else if Self::integer_vector_relation(name).is_some() {
                    arguments
                        .iter()
                        .all(|arg| Self::is_pure_vector_temp(&Arc::new(arg.clone())))
                } else if matches!(name.as_ref(), "load.compound" | "load.unknown") {
                    Self::try_constant_address(value).is_some()
                } else {
                    false
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                Self::is_pure_vector_temp(left) && Self::is_pure_vector_temp(right)
            }
            _ => false,
        }
    }

    fn try_trace_compare_lane(
        expression: &Arc<SemanticExpression>,
        lane: i32,
        definitions: &Definitions,
        depth: i32,
    ) -> Option<(Arc<SemanticExpression>, i32, i32, i32)> {
        if depth > 12 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "truncate" | "zero_extend" | "sign_extend" | "int_convert" | "uint_convert"
                ) =>
            {
                Self::try_trace_compare_lane(operand, lane, definitions, depth + 1)
            }
            SemanticExpressionKind::Local { id, .. } => definitions.get(id).and_then(|defined| {
                Self::try_trace_compare_lane(defined, lane, definitions, depth + 1)
            }),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && lane == 0 && arguments.len() == 2 => {
                let extracted = SemanticConstants::try_int64(&arguments[1])?;
                if !(0..16).contains(&extracted) {
                    return None;
                }
                Self::try_trace_compare_lane(
                    &Arc::new(arguments[0].clone()),
                    extracted as i32,
                    definitions,
                    depth + 1,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "insert.compound_part" => {
                // 先沿整条 insert 链量出总 lane 数，再找出写入当前 lane 的那一条标量比较。
                let mut matched_val: Option<Arc<SemanticExpression>> = None;
                let mut max_lane: i32 = -1;
                let mut cur = expression.clone();
                while let SemanticExpressionKind::RuntimeIntrinsic {
                    name: cur_name,
                    arguments: cur_args,
                    ..
                } = &cur.kind
                {
                    if cur_name.as_ref() != "insert.compound_part" || cur_args.len() != 3 {
                        break;
                    }
                    let inserted_lane = SemanticConstants::try_int64(&cur_args[1])?;
                    if !(0..16).contains(&inserted_lane) {
                        break;
                    }
                    max_lane = max_lane.max(inserted_lane as i32);
                    if matched_val.is_none() && inserted_lane as i32 == lane {
                        matched_val = Some(Arc::new(cur_args[2].clone()));
                    }
                    cur = Arc::new(cur_args[0].clone());
                }
                let Some(matched_val) = matched_val else {
                    return Self::try_trace_compare_lane(&cur, lane, definitions, depth + 1);
                };
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name: scalar_name, ..
                } = &matched_val.kind
                    && Self::integer_vector_relation(scalar_name).is_some()
                {
                    let scalar_ty = &matched_val.ty;
                    let scalar_evidence = &matched_val.evidence;
                    let mut count = max_lane + 1;
                    let mut elem = match scalar_ty {
                        TypeConstraint::Integer { width: 8, .. } => 1,
                        TypeConstraint::Integer { width: 16, .. } => 2,
                        TypeConstraint::Integer { width: 32, .. } => 4,
                        TypeConstraint::Integer { width: 64, .. } => 8,
                        _ => {
                            if count == 2 {
                                8
                            } else if count == 4 {
                                4
                            } else {
                                0
                            }
                        }
                    };
                    if let Some((ev_elem, ev_count)) = VectorFormatEvidence::read(scalar_evidence)
                        && matches!(ev_elem, 1 | 2 | 4 | 8)
                        && ev_count >= 2
                    {
                        elem = ev_elem;
                        count = count.max(ev_count);
                    }
                    if matches!(elem, 1 | 2 | 4 | 8) && count >= 2 && lane >= 0 && lane < count {
                        return Some((matched_val, lane, elem, count));
                    }
                }
                Self::try_trace_compare_lane(&matched_val, 0, definitions, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.xtn" && !arguments.is_empty() => {
                if let Some((_, count)) = VectorFormatEvidence::read(&expression.evidence)
                    && lane >= count
                {
                    return None;
                }
                Self::try_trace_compare_lane(
                    &Arc::new(arguments[0].clone()),
                    lane,
                    definitions,
                    depth + 1,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.xtn2" && !arguments.is_empty() => {
                // xtn2 永远写高 64 位，每半正好 8 / elem 路。
                let half = VectorFormatEvidence::read(&expression.evidence)
                    .filter(|(elem, _)| matches!(elem, 1 | 2 | 4))
                    .map(|(elem, _)| 8 / elem)
                    .unwrap_or(2);
                if lane >= half && lane < half * 2 {
                    return Self::try_trace_compare_lane(
                        &Arc::new(arguments[arguments.len() - 1].clone()),
                        lane - half,
                        definitions,
                        depth + 1,
                    );
                }
                if lane < half && arguments.len() >= 2 {
                    return Self::try_trace_compare_lane(
                        &Arc::new(arguments[0].clone()),
                        lane,
                        definitions,
                        depth + 1,
                    );
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if Self::integer_vector_relation(name).is_some() =>
            {
                let (elem, count) = VectorFormatEvidence::read(&expression.evidence)?;
                if !matches!(elem, 1 | 2 | 4 | 8) || lane < 0 || lane >= count {
                    return None;
                }
                Some((expression.clone(), lane, elem, count))
            }
            _ => None,
        }
    }

    fn build_induction_plan(
        local_id: i32,
        element_bytes: i32,
        lane_count: i32,
        unsigned: bool,
        writes: &HashMap<i32, Vec<(i32, usize, SemanticStatement)>>,
        definitions: &Definitions,
        memory: Option<&dyn IConstantMemoryReader>,
        next_local: &mut i32,
    ) -> Option<VectorInductionPlan> {
        let list = writes.get(&local_id)?;
        if list.len() != 2 {
            return None;
        }
        let elem_type = TypeConstraint::Integer {
            width: element_bytes * 8,
            signedness: if unsigned {
                Signedness::Unsigned
            } else {
                Signedness::Signed
            },
            evidence: list[0].2.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        for init_idx in 0..2 {
            let (init_block, init_index, init_write) = &list[init_idx];
            let (update_block, update_index, update_write) = &list[1 - init_idx];
            let SemanticStatementKind::Assign {
                value: init_value, ..
            } = &init_write.kind
            else {
                continue;
            };
            let Some(init_lanes) = Self::extract_static_vector_lanes(
                init_value,
                element_bytes,
                lane_count,
                &elem_type,
                definitions,
                memory,
                0,
            ) else {
                continue;
            };

            let mut step_temp: Option<(i32, usize)> = None;
            let mut update_rhs = match &update_write.kind {
                SemanticStatementKind::Assign { value, .. } => value.clone(),
                _ => continue,
            };
            if let SemanticExpressionKind::Local { id: temp_id, .. } = &update_rhs.kind
                && let Some(temp_writes) = writes.get(temp_id)
                && temp_writes.len() == 1
            {
                step_temp = Some((temp_writes[0].0, temp_writes[0].1));
                if let SemanticStatementKind::Assign { value, .. } = &temp_writes[0].2.kind {
                    update_rhs = value.clone();
                }
            }

            let (step_op, step_lanes): (String, Vec<Arc<SemanticExpression>>) = {
                let mut resolved: Option<(String, Vec<Arc<SemanticExpression>>)> = None;
                if let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &update_rhs.kind
                    && matches!(operator.as_ref(), "+" | "-")
                {
                    let step_expr: Option<Arc<SemanticExpression>> = if matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    {
                        Some(right.clone())
                    } else if operator.as_ref() == "+"
                        && matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    {
                        Some(left.clone())
                    } else {
                        None
                    };
                    if let Some(step_expr) = step_expr
                        && let Some(lanes) = Self::extract_static_vector_lanes(
                            &step_expr,
                            element_bytes,
                            lane_count,
                            &elem_type,
                            definitions,
                            memory,
                            0,
                        )
                    {
                        resolved = Some((operator.to_string(), lanes));
                    }
                }
                if resolved.is_none()
                    && let Some((packed_op, packed_steps)) = Self::try_extract_packed_induction_step(
                        &update_rhs,
                        local_id,
                        lane_count,
                        &elem_type,
                        definitions,
                    )
                {
                    resolved = Some((packed_op, packed_steps));
                }
                match resolved {
                    Some(pair) => pair,
                    None => continue,
                }
            };

            let mut scalar_locals: Vec<Arc<SemanticExpression>> = Vec::new();
            for _ in 0..lane_count {
                scalar_locals.push(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: *next_local,
                        preferred_name: None,
                        ssa_identity: 0,
                    },
                    ty: elem_type.clone(),
                    evidence: init_write.evidence.clone(),
                }));
                *next_local += 1;
            }

            return Some(VectorInductionPlan {
                local_id,
                element_bytes,
                lane_count: lane_count as usize,
                init_block: *init_block,
                init_index: *init_index,
                init_lanes,
                step_temp,
                update_block: *update_block,
                update_index: *update_index,
                step_lanes,
                step_operator: step_op,
                scalar_locals,
                init_evidence: init_write.evidence.clone(),
                update_evidence: update_write.evidence.clone(),
            });
        }
        None
    }

    /// 按 lane 拆降的向量步进：每一路都是同一归纳变量对应 lane 加/减常量或单定义标量步长时抽出。
    fn try_extract_packed_induction_step(
        expression: &Arc<SemanticExpression>,
        local_id: i32,
        lane_count: i32,
        elem_type: &TypeConstraint,
        definitions: &Definitions,
    ) -> Option<(String, Vec<Arc<SemanticExpression>>)> {
        if !matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part")
        {
            return None;
        }
        let mut inserted: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut current = expression.clone();
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        {
            if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
                break;
            }
            let lane = SemanticConstants::try_int64(&arguments[1])?;
            if lane < 0 || lane >= lane_count as i64 {
                return None;
            }
            inserted
                .entry(lane as i32)
                .or_insert_with(|| Arc::new(arguments[2].clone()));
            current = Arc::new(arguments[0].clone());
        }
        if inserted.len() != lane_count as usize {
            return None;
        }

        let mut common_op: Option<String> = None;
        let mut steps: Vec<Arc<SemanticExpression>> = Vec::new();
        for i in 0..lane_count {
            let lane_value = inserted.get(&i)?;
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &lane_value.kind
            else {
                return None;
            };
            if !matches!(operator.as_ref(), "+" | "-") {
                return None;
            }
            match &common_op {
                None => common_op = Some(operator.to_string()),
                Some(existing) if existing.as_str() != operator.as_ref() => return None,
                _ => {}
            }
            let step_operand: Option<Arc<SemanticExpression>> =
                if Self::is_local_lane_read(left, local_id, i) {
                    Some(right.clone())
                } else if operator.as_ref() == "+" && Self::is_local_lane_read(right, local_id, i) {
                    Some(left.clone())
                } else {
                    None
                };
            let step_operand = step_operand?;
            let resolved = SemanticDefinitions::deref(&step_operand, definitions);
            if !matches!(&resolved.kind, SemanticExpressionKind::Constant { .. })
                && !AsyncStateMachineGraph::is_side_effect_free(&resolved)
            {
                return None;
            }
            steps.push(Self::cast_lane(&resolved, elem_type));
        }
        Some((common_op?, steps))
    }

    fn is_local_lane_read(
        node: &Arc<SemanticExpression>,
        target_local_id: i32,
        expected_lane: i32,
    ) -> bool {
        matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == target_local_id)
                && SemanticConstants::try_int64(&arguments[1]) == Some(expected_lane as i64))
    }

    fn induction_used_only_by_compares(
        method: &SemanticMethod,
        plan: &VectorInductionPlan,
        compare_exprs: &[Arc<SemanticExpression>],
    ) -> bool {
        fn mentions_outside(
            expr: &Arc<SemanticExpression>,
            plan: &VectorInductionPlan,
            compare_exprs: &[Arc<SemanticExpression>],
        ) -> bool {
            if compare_exprs
                .iter()
                .any(|compare| Arc::ptr_eq(compare, expr))
            {
                return false;
            }
            if matches!(&expr.kind, SemanticExpressionKind::Local { id, .. }
            if *id == plan.local_id
                || plan.step_temp.is_some_and(|(_, _)| {
                    // step temp id 由 scalar_locals 之外的局部号记录在 step_temp 语句目标里；
                    // 这里用 step_temp 语句的目标 id 近似（见 build_induction_plan）。
                    false
                }))
            {
                return true;
            }
            for child in SemanticExpressionWalk::children(expr) {
                if mentions_outside(&child, plan, compare_exprs) {
                    return true;
                }
            }
            false
        }

        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if (block.id == plan.init_block && index == plan.init_index)
                    || (block.id == plan.update_block && index == plan.update_index)
                    || plan.step_temp == Some((block.id, index))
                {
                    continue;
                }
                for root in SemanticExpressionWalk::roots(statement) {
                    if mentions_outside(&root, plan, compare_exprs) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn extract_static_vector_lanes(
        expression: &Arc<SemanticExpression>,
        element_bytes: i32,
        lane_count: i32,
        elem_type: &TypeConstraint,
        definitions: &Definitions,
        memory: Option<&dyn IConstantMemoryReader>,
        depth: i32,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        if depth > 8 {
            return None;
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(defined) = definitions.get(id)
        {
            return Self::extract_static_vector_lanes(
                defined,
                element_bytes,
                lane_count,
                elem_type,
                definitions,
                memory,
                depth + 1,
            );
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup")
            && arguments.len() == 1
        {
            let lane_value = Self::cast_lane(&Arc::new(arguments[0].clone()), elem_type);
            return Some(vec![lane_value; lane_count as usize]);
        }

        if let Some(memory) = memory
            && matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if matches!(name.as_ref(), "load.compound" | "load.unknown")
                    && (arguments.len() == 1 || arguments.len() == 2))
            && let Some(address) = Self::try_constant_address(expression)
            && let Some(raw) = memory.try_read(address, element_bytes * lane_count)
            && (raw.len() as i32) >= element_bytes * lane_count
        {
            let unsigned = matches!(
                elem_type,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            );
            let mut lanes: Vec<Arc<SemanticExpression>> = Vec::new();
            for i in 0..lane_count {
                let mut bits: u64 = 0;
                for b in 0..element_bytes {
                    bits |= (raw[(i * element_bytes + b) as usize] as u64) << (b * 8);
                }
                let value = if unsigned {
                    ConstValue::U64(bits)
                } else {
                    match element_bytes {
                        1 => ConstValue::I64(bits as u8 as i8 as i64),
                        2 => ConstValue::I64(bits as u16 as i16 as i64),
                        4 => ConstValue::I64(bits as u32 as i32 as i64),
                        _ => ConstValue::I64(bits as i64),
                    }
                };
                lanes.push(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value,
                        written_to_register: false,
                    },
                    ty: elem_type.clone(),
                    evidence: expression.evidence.clone(),
                }));
            }
            return Some(lanes);
        }
        None
    }

    fn try_constant_address(expression: &Arc<SemanticExpression>) -> Option<u64> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        let base_val = SemanticConstants::try_int64(&arguments[0])?;
        let mut disp: i64 = 0;
        if arguments.len() == 2 {
            disp = SemanticConstants::try_int64(&arguments[1])?;
        }
        let combined = (base_val as u64).wrapping_add(disp as u64);
        (combined != 0).then_some(combined)
    }

    fn evaluate_vector_lane(
        expression: &Arc<SemanticExpression>,
        lane: i32,
        element_bytes: i32,
        lane_count: i32,
        elem_type: &TypeConstraint,
        definitions: &Definitions,
        memory: Option<&dyn IConstantMemoryReader>,
        induction_plans: &HashMap<i32, VectorInductionPlan>,
        used_inductions: &mut Vec<i32>,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 8 {
            return None;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]).is_some_and(|extracted| extracted >= 0)
        {
            let extracted_lane = SemanticConstants::try_int64(&arguments[1])? as i32;
            return Self::evaluate_vector_lane(
                &Arc::new(arguments[0].clone()),
                extracted_lane,
                element_bytes,
                lane_count,
                elem_type,
                definitions,
                memory,
                induction_plans,
                used_inductions,
                depth + 1,
            );
        }

        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            if let Some(plan) = induction_plans.get(id)
                && lane < plan.scalar_locals.len() as i32
            {
                used_inductions.push(*id);
                return Some(plan.scalar_locals[lane as usize].clone());
            }
            if let Some(defined) = definitions.get(id)
                && let Some(evaluated) = Self::evaluate_vector_lane(
                    defined,
                    lane,
                    element_bytes,
                    lane_count,
                    elem_type,
                    definitions,
                    memory,
                    induction_plans,
                    used_inductions,
                    depth + 1,
                )
            {
                return Some(evaluated);
            }
            // 已按 lane 展开的标量比较里，另一操作数是普通标量局部。
            if matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width == element_bytes * 8)
            {
                return Some(expression.clone());
            }
            return None;
        }

        if let Some(static_lanes) = Self::extract_static_vector_lanes(
            expression,
            element_bytes,
            lane_count,
            elem_type,
            definitions,
            memory,
            depth,
        ) && lane >= 0
            && (lane as usize) < static_lanes.len()
        {
            return Some(static_lanes[lane as usize].clone());
        }

        // 标量常量 / 纯标量整数算术表达式（按 lane 展开后的比较操作数）。
        if matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width == element_bytes * 8)
            && AsyncStateMachineGraph::is_side_effect_free(expression)
        {
            return Some(expression.clone());
        }
        None
    }

    fn cast_lane(
        value: &Arc<SemanticExpression>,
        target_type: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        if matches!(&value.kind, SemanticExpressionKind::Constant { .. })
            && let Some(raw) = SemanticConstants::try_int64(value)
        {
            let unsigned = matches!(
                target_type,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            );
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: if unsigned {
                        ConstValue::U64(raw as u64)
                    } else {
                        ConstValue::I64(raw)
                    },
                    written_to_register: false,
                },
                ty: target_type.clone(),
                evidence: value.evidence.clone(),
            });
        }
        if matches!(&value.ty, TypeConstraint::Integer { width, signedness, .. }
        if Some(*width) == (match target_type {
            TypeConstraint::Integer { width, .. } => Some(*width),
            _ => None,
        }) && Some(*signedness) == (match target_type {
            TypeConstraint::Integer { signedness, .. } => Some(*signedness),
            _ => None,
        })) {
            return value.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: value.clone(),
            },
            ty: target_type.clone(),
            evidence: value.evidence.clone(),
        })
    }

    fn negate_condition(condition: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: condition.clone(),
                },
                ty: condition.ty.clone(),
                evidence: condition.evidence.clone(),
            });
        };
        let flipped = match operator.as_ref() {
            ">=" => "<",
            ">" => "<=",
            "<=" => ">",
            "<" => ">=",
            "==" => "!=",
            "!=" => "==",
            _ => {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("!"),
                        operand: condition.clone(),
                    },
                    ty: condition.ty.clone(),
                    evidence: condition.evidence.clone(),
                });
            }
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(flipped),
                left: left.clone(),
                right: right.clone(),
            },
            ty: condition.ty.clone(),
            evidence: condition.evidence.clone(),
        })
    }
}
