//! Port of `Khymics.Decompiler/Semantics/ConditionCodeFolding.cs`（3084 行）。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, ManagedArrayType, SemanticBlock,
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::definition_coverage::DefinitionCoverage;
use super::integer_width_masks::IntegerWidthMasks;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::semantic_substitution::SemanticSubstitution;

pub struct ConditionCodeFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把 ARM64 的"比较写 NZCV、分支读 NZCV"合回一个比较表达式。
pub struct ConditionCodeFolding;

impl ConditionCodeFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }

    /// C# `TypeReferenceSelects`（ConditionCodeFolding.cs:2131–2132）：`csel`
    /// 两臂同为引用类型（或一臂是 null）时把结果类型收成那个引用类型（或两臂
    /// 的上界）。在折回闭包、定型都做完之后再收一次，故臂上的
    /// `this.<>4__this` 这时才换成宿主的 `this`。
    pub fn type_reference_selects(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let context = method.method.declaring_type.clone();
        SemanticExpressionMap::map_method(&method, &|expression| {
            try_type_reference_select(&expression, lookup, &context).unwrap_or(expression)
        })
    }
}

/// C# `Counter`（25–77）。
#[derive(Default)]
struct Counter {
    value: i32,
    /// 只赋过一次值、且赋的就是一次比较的局部。
    comparisons: IndexMap<i32, Arc<SemanticExpression>>,
    /// 单赋值局部的定义。
    definitions: IndexMap<i32, Arc<SemanticExpression>>,
    /// 每个局部在整个方法里被读了几次。
    local_uses: IndexMap<i32, i32>,
    /// 每次赋值都是 0/1 的多赋值局部。
    boolean_locals: HashSet<i32>,
    /// 当前块里走到这一句为止、最近一次「赋成比较」的局部。
    reaching: IndexMap<i32, Arc<SemanticExpression>>,
    /// 本块里 `v = v - k`（步长与那一句的证据）。
    self_subtract: IndexMap<i32, (i64, EvidenceSet)>,
    /// 本块里 `v = v + other`（另一加数与那一句的证据）。
    self_add: IndexMap<i32, (Arc<SemanticExpression>, EvidenceSet)>,
    /// 比较之后、读标志之前操作数被改写、又说不清改写前的值的标志局部。
    stale: HashSet<i32>,
    /// 由 `NoteOperandRewrite` 逆算过改写前值的标志局部。
    rebased_flags: HashSet<i32>,
}

/// C# `Apply`（121–176）。
pub fn apply_result(method: SemanticMethod) -> ConditionCodeFoldingResult {
    let mut joined = Counter::default();
    let method = fold_joined_flag_locals(method, &mut joined, 2);
    let mut folded = Counter {
        comparisons: comparisons(&method),
        definitions: SemanticDefinitions::collect(&method),
        local_uses: local_use_counts(&method),
        ..Counter::default()
    };
    folded.boolean_locals = boolean_locals(&method, &folded);
    folded.value = joined.value;

    let mut result = SemanticMethod::new(
        method.method.clone(),
        method.is_static,
        method.return_type.clone(),
        method.parameters.clone(),
    );
    result.entry_block_id = method.entry_block_id;
    result.copy_metadata_from(&method, false);
    for block in &method.blocks {
        folded.reaching.clear();
        folded.self_subtract.clear();
        folded.self_add.clear();
        folded.stale.clear();
        folded.rebased_flags.clear();
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        for statement in block.statements.iter() {
            let rewritten = rewrite_statement(statement, &mut folded);
            note_operand_rewrite(&rewritten, &mut folded);
            note_reaching_compare(&rewritten, &mut folded);
            note_self_subtract(&rewritten, &mut folded);
            note_self_add(&rewritten, &mut folded);
            statements.push(rewritten);
        }
        result.add_block(SemanticBlock::with_exception_successors(
            block.id,
            statements,
            block.exception_successors.clone(),
        ));
    }

    // 主循环里判成过期的标志在比较那一句收成布尔局部（见 C# Apply 注释）。
    let materialized = fold_joined_flag_locals(result, &mut folded, 1);
    materialized.diagnostics.extend_from(&method.diagnostics);
    ConditionCodeFoldingResult {
        folded: folded.value,
        method: materialized,
    }
}

/// C# `RelationOperator`（ConditionCodeFolding.cs:586–589）：先查
/// `SignedOperators`（79–87），查不到再查 `UnsignedOperators`（94–104）。
/// 两表并集即下列映射；`mi`/`pl`/`vs`/`vc`/`al`/`nv` 不在任何一表
/// （溢出类与符号位类走 `sign_bit_relation`/`try_fold_signed_overflow`）。
/// `cc`/`cs` 是 `lo`/`hs` 的别名：
/// 类层级深度比较 `cmp; b.cc` 折不出 `<`，RuntimeHelperCallFolding
/// 的 TryDepthOperands（只认 Binary 比较）就永远认不出这处 castcheck。
fn signed_operator(condition: &str) -> Option<&'static str> {
    match condition {
        "eq" => Some("=="),
        "ne" => Some("!="),
        "lt" => Some("<"),
        "le" => Some("<="),
        "gt" => Some(">"),
        "ge" => Some(">="),
        "lo" | "cc" => Some("<"),
        "ls" => Some("<="),
        "hi" => Some(">"),
        "hs" | "cs" => Some(">="),
        _ => None,
    }
}

/// C# `CompareNames`（ConditionCodeFolding.cs:110–119）：会把 NZCV 写成
/// “两个数之差”的名字。`Operands` 只认这些名字的 Binary 运算符或
/// RuntimeIntrinsic，别的 Binary（`+`、`&`…）不是比较、不能折。
const COMPARE_NAMES: [&str; 7] = [
    "compare",
    "compare.f",
    "ssa.floatcompare",
    "arm64.cmp",
    "arm64.fcmp",
    "arm64.nzcv.subtract",
    "arm64.nzcv.compare",
];

/// C# `IsUnsignedRelation`（2476–2477）：只在无符号关系条件码上成立；
/// `eq`/`ne` 两张表都有，不能当无符号证据。
fn is_unsigned_relation(condition: &str) -> bool {
    matches!(condition, "lo" | "cc" | "ls" | "hi" | "hs" | "cs")
}

/// C# `IsSignedRelation`（2479–2480）。
fn is_signed_relation(condition: &str) -> bool {
    matches!(condition, "lt" | "le" | "gt" | "ge")
}

/// C# `IsEquality`（2482）。
fn is_equality(condition: &str) -> bool {
    matches!(condition, "eq" | "ne")
}

/// C# `FloatZero`（2911–2915）：一元浮点比较的隐含右操作数 `0f`。
fn float_zero(evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::constant(
        ConstValue::F32(0.0),
        TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        },
        evidence.clone(),
    ))
}

/// C# `Operands`（2896–2909）。
fn operands(
    flags: &SemanticExpression,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    match &flags.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if COMPARE_NAMES.contains(&operator.as_ref()) => Some((left.clone(), right.clone())),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if COMPARE_NAMES.contains(&name.as_ref()) && arguments.len() == 2 => Some((
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
        )),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if COMPARE_NAMES.contains(&name.as_ref()) && arguments.len() == 1 => {
            Some((Arc::new(arguments[0].clone()), float_zero(&flags.evidence)))
        }
        _ => None,
    }
}

/// C# `IsFloatCompare`（2342–2346）。
fn is_float_compare(
    flags: &SemanticExpression,
    left: &SemanticExpression,
    right: &SemanticExpression,
) -> bool {
    const FLOAT_COMPARE_NAMES: [&str; 3] = ["compare.f", "arm64.fcmp", "ssa.floatcompare"];
    let named = match &flags.kind {
        SemanticExpressionKind::Binary { operator, .. } => {
            FLOAT_COMPARE_NAMES.contains(&operator.as_ref())
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            FLOAT_COMPARE_NAMES.contains(&name.as_ref())
        }
        _ => false,
    };
    named
        || matches!(left.ty, TypeConstraint::Float { .. })
        || matches!(right.ty, TypeConstraint::Float { .. })
}

/// C# `FloatRelation`（2363–2398）：`fcmp` 的 NZCV 在无序（NaN）时把
/// 互补条件码也算进去，故 `lt`/`le`/`hi`/`hs`/`cs`/`pl` 译成否定式；
/// `vs`/`vc`（是否无序）走 C# `Unordered`。
fn float_relation(
    condition: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    if matches!(condition, "vs" | "vc") {
        let unordered = unordered(&left, &right, &ty, &evidence)?;
        return Some(if condition == "vs" {
            unordered
        } else {
            negate(unordered, &evidence)
        });
    }
    let (operator, negated) = match condition {
        "eq" => ("==", false),
        "ne" => ("!=", false),
        "mi" | "lo" | "cc" => ("<", false),
        "ls" => ("<=", false),
        "gt" => (">", false),
        "ge" => (">=", false),
        "lt" => (">=", true),
        "le" => (">", true),
        "hi" => ("<=", true),
        "hs" | "cs" | "pl" => ("<", true),
        _ => return None,
    };
    let relation = Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence.clone(),
    ));
    if negated {
        // C# `Negate`（2685–2690）。
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("!"),
                operand: relation.clone(),
            },
            relation.ty.clone(),
            evidence.union(&relation.evidence),
        )))
    } else {
        Some(relation)
    }
}

/// C# `IntegerWidth`（2554–2555）。
fn integer_width(ty: &TypeConstraint) -> i32 {
    match ty {
        TypeConstraint::Integer { width, .. } if *width > 1 => *width,
        _ => 0,
    }
}

/// C# `WithUnsignedType`（2557–2579）。
fn with_unsigned_type(expression: Arc<SemanticExpression>, width: i32) -> Arc<SemanticExpression> {
    if matches!(expression.ty, TypeConstraint::Float { .. })
        || matches!(
            &expression.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                width: existing,
                ..
            } if *existing == width
        )
    {
        return expression;
    }
    let ty = TypeConstraint::Integer {
        width,
        signedness: Signedness::Unsigned,
        evidence: expression.evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    };
    if matches!(expression.kind, SemanticExpressionKind::Constant { .. }) {
        let mut node = (*expression).clone();
        node.ty = ty;
        Arc::new(node)
    } else {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: expression.clone(),
            },
            ty,
            expression.evidence.clone(),
        ))
    }
}

/// C# `FitsIn32BitUnsignedOrSigned`（2550–2552）。
fn fits_in_32bit_unsigned_or_signed(expression: &SemanticExpression) -> bool {
    SemanticConstants::try_int64(expression)
        .is_some_and(|value| (i32::MIN as i64..=u32::MAX as i64).contains(&value))
}

/// C# `UnsignedCompareWidth`（2520–2548）。
fn unsigned_compare_width(left: &SemanticExpression, right: &SemanticExpression) -> i32 {
    let left_width = integer_width(&left.ty);
    let right_width = integer_width(&right.ty);
    if left_width == 32
        && matches!(right.kind, SemanticExpressionKind::Constant { .. })
        && fits_in_32bit_unsigned_or_signed(right)
    {
        return 32;
    }
    if right_width == 32
        && matches!(left.kind, SemanticExpressionKind::Constant { .. })
        && fits_in_32bit_unsigned_or_signed(left)
    {
        return 32;
    }
    let truncated32 = |expression: &SemanticExpression| {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "truncate"
        ) && matches!(&expression.ty, TypeConstraint::Integer { width: 32, .. })
    };
    if (truncated32(left) || truncated32(right)) && left_width != 64 && right_width != 64 {
        return 32;
    }
    if left_width == 64 || right_width == 64 {
        64
    } else {
        32
    }
}

/// C# `WithSignedConstant`（2501–2518）：32 位有符号比较里的整数常量按
/// 二补数读（立即数位型 `0xEFBB9D28` 是 -272933656，不是 4022033640）。
fn with_signed_constant(
    expression: Arc<SemanticExpression>,
    other: &SemanticExpression,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Constant { .. } = &expression.kind else {
        return expression;
    };
    let Some(raw) = SemanticConstants::try_int64(&expression) else {
        return expression;
    };
    if matches!(
        &expression.ty,
        TypeConstraint::Integer { width, .. } if *width != 32
    ) {
        return expression;
    }
    let other32 = matches!(&other.ty, TypeConstraint::Integer { width: 32, .. })
        || matches!(
            &other.ty,
            TypeConstraint::Enum { underlying, .. }
                if matches!(underlying.as_ref(), TypeConstraint::Integer { width: 32, .. })
        );
    if !other32 {
        return expression;
    }
    let signed = (raw as u32 as i32) as i64;
    if signed == raw
        && matches!(
            &expression.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Signed,
                ..
            }
        )
    {
        return expression;
    }
    Arc::new(SemanticExpression::constant(
        ConstValue::I64(signed),
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: expression.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        expression.evidence.clone(),
    ))
}

/// C# `WithSignedConstantBeside`（2489–2493）。
fn with_signed_constant_beside(
    expression: Arc<SemanticExpression>,
    other: &SemanticExpression,
) -> Arc<SemanticExpression> {
    let signed32 = |ty: &TypeConstraint| {
        matches!(
            ty,
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                ..
            }
        ) || matches!(
            ty,
            TypeConstraint::Enum { underlying, .. }
                if matches!(
                    underlying.as_ref(),
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        ..
                    }
                )
        )
    };
    if signed32(&other.ty) {
        with_signed_constant(expression, other)
    } else {
        expression
    }
}

fn int_ty(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn const_i64(value: i64, ty: TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::constant(
        ConstValue::I64(value),
        ty,
        evidence.clone(),
    ))
}

fn bin_expr(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence.clone(),
    ))
}

/// C# `Negate`（2685–2690）。
fn negate(operand: Arc<SemanticExpression>, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Unary {
            operator: Arc::from("!"),
            operand: operand.clone(),
        },
        operand.ty.clone(),
        evidence.union(&operand.evidence),
    ))
}

fn make_intrinsic(
    name: &str,
    arguments: Vec<Arc<SemanticExpression>>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(name),
            arguments: Arc::from(
                arguments
                    .into_iter()
                    .map(|a| (*a).clone())
                    .collect::<Vec<_>>(),
            ),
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
        ty,
        evidence.clone(),
    ))
}

fn with_type(expression: &Arc<SemanticExpression>, ty: TypeConstraint) -> Arc<SemanticExpression> {
    let mut node = (**expression).clone();
    node.ty = ty;
    Arc::new(node)
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn binary_parts(
    expression: &SemanticExpression,
) -> Option<(&str, &Arc<SemanticExpression>, &Arc<SemanticExpression>)> {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => Some((operator.as_ref(), left, right)),
        _ => None,
    }
}

/// C# `IsZero`（2692–2704）。
fn is_zero_value(value: &ConstValue) -> bool {
    match value {
        ConstValue::Bool(flag) => !*flag,
        ConstValue::I8(v) => *v == 0,
        ConstValue::I16(v) => *v == 0,
        ConstValue::I32(v) => *v == 0,
        ConstValue::I64(v) => *v == 0,
        ConstValue::U8(v) => *v == 0,
        ConstValue::U16(v) => *v == 0,
        ConstValue::U32(v) => *v == 0,
        ConstValue::U64(v) => *v == 0,
        _ => false,
    }
}

/// C# `IsOne`（2717–2729）。
fn is_one_value(value: &ConstValue) -> bool {
    match value {
        ConstValue::Bool(flag) => *flag,
        ConstValue::I8(v) => *v == 1,
        ConstValue::I16(v) => *v == 1,
        ConstValue::I32(v) => *v == 1,
        ConstValue::I64(v) => *v == 1,
        ConstValue::U8(v) => *v == 1,
        ConstValue::U16(v) => *v == 1,
        ConstValue::U32(v) => *v == 1,
        ConstValue::U64(v) => *v == 1,
        _ => false,
    }
}

fn constant_value(expression: &SemanticExpression) -> Option<&ConstValue> {
    match &expression.kind {
        SemanticExpressionKind::Constant { value, .. } => Some(value),
        _ => None,
    }
}

/// C# `HasInstructionAddress`（1154–1155）。
fn has_instruction_address(evidence: &EvidenceSet) -> bool {
    evidence
        .items()
        .iter()
        .any(|item| item.address_start.is_some())
}

/// C# `SameInstruction`（756–760）。
fn same_instruction(left: &EvidenceSet, right: &EvidenceSet) -> bool {
    let addresses: HashSet<u64> = left
        .items()
        .iter()
        .filter_map(|item| item.address_start)
        .collect();
    !addresses.is_empty()
        && right
            .items()
            .iter()
            .any(|item| item.address_start.is_some_and(|a| addresses.contains(&a)))
}

/// C# `Rewrite(statement, …)`（864–898）。
fn rewrite_statement(statement: &SemanticStatement, folded: &mut Counter) -> SemanticStatement {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            let rewritten_value = rewrite_expression(value.clone(), folded);
            // 引用型 select 定下来了，接住它的寄存器局部也跟着定型，否则声明仍是 long。
            let new_target = if local_id(target).is_some()
                && matches!(
                    target.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                )
                && matches!(&rewritten_value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ssa.select")
                && matches!(&rewritten_value.ty, TypeConstraint::ManagedReference { .. })
                && !matches!(value.ty, TypeConstraint::ManagedReference { .. })
            {
                with_type(target, rewritten_value.ty.clone())
            } else {
                target.clone()
            };
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: new_target,
                    value: rewritten_value,
                },
                evidence: statement.evidence.clone(),
            }
        }
        SemanticStatementKind::Expression { value } => SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: rewrite_expression(value.clone(), folded),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(rewrite_expression(value.clone(), folded)),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            is_rethrow,
        } => SemanticStatement {
            kind: SemanticStatementKind::Throw {
                value: rewrite_expression(value.clone(), folded),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => SemanticStatement {
            kind: SemanticStatementKind::ConditionalBranch {
                condition: rewrite_expression(condition.clone(), folded),
                true_block: *true_block,
                false_block: *false_block,
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } => SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Arc::from(
                    arguments
                        .iter()
                        .map(|a| (*rewrite_expression(Arc::new(a.clone()), folded)).clone())
                        .collect::<Vec<_>>(),
                ),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            },
            evidence: statement.evidence.clone(),
        },
        _ => statement.clone(),
    }
}

/// C# `Rewrite(expression, …)`（900–1074），调用点顺序与 C# 一致。
fn rewrite_expression(
    expression: Arc<SemanticExpression>,
    folded: &mut Counter,
) -> Arc<SemanticExpression> {
    if let Some(folded_clz) = try_fold_clz_shift(&expression, folded) {
        folded.value += 1;
        return folded_clz;
    }
    let rewritten = rewrite_children(&expression, folded);
    let rewritten = match inline_select_branches(&rewritten, folded) {
        Some(inlined) => {
            folded.value += 1;
            inlined
        }
        None => rewritten,
    };
    if let Some(test) = try_fold_bit_test_expr(&rewritten, folded) {
        return rewrite_expression(test, folded);
    }
    if let Some(boolean) = try_fold_boolean_bits(&rewritten, folded) {
        folded.value += 1;
        return boolean;
    }
    if let Some(compared) = try_fold_boolean_compare(&rewritten, folded) {
        folded.value += 1;
        return compared;
    }
    if let Some(identity) = try_fold_select_identity(&rewritten) {
        folded.value += 1;
        return identity;
    }
    if let Some(selected) = try_fold_select_truth(&rewritten) {
        folded.value += 1;
        return selected;
    }
    if let Some(selected_condition) = try_fold_select_condition(&rewritten, folded) {
        folded.value += 1;
        return selected_condition;
    }
    if let Some(selected_truth) = try_fold_select_self_truth(&rewritten) {
        folded.value += 1;
        return selected_truth;
    }
    if let Some(selected_boolean) = try_fold_select_boolean(&rewritten, folded) {
        folded.value += 1;
        return selected_boolean;
    }
    let empty_key = TypeKey::new(Arc::from(""), Arc::from(""), Arc::from(""));
    if let Some(typed_select) = try_type_reference_select(&rewritten, None, &empty_key) {
        folded.value += 1;
        return typed_select;
    }
    if let Some(masked) = try_fold_width_mask(&rewritten, folded) {
        folded.value += 1;
        return masked;
    }
    if let Some(distributed) = try_fold_condition_code(&rewritten, folded) {
        return distributed;
    }
    if let Some(carried) = try_fold_carry_arithmetic(&rewritten, folded) {
        folded.value += 1;
        return carried;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &rewritten.kind
    else {
        return rewritten.clone();
    };
    if arguments.len() != 1 {
        return rewritten.clone();
    }
    let Some(condition) = name.strip_prefix("arm64.condition.") else {
        return rewritten.clone();
    };
    let condition = condition.to_string();
    let argument = Arc::new(arguments[0].clone());
    let mut flags = resolve_flags(argument.clone(), folded);
    if let SemanticExpressionKind::Local { id, .. } = &flags.kind
        && !folded.stale.contains(id)
        && let Some(defined) = folded.definitions.get(id)
    {
        flags = defined.clone();
    }
    if let Some(tested) = try_fold_bit_test_condition(&condition, &flags, &rewritten) {
        folded.value += 1;
        return tested;
    }
    if let Some(from_result) =
        try_fold_result_flags(&condition, &flags, &rewritten, Some(&mut *folded))
    {
        folded.value += 1;
        return from_result;
    }
    let Some((mut left, right)) = operands(&flags) else {
        return rewritten.clone();
    };
    let floating = is_float_compare(&flags, &left, &right);
    if floating {
        let ev = rewritten.evidence.union(&argument.evidence);
        return match float_relation(&condition, left, right, rewritten.ty.clone(), ev) {
            Some(relation) => {
                folded.value += 1;
                relation
            }
            None => rewritten.clone(),
        };
    }
    // subs x, x, #k：标志与前面那句自减出自同一条指令时，比较里的 x 是改写前的 x + k。
    let mut rebased = false;
    if let Some(before) = rebased_subtract(&flags, &left, &right, folded) {
        left = before;
        rebased = true;
    }
    if matches!(condition.as_str(), "mi" | "pl") {
        folded.value += 1;
        let ev = rewritten.evidence.union(&argument.evidence);
        return sign_bit_relation(&condition, left, right, rebased, rewritten.ty.clone(), &ev);
    }
    let Some(operator) = signed_operator(&condition) else {
        if matches!(condition.as_str(), "vs" | "vc")
            && let Some(overflow_check) = try_fold_signed_overflow(
                condition == "vs",
                left.clone(),
                right.clone(),
                &flags,
                &rewritten,
                false,
            )
        {
            folded.value += 1;
            return overflow_check;
        }
        return rewritten.clone();
    };
    folded.value += 1;
    let (left, right) = if is_unsigned_relation(&condition) {
        let width = unsigned_compare_width(&left, &right);
        (
            with_unsigned_type(left.clone(), width),
            with_unsigned_type(right.clone(), width),
        )
    } else if is_signed_relation(&condition) {
        let l = with_signed_constant(left.clone(), &right);
        let r = with_signed_constant(right.clone(), &left);
        (l, r)
    } else if is_equality(&condition) {
        let l = with_signed_constant_beside(left.clone(), &right);
        let r = with_signed_constant_beside(right.clone(), &left);
        (l, r)
    } else {
        (left, right)
    };
    let relation = bin_expr(
        operator,
        left,
        right,
        rewritten.ty.clone(),
        &rewritten.evidence.union(&argument.evidence),
    );
    let allow_ordering_fold = rebased
        || matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if folded.rebased_flags.contains(id));
    match fold_constant_compare(&relation) {
        Some(constant) => constant,
        None => {
            if is_unsigned_relation(&condition) {
                relation
            } else {
                fold_offset_compare(&relation, allow_ordering_fold)
            }
        }
    }
}

/// C# `RewriteChildren`（3016–3070）与 `Rewritten`（3072–3083）。
fn rewrite_children(
    expression: &Arc<SemanticExpression>,
    folded: &mut Counter,
) -> Arc<SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: rewrite_expression(left.clone(), folded),
                right: rewrite_expression(right.clone(), folded),
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        )),
        SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: operator.clone(),
                operand: rewrite_expression(operand.clone(), folded),
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        )),
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let mut node = (**expression).clone();
            if let SemanticExpressionKind::Call {
                receiver: slot_receiver,
                arguments: slot_arguments,
                ..
            } = &mut node.kind
            {
                *slot_receiver = receiver
                    .as_ref()
                    .map(|r| rewrite_expression(r.clone(), folded));
                *slot_arguments = Arc::from(
                    arguments
                        .iter()
                        .map(|a| (*rewrite_expression(Arc::new(a.clone()), folded)).clone())
                        .collect::<Vec<_>>(),
                );
            }
            Arc::new(node)
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            let mut node = (**expression).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: slot, ..
            } = &mut node.kind
            {
                *slot = Arc::from(
                    arguments
                        .iter()
                        .map(|a| (*rewrite_expression(Arc::new(a.clone()), folded)).clone())
                        .collect::<Vec<_>>(),
                );
            }
            Arc::new(node)
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => {
            let mut node = (**expression).clone();
            if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut node.kind {
                *slot = Some(rewrite_expression(receiver.clone(), folded));
            }
            Arc::new(node)
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => {
            let mut node = (**expression).clone();
            if let SemanticExpressionKind::ArrayElement {
                array: slot_array,
                index: slot_index,
                second: slot_second,
                extra_indices: slot_extra,
            } = &mut node.kind
            {
                *slot_array = rewrite_expression(array.clone(), folded);
                *slot_index = rewrite_expression(index.clone(), folded);
                *slot_second = second
                    .as_ref()
                    .map(|s| rewrite_expression(s.clone(), folded));
                *slot_extra = Arc::from(
                    extra_indices
                        .iter()
                        .map(|a| (*rewrite_expression(Arc::new(a.clone()), folded)).clone())
                        .collect::<Vec<_>>(),
                );
            }
            Arc::new(node)
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            let mut node = (**expression).clone();
            if let SemanticExpressionKind::NewObject {
                arguments: slot, ..
            } = &mut node.kind
            {
                *slot = Arc::from(
                    arguments
                        .iter()
                        .map(|a| (*rewrite_expression(Arc::new(a.clone()), folded)).clone())
                        .collect::<Vec<_>>(),
                );
            }
            let constructed = Arc::new(node);
            try_collapse_component_select(&constructed, folded).unwrap_or(constructed)
        }
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            let mut node = (**expression).clone();
            if let SemanticExpressionKind::NewArray {
                length: slot_length,
                extra_lengths: slot_extra,
                elements: slot_elements,
                ..
            } = &mut node.kind
            {
                *slot_length = rewrite_expression(length.clone(), folded);
                *slot_extra = Arc::from(
                    extra_lengths
                        .iter()
                        .map(|a| (*rewrite_expression(Arc::new(a.clone()), folded)).clone())
                        .collect::<Vec<_>>(),
                );
                *slot_elements = Arc::from(
                    elements
                        .iter()
                        .map(|a| (*rewrite_expression(Arc::new(a.clone()), folded)).clone())
                        .collect::<Vec<_>>(),
                );
            }
            Arc::new(node)
        }
        SemanticExpressionKind::Await { expression: inner } => Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Await {
                expression: rewrite_expression(inner.clone(), folded),
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        )),
        SemanticExpressionKind::Lambda { body, .. } => {
            let mut node = (**expression).clone();
            if let SemanticExpressionKind::Lambda { body: slot, .. } = &mut node.kind {
                *slot = Arc::from(
                    body.iter()
                        .map(|s| rewrite_statement(s, folded))
                        .collect::<Vec<_>>(),
                );
            }
            Arc::new(node)
        }
        _ => expression.clone(),
    }
}

/// C# `ResolveFlags`（819–827）。
fn resolve_flags(flags: Arc<SemanticExpression>, folded: &Counter) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Local { id, .. } = &flags.kind
        && !folded.stale.contains(id)
        && let Some(reaching) = folded
            .reaching
            .get(id)
            .or_else(|| folded.comparisons.get(id))
    {
        return reaching.clone();
    }
    flags
}

/// C# `IsConditionalCompare`（629–633）。
fn is_conditional_compare(value: &SemanticExpression) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return false;
    };
    matches!(name.as_ref(), "ssa.select" | "cselect")
        && arguments.len() == 3
        && operands(&Arc::new(arguments[1].clone())).is_some()
        && is_literal(&arguments[2]).is_some_and(|nzcv| (0..=15).contains(&nzcv))
}

/// C# `Comparisons`（596–626）。
fn comparisons(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
    let mut uses: IndexMap<i32, i32> = IndexMap::new();
    let mut assignments: IndexMap<i32, i32> = IndexMap::new();
    let mut candidates: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        SemanticSubstitution::count_uses_statement(statement, &mut uses);
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        let Some(id) = local_id(target) else { continue };
        *assignments.entry(id).or_insert(0) += 1;
        if operands(value).is_some() || is_conditional_compare(value) {
            candidates.insert(id, value.clone());
        }
    }
    candidates
        .into_iter()
        .filter(|(id, value)| {
            assignments.get(id).copied().unwrap_or(0) == 1
                && (uses.get(id).copied().unwrap_or(0) <= 1
                    || (!is_conditional_compare(value)
                        && operands(value).is_some_and(|(l, r)| is_simple(&l) && is_simple(&r))))
        })
        .collect()
}

/// C# `IsSimple`（829–862）。
fn is_simple(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Unary { operand, .. } => is_simple(operand),
        SemanticExpressionKind::Binary { left, right, .. } => is_simple(left) && is_simple(right),
        SemanticExpressionKind::Field { receiver, .. } => {
            receiver.as_ref().is_none_or(|r| is_simple(r))
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => {
            is_simple(array)
                && is_simple(index)
                && second.as_ref().is_none_or(|s| is_simple(s))
                && extra_indices.iter().all(is_simple)
        }
        SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            ..
        } => {
            let name = method
                .as_ref()
                .map(|m| m.name.as_ref())
                .unwrap_or_else(|| display_name.as_ref());
            arguments.is_empty()
                && name.starts_with("get_")
                && receiver.as_ref().is_none_or(|r| is_simple(r))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => name.as_ref().starts_with("load.") && arguments.iter().all(is_simple),
        _ => false,
    }
}

/// C# `NoteReachingCompare`（638–658）。
fn note_reaching_compare(statement: &SemanticStatement, folded: &mut Counter) {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return;
    };
    let Some(id) = local_id(target) else { return };
    if operands(value).is_some() || is_result_flags(value) || is_conditional_compare(value) {
        folded.reaching.insert(id, value.clone());
        folded.stale.remove(&id);
        folded.rebased_flags.remove(&id);
        return;
    }
    folded.reaching.shift_remove(&id);
    folded.rebased_flags.remove(&id);
}

/// C# `Inverse`（714–738）。
fn inverse(
    written: &Arc<SemanticExpression>,
    value: &SemanticExpression,
) -> Option<Arc<SemanticExpression>> {
    let (operator, left, right) = binary_parts(value)?;
    if !matches!(operator, "-" | "subtract" | "+" | "add") {
        return None;
    }
    if SemanticConstants::try_int64(left).is_none() && SemanticConstants::try_int64(right).is_none()
    {
        return None;
    }
    let written_id = local_id(written)?;
    let constant: &Arc<SemanticExpression> = if local_id(left) == Some(written_id) {
        right
    } else if matches!(operator, "+" | "add") && local_id(right) == Some(written_id) {
        left
    } else {
        return None;
    };
    if SemanticConstants::try_int64(constant).is_none() {
        return None;
    }
    Some(bin_expr(
        if matches!(operator, "-" | "subtract") {
            "+"
        } else {
            "-"
        },
        written.clone(),
        constant.clone(),
        written.ty.clone(),
        &value.evidence,
    ))
}

/// C# `NoteOperandRewrite`（670–711）。
fn note_operand_rewrite(statement: &SemanticStatement, folded: &mut Counter) {
    if folded.reaching.is_empty() {
        return;
    }
    for flags_id in folded.reaching.keys().copied().collect::<Vec<_>>() {
        let Some(compare) = folded.reaching.get(&flags_id).cloned() else {
            continue;
        };
        let nodes = SemanticExpressionWalk::all(Some(&compare));
        let has_local = |id: i32| {
            nodes.iter().any(
                |n| matches!(&n.kind, SemanticExpressionKind::Local { id: lid, .. } if *lid == id),
            )
        };
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if local_id(target).is_some_and(|wid| wid != flags_id && has_local(wid)) =>
            {
                let written_id = local_id(target).unwrap_or(i32::MIN);
                if let Some(before) = inverse(&Arc::new((**target).clone()), value) {
                    let rebased_compare = SemanticExpressionMap::map(compare.clone(), &|node| {
                        if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == written_id)
                        {
                            before.clone()
                        } else {
                            node
                        }
                    });
                    folded.reaching.insert(flags_id, rebased_compare);
                    folded.rebased_flags.insert(flags_id);
                } else {
                    folded.reaching.shift_remove(&flags_id);
                    folded.stale.insert(flags_id);
                }
            }
            SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Field { key, .. }
                    if nodes.iter().any(|n| matches!(&n.kind, SemanticExpressionKind::Field { key: read, .. } if read.name == key.name))) =>
            {
                folded.reaching.shift_remove(&flags_id);
                folded.stale.insert(flags_id);
            }
            SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. })
                    && nodes.iter().any(|n| matches!(n.kind, SemanticExpressionKind::ArrayElement { .. })) =>
            {
                folded.reaching.shift_remove(&flags_id);
                folded.stale.insert(flags_id);
            }
            SemanticStatementKind::StoreIntrinsic { .. }
                if nodes.iter().any(|n| {
                    matches!(
                        n.kind,
                        SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
                    ) || matches!(&n.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("load."))
                }) =>
            {
                folded.reaching.shift_remove(&flags_id);
                folded.stale.insert(flags_id);
            }
            _ => {}
        }
    }
}

/// C# `RebasedSubtract`（746–754）。
fn rebased_subtract(
    flags: &Arc<SemanticExpression>,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &flags.kind else {
        return None;
    };
    if name.as_ref() != "arm64.nzcv.subtract" {
        return None;
    }
    let operand_id = local_id(left)?;
    let (step, evidence) = folded.self_subtract.get(&operand_id)?;
    let right_step = SemanticConstants::try_int64(right)?;
    if right_step != *step || !same_instruction(evidence, &flags.evidence) {
        return None;
    }
    Some(bin_expr(
        "+",
        left.clone(),
        right.clone(),
        left.ty.clone(),
        &left.evidence,
    ))
}

/// C# `NoteSelfSubtract`（765–786）。
fn note_self_subtract(statement: &SemanticStatement, folded: &mut Counter) {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return;
    };
    let Some(id) = local_id(target) else { return };
    let matched = binary_parts(value).and_then(|(op, left, right)| {
        if !matches!(op, "-" | "subtract") || local_id(left) != Some(id) {
            return None;
        }
        let step = SemanticConstants::try_int64(right)?;
        (step != 0).then_some(step)
    });
    match matched {
        Some(step) => {
            folded
                .self_subtract
                .insert(id, (step, statement.evidence.clone()));
        }
        None => {
            folded.self_subtract.shift_remove(&id);
        }
    }
}

/// C# `NoteSelfAdd`（788–813）。
fn note_self_add(statement: &SemanticStatement, folded: &mut Counter) {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return;
    };
    let Some(id) = local_id(target) else { return };
    if let Some((op, left, right)) = binary_parts(value)
        && matches!(op, "+" | "add")
    {
        if local_id(left) == Some(id) && local_id(right) != Some(id) {
            folded
                .self_add
                .insert(id, (right.clone(), statement.evidence.clone()));
            return;
        }
        if local_id(right) == Some(id) && local_id(left) != Some(id) {
            folded
                .self_add
                .insert(id, (left.clone(), statement.evidence.clone()));
            return;
        }
    }
    folded.self_add.shift_remove(&id);
}

/// C# `EnsureSigned`（1157–1183）。
fn ensure_signed(
    operand: Arc<SemanticExpression>,
    signed_type: &TypeConstraint,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Constant { value, .. } = &operand.kind
        && let Some(raw) = SemanticConstants::try_int64_value(value)
    {
        let signed_value = match signed_type {
            TypeConstraint::Integer { width: 32, .. } => (raw as i32) as i64,
            _ => raw,
        };
        let mut node = (*operand).clone();
        node.ty = signed_type.clone();
        node.kind = SemanticExpressionKind::Constant {
            value: ConstValue::I64(signed_value),
            written_to_register: matches!(&operand.kind, SemanticExpressionKind::Constant { written_to_register, .. } if *written_to_register),
        };
        return Arc::new(node);
    }
    if let TypeConstraint::Integer {
        signedness, width, ..
    } = &operand.ty
        && *width
            == match signed_type {
                TypeConstraint::Integer { width: w, .. } => *w,
                _ => 0,
            }
        && (*signedness == Signedness::Signed || *signedness == Signedness::Unknown)
    {
        return operand;
    }
    if matches!(operand.ty, TypeConstraint::Unknown { .. }) {
        return operand;
    }
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Unary {
            operator: Arc::from("cast"),
            operand: operand.clone(),
        },
        signed_type.clone(),
        operand.evidence.clone(),
    ))
}

/// C# `InferOverflowWidth`（1185–1200）。
fn infer_overflow_width(a: &SemanticExpression, b: &SemanticExpression) -> i32 {
    let width_of = |ty: &TypeConstraint| match ty {
        TypeConstraint::Integer { width, .. } if *width > 0 => *width,
        _ => 0,
    };
    let wa = width_of(&a.ty);
    let wb = width_of(&b.ty);
    if wa == 32 || wb == 32 {
        32
    } else if wa == 64 || wb == 64 {
        64
    } else {
        0
    }
}

fn intrinsic_argument_evidence(intrinsic: &SemanticExpression) -> EvidenceSet {
    // C# `intrinsic.Evidence.Union(intrinsic.Arguments[0].Evidence)`；伪造的
    // `ResultFlagsTruth` 内联节点没有实参时只取自身证据，避免越界。
    match &intrinsic.kind {
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if !arguments.is_empty() => {
            intrinsic.evidence.union(&arguments[0].evidence)
        }
        _ => intrinsic.evidence.clone(),
    }
}

/// C# `TryFoldSignedOverflow`（1082–1152）。
fn try_fold_signed_overflow(
    overflow_set: bool,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    flags: &SemanticExpression,
    intrinsic: &SemanticExpression,
    force_addition: bool,
) -> Option<Arc<SemanticExpression>> {
    let mut is_addition = force_addition;
    let a = left.clone();
    let mut b = right.clone();
    if !is_addition
        && let SemanticExpressionKind::Unary { operator, operand } = &right.kind
        && operator.as_ref() == "-"
        && (!has_instruction_address(&flags.evidence)
            || !has_instruction_address(&right.evidence)
            || same_instruction(&flags.evidence, &right.evidence))
    {
        is_addition = true;
        b = operand.clone();
    }
    let width = infer_overflow_width(&a, &b);
    if !matches!(width, 32 | 64) {
        return None;
    }
    let ev = intrinsic_argument_evidence(intrinsic);
    let bool_type = intrinsic.ty.clone();
    let int_type = int_ty(width, Signedness::Signed, &ev);
    let a = ensure_signed(a, &int_type);
    let b = ensure_signed(b, &int_type);
    let zero = const_i64(0, int_type.clone(), &ev);
    let max = const_i64(
        if width == 32 {
            i32::MAX as i64
        } else {
            i64::MAX
        },
        int_type.clone(),
        &ev,
    );
    let min = const_i64(
        if width == 32 {
            i32::MIN as i64
        } else {
            i64::MIN
        },
        int_type.clone(),
        &ev,
    );
    let (high_check, low_check) = if is_addition {
        (
            bin_expr(
                "&&",
                bin_expr(">", b.clone(), zero.clone(), bool_type.clone(), &ev),
                bin_expr(
                    ">",
                    a.clone(),
                    bin_expr("-", max.clone(), b.clone(), int_type.clone(), &ev),
                    bool_type.clone(),
                    &ev,
                ),
                bool_type.clone(),
                &ev,
            ),
            bin_expr(
                "&&",
                bin_expr("<", b.clone(), zero.clone(), bool_type.clone(), &ev),
                bin_expr(
                    "<",
                    a.clone(),
                    bin_expr("-", min.clone(), b.clone(), int_type.clone(), &ev),
                    bool_type.clone(),
                    &ev,
                ),
                bool_type.clone(),
                &ev,
            ),
        )
    } else {
        (
            bin_expr(
                "&&",
                bin_expr("<", b.clone(), zero.clone(), bool_type.clone(), &ev),
                bin_expr(
                    ">",
                    a.clone(),
                    bin_expr("+", max.clone(), b.clone(), int_type.clone(), &ev),
                    bool_type.clone(),
                    &ev,
                ),
                bool_type.clone(),
                &ev,
            ),
            bin_expr(
                "&&",
                bin_expr(">", b.clone(), zero.clone(), bool_type.clone(), &ev),
                bin_expr(
                    "<",
                    a.clone(),
                    bin_expr("+", min.clone(), b.clone(), int_type.clone(), &ev),
                    bool_type.clone(),
                    &ev,
                ),
                bool_type.clone(),
                &ev,
            ),
        )
    };
    let overflow = bin_expr("||", high_check, low_check, bool_type.clone(), &ev);
    Some(if overflow_set {
        overflow
    } else {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("!"),
                operand: overflow.clone(),
            },
            bool_type,
            ev,
        ))
    })
}

/// C# `TryMaskAndValue`（1653–1673）。
fn try_mask_and_value(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
) -> Option<(i64, Arc<SemanticExpression>)> {
    if let Some(mask) = is_literal(left) {
        return Some((mask, right.clone()));
    }
    if let Some(mask) = is_literal(right) {
        return Some((mask, left.clone()));
    }
    None
}

/// C# `IsFullWidthMask`（1679–1693）。
fn is_full_width_mask(mask: i64, ty: &TypeConstraint) -> bool {
    let TypeConstraint::Integer { width, .. } = ty else {
        return false;
    };
    if !(1..=64).contains(width) {
        return false;
    }
    if *width == 64 {
        return mask == -1;
    }
    mask == (((1u64 << *width) - 1) as i64)
}

/// C# `TryFoldBitTest(condition, flags, intrinsic)`（1208–1256）。
fn try_fold_bit_test_condition(
    condition: &str,
    flags: &Arc<SemanticExpression>,
    intrinsic: &Arc<SemanticExpression>,
) -> Option<Arc<SemanticExpression>> {
    if !matches!(condition, "ne" | "eq") {
        return None;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &flags.kind
    else {
        return None;
    };
    if name.as_ref() != "arm64.nzcv.and" || arguments.len() != 2 {
        return None;
    }
    let (mask, value) = try_mask_and_value(
        &Arc::new(arguments[0].clone()),
        &Arc::new(arguments[1].clone()),
    )?;
    let positive = condition == "ne";
    if matches!(&value.ty, TypeConstraint::Integer { width: 1, .. }) && mask == 1 {
        return Some(if positive {
            value
        } else {
            negate(value, &intrinsic.evidence)
        });
    }
    let evidence = intrinsic.evidence.clone();
    if is_full_width_mask(mask, &value.ty) {
        let zero = const_i64(0, value.ty.clone(), &evidence);
        return Some(bin_expr(
            if positive { "!=" } else { "==" },
            value,
            zero,
            intrinsic.ty.clone(),
            &evidence,
        ));
    }
    let bits = if (i32::MIN as i64..=i32::MAX as i64).contains(&mask) {
        32
    } else {
        64
    };
    let mask_type = int_ty(bits, Signedness::Unsigned, &evidence);
    let masked = bin_expr(
        "&",
        value.clone(),
        const_i64(mask, mask_type.clone(), &evidence),
        mask_type.clone(),
        &evidence,
    );
    Some(bin_expr(
        if positive { "!=" } else { "==" },
        masked,
        const_i64(0, mask_type, &evidence),
        intrinsic.ty.clone(),
        &evidence,
    ))
}

/// C# `TryFoldBitTest(expression, …)`（2840–2869）：`tbz`/`tbnz` 测一位。
fn try_fold_bit_test_expr(
    expression: &Arc<SemanticExpression>,
    folded: &mut Counter,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "arm64.tbnz" | "arm64.tbz") || arguments.len() != 2 {
        return None;
    }
    let value = Arc::new(arguments[0].clone());
    let position_value = constant_value(&arguments[1])?;
    let position = SemanticConstants::try_int64_value(position_value)?;
    if !(0..=63).contains(&position) {
        return None;
    }
    let integer = int_ty(64, Signedness::Unsigned, &value.evidence);
    let masked = bin_expr(
        "&",
        value.clone(),
        const_i64(1i64 << position, integer.clone(), &expression.evidence),
        integer.clone(),
        &value.evidence,
    );
    folded.value += 1;
    Some(bin_expr(
        if name.as_ref() == "arm64.tbnz" {
            "!="
        } else {
            "=="
        },
        masked,
        const_i64(0, integer, &expression.evidence),
        expression.ty.clone(),
        &expression.evidence.union(&value.evidence),
    ))
}

/// C# `CarryFlagCode`（1267–1272）。
fn carry_flag_code(name: &str) -> Option<&'static str> {
    match name {
        "arm64.adc" | "arm64.adcs" => Some("cs"),
        "arm64.sbc" | "arm64.sbcs" | "arm64.ngc" | "arm64.ngcs" => Some("cc"),
        _ => None,
    }
}

/// C# `BuildCarryArithmetic`（1318–1354）。
fn build_carry_arithmetic(
    is_add: bool,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    carry_or_borrow: Arc<SemanticExpression>,
    target_type: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    let result_type = if matches!(target_type, TypeConstraint::Integer { .. }) {
        target_type
    } else if matches!(left.ty, TypeConstraint::Integer { .. }) {
        left.ty.clone()
    } else {
        int_ty(64, Signedness::Signed, evidence)
    };
    let op = if is_add { "+" } else { "-" };
    let sum_or_diff = if is_add && is_literal(&right) == Some(0) {
        left.clone()
    } else if is_add && is_literal(&left) == Some(0) {
        right.clone()
    } else {
        bin_expr(
            op,
            left.clone(),
            right.clone(),
            result_type.clone(),
            evidence,
        )
    };
    if let Some(bit) = is_literal(&carry_or_borrow) {
        return if bit == 0 {
            sum_or_diff
        } else {
            bin_expr(
                op,
                sum_or_diff,
                const_i64(1, result_type.clone(), evidence),
                result_type,
                evidence,
            )
        };
    }
    let carry_delta = make_intrinsic(
        "ssa.select",
        vec![
            carry_or_borrow,
            const_i64(1, result_type.clone(), evidence),
            const_i64(0, result_type.clone(), evidence),
        ],
        result_type.clone(),
        evidence,
    );
    bin_expr(op, sum_or_diff, carry_delta, result_type, evidence)
}

/// C# `TryFoldCarryArithmetic`（1279–1316）。
fn try_fold_carry_arithmetic(
    expression: &Arc<SemanticExpression>,
    folded: &mut Counter,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if arguments.len() != 3 {
        return None;
    }
    let code = carry_flag_code(name)?;
    let left = Arc::new(arguments[0].clone());
    let right = Arc::new(arguments[1].clone());
    let flag_arg = Arc::new(arguments[2].clone());
    let is_add = code == "cs";
    let bool_type = int_ty(1, Signedness::Unsigned, &expression.evidence);
    let already_boolean = (matches!(&flag_arg.ty, TypeConstraint::Integer { width: 1, .. })
        && !matches!(
            flag_arg.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ))
        || matches!(&flag_arg.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"));
    let carry = if already_boolean {
        flag_arg
    } else {
        let probe = make_intrinsic(
            &format!("arm64.condition.{code}"),
            vec![flag_arg],
            bool_type,
            &expression.evidence,
        );
        let folded_carry = rewrite_expression(probe, folded);
        if matches!(&folded_carry.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref().starts_with("arm64.condition."))
        {
            return None;
        }
        folded_carry
    };
    Some(build_carry_arithmetic(
        is_add,
        left,
        right,
        carry,
        expression.ty.clone(),
        &expression.evidence,
    ))
}

/// C# `IsResultFlags`（2881–2883）。
fn is_result_flags(value: &SemanticExpression) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return false;
    };
    (matches!(name.as_ref(), "arm64.nzcv.and" | "arm64.nzcv.add") && arguments.len() == 2)
        || (name.as_ref() == "arm64.nzcv.result" && arguments.len() == 1)
}

/// C# `TryFoldResultFlags`（1356–1651）。
fn try_fold_result_flags(
    condition: &str,
    flags: &Arc<SemanticExpression>,
    intrinsic: &Arc<SemanticExpression>,
    folded: Option<&mut Counter>,
) -> Option<Arc<SemanticExpression>> {
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &flags.kind
        && name.as_ref() == "arm64.nzcv.result"
        && arguments.len() == 1
    {
        let result_val = Arc::new(arguments[0].clone());
        let res_ev = intrinsic.evidence.union(&flags.evidence);
        let res_width = integer_width(&result_val.ty);
        let res_rel = |op: &str, a: Arc<SemanticExpression>, b: Arc<SemanticExpression>| {
            bin_expr(op, a, b, intrinsic.ty.clone(), &res_ev)
        };
        let res_truth = |v: bool| const_i64(if v { 1 } else { 0 }, intrinsic.ty.clone(), &res_ev);
        if matches!(condition, "hs" | "cs" | "hi" | "vs") {
            return Some(res_truth(false));
        }
        if matches!(condition, "lo" | "cc" | "ls" | "vc") {
            return Some(res_truth(true));
        }
        let signed_res_type = if matches!(res_width, 32 | 64) {
            int_ty(res_width, Signedness::Signed, &res_ev)
        } else {
            result_val.ty.clone()
        };
        let zero_res = const_i64(0, signed_res_type, &res_ev);
        return match condition {
            "eq" => Some(res_rel("==", result_val, zero_res)),
            "ne" => Some(res_rel("!=", result_val, zero_res)),
            "mi" | "lt" if matches!(res_width, 32 | 64) => Some(res_rel("<", result_val, zero_res)),
            "pl" | "ge" if matches!(res_width, 32 | 64) => {
                Some(res_rel(">=", result_val, zero_res))
            }
            "gt" if matches!(res_width, 32 | 64) => Some(res_rel(">", result_val, zero_res)),
            "le" if matches!(res_width, 32 | 64) => Some(res_rel("<=", result_val, zero_res)),
            _ => None,
        };
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &flags.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "arm64.nzcv.and" | "arm64.nzcv.add") || arguments.len() != 2 {
        return None;
    }
    let left = Arc::new(arguments[0].clone());
    let right = Arc::new(arguments[1].clone());
    let evidence = intrinsic.evidence.union(&flags.evidence);
    let width = integer_width(&left.ty).max(integer_width(&right.ty));
    let relation = |op: &str, a: Arc<SemanticExpression>, b: Arc<SemanticExpression>| {
        bin_expr(op, a, b, intrinsic.ty.clone(), &evidence)
    };
    let truth = |v: bool| const_i64(if v { 1 } else { 0 }, intrinsic.ty.clone(), &evidence);
    if name.as_ref() == "arm64.nzcv.and" {
        if matches!(condition, "hs" | "cs" | "hi" | "vs") {
            return Some(truth(false));
        }
        if matches!(condition, "lo" | "cc" | "ls" | "vc") {
            return Some(truth(true));
        }
        let result_type = if matches!(width, 32 | 64) {
            int_ty(width, Signedness::Signed, &evidence)
        } else {
            left.ty.clone()
        };
        let masked = bin_expr(
            "&",
            left.clone(),
            right.clone(),
            result_type.clone(),
            &evidence,
        );
        let zero = const_i64(0, result_type, &evidence);
        return match condition {
            "eq" => Some(relation("==", masked, zero)),
            "ne" => Some(relation("!=", masked, zero)),
            "mi" | "lt" if matches!(width, 32 | 64) => Some(relation("<", masked, zero)),
            "pl" | "ge" if matches!(width, 32 | 64) => Some(relation(">=", masked, zero)),
            "gt" if matches!(width, 32 | 64) => Some(relation(">", masked, zero)),
            "le" if matches!(width, 32 | 64) => Some(relation("<=", masked, zero)),
            _ => None,
        };
    }
    if !matches!(width, 32 | 64) {
        return None;
    }
    if matches!(condition, "vs" | "vc") {
        return try_fold_signed_overflow(condition == "vs", left, right, flags, intrinsic, true);
    }
    // 先检查同指令原地加法 SelfAdd（包括常数情形）。
    let mut already_sum: Option<Arc<SemanticExpression>> = None;
    let mut other_addend: Option<Arc<SemanticExpression>> = None;
    if let Some(counter) = folded.as_deref() {
        if let Some(left_id) = local_id(&left)
            && let Some((other, update_evidence)) = counter.self_add.get(&left_id)
            && same_instruction(update_evidence, &flags.evidence)
            && **other == *right
        {
            already_sum = Some(left.clone());
            other_addend = Some(right.clone());
        } else if let Some(right_id) = local_id(&right)
            && let Some((other, update_evidence)) = counter.self_add.get(&right_id)
            && same_instruction(update_evidence, &flags.evidence)
            && **other == *left
        {
            already_sum = Some(right.clone());
            other_addend = Some(left.clone());
        }
    }
    if let (Some(already_sum), Some(other_addend)) = (already_sum, other_addend) {
        let signed_self = int_ty(width, Signedness::Signed, &evidence);
        let zero_self = const_i64(0, signed_self.clone(), &evidence);
        if matches!(condition, "hs" | "cs" | "lo" | "cc") {
            return Some(relation(
                if matches!(condition, "hs" | "cs") {
                    "<"
                } else {
                    ">="
                },
                with_unsigned_type(already_sum, width),
                with_unsigned_type(other_addend, width),
            ));
        }
        if matches!(condition, "eq" | "ne" | "mi" | "pl") {
            return Some(match condition {
                "eq" => relation("==", already_sum, zero_self),
                "ne" => relation("!=", already_sum, zero_self),
                "mi" => relation("<", already_sum, zero_self),
                _ => relation(">=", already_sum, zero_self),
            });
        }
        if matches!(condition, "hi" | "ls") {
            let carry = relation(
                "<",
                with_unsigned_type(already_sum.clone(), width),
                with_unsigned_type(other_addend.clone(), width),
            );
            let non_zero = relation("!=", already_sum.clone(), zero_self.clone());
            return Some(if condition == "hi" {
                bin_expr("&&", carry, non_zero, intrinsic.ty.clone(), &evidence)
            } else {
                bin_expr(
                    "||",
                    negate(carry, &evidence),
                    relation("==", already_sum, zero_self),
                    intrinsic.ty.clone(),
                    &evidence,
                )
            });
        }
        // lt/ge/gt/le 需结合 V 标志，不能只看已改写后的 alreadySum。
        return None;
    }
    let (value, mut addend) = if let Some(addend) = is_literal(&right) {
        (left.clone(), addend)
    } else if let Some(addend) = is_literal(&left) {
        (right.clone(), addend)
    } else {
        // `adds dst, a, b`（a、b 均为非原地改写的变量操作数）
        let signed = int_ty(width, Signedness::Signed, &evidence);
        let unsigned = int_ty(width, Signedness::Unsigned, &evidence);
        let u_left = with_unsigned_type(left.clone(), width);
        let u_right = with_unsigned_type(right.clone(), width);
        let u_sum = bin_expr("+", u_left.clone(), u_right, unsigned, &evidence);
        let sum = bin_expr("+", left.clone(), right.clone(), signed.clone(), &evidence);
        let none = const_i64(0, signed.clone(), &evidence);
        if matches!(condition, "hs" | "cs" | "lo" | "cc") {
            return Some(relation(
                if matches!(condition, "hs" | "cs") {
                    "<"
                } else {
                    ">="
                },
                u_sum,
                u_left,
            ));
        }
        if matches!(condition, "hi" | "ls") {
            let carry = relation("<", u_sum.clone(), u_left.clone());
            let non_zero = relation("!=", sum.clone(), none.clone());
            return Some(if condition == "hi" {
                bin_expr("&&", carry, non_zero, intrinsic.ty.clone(), &evidence)
            } else {
                bin_expr(
                    "||",
                    relation(">=", u_sum, u_left),
                    relation("==", sum, none),
                    intrinsic.ty.clone(),
                    &evidence,
                )
            });
        }
        if matches!(condition, "lt" | "ge" | "gt" | "le") {
            if width == 32 {
                let wide_type = int_ty(64, Signedness::Signed, &evidence);
                let wide_left = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("sign_extend"),
                        operand: ensure_signed(left.clone(), &signed),
                    },
                    wide_type.clone(),
                    evidence.clone(),
                ));
                let wide_right = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("sign_extend"),
                        operand: ensure_signed(right.clone(), &signed),
                    },
                    wide_type.clone(),
                    evidence.clone(),
                ));
                let wide_sum = bin_expr("+", wide_left, wide_right, wide_type.clone(), &evidence);
                let wide_zero = const_i64(0, wide_type, &evidence);
                return Some(match condition {
                    "lt" => relation("<", wide_sum, wide_zero),
                    "ge" => relation(">=", wide_sum, wide_zero),
                    "gt" => relation(">", wide_sum, wide_zero),
                    _ => relation("<=", wide_sum, wide_zero),
                });
            }
            // 64 位精确关系：N != V 等价于 (a + b < 0) != overflow(a, b)
            if let Some(ovf) =
                try_fold_signed_overflow(true, left.clone(), right.clone(), flags, intrinsic, true)
            {
                let neg = relation("<", sum.clone(), none.clone());
                let lt_expr = bin_expr(
                    "!=",
                    neg.clone(),
                    ovf.clone(),
                    intrinsic.ty.clone(),
                    &evidence,
                );
                let ge_expr = bin_expr("==", neg, ovf, intrinsic.ty.clone(), &evidence);
                return Some(match condition {
                    "lt" => lt_expr,
                    "ge" => ge_expr,
                    "gt" => bin_expr(
                        "&&",
                        relation("!=", sum.clone(), none.clone()),
                        ge_expr,
                        intrinsic.ty.clone(),
                        &evidence,
                    ),
                    _ => bin_expr(
                        "||",
                        relation("==", sum, none),
                        lt_expr,
                        intrinsic.ty.clone(),
                        &evidence,
                    ),
                });
            }
        }
        return match condition {
            "eq" => Some(relation("==", sum, none)),
            "ne" => Some(relation("!=", sum, none)),
            "mi" => Some(relation("<", sum, none)),
            "pl" => Some(relation(">=", sum, none)),
            _ => None,
        };
    };
    if width == 32 {
        addend = (addend as i32) as i64;
    }
    if addend == 0 || (width == 32 && addend == i32::MIN as i64) || addend == i64::MIN {
        return None;
    }
    let signed_type = int_ty(width, Signedness::Signed, &evidence);
    let negated = const_i64(addend.wrapping_neg(), signed_type.clone(), &evidence);
    match condition {
        "eq" => Some(relation("==", value, negated)),
        "ne" => Some(relation("!=", value, negated)),
        "lt" => Some(relation("<", value, negated)),
        "ge" => Some(relation(">=", value, negated)),
        "gt" => Some(relation(">", value, negated)),
        "le" => Some(relation("<=", value, negated)),
        "mi" | "pl" => {
            let sum = bin_expr(
                "+",
                value.clone(),
                const_i64(addend, signed_type.clone(), &evidence),
                signed_type.clone(),
                &evidence,
            );
            Some(relation(
                if condition == "mi" { "<" } else { ">=" },
                sum,
                const_i64(0, signed_type, &evidence),
            ))
        }
        "hs" | "cs" | "lo" | "cc" => {
            let unsigned_type = int_ty(width, Signedness::Unsigned, &evidence);
            let threshold = if width == 32 {
                (addend.wrapping_neg() as i32 as u32) as u64
            } else {
                addend.wrapping_neg() as u64
            };
            if threshold
                == if width == 32 {
                    u32::MAX as u64
                } else {
                    u64::MAX
                }
            {
                return Some(relation(
                    if matches!(condition, "hs" | "cs") {
                        "=="
                    } else {
                        "!="
                    },
                    value,
                    const_i64(-1, signed_type, &evidence),
                ));
            }
            Some(relation(
                if matches!(condition, "hs" | "cs") {
                    ">="
                } else {
                    "<"
                },
                with_unsigned_type(value, width),
                Arc::new(SemanticExpression::constant(
                    ConstValue::U64(threshold),
                    unsigned_type,
                    evidence.clone(),
                )),
            ))
        }
        _ => None,
    }
}

/// C# `ResultFlagsTruth`（2886–2894）。
fn result_flags_truth(
    code: &str,
    ty: &TypeConstraint,
    produced: &Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let fake = make_intrinsic(
        &format!("arm64.condition.{code}"),
        vec![],
        ty.clone(),
        evidence,
    );
    try_fold_result_flags(code, produced, &fake, None)
}

/// C# `TryEvaluateNzcv`（2272–2300）：按 ARM NZCV 位（N=bit3, Z=bit2, C=bit1, V=bit0）求条件码。
fn try_evaluate_nzcv(condition: &str, nzcv: i32) -> Option<bool> {
    let n = nzcv & 8 != 0;
    let z = nzcv & 4 != 0;
    let c = nzcv & 2 != 0;
    let v = nzcv & 1 != 0;
    match condition {
        "eq" => Some(z),
        "ne" => Some(!z),
        "cs" | "hs" => Some(c),
        "cc" | "lo" => Some(!c),
        "mi" => Some(n),
        "pl" => Some(!n),
        "vs" => Some(v),
        "vc" => Some(!v),
        "hi" => Some(c && !z),
        "ls" => Some(!c || z),
        "ge" => Some(n == v),
        "lt" => Some(n != v),
        "gt" => Some(!z && n == v),
        "le" => Some(z || n != v),
        "al" | "nv" => Some(true),
        _ => None,
    }
}

/// C# `SignBitRelation`（2305–2339）。
fn sign_bit_relation(
    condition: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    rebased: bool,
    result_type: TypeConstraint,
    ev: &EvidenceSet,
) -> Arc<SemanticExpression> {
    let sign_op = if condition == "mi" { "<" } else { ">=" };
    let left_width = integer_width(&left.ty);
    let right_width = integer_width(&right.ty);
    let diff_width = if matches!(left_width, 32 | 64) {
        left_width
    } else if matches!(right_width, 32 | 64) {
        right_width
    } else {
        32
    };
    let signed_type = int_ty(diff_width, Signedness::Signed, ev);
    let zero = const_i64(0, signed_type.clone(), ev);
    let subject = if is_literal(&right) == Some(0) {
        ensure_signed(left.clone(), &signed_type)
    } else if rebased
        && let Some((op, base_var, step)) = binary_parts(&left)
        && op == "+"
        && is_literal(step)
            .is_some_and(|step_lit| is_literal(&right).is_some_and(|cmp_lit| step_lit == cmp_lit))
    {
        ensure_signed(base_var.clone(), &signed_type)
    } else {
        bin_expr(
            "-",
            ensure_signed(left.clone(), &signed_type),
            ensure_signed(right.clone(), &signed_type),
            signed_type.clone(),
            ev,
        )
    };
    let sign_relation = bin_expr(sign_op, subject, zero, result_type, ev);
    fold_constant_compare(&sign_relation).unwrap_or(sign_relation)
}

/// C# `FoldConstantCompare`（1756–1784）。
fn fold_constant_compare(binary: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    let (operator, left, right) = binary_parts(binary)?;
    let left_value = is_literal(left)?;
    let right_value = is_literal(right)?;
    let unsigned = matches!(
        &left.ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    ) || matches!(
        &right.ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    );
    let width = unsigned_compare_width(left, right);
    let u_left = if width == 32 {
        (left_value as u32) as u64
    } else {
        left_value as u64
    };
    let u_right = if width == 32 {
        (right_value as u32) as u64
    } else {
        right_value as u64
    };
    let passed = match operator {
        "==" => Some(if unsigned {
            u_left == u_right
        } else {
            left_value == right_value
        }),
        "!=" => Some(if unsigned {
            u_left != u_right
        } else {
            left_value != right_value
        }),
        "<" => Some(if unsigned {
            u_left < u_right
        } else {
            left_value < right_value
        }),
        ">" => Some(if unsigned {
            u_left > u_right
        } else {
            left_value > right_value
        }),
        "<=" => Some(if unsigned {
            u_left <= u_right
        } else {
            left_value <= right_value
        }),
        ">=" => Some(if unsigned {
            u_left >= u_right
        } else {
            left_value >= right_value
        }),
        _ => None,
    }?;
    Some(const_i64(
        if passed { 1 } else { 0 },
        binary.ty.clone(),
        &binary.evidence,
    ))
}

/// C# `FoldOffsetCompare`（1704–1754）。
fn fold_offset_compare(
    relation: &Arc<SemanticExpression>,
    allow_ordering_fold: bool,
) -> Arc<SemanticExpression> {
    let Some((operator, left, right)) = binary_parts(relation) else {
        return relation.clone();
    };
    if !matches!(operator, "<" | "<=" | ">" | ">=" | "==" | "!=") {
        return relation.clone();
    }
    if !allow_ordering_fold && !matches!(operator, "==" | "!=") {
        return relation.clone();
    }
    let Some((offset_op, offset_left, step)) = binary_parts(left) else {
        return relation.clone();
    };
    if !matches!(offset_op, "+" | "-") {
        return relation.clone();
    }
    if !matches!(
        offset_left.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
    ) {
        return relation.clone();
    }
    let Some(c) = is_literal(step) else {
        return relation.clone();
    };
    let Some(k) = is_literal(right) else {
        return relation.clone();
    };
    if matches!(right.ty, TypeConstraint::Float { .. }) {
        return relation.clone();
    }
    let with_right =
        |new_left: Arc<SemanticExpression>, new_right: Arc<SemanticExpression>, new_op: &str| {
            bin_expr(
                new_op,
                new_left,
                new_right,
                relation.ty.clone(),
                &relation.evidence,
            )
        };
    // 无符号判等在模算术下必须按目标宽度回绕。
    if matches!(operator, "==" | "!=") {
        let unsigned_width = match &offset_left.ty {
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                width,
                ..
            } => Some(*width),
            _ => match &right.ty {
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    width,
                    ..
                } if *width > 0 => Some(*width),
                _ => None,
            },
        };
        if let Some(uw) = unsigned_width {
            let raw_bound = if offset_op == "+" {
                k.wrapping_sub(c)
            } else {
                k.wrapping_add(c)
            };
            let unsigned_type = int_ty(
                if matches!(uw, 32 | 64) { uw } else { 32 },
                Signedness::Unsigned,
                &right.evidence,
            );
            let wrapped = if matches!(&unsigned_type, TypeConstraint::Integer { width, .. } if *width <= 32)
            {
                ConstValue::U32(raw_bound as u32)
            } else {
                ConstValue::U64(raw_bound as u64)
            };
            return with_right(
                offset_left.clone(),
                Arc::new(SemanticExpression::constant(
                    wrapped,
                    unsigned_type,
                    right.evidence.clone(),
                )),
                operator,
            );
        }
    }
    let bound = if offset_op == "+" {
        k.checked_sub(c)
    } else {
        k.checked_add(c)
    };
    let Some(bound) = bound else {
        return relation.clone();
    };
    if matches!(&right.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
        && !(i32::MIN as i64..=i32::MAX as i64).contains(&bound)
    {
        return relation.clone();
    }
    let (op, value) = match (operator, bound) {
        (">", -1) => (">=", 0),
        ("<=", -1) => ("<", 0),
        _ => (operator, bound),
    };
    with_right(
        offset_left.clone(),
        const_i64(value, right.ty.clone(), &right.evidence),
        op,
    )
}

/// C# `Unordered`（2406–2474）。
fn unordered(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    ty: &TypeConstraint,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let width = match (&left.ty, &right.ty) {
        (TypeConstraint::Float { width, .. }, _) => Some(*width),
        (_, TypeConstraint::Float { width, .. }) => Some(*width),
        _ => None,
    }?;
    if !matches!(width, 32 | 64) {
        return None;
    }
    let floating = TypeConstraint::Float {
        width,
        evidence: evidence.clone(),
    };
    let always_true = const_i64(1, ty.clone(), evidence);
    let isnan = |operand: &Arc<SemanticExpression>| -> Option<Arc<SemanticExpression>> {
        match &operand.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(single),
                ..
            } => {
                return single.is_nan().then(|| always_true.clone());
            }
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(wide),
                ..
            } => {
                return wide.is_nan().then(|| always_true.clone());
            }
            SemanticExpressionKind::Constant { value, .. } => {
                if matches!(
                    value,
                    ConstValue::I8(_)
                        | ConstValue::I16(_)
                        | ConstValue::I32(_)
                        | ConstValue::I64(_)
                        | ConstValue::U8(_)
                        | ConstValue::U16(_)
                        | ConstValue::U32(_)
                        | ConstValue::U64(_)
                ) && let Some(bits) = SemanticConstants::try_int64_value(value)
                {
                    let is_raw_nan = if width == 64 {
                        f64::from_bits(bits as u64).is_nan()
                    } else {
                        f32::from_bits(bits as u32).is_nan()
                    };
                    return is_raw_nan.then(|| always_true.clone());
                }
            }
            _ => {}
        }
        let declaring = TypeKey::new(
            Arc::from("mscorlib.dll"),
            Arc::from("System"),
            Arc::from(if width == 64 { "Double" } else { "Single" }),
        );
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(MethodKey::new(declaring, Arc::from("IsNaN"))),
                display_name: Arc::from("IsNaN"),
                receiver: None,
                arguments: Arc::from(vec![(**operand).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![floating.clone()]),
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
            ty.clone(),
            evidence.clone(),
        )))
    };
    let first = isnan(left);
    if first.as_ref().is_some_and(|f| Arc::ptr_eq(f, &always_true)) {
        return Some(always_true);
    }
    let second = if left.kind == right.kind {
        None
    } else {
        isnan(right)
    };
    if second
        .as_ref()
        .is_some_and(|s| Arc::ptr_eq(s, &always_true))
    {
        return Some(always_true);
    }
    match (first, second) {
        (None, None) => Some(const_i64(0, ty.clone(), evidence)),
        (Some(only), None) | (None, Some(only)) => Some(only),
        (Some(first), Some(second)) => Some(bin_expr("||", first, second, ty.clone(), evidence)),
    }
}

/// C# `IsFloatConstant`（2581–2583）。
fn is_float_constant(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::F32(_) | ConstValue::F64(_),
            ..
        }
    ) || matches!(expression.ty, TypeConstraint::Float { .. })
}

/// C# `TrySelectBits`（2024–2053）。
fn try_select_bits(expression: &SemanticExpression) -> Option<(Arc<SemanticExpression>, bool)> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "ssa.select" || arguments.len() != 3 {
        return None;
    }
    if matches!(expression.ty, TypeConstraint::Float { .. }) {
        return None;
    }
    let test = Arc::new(arguments[0].clone());
    let when_true = &arguments[1];
    let when_false = &arguments[2];
    if is_float_constant(when_true) || is_float_constant(when_false) {
        return None;
    }
    let true_value = is_literal(when_true)?;
    let false_value = is_literal(when_false)?;
    if true_value == false_value || !matches!(true_value, 0 | 1) || !matches!(false_value, 0 | 1) {
        return None;
    }
    Some((test, true_value == 1))
}

fn local_use_counts(method: &SemanticMethod) -> IndexMap<i32, i32> {
    let mut counts: IndexMap<i32, i32> = IndexMap::new();
    for block in method.blocks.iter() {
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                        for node in khymics_core::ir::SemanticExpressionWalk::all(Some(target)) {
                            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                                *counts.entry(*id).or_insert(0) += 1;
                            }
                        }
                    }
                    for node in khymics_core::ir::SemanticExpressionWalk::all(Some(value)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            *counts.entry(*id).or_insert(0) += 1;
                        }
                    }
                }
                _ => {
                    for node in khymics_core::ir::SemanticExpressionWalk::all_statement(statement) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            *counts.entry(*id).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
    }
    counts
}

fn inline_pure_local(
    expression: Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let mut current = expression;
    let mut changed = false;
    for _ in 0..4 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            break;
        };
        if folded.local_uses.get(id).copied().unwrap_or(0) != 1 {
            break;
        }
        let Some(definition) = folded.definitions.get(id) else {
            break;
        };
        if super::delegate_invoke_folding::DelegateInvokeFolding::has_side_effects(definition) {
            break;
        }
        current = definition.clone();
        changed = true;
    }
    changed.then_some(current)
}

fn inline_select_branches(
    expression: &Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
        return None;
    }
    let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
    let mut changed = false;
    for index in [1usize, 2usize] {
        let branch = Arc::new(new_arguments[index].clone());
        if let Some(inlined) = inline_pure_local(branch, folded) {
            new_arguments[index] = (*inlined).clone();
            changed = true;
        }
    }
    if !changed {
        return None;
    }
    let mut node = (**expression).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic { arguments: slot, .. } = &mut node.kind {
        *slot = Arc::from(new_arguments);
    }
    Some(Arc::new(node))
}

/// 两臂相同的 select 恒等于那一臂。
fn try_fold_select_identity(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "ssa.select" || arguments.len() != 3 {
        return None;
    }
    if crate::structuring::flow_equivalence::StructuralEquality::equal_expression(
        &arguments[1],
        &arguments[2],
    ) {
        return Some(Arc::new(arguments[1].clone()));
    }
    None
}

/// C# `TryFoldSelectTruth`（2002–2022）。
fn try_fold_select_truth(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    let (operator, left, right) = binary_parts(expression)?;
    if !matches!(operator, "==" | "!=") {
        return None;
    }
    let constant = constant_value(right)?;
    if !is_zero_value(constant) && !is_one_value(constant) {
        return None;
    }
    let (condition, when_true_is_one) = try_select_bits(left)?;
    let mut negate_result = if operator == "==" {
        is_zero_value(constant)
    } else {
        is_one_value(constant)
    };
    if !when_true_is_one {
        negate_result = !negate_result;
    }
    Some(if negate_result {
        negate(condition, &expression.evidence)
    } else {
        condition
    })
}

/// C# `TryFoldSelectCondition`（2058–2064）。
fn try_fold_select_condition(
    expression: &Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let (condition, when_true_is_one) = try_select_bits(expression)?;
    if !is_boolean_valued(&condition, folded) {
        return None;
    }
    Some(if when_true_is_one {
        condition
    } else {
        negate(condition, &expression.evidence)
    })
}

/// `select(x != 0, 1, x)` 恒等于 `x != 0`：x 为 0 时两臂都得到 0。
fn try_fold_select_self_truth(
    expression: &Arc<SemanticExpression>,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "ssa.select" || arguments.len() != 3 {
        return None;
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &arguments[0].kind
    else {
        return None;
    };
    let Some(constant) = constant_value(right) else {
        return None;
    };
    if operator.as_ref() != "!=" || !is_zero_value(constant) || is_literal(&arguments[1]) != Some(1) {
        return None;
    }
    if !crate::structuring::flow_equivalence::StructuralEquality::equal_expression(
        left,
        &arguments[2],
    ) {
        return None;
    }
    Some(Arc::new(arguments[0].clone()))
}

/// C# `TryFoldSelectBoolean`（2207–2266）。
fn try_fold_select_boolean(
    expression: &Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "ssa.select" || arguments.len() != 3 {
        return None;
    }
    let test = Arc::new(arguments[0].clone());
    let when_true = Arc::new(arguments[1].clone());
    let when_false = Arc::new(arguments[2].clone());
    if !is_boolean_valued(&test, folded) {
        return None;
    }
    let true_zero = is_literal(&when_true) == Some(0);
    let true_one = is_literal(&when_true) == Some(1);
    let false_zero = is_literal(&when_false) == Some(0);
    let false_one = is_literal(&when_false) == Some(1);
    if true_zero && is_boolean_valued(&when_false, folded) {
        return Some(bin_expr(
            "&&",
            negate(test, &expression.evidence),
            when_false,
            expression.ty.clone(),
            &expression.evidence,
        ));
    }
    if true_one && is_boolean_valued(&when_false, folded) {
        return Some(bin_expr(
            "||",
            test,
            when_false,
            expression.ty.clone(),
            &expression.evidence,
        ));
    }
    if false_zero && is_boolean_valued(&when_true, folded) {
        return Some(bin_expr(
            "&&",
            test,
            when_true,
            expression.ty.clone(),
            &expression.evidence,
        ));
    }
    if false_one && is_boolean_valued(&when_true, folded) {
        return Some(bin_expr(
            "||",
            negate(test, &expression.evidence),
            when_true,
            expression.ty.clone(),
            &expression.evidence,
        ));
    }
    if is_boolean_valued(&test, folded) {
        let same_as_test = |branch: &Arc<SemanticExpression>| {
            crate::structuring::flow_equivalence::StructuralEquality::equal_expression(
                branch, &test,
            )
        };
        // select(c, x, c)：c 为假时结果就是 c（假），c 为真时取 x ⇒ c && x。
        if same_as_test(&when_false) {
            if true_one || matches!(is_literal(&when_true), Some(1)) {
                return Some(test.clone());
            }
            if is_boolean_valued(&when_true, folded) {
                return Some(bin_expr(
                    "&&",
                    test,
                    when_true,
                    expression.ty.clone(),
                    &expression.evidence,
                ));
            }
        }
        // select(c, c, y)：c 为真时结果就是 c（真），c 为假时取 y ⇒ c || y。
        if same_as_test(&when_true) {
            if false_zero || matches!(is_literal(&when_false), Some(0)) {
                return Some(test.clone());
            }
            if is_boolean_valued(&when_false, folded) {
                return Some(bin_expr(
                    "||",
                    test,
                    when_false,
                    expression.ty.clone(),
                    &expression.evidence,
                ));
            }
        }
    }
    None
}

/// C# `TryFoldConditionCode`（2071–2123）：NZCV 立即数求值 + 条件码分配进 select 两臂。
fn try_fold_condition_code(
    expression: &Arc<SemanticExpression>,
    folded: &mut Counter,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if arguments.len() != 1 {
        return None;
    }
    let condition = name.strip_prefix("arm64.condition.")?;
    let inner = resolve_flags(Arc::new(arguments[0].clone()), folded);
    if let Some(nzcv) = is_literal(&inner)
        && (0..=15).contains(&nzcv)
        && let Some(passed) = try_evaluate_nzcv(condition, nzcv as i32)
    {
        folded.value += 1;
        return Some(const_i64(
            if passed { 1 } else { 0 },
            expression.ty.clone(),
            &expression.evidence,
        ));
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name: inner_name,
        arguments: inner_args,
        ..
    } = &inner.kind
    else {
        return None;
    };
    if !matches!(inner_name.as_ref(), "ssa.select" | "cselect") || inner_args.len() != 3 {
        return None;
    }
    let test = inner_args[0].clone();
    let when_true = inner_args[1].clone();
    let when_false = inner_args[2].clone();
    folded.value += 1;
    let distributed = {
        let mut node = (**expression).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: slot, ..
        } = &mut node.kind
        {
            *slot = Arc::from(vec![when_true]);
        }
        Arc::new(node)
    };
    let other = {
        let mut node = (**expression).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: slot, ..
        } = &mut node.kind
        {
            *slot = Arc::from(vec![when_false]);
        }
        Arc::new(node)
    };
    let distributed = rewrite_expression(distributed, folded);
    let other = rewrite_expression(other, folded);
    Some(rewrite_expression(
        make_intrinsic(
            "ssa.select",
            vec![Arc::new(test), distributed, other],
            expression.ty.clone(),
            &expression.evidence,
        ),
        folded,
    ))
}

/// C# `TryFoldWidthMask`（2710–2715）。
fn try_fold_width_mask(
    expression: &Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let definitions = &folded.definitions;
    IntegerWidthMasks::try_peel(
        expression,
        Some(&|operand: &SemanticExpression| {
            IntegerWidthMasks::is_character_like(operand, Some(definitions), None)
        }),
    )
}

fn is_constant_one(expression: &SemanticExpression) -> bool {
    constant_value(expression).is_some_and(is_one_value)
}

/// C# `TryBitwiseNotOfBoolean`（1956–1970）。
fn try_bitwise_not_of_boolean(
    expression: &SemanticExpression,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
        return None;
    };
    if operator.as_ref() != "~" || !is_boolean_valued(operand, folded) {
        return None;
    }
    Some(operand.clone())
}

/// C# `LogicOr`（1902–1911）。
fn logic_or(
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    bin_expr(
        "||",
        left,
        right,
        int_ty(1, Signedness::Unsigned, evidence),
        evidence,
    )
}

/// C# `MayShortCircuit`（1940–1945）。
fn may_short_circuit(right: &Arc<SemanticExpression>, folded: &Counter) -> bool {
    !SemanticSubstitution::has_side_effects(right)
        && SemanticExpressionWalk::all(Some(right))
            .iter()
            .filter_map(|node| local_id(node))
            .all(|id| {
                folded
                    .definitions
                    .get(&id)
                    .is_none_or(|definition| !SemanticSubstitution::has_side_effects(definition))
            })
}

/// C# `IsRegisterValue`（1948–1954）。
fn is_register_value(expression: &Arc<SemanticExpression>) -> bool {
    SemanticExpressionWalk::all(Some(expression))
        .iter()
        .all(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Unary { .. }
                    | SemanticExpressionKind::Binary { .. }
            )
        })
}

/// C# `ShortCircuit`（1920–1937）。
fn short_circuit(
    logical: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let ty = int_ty(1, Signedness::Unsigned, evidence);
    if may_short_circuit(&right, folded) {
        return Some(bin_expr(logical, left, right, ty, evidence));
    }
    if may_short_circuit(&left, folded) && (is_register_value(&left) || is_register_value(&right)) {
        return Some(bin_expr(logical, right, left, ty, evidence));
    }
    None
}

/// C# `TryOrOfBooleanAndNot`（1872–1900）。
fn try_or_of_boolean_and_not(
    expression: &SemanticExpression,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let (operator, left, right) = binary_parts(expression)?;
    if operator != "|" {
        return None;
    }
    if let Some(right_not) = try_bitwise_not_of_boolean(right, folded)
        && is_boolean_valued(left, folded)
    {
        return Some(logic_or(
            left.clone(),
            negate(right_not, &expression.evidence),
            &expression.evidence,
        ));
    }
    if let Some(left_not) = try_bitwise_not_of_boolean(left, folded)
        && is_boolean_valued(right, folded)
    {
        return Some(logic_or(
            negate(left_not, &expression.evidence),
            right.clone(),
            &expression.evidence,
        ));
    }
    None
}

/// C# `IsStableLeaf`（2681–2683）。
fn is_stable_leaf(expression: &SemanticExpression, folded: &Counter) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Constant { .. }
    ) || local_id(expression).is_some_and(|id| folded.definitions.contains_key(&id))
}

/// C# `LowBit`（2641–2679）。
fn low_bit(
    expression: &Arc<SemanticExpression>,
    folded: &Counter,
    seen: &mut HashSet<i32>,
    inlined: bool,
    inverted: &mut bool,
) -> Option<Arc<SemanticExpression>> {
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && operator.as_ref() == "~"
        && is_boolean_valued(operand, folded)
        && (!inlined || is_stable_leaf(operand, folded))
    {
        *inverted = true;
        return Some(negate(operand.clone(), &expression.evidence));
    }
    if let Some((operator, left, right)) = binary_parts(expression)
        && matches!(operator, "|" | "&" | "^")
    {
        let left_bit = low_bit(left, folded, seen, inlined, inverted)?;
        let right_bit = low_bit(right, folded, seen, inlined, inverted)?;
        if operator == "^" {
            return Some(bin_expr(
                "!=",
                left_bit,
                right_bit,
                int_ty(1, Signedness::Unsigned, &expression.evidence),
                &expression.evidence,
            ));
        }
        if let Some(logical) = short_circuit(
            if operator == "|" { "||" } else { "&&" },
            left_bit.clone(),
            right_bit.clone(),
            &expression.evidence,
            folded,
        ) {
            return Some(logical);
        }
        return Some(bin_expr(
            operator,
            left_bit,
            right_bit,
            int_ty(1, Signedness::Unsigned, &expression.evidence),
            &expression.evidence,
        ));
    }
    if let Some(id) = local_id(expression)
        && seen.insert(id)
        && let Some(definition) = folded.definitions.get(&id).cloned()
        && (matches!(&definition.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "~")
            || matches!(&definition.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "|" | "&" | "^")))
    {
        let mut introduced = false;
        if let Some(bit) = low_bit(&definition, folded, seen, true, &mut introduced)
            && introduced
        {
            *inverted = true;
            return Some(bit);
        }
        return if is_boolean_valued(expression, folded)
            && (!inlined || is_stable_leaf(expression, folded))
        {
            Some(expression.clone())
        } else {
            None
        };
    }
    if is_boolean_valued(expression, folded) && (!inlined || is_stable_leaf(expression, folded)) {
        Some(expression.clone())
    } else {
        None
    }
}

/// C# `TryLowBitAnd`（2606–2634）。
fn try_low_bit_and(
    and: &Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let (_, left, right) = binary_parts(and)?;
    for tree_on_left in [true, false] {
        let (tree, mask) = if tree_on_left {
            (left.clone(), right.clone())
        } else {
            (right.clone(), left.clone())
        };
        let mut inverted = false;
        let mut seen = HashSet::new();
        let Some(bit) = low_bit(&tree, folded, &mut seen, false, &mut inverted) else {
            continue;
        };
        if !inverted {
            continue;
        }
        if is_constant_one(&mask) {
            return Some(bit);
        }
        if is_boolean_valued(&mask, folded) {
            let (first, second) = if tree_on_left {
                (bit, mask)
            } else {
                (mask, bit)
            };
            return Some(bin_expr(
                "&&",
                first,
                second,
                int_ty(1, Signedness::Unsigned, &and.evidence),
                &and.evidence,
            ));
        }
    }
    None
}

/// C# `TryFoldBooleanBits`（1796–1870）。
fn try_fold_boolean_bits(
    expression: &Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let (operator, left, right) = binary_parts(expression)?;
    if !matches!(operator, "^" | "&" | "|") {
        return None;
    }
    if operator == "&"
        && let Some(low_bit) = try_low_bit_and(expression, folded)
    {
        return Some(low_bit);
    }
    if operator == "&"
        && let Some(inverted) = try_bitwise_not_of_boolean(right, folded)
        && is_constant_one(left)
    {
        return Some(negate(inverted, &expression.evidence));
    }
    if operator == "&"
        && let Some(inverted) = try_bitwise_not_of_boolean(left, folded)
        && is_constant_one(right)
    {
        return Some(negate(inverted, &expression.evidence));
    }
    if operator == "&"
        && (is_constant_one(left) || is_constant_one(right))
        && let Some(masked_or) =
            try_or_of_boolean_and_not(if is_constant_one(left) { right } else { left }, folded)
    {
        return Some(masked_or);
    }
    if matches!(operator, "&" | "^") && is_constant_one(right) && is_boolean_valued(left, folded) {
        return Some(if operator == "&" {
            left.clone()
        } else {
            negate(left.clone(), &expression.evidence)
        });
    }
    if matches!(operator, "&" | "^") && is_constant_one(left) && is_boolean_valued(right, folded) {
        return Some(if operator == "&" {
            right.clone()
        } else {
            negate(right.clone(), &expression.evidence)
        });
    }
    if matches!(operator, "&" | "|")
        && is_boolean_valued(left, folded)
        && is_boolean_valued(right, folded)
        && let Some(logical) = short_circuit(
            if operator == "&" { "&&" } else { "||" },
            left.clone(),
            right.clone(),
            &expression.evidence,
            folded,
        )
    {
        return Some(logical);
    }
    None
}

/// `arm64.clz(x) >> 5` 在 32 位宽度上是 `x == 0`；再左移 k 位就是
/// `x ? 0 : (1 << k)`（x 为布尔）或 `(x == 0) ? (1 << k) : 0`。
fn try_fold_clz_shift(
    expression: &Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    fn clz_truth(expr: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expr.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">>u" | ">>")
            || SemanticConstants::try_int64(right) != Some(5)
        {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &left.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.clz" || arguments.len() != 1 {
            return None;
        }
        let arg = Arc::new(arguments[0].clone());
        let width = match &arg.ty {
            TypeConstraint::Integer { width, .. } => *width,
            _ => return None,
        };
        if width > 32 {
            return None;
        }
        Some(arg)
    }

    if let Some(arg) = clz_truth(expression) {
        let ev = expression.evidence.clone();
        if is_boolean_valued(&arg, folded) {
            return Some(negate(arg, &ev));
        }
        let ty = int_ty(1, Signedness::Unsigned, &ev);
        return Some(bin_expr(
            "==",
            arg.clone(),
            const_i64(0, arg.ty.clone(), &ev),
            ty,
            &ev,
        ));
    }

    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    if operator.as_ref() != "<<" {
        return None;
    }
    let shift = SemanticConstants::try_int64(right)?;
    if !(1..=30).contains(&shift) {
        return None;
    }
    let arg = clz_truth(left)?;
    let ev = expression.evidence.clone();
    let result_ty = expression.ty.clone();
    let bit = 1i64 << shift;
    let (condition, when_true, when_false) = if is_boolean_valued(&arg, folded) {
        (
            arg,
            const_i64(0, result_ty.clone(), &ev),
            const_i64(bit, result_ty.clone(), &ev),
        )
    } else {
        let bool_ty = int_ty(1, Signedness::Unsigned, &ev);
        (
            bin_expr(
                "==",
                arg.clone(),
                const_i64(0, arg.ty.clone(), &ev),
                bool_ty,
                &ev,
            ),
            const_i64(bit, result_ty.clone(), &ev),
            const_i64(0, result_ty.clone(), &ev),
        )
    };
    Some(make_intrinsic(
        "ssa.select",
        vec![condition, when_true, when_false],
        result_ty,
        &ev,
    ))
}

/// C# `TryFoldBooleanCompare`（1979–1996）。
fn try_fold_boolean_compare(
    expression: &Arc<SemanticExpression>,
    folded: &Counter,
) -> Option<Arc<SemanticExpression>> {
    let (operator, left, right) = binary_parts(expression)?;
    if !matches!(operator, "==" | "!=") {
        return None;
    }
    let constant = constant_value(right)?;
    if !is_boolean_valued(left, folded) {
        return None;
    }
    if !is_zero_value(constant) && !is_one_value(constant) {
        return None;
    }
    let negate_result = if operator == "==" {
        is_zero_value(constant)
    } else {
        is_one_value(constant)
    };
    Some(if negate_result {
        negate(left.clone(), &expression.evidence)
    } else {
        left.clone()
    })
}

/// C# `IsEqualityOperatorCall`（2822–2833）。
fn is_equality_operator_call(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &expression.kind
    else {
        return false;
    };
    let name = method
        .as_ref()
        .map(|m| m.name.as_ref())
        .unwrap_or_else(|| display_name.as_ref());
    let simple = name.rsplit('.').next().unwrap_or(name);
    matches!(simple, "op_Equality" | "op_Inequality")
}

/// C# `IsBooleanValuedCore`（2810–2820）。
fn is_boolean_valued_core(expression: &SemanticExpression) -> bool {
    if matches!(&expression.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "~")
    {
        return false;
    }
    matches!(&expression.ty, TypeConstraint::Integer { width: 1, .. })
        || matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if ty.full_name() == "System.Boolean")
        || matches!(&expression.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!")
        || matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"))
        || is_equality_operator_call(expression)
        || try_select_bits(expression).is_some()
}

/// C# `IsBooleanValued`（2732–2808）。
fn is_boolean_valued(expression: &Arc<SemanticExpression>, folded: &Counter) -> bool {
    is_boolean_valued_seen(expression, folded, &mut HashSet::new())
}

fn is_boolean_valued_seen(
    expression: &Arc<SemanticExpression>,
    folded: &Counter,
    seen: &mut HashSet<i32>,
) -> bool {
    if let Some(id) = local_id(expression)
        && folded.boolean_locals.contains(&id)
    {
        return true;
    }
    let mut current = expression.clone();
    while let Some(id) = local_id(&current)
        && seen.insert(id)
        && let Some(definition) = folded.definitions.get(&id)
    {
        if is_boolean_valued_core(&current) {
            return true;
        }
        current = definition.clone();
    }
    if let Some((operator, left, right)) = binary_parts(&current)
        && matches!(operator, "&" | "|")
    {
        return is_boolean_valued_seen(left, folded, seen)
            && is_boolean_valued_seen(right, folded, seen);
    }
    is_boolean_valued_core(&current)
}

/// C# `BooleanLocals`（2738–2777）。
fn boolean_locals(method: &SemanticMethod, folded: &Counter) -> HashSet<i32> {
    let mut assigned: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        let Some(id) = local_id(target) else { continue };
        assigned.entry(id).or_default().push(value.clone());
    }
    let uncovered = DefinitionCoverage::uncovered(method);
    let mut result: HashSet<i32> = assigned
        .iter()
        .filter(|(id, values)| values.len() > 1 && !uncovered.contains(id))
        .map(|(id, _)| *id)
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for id in result.iter().copied().collect::<Vec<_>>() {
            let Some(values) = assigned.get(&id) else {
                continue;
            };
            let all_boolean = values.iter().all(|value| {
                constant_value(value).is_some_and(|c| is_zero_value(c) || is_one_value(c))
                    || local_id(value).is_some_and(|other| result.contains(&other))
                    || is_boolean_valued(value, folded)
            });
            if !all_boolean {
                result.remove(&id);
                changed = true;
            }
        }
    }
    result
}

/// C# `SameShape`（2997–3014）。
fn same_shape(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Field {
                key: ka,
                receiver: ra,
                is_static: sa,
            },
            SemanticExpressionKind::Field {
                key: kb,
                receiver: rb,
                is_static: sb,
            },
        ) => {
            ka.name == kb.name
                && sa == sb
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(la), Some(lb)) => same_shape(la, lb),
                    _ => false,
                }
        }
        (
            SemanticExpressionKind::Unary {
                operator: oa,
                operand: pa,
            },
            SemanticExpressionKind::Unary {
                operator: ob,
                operand: pb,
            },
        ) if oa.as_ref() == "!" && ob.as_ref() == "!" => same_shape(pa, pb),
        _ => false,
    }
}

/// C# `PeelSelect`（2984–2995）。
fn peel_select(
    expression: Arc<SemanticExpression>,
    folded: &mut Counter,
) -> Arc<SemanticExpression> {
    let mut expression = expression;
    if let Some(id) = local_id(&expression)
        && let Some(defined) = folded.definitions.get(&id)
    {
        expression = defined.clone();
    }
    if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ssa.select")
    {
        rewrite_expression(expression, folded)
    } else {
        expression
    }
}

/// C# `TryCollapseComponentSelect`（2921–2979）。
fn try_collapse_component_select(
    created: &Arc<SemanticExpression>,
    folded: &mut Counter,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        ..
    } = &created.kind
    else {
        return None;
    };
    let names: &[&str] = match arguments.len() {
        2 => &["x", "y"],
        3 => &["x", "y", "z"],
        4 if object_type.name.as_ref() == "Color" => &["r", "g", "b", "a"],
        4 => &["x", "y", "z", "w"],
        _ => return None,
    };
    let mut condition: Option<Arc<SemanticExpression>> = None;
    let mut when_true: Option<Arc<SemanticExpression>> = None;
    let mut when_false: Option<Arc<SemanticExpression>> = None;
    for (index, name) in names.iter().enumerate() {
        let argument = peel_select(Arc::new(arguments[index].clone()), folded);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: select_name,
            arguments: select_args,
            ..
        } = &argument.kind
        else {
            return None;
        };
        if select_name.as_ref() != "ssa.select" || select_args.len() != 3 {
            return None;
        }
        let arm_condition = Arc::new(select_args[0].clone());
        let true_arm = &select_args[1];
        let false_arm = &select_args[2];
        let true_field = match &true_arm.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => (key, receiver.clone()),
            _ => return None,
        };
        let false_field = match &false_arm.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => (key, receiver.clone()),
            _ => return None,
        };
        if true_field.0.name.as_ref() != *name
            || false_field.0.name.as_ref() != *name
            || !same_shape(&true_field.1, when_true.as_deref().unwrap_or(&true_field.1))
            || !same_shape(
                &false_field.1,
                when_false.as_deref().unwrap_or(&false_field.1),
            )
            || !same_shape(
                &arm_condition,
                condition.as_deref().unwrap_or(&arm_condition),
            )
        {
            return None;
        }
        condition.get_or_insert_with(|| arm_condition.clone());
        when_true.get_or_insert_with(|| true_field.1.clone());
        when_false.get_or_insert_with(|| false_field.1.clone());
    }
    let condition = condition?;
    let when_true = when_true?;
    let when_false = when_false?;
    if same_shape(&when_true, &when_false) {
        return None;
    }
    Some(make_intrinsic(
        "ssa.select",
        vec![condition, when_true, when_false],
        created.ty.clone(),
        &created.evidence,
    ))
}

/// C# `FoldJoinedFlagLocals`（184–466）。
fn fold_joined_flag_locals(
    method: SemanticMethod,
    folded: &mut Counter,
    minimum_definitions: i32,
) -> SemanticMethod {
    let mut definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    let mut rejected: HashSet<i32> = HashSet::new();
    let mut codes: IndexMap<i32, (String, TypeConstraint)> = IndexMap::new();
    let mut copies: Vec<(i32, i32)> = Vec::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        let mut is_copy = false;
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let Some(id) = local_id(target)
        {
            let values = definitions.entry(id).or_default();
            if let SemanticExpressionKind::Local { id: source, .. } = &value.kind
                && *source != id
            {
                copies.push((id, *source));
                values.push(value.clone());
                is_copy = true;
            } else if operands(value).is_some()
                || is_result_flags(value)
                || is_conditional_compare(value)
            {
                values.push(value.clone());
            } else {
                rejected.insert(id);
            }
        }
        if !is_copy {
            note_flag_uses(statement, &mut codes, &mut rejected);
        }
    }

    // 经拷贝连起来的一组：一颗被拒整组拒，读点的条件码要一致。
    let mut groups: Vec<Vec<i32>> = Vec::new();
    if !copies.is_empty() {
        let mut parent: IndexMap<i32, i32> = IndexMap::new();
        let find = |parent: &IndexMap<i32, i32>, mut id: i32| {
            loop {
                match parent.get(&id) {
                    Some(&up) if up != id => id = up,
                    _ => break,
                }
            }
            id
        };
        for (target, source) in &copies {
            let a = find(&parent, *target);
            let b = find(&parent, *source);
            parent.entry(a).or_insert(a);
            parent.entry(b).or_insert(b);
            if a != b {
                parent.insert(a, b);
            }
        }
        let roots: Vec<i32> = parent.keys().copied().collect();
        let mut seen_roots: Vec<i32> = Vec::new();
        for id in &roots {
            let root = find(&parent, *id);
            if seen_roots.contains(&root) {
                continue;
            }
            seen_roots.push(root);
            let ids: Vec<i32> = roots
                .iter()
                .copied()
                .filter(|member| find(&parent, *member) == root)
                .collect();
            let group_codes: Vec<(String, TypeConstraint)> = ids
                .iter()
                .filter_map(|member| codes.get(member).cloned())
                .collect();
            if ids.iter().any(|member| rejected.contains(member))
                || ids.iter().any(|member| !definitions.contains_key(member))
                || group_codes.is_empty()
                || group_codes.iter().any(|code| code.0 != group_codes[0].0)
            {
                rejected.extend(ids.iter().copied());
                continue;
            }
            let first = group_codes[0].clone();
            for member in &ids {
                codes.insert(*member, first.clone());
            }
            groups.push(ids);
        }
    }

    let mut chosen: HashSet<i32> = definitions
        .iter()
        .filter(|(id, values)| {
            let count = if let Some(group) = groups.iter().find(|g| g.contains(id)) {
                group
                    .iter()
                    .map(|member| definitions.get(member).map_or(0, Vec::len) as i32)
                    .sum::<i32>()
            } else {
                values.len() as i32
            };
            let code = codes.get(*id);
            count >= minimum_definitions
                && !rejected.contains(id)
                && code.is_some_and(|code| {
                    (signed_operator(&code.0).is_some()
                        || matches!(code.0.as_str(), "mi" | "pl" | "vs" | "vc"))
                        && values.iter().all(|value| {
                            !is_result_flags(value)
                                || result_flags_truth(&code.0, &code.1, value, &value.evidence)
                                    .is_some()
                        })
                })
        })
        .map(|(id, _)| *id)
        .collect();
    // 一组要么整组改成布尔，要么都不动。
    let incomplete: Vec<Vec<i32>> = groups
        .iter()
        .filter(|group| !group.iter().all(|id| chosen.contains(id)))
        .cloned()
        .collect();
    for group in &incomplete {
        for member in group {
            chosen.remove(member);
        }
    }
    if chosen.is_empty() {
        return method;
    }

    let delta = Cell::new(0i32);
    let replaced = SemanticExpressionMap::map_method(&method, &|expression| {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && arguments.len() == 3
            && let Some(carry_code) = carry_flag_code(name)
            && let Some(carry_id) = local_id(&arguments[2])
            && chosen.contains(&carry_id)
            && codes
                .get(&carry_id)
                .is_some_and(|(code, _)| code == carry_code)
        {
            delta.set(delta.get() + 1);
            let (_, carry_type) = codes.get(&carry_id).cloned().unwrap_or_default_code();
            return build_carry_arithmetic(
                carry_code == "cs",
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
                with_type(&Arc::new(arguments[2].clone()), carry_type),
                expression.ty.clone(),
                &expression.evidence,
            );
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        if arguments.len() != 1 || !name.as_ref().starts_with("arm64.condition.") {
            return expression.clone();
        }
        let Some(flag) = arguments[0].clone().into_local_arc() else {
            return expression.clone();
        };
        let Some(flag_id) = local_id(&flag) else {
            return expression.clone();
        };
        if !chosen.contains(&flag_id)
            || name
                .strip_prefix("arm64.condition.")
                .is_some_and(|code| codes.get(&flag_id).is_some_and(|(c, _)| c != code))
        {
            return expression.clone();
        }
        // 条件码不一致时上一个分支已拦下；这里码一致才替换。
        if !codes
            .get(&flag_id)
            .is_some_and(|(c, _)| name.strip_prefix("arm64.condition.") == Some(c.as_str()))
        {
            return expression.clone();
        }
        delta.set(delta.get() + 1);
        with_type(&flag, expression.ty.clone())
    });
    folded.value += delta.get();

    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &replaced.blocks {
        let mut changed = false;
        let mut statements: Vec<SemanticStatement> = block.statements.iter().cloned().collect();
        for index in 0..statements.len() {
            let statement = statements[index].clone();
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let Some(target_id) = local_id(target) else {
                continue;
            };
            if !chosen.contains(&target_id) {
                continue;
            }
            let Some((target_code, target_type)) = codes.get(&target_id).cloned() else {
                continue;
            };
            if is_result_flags(value)
                && let Some(truth) =
                    result_flags_truth(&target_code, &target_type, value, &statement.evidence)
            {
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: truth,
                    },
                    evidence: statement.evidence.clone(),
                };
                changed = true;
                folded.value += 1;
                continue;
            }
            // 组里的拷贝照拷，拷的已经是布尔。
            if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
                && chosen.contains(source_id)
            {
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: with_type(target, target_type.clone()),
                        value: with_type(value, target_type),
                    },
                    evidence: statement.evidence.clone(),
                };
                changed = true;
                continue;
            }
            if is_conditional_compare(value) {
                let fake = make_intrinsic(
                    &format!("arm64.condition.{target_code}"),
                    vec![value.clone()],
                    target_type.clone(),
                    &statement.evidence,
                );
                if let Some(distributed) = try_fold_condition_code(&fake, folded) {
                    statements[index] = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: distributed,
                        },
                        evidence: statement.evidence.clone(),
                    };
                    changed = true;
                    continue;
                }
            }
            let Some((left, right)) = operands(value) else {
                continue;
            };
            if is_float_compare(value, &left, &right) {
                let Some(relation) = float_relation(
                    &target_code,
                    left.clone(),
                    right.clone(),
                    target_type.clone(),
                    statement.evidence.clone(),
                ) else {
                    continue;
                };
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: relation,
                    },
                    evidence: statement.evidence.clone(),
                };
                changed = true;
                folded.value += 1;
                continue;
            }
            if matches!(target_code.as_str(), "mi" | "pl") {
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: sign_bit_relation(
                            &target_code,
                            left.clone(),
                            right.clone(),
                            false,
                            target_type.clone(),
                            &statement.evidence,
                        ),
                    },
                    evidence: statement.evidence.clone(),
                };
                changed = true;
                folded.value += 1;
                continue;
            }
            let Some(op) = signed_operator(&target_code) else {
                continue;
            };
            // 降层把 hs / lo 规范成了 cs / cc（同一个条件码）：别名也是无符号比较。
            let (typed_left, typed_right) = if is_unsigned_relation(&target_code) {
                let width = unsigned_compare_width(&left, &right);
                (
                    with_unsigned_type(left.clone(), width),
                    with_unsigned_type(right.clone(), width),
                )
            } else if is_signed_relation(&target_code) {
                (
                    with_signed_constant(left.clone(), &right),
                    with_signed_constant(right.clone(), &left),
                )
            } else if is_equality(&target_code) {
                (
                    with_signed_constant_beside(left.clone(), &right),
                    with_signed_constant_beside(right.clone(), &left),
                )
            } else {
                (left.clone(), right.clone())
            };
            statements[index] = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: bin_expr(
                        op,
                        typed_left,
                        typed_right,
                        target_type,
                        &statement.evidence,
                    ),
                },
                evidence: statement.evidence.clone(),
            };
            changed = true;
            folded.value += 1;
        }
        if changed {
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    if rewritten.is_empty() {
        replaced
    } else {
        SemanticReachability::keep_reachable(&replaced, &rewritten)
    }
}

trait IntoLocalArc {
    fn into_local_arc(self) -> Option<Arc<SemanticExpression>>;
}

impl IntoLocalArc for SemanticExpression {
    fn into_local_arc(self) -> Option<Arc<SemanticExpression>> {
        match self.kind {
            SemanticExpressionKind::Local { .. } => Some(Arc::new(self)),
            _ => None,
        }
    }
}

trait DefaultCode {
    fn unwrap_or_default_code(self) -> (String, TypeConstraint);
}

impl DefaultCode for Option<(String, TypeConstraint)> {
    fn unwrap_or_default_code(self) -> (String, TypeConstraint) {
        self.unwrap_or_else(|| (String::new(), TypeConstraint::unknown(EvidenceSet::empty())))
    }
}

/// C# `NoteFlagUses`（468–584）。
fn note_flag_uses(
    statement: &SemanticStatement,
    codes: &mut IndexMap<i32, (String, TypeConstraint)>,
    rejected: &mut HashSet<i32>,
) {
    let all = SemanticExpressionWalk::all_statement(statement);
    for expression in &all {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            continue;
        };
        if arguments.len() == 1
            && name.as_ref().starts_with("arm64.condition.")
            && let Some(flag_id) = local_id(&arguments[0])
        {
            let code = name
                .strip_prefix("arm64.condition.")
                .unwrap_or_default()
                .to_string();
            if codes
                .get(&flag_id)
                .is_some_and(|(previous, _)| previous != &code)
            {
                rejected.insert(flag_id);
            } else {
                codes.insert(flag_id, (code, expression.ty.clone()));
            }
            continue;
        }
        if arguments.len() == 3
            && let Some(carry_code) = carry_flag_code(name)
            && let Some(carry_id) = local_id(&arguments[2])
        {
            let bool_type = int_ty(1, Signedness::Unsigned, &expression.evidence);
            if codes
                .get(&carry_id)
                .is_some_and(|(previous, _)| previous != carry_code)
            {
                rejected.insert(carry_id);
            } else {
                codes.insert(carry_id, (carry_code.to_string(), bool_type));
            }
        }
    }

    // 裸局部出现在条件码实参和赋值目标之外，就是别的读，不能改定义。
    let assign_target_id = match &statement.kind {
        SemanticStatementKind::Assign { target, .. } => local_id(target),
        _ => None,
    };
    let mut flag_arg_ptrs: Vec<Arc<SemanticExpression>> = Vec::new();
    for parent in &all {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &parent.kind
        else {
            continue;
        };
        if arguments.len() == 1
            && name.as_ref().starts_with("arm64.condition.")
            && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
        {
            flag_arg_ptrs.push(Arc::new(arguments[0].clone()));
        } else if arguments.len() == 3
            && carry_flag_code(name).is_some()
            && matches!(arguments[2].kind, SemanticExpressionKind::Local { .. })
        {
            flag_arg_ptrs.push(Arc::new(arguments[2].clone()));
        }
    }
    // NOTE(port): C# 用 `ReferenceEquals` 区分目标/拷贝源那一次出现；Rust 的 walk
    // 克隆 Arc 后指针同一性不可靠，按同一条语句里目标 id / 纯拷贝值等价处理
    // （最终判定里 C# 本来也用 `assigned.Id == local.Id` 把目标那颗整体放行）。
    let copy_source_id = match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            match (local_id(target), local_id(value)) {
                (Some(target_id), Some(source_id)) if target_id != source_id => Some(source_id),
                _ => None,
            }
        }
        _ => None,
    };
    for expression in &all {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && arguments.len() == 1
            && name.as_ref().starts_with("arm64.condition.")
            && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
        {
            continue;
        }
        let Some(id) = local_id(expression) else {
            continue;
        };
        if assign_target_id == Some(id) {
            continue;
        }
        if copy_source_id == Some(id)
            && matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                if local_id(value) == Some(id))
        {
            // 纯拷贝语句里那次出现即拷贝源本身。
            let is_top_value = matches!(&statement.kind, SemanticStatementKind::Assign { value, .. } if value.kind == expression.kind);
            if is_top_value {
                continue;
            }
        }
        // 指针同一性只在 walk 克隆共享分配时成立；退化为同语句有标志实参同 id 时放行，
        // 与 C# 的 `usedAsFlag` 在单次出现场景等价。
        let used_as_flag = flag_arg_ptrs
            .iter()
            .any(|flag| Arc::ptr_eq(flag, expression) || local_id(flag) == Some(id));
        if !used_as_flag {
            rejected.insert(id);
        }
    }
}

/// C# `TryTypeReferenceSelect`（ConditionCodeFolding.cs:2134–2191）。
fn try_type_reference_select(
    expression: &Arc<SemanticExpression>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
        return None;
    }
    let when_true = &arguments[1];
    let when_false = &arguments[2];

    fn managed_reference<'a>(expr: &'a SemanticExpression) -> Option<&'a TypeKey> {
        match &expr.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key),
            _ => None,
        }
    }

    // 已经定成引用的：两臂是不同的引用、节点类型又不是两臂的上界（造它时按第一臂给的）时改成上界——C# 条件表达式的类型。
    // 不然发射端照节点类型去接另一臂：`c ? property.TargetComponent : (Component)((object)property.TargetScriptableObject)`，运行时必抛。
    if let TypeConstraint::ManagedReference {
        ty: Some(declared), ..
    } = &expression.ty
    {
        let declared = declared.clone();
        let (Some(true_key), Some(false_key)) =
            (managed_reference(when_true), managed_reference(when_false))
        else {
            return None;
        };
        let lookup = lookup?;
        if ManagedArrayType::is_array_key(true_key) || ManagedArrayType::is_array_key(false_key) {
            return None;
        }
        let true_key = true_key.clone();
        let false_key = false_key.clone();
        if lookup.is_assignable_to(&true_key, &declared, Some(context)) == Some(false)
            || lookup.is_assignable_to(&false_key, &declared, Some(context)) == Some(false)
        {
            let upper = upper_type(&true_key, &false_key, lookup, context);
            let mut node = (**expression).clone();
            node.ty = TypeConstraint::ManagedReference {
                ty: Some(upper),
                evidence: expression.evidence.clone(),
            };
            return Some(Arc::new(node));
        }
        return None;
    }

    let true_reference = &when_true.ty;
    let false_reference = &when_false.ty;
    let picked: Option<TypeConstraint> = if let (
        TypeConstraint::ManagedReference { ty: Some(left), .. },
        TypeConstraint::ManagedReference {
            ty: Some(right), ..
        },
    ) = (true_reference, false_reference)
        && left.namespace == right.namespace
        && left.name == right.name
    {
        // 程序集名可能一边来自字面量、一边来自方法签名（mscorlib / netstandard），只比命名空间与类型名。
        Some(true_reference.clone())
    } else if let (
        TypeConstraint::ManagedReference {
            ty: Some(derived_left),
            ..
        },
        TypeConstraint::ManagedReference {
            ty: Some(derived_right),
            ..
        },
    ) = (true_reference, false_reference)
        && let Some(lookup) = lookup
        && !ManagedArrayType::is_array_key(derived_left)
        && !ManagedArrayType::is_array_key(derived_right)
        && (lookup.is_assignable_to(derived_left, derived_right, Some(context)) == Some(true)
            || lookup.is_assignable_to(derived_right, derived_left, Some(context)) == Some(true))
    {
        Some(TypeConstraint::ManagedReference {
            ty: Some(upper_type(derived_left, derived_right, lookup, context)),
            evidence: expression.evidence.clone(),
        })
    } else if matches!(
        true_reference,
        TypeConstraint::ManagedReference { ty: Some(_), .. }
    ) && is_null_like(when_false)
    {
        Some(true_reference.clone())
    } else if matches!(
        false_reference,
        TypeConstraint::ManagedReference { ty: Some(_), .. }
    ) && is_null_like(when_true)
    {
        Some(false_reference.clone())
    } else {
        None
    };

    picked.map(|ty| {
        let mut node = (**expression).clone();
        node.ty = ty;
        Arc::new(node)
    })
}

/// C# `Upper`（ConditionCodeFolding.cs:2194–2197）：两个引用的上界：一个能当
/// 另一个用就是上面那个，否则最小公共超类型，都说不清就是 object。
fn upper_type(
    left: &TypeKey,
    right: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> TypeKey {
    if lookup.is_assignable_to(right, left, Some(context)) == Some(true) {
        return left.clone();
    }
    if lookup.is_assignable_to(left, right, Some(context)) == Some(true) {
        return right.clone();
    }
    lookup
        .common_supertype(&[left.clone(), right.clone()], Some(context))
        .unwrap_or_else(|| {
            TypeKey::new(
                left.assembly.clone(),
                Arc::from("System"),
                Arc::from("Object"),
            )
        })
}

/// C# `IsNullLike`（ConditionCodeFolding.cs:2199–2201）。
fn is_null_like(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || is_literal(expression) == Some(0)
}

/// C# `IsLiteral`（ConditionCodeFolding.cs:2585–2600）：bool 常量先按 1/0 读，
/// 其余走 `SemanticConstants.TryInt64`。
fn is_literal(expression: &SemanticExpression) -> Option<i64> {
    if let SemanticExpressionKind::Constant {
        value: ConstValue::Bool(flag),
        ..
    } = &expression.kind
    {
        return Some(if *flag { 1 } else { 0 });
    }
    SemanticConstants::try_int64(expression)
}

#[allow(dead_code)]
fn _stmt_marker(_: &SemanticStatementKind) {}
