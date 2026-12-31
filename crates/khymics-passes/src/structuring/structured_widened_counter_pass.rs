//! Port of `Khymics.Decompiler/Structuring/StructuredWidenedCounterPass.cs` (1211 lines):
//! 被 LLVM 加宽成 64 位的 int 局部收回 int。il2cpp 的 C++ 里 C# 的 int 是 `int32_t`，有符号溢出是未定义行为，
//! 归纳变量加宽（IndVarSimplify）据此把计数器整个搬进 x 寄存器：
//! `long num = 0L; for (; (int)num < arr.Length && arr[num].activeSelf; num++) { } return (int)num >= arr.Length;`，
//! 源码是 `int`。
//!
//! 一个 64 位整数局部能收成 int，要同时满足（不动点，互相赋值的局部一起判）：
//! - 每次赋值都是 int 值：放得进 int 的字面量、32 位及更窄的整数（符号扩展过来的也算）、另一个可收的局部，或它们的加减乘与位运算；
//! - 每次读都在两类位置之一：「只用低 32 位」（截成 32 位、存进 32 位及更窄的地方、当 32 位形参的实参、作 int 方法的返回值、
//!   一维数组的下标，以及这些位置上的加减乘与位运算的操作数）或「用整个值、另一侧也是 int 值」（64 位比较、多维数组下标、long 形参、
//!   long 存储、整数转浮点）；
//! - 用到整个值的局部，赋值里的运算只能是步进（`v ± 常数`）。
//!
//! 只用低 32 位时收窄按模 2^32 运算精确保值（加减乘与位运算的低 32 位只取决于操作数的低 32 位）。用到整个值时，
//! 靠的是 nsw：步进的计数器在 int 范围内走，64 位值就是那个 int 的符号扩展；累加器（`sum += x`）不满足这一条，
//! 拿去和 int 比较、传给 long 形参的累加器保持 long。指针算术、字节偏移、除法、被右移、无符号大小比较这类位置一处就不动；
//! 当移位量用（`width >> i`，只取低几位）算只用低 32 位。一维数组的下标也只用低 32 位：il2cpp 的越界检查
//! `IL2CPP_ARRAY_BOUNDS_CHECK` 按 `(uint32_t)index >= (uint32_t)length` 比，访问会不会抛只取决于低 32 位；通过之后低 32 位在
//! [0, length) 里，下标就是它（高位与之一致，clang 用零扩展还是符号扩展的寄存器都一样）。C# 的 `arr[int]` 查的是同一个区间。
//! 于是 `mov w8, #-1` 写进 x 寄存器的 `4294967295L`（零扩展的 -1）当下标用时也收回 int 的 -1（SpecialOffersManager.ActivateNewOffer）。
//! 判据只看数据流与运算的位宽语义，不按名字。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreExpressionWalk, SemanticStatement, SemanticStatementKind,
    Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredWidenedCounterPass : IStructuredResugaringPass`。
pub struct StructuredWidenedCounterPass;

impl Default for StructuredWidenedCounterPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredWidenedCounterPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredWidenedCounterPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mapped = StructuredExpressionMap::map_block(
            &body,
            &|node: Arc<SemanticExpression>| int_min_max(node),
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        let counting = non_negative_counters(&mapped);
        let mut candidates = candidates_of(&mapped);
        if candidates.is_empty() {
            return Box::new(counter_comparisons(mapped, &counting));
        }

        let lookup = context.field_lookup.as_deref();
        let returned = return_use(&underlying(&context.semantic.return_type, lookup));
        while !candidates.is_empty() {
            let mut checker = Checker {
                candidates: &candidates,
                returned,
                lookup,
                violations: HashSet::new(),
                value_uses: HashSet::new(),
                unbounded: HashSet::new(),
                flows: HashMap::new(),
                flow_target: -1,
            };
            checker.statement(&mapped);
            let rejected = checker.rejected();
            if rejected.is_empty() {
                break;
            }
            candidates = candidates.difference(&rejected).copied().collect();
        }

        if candidates.is_empty() {
            return Box::new(counter_comparisons(mapped, &counting));
        }

        // 每次出现都要改到：漏掉一处，声明按最宽的出现定型还是 long，那就整个不动。
        let rewritten = Rewriter {
            narrowed: &candidates,
            returned,
            lookup,
        }
        .block(&mapped);
        let mut all_int32 = true;
        for local in StructuredExpressionWalk::all(&rewritten) {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                continue;
            };
            if candidates.contains(id)
                && !matches!(
                    &local.ty,
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        ..
                    }
                )
            {
                all_int32 = false;
                break;
            }
        }
        Box::new(counter_comparisons(
            if all_int32 { rewritten } else { mapped },
            &counting,
        ))
    }
}

/// <summary>
/// int 型的非负计数器与 32 位值的零扩展判等（见 `CounterEqualityWord`）按 32 位比：`k != list[0]`，
/// 不写成 `(ulong)k != (ulong)((ulong)list[0] & 4294967295UL)`（g3 RFShatterAdvanced.IsCoplanar）。
/// </summary>
fn counter_comparisons(body: StructuredStatement, counting: &HashSet<i32>) -> StructuredStatement {
    if counting.is_empty() {
        return body;
    }

    fn is_int(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { .. })
            && matches!(
                &expression.ty,
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    is_character: false,
                    ..
                }
            )
    }

    StructuredExpressionMap::map_block(
        &body,
        &|expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
            else {
                return expression;
            };
            if !matches!(operator.as_ref(), "==" | "!=") {
                return expression;
            }
            if is_int(left)
                && let Some(right_word) = counter_equality_word(&expression, left, right, counting)
            {
                return replace_binary(&expression, left.clone(), right_word, None);
            }
            if is_int(right)
                && let Some(left_word) = counter_equality_word(&expression, right, left, counting)
            {
                return replace_binary(&expression, left_word, right.clone(), None);
            }
            expression
        },
        None::<&fn(&SemanticStatement) -> SemanticStatement>,
    )
}

/// <summary>
/// x 寄存器上比两个符号扩展的 int 选出来的 `Math.Min` / `Math.Max`，就是那两个 int 的 Min / Max 的符号扩展：
/// 按 int 重载写（`Math.Min(11, papersCount)`，不是 `Math.Min(11L, papersCount)`），结果是 int 值，
/// 接它的局部才收得回 int。实参里有 64 位运算（可能越过 int）的不动。截成 int 的 int 去掉截断。
/// </summary>
fn int_min_max(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Call {
        method: Some(method),
        arguments,
        ..
    } = &expression.kind
        && method.declaring_type.namespace.as_ref() == "System"
        && method.declaring_type.name.as_ref() == "Math"
        && matches!(method.name.as_ref(), "Min" | "Max")
        && arguments.len() == 2
        && matches!(
            &expression.ty,
            TypeConstraint::Integer {
                width: 64,
                signedness,
                ..
            } if *signedness != Signedness::Unsigned
        )
        && is_exact_int(&arguments[0])
        && is_exact_int(&arguments[1])
    {
        let left = as_int(&arguments[0]);
        let right = as_int(&arguments[1]);
        let mut cloned = (*expression).clone();
        cloned.ty = int_type(&expression.ty);
        if let SemanticExpressionKind::Call { arguments, .. } = &mut cloned.kind {
            *arguments = Arc::from(vec![left, right]);
        }
        return Arc::new(cloned);
    }
    if let SemanticExpressionKind::Unary { operand, .. } = &expression.kind
        && is_truncation(&expression)
        && matches!(
            &expression.ty,
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                is_character: false,
                ..
            }
        )
        && matches!(
            &operand.ty,
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                is_character: false,
                ..
            }
        )
    {
        return operand.clone();
    }
    expression
}

/// <summary>不经 64 位运算的 int 值：int 范围的字面量、32 位及更窄的整数（含其上的 32 位运算）、它们的符号扩展。</summary>
fn is_exact_int(value: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
        && operator.as_ref() == "sign_extend"
    {
        return is_exact_int(operand);
    }
    if matches!(&value.kind, SemanticExpressionKind::Binary { .. })
        && matches!(&value.ty, TypeConstraint::Integer { width: 64, .. })
    {
        return false;
    }
    let empty: HashSet<i32> = HashSet::new();
    int_valued(value, &empty)
}

/// <summary>出现处都是整数（不是字符、不是 bool）、至少一处是 64 位的局部。</summary>
fn candidates_of(body: &StructuredStatement) -> HashSet<i32> {
    let mut wide: HashSet<i32> = HashSet::new();
    let mut other: HashSet<i32> = HashSet::new();
    for local in StructuredExpressionWalk::all(body) {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            continue;
        };
        match &local.ty {
            TypeConstraint::Integer {
                width: 64,
                is_character: false,
                ..
            } => {
                wide.insert(*id);
            }
            TypeConstraint::Integer {
                width,
                is_character: false,
                ..
            } if *width > 1 && *width <= 32 => {}
            _ => {
                other.insert(*id);
            }
        }
    }
    wide = wide.difference(&other).copied().collect();
    let narrow_holders = narrow_value_holders(body, &wide);
    wide.difference(&narrow_holders).copied().collect()
}

/// <summary>
/// 只装着同一种比 int 窄的值的 64 位局部（`x0 = reader.ReadBlittable<byte>()`，定型停在返回寄存器的宽度上）不是被加宽的计数器：
/// 窄值在寄存器里的高位不归它管（AAPCS64 不要求加宽窄返回值），源码的局部就是那个窄类型，发射层按赋值收窄
/// （`DeclaredMemberCollector.NarrowRegisterWidthIntegers`）。在这里收成 int，交给枚举形参时就少了那次显式转换
/// （Mirror SyncList.OnDeserializeDelta 的 `Callback.Invoke(op, …)`，CS1503）。字面量要在那个窄类型里放得下；按引用交出去的不算。
/// </summary>
fn narrow_value_holders(body: &StructuredStatement, wide: &HashSet<i32>) -> HashSet<i32> {
    let mut narrow: HashMap<i32, TypeConstraint> = HashMap::new();
    let mut constants: HashMap<i32, Vec<i64>> = HashMap::new();
    let mut mixed: HashSet<i32> = HashSet::new();
    for statement in StructuredExpressionWalk::semantics(body) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && wide.contains(id)
        {
            if let Some(literal) = SemanticConstants::try_int64(value) {
                constants.entry(*id).or_default().push(literal);
                continue;
            }
            let narrow_type = match &value.ty {
                TypeConstraint::Integer {
                    width,
                    signedness,
                    is_character,
                    ..
                } if *width > 1 && *width < 32 && *signedness != Signedness::Unknown => {
                    Some((*width, *signedness, *is_character))
                }
                _ => None,
            };
            if let Some((width, signedness, is_character)) = narrow_type {
                let agrees = match narrow.get(id) {
                    None => true,
                    Some(TypeConstraint::Integer {
                        width: seen_width,
                        signedness: seen_signedness,
                        is_character: seen_character,
                        ..
                    }) => {
                        *seen_width == width
                            && *seen_signedness == signedness
                            && *seen_character == is_character
                    }
                    Some(_) => false,
                };
                if agrees {
                    narrow.insert(id.clone(), value.ty.clone());
                    continue;
                }
            }
            mixed.insert(*id);
            continue;
        }

        for local in CoreExpressionWalk::roots(&statement)
            .iter()
            .flat_map(|root| CoreExpressionWalk::all(Some(root)))
        {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                continue;
            };
            if wide.contains(id) && StructuredLocalWrites::writes_statement(&statement, *id) {
                mixed.insert(*id);
            }
        }
    }

    fn fits(literal: i64, ty: &TypeConstraint) -> bool {
        let TypeConstraint::Integer {
            width, signedness, ..
        } = ty
        else {
            return false;
        };
        if *signedness == Signedness::Unsigned {
            literal >= 0 && literal < (1i64 << width)
        } else {
            literal >= -(1i64 << (width - 1)) && literal < (1i64 << (width - 1))
        }
    }

    let mut holders: HashSet<i32> = HashSet::new();
    for (key, ty) in narrow.iter() {
        if mixed.contains(key) {
            continue;
        }
        let literals_fit = match constants.get(key) {
            None => true,
            Some(literals) => literals.iter().all(|literal| fits(*literal, ty)),
        };
        if literals_fit {
            holders.insert(*key);
        }
    }
    holders
}

/// C# `Use` 枚举。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Use {
    /// <summary>高 32 位有影响、或根本不是整数位置：出现一次就不收。</summary>
    None,

    /// <summary>只用低 32 位。</summary>
    Low,

    /// <summary>用整个 64 位值，而那个值就是一个 int（另一侧也是 int 值、或 long 位置接收 int）。</summary>
    Value,

    /// <summary>赋给另一个候选局部：跟随那个局部的用法。</summary>
    Flow,
}

fn return_use(ty: &TypeConstraint) -> Use {
    match ty {
        TypeConstraint::Integer { width, .. } if *width > 1 && *width <= 32 => Use::Low,
        TypeConstraint::Integer { width: 64, .. } => Use::Value,
        _ => Use::None,
    }
}

/// <summary>整数存储（局部、字段、数组元素、形参）接收一个值时这个值的用法。</summary>
fn storage_use(ty: &TypeConstraint) -> Use {
    match ty {
        TypeConstraint::Integer {
            width,
            is_character: false,
            ..
        } if *width > 1 && *width <= 32 => Use::Low,
        TypeConstraint::Integer {
            width: 64,
            is_character: false,
            ..
        } => Use::Value,
        _ => Use::None,
    }
}

/// <summary>
/// 枚举按底层整数类型算：约束上带着的，或 metadata 里偏移 0 的 `value__` 字段的类型（返回 / 存进 int 枚举只用低 32 位）。
/// 查不到底层类型的不改。
/// </summary>
fn underlying(ty: &TypeConstraint, lookup: Option<&dyn IInstanceFieldLookup>) -> TypeConstraint {
    match ty {
        TypeConstraint::Enum { underlying, .. } => (**underlying).clone(),
        TypeConstraint::ManagedValue { ty: key, .. } => {
            match lookup.and_then(|lookup| lookup.find_instance_field(key, 0, None)) {
                Some(binding)
                    if binding.key.name.as_ref() == "value__"
                        && matches!(binding.ty, TypeConstraint::Integer { .. }) =>
                {
                    binding.ty.clone()
                }
                _ => ty.clone(),
            }
        }
        _ => ty.clone(),
    }
}

fn is_narrow_integer(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::Integer { width, .. } if *width > 1 && *width <= 32)
}

/// <summary>截成 32 位及更窄：结果只取操作数的低位。</summary>
fn is_truncation(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Unary { operator, .. } = &expression.kind else {
        return false;
    };
    matches!(
        operator.as_ref(),
        "truncate" | "int_convert" | "uint_convert" | "cast"
    ) && is_narrow_integer(&expression.ty)
}

fn is_low_bits_operator(name: &str) -> bool {
    matches!(name, "+" | "-" | "*" | "&" | "|" | "^")
}

fn is_comparison(name: &str) -> bool {
    matches!(name, "<" | "<=" | ">" | ">=" | "==" | "!=")
}

fn is_int32_constant(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return false;
    };
    if matches!(
        value,
        ConstValue::Null
            | ConstValue::Bool(_)
            | ConstValue::Char(_)
            | ConstValue::F32(_)
            | ConstValue::F64(_)
            | ConstValue::Str(_)
    ) {
        return false;
    }
    match SemanticConstants::try_int64(expression) {
        Some(value) => value >= i64::from(i32::MIN) && value <= i64::from(i32::MAX),
        None => false,
    }
}

/// <summary>值放得进 int：字面量在 int 范围内、本来就是 32 位及更窄的整数、可收的局部、或它们的加减乘与位运算。</summary>
fn int_valued(expression: &SemanticExpression, candidates: &HashSet<i32>) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. } => is_int32_constant(expression),
        SemanticExpressionKind::Local { id, .. } if candidates.contains(id) => true,
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "&" && masked_non_negative(left, right).is_some() => true,
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
            int_valued(&arguments[1], candidates) && int_valued(&arguments[2], candidates)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if operator.as_ref() == "sign_extend" =>
        {
            int_valued(operand, candidates)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if operator.as_ref() == "zero_extend" =>
        {
            matches!(&operand.ty, TypeConstraint::Integer { width, .. } if *width < 32)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "&" | "|" | "^") => {
            int_valued(left, candidates) && int_valued(right, candidates)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-" | "*") => {
            let allowed = matches!(
                &expression.ty,
                TypeConstraint::Integer {
                    width,
                    signedness,
                    ..
                } if *width <= 32 && *signedness != Signedness::Unsigned
            ) || is_step_counter(expression, candidates)
                || in_int_range(expression);
            allowed && int_valued(left, candidates) && int_valued(right, candidates)
        }
        _ => {
            matches!(
                &expression.ty,
                TypeConstraint::Integer {
                    width,
                    signedness,
                    ..
                } if *width > 1 && *width <= 32 && !(*width == 32 && *signedness == Signedness::Unsigned)
            )
        }
    }
}

/// <summary>
/// 只看低 32 位时的 int 值：`IntValued` 之外，放不进 int 的 64 位字面量（按模 2^32 就是它的低 32 位：
/// int 方法里 `mov x0, #0xffffffff` 的 -1）以及由它们组成的选择、加减乘与位运算。定义里有这种值的局部按
/// 「值无界」处理：只要有一处用到整个值就不收。
/// </summary>
fn low_valued(expression: &SemanticExpression, candidates: &HashSet<i32>) -> bool {
    if int_valued(expression, candidates) {
        return true;
    }
    match &expression.kind {
        SemanticExpressionKind::Constant { value, .. } => {
            !matches!(
                value,
                ConstValue::Null
                    | ConstValue::Bool(_)
                    | ConstValue::Char(_)
                    | ConstValue::F32(_)
                    | ConstValue::F64(_)
                    | ConstValue::Str(_)
            ) && SemanticConstants::try_int64(expression).is_some()
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
            low_valued(&arguments[1], candidates) && low_valued(&arguments[2], candidates)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if is_low_bits_operator(operator) => {
            low_valued(left, candidates) && low_valued(right, candidates)
        }
        _ => false,
    }
}

/// <summary>
/// uxtw 的零扩展 `x & 0xFFFFFFFF`：x 是非负的 32 位值（区间在 [0, int.Max]）时它就是 x，返回 x；否则 null。
/// 数组长度（`(arr.Length & 4294967295L) - 1`）是最常见的来源。
/// </summary>
fn masked_non_negative(
    left: &SemanticExpression,
    right: &SemanticExpression,
) -> Option<SemanticExpression> {
    if is_low32_mask(right)
        && matches!(range(left), Some((low, high)) if low >= 0 && high <= i64::from(i32::MAX))
    {
        return Some(left.clone());
    }
    if is_low32_mask(left)
        && matches!(range(right), Some((low, high)) if low >= 0 && high <= i64::from(i32::MAX))
    {
        return Some(right.clone());
    }
    None
}

fn is_low32_mask(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return false;
    };
    if matches!(
        value,
        ConstValue::Null
            | ConstValue::Bool(_)
            | ConstValue::Char(_)
            | ConstValue::F32(_)
            | ConstValue::F64(_)
            | ConstValue::Str(_)
    ) {
        return false;
    }
    SemanticConstants::try_int64(expression) == Some(i64::from(u32::MAX))
}

/// <summary>
/// 不会是负数的计数器：每次赋值都是非负的字面量、或它自己加一个正的字面量（`for (k = 0; …; k++)`），不经 ref / out 写、不进 lambda。
/// 有符号溢出是未定义行为（IndVarSimplify 正是据此加宽），步进不会绕回负数。
/// </summary>
fn non_negative_counters(body: &StructuredStatement) -> HashSet<i32> {
    let mut captured: HashSet<i32> = HashSet::new();
    for expression in StructuredExpressionWalk::all(body) {
        if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
            for node in CoreExpressionWalk::all(Some(&expression)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    captured.insert(*id);
                }
            }
        }
    }
    let mut counting: HashSet<i32> = HashSet::new();
    let mut broken: HashSet<i32> = captured;
    for statement in StructuredExpressionWalk::semantics(body) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            if matches!(
                &target.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            ) {
                broken.insert(*id);
            } else if match SemanticConstants::try_int64(value) {
                Some(initial) => {
                    initial >= 0
                        && initial <= i64::from(i32::MAX)
                        && !matches!(
                            &value.ty,
                            TypeConstraint::Integer {
                                signedness: Signedness::Unsigned,
                                ..
                            }
                        )
                }
                None => is_positive_step(value, *id),
            } {
                counting.insert(*id);
            } else {
                broken.insert(*id);
            }
        }

        for local in CoreExpressionWalk::roots(&statement)
            .iter()
            .flat_map(|root| CoreExpressionWalk::all(Some(root)))
        {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                continue;
            };
            let is_own_assign = matches!(
                &statement.kind,
                SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == *id)
            );
            if !is_own_assign && StructuredLocalWrites::writes_statement(&statement, *id) {
                broken.insert(*id);
            }
        }
    }

    counting.difference(&broken).copied().collect()
}

fn is_positive_step(value: &SemanticExpression, id: i32) -> bool {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
    else {
        return false;
    };
    operator.as_ref() == "+"
        && ((matches!(&left.kind, SemanticExpressionKind::Local { id: left_id, .. } if *left_id == id)
            && SemanticConstants::try_int64(right).is_some_and(|step| step > 0))
            || (matches!(&right.kind, SemanticExpressionKind::Local { id: right_id, .. } if *right_id == id)
                && SemanticConstants::try_int64(left).is_some_and(|leading| leading > 0)))
}

/// <summary>
/// 32 位值的零扩展 `x & 0xFFFFFFFF`（`cmp x22, w0, uxtw` 的那一侧）里的 x；不是时为 null。
/// </summary>
fn zero_extended_word(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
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
    let word: &SemanticExpression = if is_low32_mask(right) {
        left
    } else if is_low32_mask(left) {
        right
    } else {
        return None;
    };
    if matches!(
        &word.ty,
        TypeConstraint::Integer {
            width: 32,
            is_character: false,
            ..
        }
    ) {
        Some(Arc::new(word.clone()))
    } else {
        None
    }
}

/// <summary>
/// 非负计数器和一个 32 位值的零扩展判等（clang 把 `k != list[0]` 里加宽的 k 和零扩展的 list[0] 比，因为它知道 k 在 [0, int.Max]）：
/// k 非负时，按 64 位比相等与按 32 位比相等是一回事——x 为负时零扩展落在 [2^31, 2^32)，k 到不了，32 位的 x 也不等于非负的 k。
/// 返回换成 x 的另一侧；不是这种比较时为 null。
/// </summary>
fn counter_equality_word(
    comparison: &SemanticExpression,
    counter: &SemanticExpression,
    other: &SemanticExpression,
    counting: &HashSet<i32>,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Binary { operator, .. } = &comparison.kind else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }
    let SemanticExpressionKind::Local { id, .. } = &counter.kind else {
        return None;
    };
    if counting.contains(id) {
        zero_extended_word(other)
    } else {
        None
    }
}

/// <summary>落在 int 范围里的值（按区间算得出、且在 [int.Min, int.Max] 内）：收成 int 不改值。</summary>
fn in_int_range(expression: &SemanticExpression) -> bool {
    matches!(
        range(expression),
        Some((low, high)) if (low >= i64::from(i32::MIN) && high <= i64::from(i32::MAX))
    )
}

/// <summary>
/// 值的区间（64 位上算，不溢出时）：字面量；数组长度 [0, int.Max]；窄整数按宽度与符号；扩展取被扩展值的区间；
/// 与非负常数相与在 [0, 常数] 内（被与的值已知非负且不超过常数时取它的区间）；加减按区间算。算不出给 null。
/// </summary>
fn range(expression: &SemanticExpression) -> Option<(i64, i64)> {
    if matches!(expression.kind, SemanticExpressionKind::Constant { .. })
        && let Some(value) = SemanticConstants::try_int64(expression)
    {
        return Some((value, value));
    }
    if let SemanticExpressionKind::Field { key, .. } = &expression.kind
        && key.name.as_ref() == "Length"
        && ManagedArrayType::rank_of_name(&key.declaring_type.name) >= 1
    {
        return Some((0, i64::from(i32::MAX)));
    }
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind {
        if operator.as_ref() == "sign_extend" {
            return range(operand);
        }
        if operator.as_ref() == "zero_extend" {
            let inner = range(operand);
            if matches!(inner, Some((low, _)) if low >= 0) {
                return inner;
            }
            return match &operand.ty {
                TypeConstraint::Integer { width, .. } if *width >= 1 && *width <= 32 => {
                    Some((0, (1i64 << width) - 1))
                }
                _ => None,
            };
        }
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && operator.as_ref() == "&"
    {
        let (bound, other): (&SemanticExpression, &SemanticExpression) =
            if matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
                (right.as_ref(), left.as_ref())
            } else {
                (left.as_ref(), right.as_ref())
            };
        if !matches!(bound.kind, SemanticExpressionKind::Constant { .. }) {
            return width_range(&expression.ty);
        }
        let Some(limit) = SemanticConstants::try_int64(bound) else {
            return width_range(&expression.ty);
        };
        if limit < 0 {
            return width_range(&expression.ty);
        }
        return match range(other) {
            Some(known @ (low, high)) if low >= 0 && high <= limit => Some(known),
            _ => Some((0, limit)),
        };
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && matches!(operator.as_ref(), "+" | "-")
        && let (Some(left_range), Some(right_range)) = (range(left), range(right))
    {
        return if operator.as_ref() == "+" {
            match (
                left_range.0.checked_add(right_range.0),
                left_range.1.checked_add(right_range.1),
            ) {
                (Some(low), Some(high)) => Some((low, high)),
                _ => None,
            }
        } else {
            match (
                left_range.0.checked_sub(right_range.1),
                left_range.1.checked_sub(right_range.0),
            ) {
                (Some(low), Some(high)) => Some((low, high)),
                _ => None,
            }
        };
    }
    width_range(&expression.ty)
}

/// <summary>32 位及更窄的整数按宽度与符号给区间（bool、char 也在内）；更宽的给 null。</summary>
fn width_range(ty: &TypeConstraint) -> Option<(i64, i64)> {
    match ty {
        TypeConstraint::Integer { width: 1, .. } => Some((0, 1)),
        TypeConstraint::Integer {
            is_character: true, ..
        } => Some((0, i64::from(u16::MAX))),
        TypeConstraint::Integer {
            width,
            signedness: Signedness::Unsigned,
            ..
        } if *width > 1 && *width <= 32 => Some((0, (1i64 << width) - 1)),
        TypeConstraint::Integer { width, .. } if *width > 1 && *width <= 32 => {
            Some((-(1i64 << (width - 1)), (1i64 << (width - 1)) - 1))
        }
        _ => None,
    }
}

/// <summary>
/// 步进：`v + c`、`c + v`、`v - c`，c 是 int 范围的字面量，v 是可收的局部或本来就是 int 的局部。
/// 后者是同一个归纳变量拆成的两个名字（LTUtility.reverse：`next = last - 1; … last = next; while (i < next)`，
/// last 处处是 int，next 只在 64 位比较里按整值用）：il2cpp 的 C++ 里 int 运算溢出是未定义行为，LLVM 才敢把它加宽成 64 位，
/// 与步进同一条 nsw 论据。自引用的累加器（`sum = sum + x`）不是常数步长，照旧不算。
/// </summary>
fn is_step_counter(value: &SemanticExpression, candidates: &HashSet<i32>) -> bool {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
    else {
        return false;
    };
    match operator.as_ref() {
        "+" => {
            (is_stepped(left, candidates) && is_int32_constant(right))
                || (is_stepped(right, candidates) && is_int32_constant(left))
        }
        "-" => is_stepped(left, candidates) && is_int32_constant(right),
        _ => false,
    }
}

fn is_stepped(operand: &SemanticExpression, candidates: &HashSet<i32>) -> bool {
    let SemanticExpressionKind::Local { id, .. } = &operand.kind else {
        return false;
    };
    candidates.contains(id)
        || matches!(
            &operand.ty,
            TypeConstraint::Integer {
                width: 32,
                signedness,
                is_character: false,
                ..
            } if *signedness != Signedness::Unsigned
        )
}

/// <summary>不含运算的 int 值：字面量、窄整数、符号扩展、另一个候选。值就是那个 int。</summary>
fn is_exact(value: &SemanticExpression, candidates: &HashSet<i32>) -> bool {
    !matches!(value.kind, SemanticExpressionKind::Binary { .. }) && int_valued(value, candidates)
}

fn int_type(original: &TypeConstraint) -> TypeConstraint {
    TypeConstraint::Integer {
        width: 32,
        signedness: Signedness::Signed,
        evidence: original.evidence().clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

/// <summary>和 int 一起算的操作数按 int 写：`sign_extend(x)` 就是 x，64 位字面量写成 int 字面量。</summary>
fn as_int(operand: &SemanticExpression) -> SemanticExpression {
    if let SemanticExpressionKind::Unary {
        operator,
        operand: inner,
    } = &operand.kind
        && operator.as_ref() == "sign_extend"
        && is_narrow_integer(&inner.ty)
    {
        return (**inner).clone();
    }
    if matches!(operand.kind, SemanticExpressionKind::Constant { .. })
        && matches!(&operand.ty, TypeConstraint::Integer { width: 64, .. })
        && is_int32_constant(operand)
    {
        let mut cloned = operand.clone();
        cloned.ty = int_type(&operand.ty);
        return cloned;
    }
    operand.clone()
}

/// 自顶向下走一遍：每个候选局部的每次出现，看它在哪一类位置。
struct Checker<'a> {
    candidates: &'a HashSet<i32>,
    returned: Use,
    lookup: Option<&'a dyn IInstanceFieldLookup>,
    violations: HashSet<i32>,
    value_uses: HashSet<i32>,
    unbounded: HashSet<i32>,
    flows: HashMap<i32, HashSet<i32>>,
    flow_target: i32,
}

impl Checker<'_> {
    /// <summary>不收的候选：出现在不能收的位置的；用到整个值、赋值里却有非步进运算的（含经赋值传过去的用法）。</summary>
    fn rejected(&self) -> HashSet<i32> {
        let mut valued: HashSet<i32> = self.value_uses.clone();
        let mut pending: Vec<i32> = valued.iter().copied().collect();
        while let Some(target) = pending.pop() {
            let Some(sources) = self.flows.get(&target) else {
                continue;
            };
            for source in sources {
                if valued.insert(*source) {
                    pending.push(*source);
                }
            }
        }
        valued = valued.intersection(&self.unbounded).copied().collect();
        valued.extend(self.violations.iter().copied());
        valued
    }

    fn statement(&mut self, statement: &StructuredStatement) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                self.semantic(statement);
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    self.statement(item);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                self.expression(condition, Use::None);
                self.statement(then);
                if let Some(otherwise) = otherwise {
                    self.statement(otherwise);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                self.expression(condition, Use::None);
                self.statement(body);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                self.statement(body);
                self.expression(condition, Use::None);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                self.semantic(initializer);
                for extra in extra_initializers.iter() {
                    self.semantic(extra);
                }
                self.expression(condition, Use::None);
                self.semantic(iterator);
                for extra in extra_iterators.iter() {
                    self.semantic(extra);
                }
                self.statement(body);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                self.expression(selector, Use::Value);
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        self.statement(body);
                    }
                }
                self.statement(default);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                self.statement(body);
                self.statement(handler);
                self.reject(exception.as_deref());
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        self.reject(clause.exception.as_deref());
                        if let Some(filter) = &clause.filter {
                            self.expression(filter, Use::None);
                        }
                        self.statement(&clause.body);
                    }
                }
                if let Some(fin) = finally {
                    self.statement(fin);
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                self.reject(item.as_deref());
                self.expression(collection, Use::None);
                self.statement(body);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                self.reject(Some(resource.as_ref()));
                self.expression(initializer, Use::None);
                self.statement(body);
            }
            _ => {
                for local in StructuredExpressionWalk::all(statement) {
                    self.reject(Some(local.as_ref()));
                }
            }
        }
    }

    fn reject(&mut self, local: Option<&SemanticExpression>) {
        if let Some(local) = local
            && let SemanticExpressionKind::Local { id, .. } = &local.kind
            && self.candidates.contains(id)
        {
            self.violations.insert(*id);
        }
    }

    fn semantic(&mut self, statement: &SemanticStatement) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if self.candidates.contains(id)) =>
            {
                let target_id = match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!("checked in guard"),
                };
                if !int_valued(value, self.candidates) {
                    if low_valued(value, self.candidates) {
                        self.unbounded.insert(target_id);
                    } else {
                        self.violations.insert(target_id);
                    }
                } else if !is_exact(value, self.candidates)
                    && !is_step_counter(value, self.candidates)
                    && !in_int_range(value)
                {
                    self.unbounded.insert(target_id);
                }
                let outer = self.flow_target;
                self.flow_target = target_id;
                self.expression(value, Use::Flow);
                self.flow_target = outer;
            }
            SemanticStatementKind::Assign { target, value } => {
                self.target(target);
                let use_ = storage_use(&underlying(&target.ty, self.lookup));
                self.expression(value, use_);
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let returned_use = self.returned;
                self.expression(value, returned_use);
            }
            _ => {
                for root in CoreExpressionWalk::roots(statement) {
                    self.expression(&root, Use::None);
                }
            }
        }
    }

    fn target(&mut self, target: &SemanticExpression) {
        match &target.kind {
            SemanticExpressionKind::Local { .. } => {}
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                self.expression(array, Use::None);
                let multi_dim = second.is_some() || !extra_indices.is_empty();
                self.expression(index, if multi_dim { Use::Value } else { Use::Low });
                if let Some(second) = second {
                    self.expression(second, Use::Value);
                }
                for extra in extra_indices.iter() {
                    self.expression(extra, Use::Value);
                }
            }
            _ => {
                for child in CoreExpressionWalk::children(target) {
                    self.expression(&child, Use::None);
                }
            }
        }
    }

    fn expression(&mut self, expression: &SemanticExpression, use_: Use) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if !self.candidates.contains(id) {
                    return;
                }
                match use_ {
                    Use::None => {
                        self.violations.insert(*id);
                    }
                    Use::Value => {
                        self.value_uses.insert(*id);
                    }
                    Use::Flow => {
                        self.flows.entry(self.flow_target).or_default().insert(*id);
                    }
                    Use::Low => {}
                }
            }
            SemanticExpressionKind::Unary { operand, .. } if is_truncation(expression) => {
                self.expression(operand, Use::Low);
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "sign_extend" | "zero_extend" | "-" | "~") =>
            {
                self.expression(operand, use_);
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "float_convert"
                    && matches!(expression.ty, TypeConstraint::Float { .. }) =>
            {
                self.expression(operand, Use::Value);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if is_low_bits_operator(operator) => {
                self.expression(left, use_);
                self.expression(right, use_);
            }
            // 移位量只取低几位（A64 的 LSLV / ASRV / LSRV 按寄存器宽度取模，C# 的移位也一样）：只用低 32 位。
            // 被移的值：64 位 << 的移位量按 mod 64 取模而 32 位 << 按 mod 32 取模，仅当移位结果 ≤32 位或移位量是 [0, 31] 常量时才可按低 32 位收窄；
            // >> / >>u 要看高位，照旧不收。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<<" | ">>" | ">>u") => {
                let can_narrow_left = operator.as_ref() == "<<"
                    && use_ == Use::Low
                    && (matches!(
                        &expression.ty,
                        TypeConstraint::Integer { width, .. } if *width <= 32
                    ) || SemanticConstants::try_int64(right)
                        .is_some_and(|sc| (0..32).contains(&sc)));
                self.expression(left, if can_narrow_left { Use::Low } else { Use::None });
                self.expression(right, Use::Low);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if is_comparison(operator) => {
                // 两侧都是 int 值时，64 位比较和 32 位比较结果相同；无符号大小比较不在此列（负数的次序不同）。
                let relational = !matches!(operator.as_ref(), "==" | "!=");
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
                let side = if int_valued(left, self.candidates)
                    && int_valued(right, self.candidates)
                    && !(relational && unsigned)
                {
                    Use::Value
                } else {
                    Use::None
                };
                self.expression(left, side);
                self.expression(right, side);
            }
            SemanticExpressionKind::ArrayElement { .. } => {
                self.target(expression);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                structure_return,
                ..
            } => {
                if let Some(receiver) = receiver {
                    self.expression(receiver, Use::None);
                }
                self.arguments(arguments, parameter_types);
                if let Some(structure) = structure_return {
                    self.expression(structure, Use::None);
                }
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                self.arguments(arguments, parameter_types);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                let arg_use = if is_narrow_integer(&underlying(&expression.ty, self.lookup)) {
                    Use::Low
                } else if matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. }) {
                    use_
                } else {
                    Use::None
                };
                self.expression(&arguments[0], arg_use);
            }
            // 条件选择：选出来的就是其中一臂，两臂跟着这次选择本身的用法；条件照常看（TextureDetector 的
            // `num = (num3 > num2) ? i : num; … return (int)num;`，取最大值的下标）。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                self.expression(&arguments[0], Use::None);
                self.expression(&arguments[1], use_);
                self.expression(&arguments[2], use_);
            }
            _ => {
                for child in CoreExpressionWalk::children(expression) {
                    self.expression(&child, Use::None);
                }
            }
        }
    }

    fn arguments(&mut self, arguments: &[SemanticExpression], parameters: &[TypeConstraint]) {
        for (index, argument) in arguments.iter().enumerate() {
            let use_ = if !parameters.is_empty() && index < parameters.len() {
                storage_use(&underlying(&parameters[index], self.lookup))
            } else {
                Use::None
            };
            self.expression(argument, use_);
        }
    }
}

/// <summary>
/// 把可收的局部定成 int，按位置改写：只用低 32 位的位置上（含一维数组的下标），和它一起算的加减乘与位运算按 int 算（模 2^32 精确），
/// 截成 int 的转换去掉；用整个值的位置上（比较、多维下标、long 存储），步进 `v ± c` 按 int 算（计数器在 int 范围内走），
/// 别的运算保持 64 位、收窄的操作数显式扩展回 long——`long n2 = (long)num * length` 不能变成会溢出的 int 乘法。
/// 和它比较的符号扩展与 64 位字面量按 int 写。
/// </summary>
struct Rewriter<'a> {
    narrowed: &'a HashSet<i32>,
    returned: Use,
    lookup: Option<&'a dyn IInstanceFieldLookup>,
}

impl Rewriter<'_> {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
        match block {
            StructuredStatement::Block {
                statements,
                evidence,
            } => StructuredStatement::Block {
                statements: Arc::from(
                    statements
                        .iter()
                        .map(|item| self.statement(item))
                        .collect::<Vec<_>>(),
                ),
                evidence: evidence.clone(),
            },
            other => other.clone(),
        }
    }

    fn statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: self.semantic(semantic),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: self.expression(condition, Use::None),
                then: Box::new(self.block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
                ..
            } => StructuredStatement::While {
                condition: self.expression(condition, Use::None),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body)),
                condition: self.expression(condition, Use::None),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
            } => StructuredStatement::For {
                initializer: self.semantic(initializer),
                extra_initializers: if extra_initializers.is_empty() {
                    extra_initializers.clone()
                } else {
                    Arc::from(
                        extra_initializers
                            .iter()
                            .map(|extra| self.semantic(extra))
                            .collect::<Vec<_>>(),
                    )
                },
                condition: self.expression(condition, Use::None),
                iterator: self.semantic(iterator),
                extra_iterators: if extra_iterators.is_empty() {
                    extra_iterators.clone()
                } else {
                    Arc::from(
                        extra_iterators
                            .iter()
                            .map(|extra| self.semantic(extra))
                            .collect::<Vec<_>>(),
                    )
                },
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch { .. } => self.switch_statement(statement),
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: self.expression(collection, Use::None),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: self.expression(initializer, Use::None),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(self.block(body)),
                handler: Box::new(self.block(handler)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| super::structured_ast::CatchClause {
                                body: Box::new(self.block(&clause.body)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause
                                    .filter
                                    .as_ref()
                                    .map(|filter| self.expression(filter, Use::None)),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally.as_ref().map(|fin| Box::new(self.block(fin))),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    fn switch_statement(&self, selection: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } = selection
        else {
            return selection.clone();
        };
        let selector = self.expression(selector, Use::Value);
        let narrow = self.is_narrowed(&selector);
        StructuredStatement::Switch {
            selector,
            cases: Arc::from(
                cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: if narrow {
                                Arc::from(matches.iter().map(as_int).collect::<Vec<_>>())
                            } else {
                                matches.clone()
                            },
                            body: Box::new(self.block(body)),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(self.block(default)),
            evidence: evidence.clone(),
        }
    }

    fn semantic(&self, statement: &SemanticStatement) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if self.narrowed.contains(id)) =>
            {
                // 收窄局部的用法要么只用低 32 位，要么它的定义都是精确值或步进：按低 32 位改写赋值的值都精确。
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: self.expression(target, Use::Low),
                        value: self.lowered(value),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Assign { target, value } => {
                let use_ = storage_use(&underlying(&target.ty, self.lookup));
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: self.target(target),
                        value: self.expression(value, use_),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(self.expression(value, self.returned)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: self.expression(value, Use::None),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: self.expression(value, Use::None),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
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
                            .map(|argument| (*self.expression(argument, Use::None)).clone())
                            .collect::<Vec<_>>(),
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: self.expression(condition, Use::None),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn target(&self, target: &SemanticExpression) -> Arc<SemanticExpression> {
        if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. }) {
            Arc::new(self.element(target))
        } else {
            self.children(target, Use::None)
        }
    }

    fn element(&self, element: &SemanticExpression) -> SemanticExpression {
        let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } = &element.kind
        else {
            return element.clone();
        };
        let multi_dim = second.is_some() || !extra_indices.is_empty();
        let new_second = second
            .as_ref()
            .map(|second| self.expression(second, Use::Value));
        let new_extra: Arc<[SemanticExpression]> = if extra_indices.is_empty() {
            extra_indices.clone()
        } else {
            Arc::from(
                extra_indices
                    .iter()
                    .map(|extra| (*self.expression(extra, Use::Value)).clone())
                    .collect::<Vec<_>>(),
            )
        };
        let mut cloned = element.clone();
        if let SemanticExpressionKind::ArrayElement {
            array: slot_array,
            index: slot_index,
            second: slot_second,
            extra_indices: slot_extra,
        } = &mut cloned.kind
        {
            *slot_array = self.expression(array, Use::None);
            *slot_index = self.expression(index, if multi_dim { Use::Value } else { Use::Low });
            *slot_second = new_second;
            *slot_extra = new_extra;
        }
        cloned
    }

    /// <summary>
    /// 收窄局部的定义按 int 写：值里没有收窄的局部也要把 64 位的加减乘与位运算按低 32 位改写（非负值的掩码零扩展去掉、
    /// 扩展去掉、字面量写 int）。定义的值都是 int 值（否则这个局部收不了），低 32 位上算就是原值。
    /// </summary>
    fn lowered(&self, value: &SemanticExpression) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
            && matches!(&value.ty, TypeConstraint::Integer { width: 64, .. })
            && is_low_bits_operator(operator)
        {
            if operator.as_ref() == "&"
                && let Some(kept) = masked_non_negative(left, right)
            {
                return self.lowered(&kept);
            }
            return replace_binary(
                value,
                self.lowered(left),
                self.lowered(right),
                Some(int_type(&value.ty)),
            );
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
            && matches!(&value.ty, TypeConstraint::Integer { width: 64, .. })
        {
            let mut cloned = value.clone();
            cloned.ty = int_type(&value.ty);
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: slot, ..
            } = &mut cloned.kind
            {
                *slot = Arc::from(vec![
                    (*self.expression(&arguments[0], Use::None)).clone(),
                    (*self.lowered(&arguments[1])).clone(),
                    (*self.lowered(&arguments[2])).clone(),
                ]);
            }
            return Arc::new(cloned);
        }
        // 放不进 int 的字面量只出现在「只用低 32 位」的局部的定义里（见 LowValued）：写它的低 32 位。
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && !is_int32_constant(value)
            && let Some(raw) = SemanticConstants::try_int64(value)
        {
            let mut cloned = value.clone();
            cloned.ty = int_type(&value.ty);
            if let SemanticExpressionKind::Constant { value: slot, .. } = &mut cloned.kind {
                *slot = ConstValue::I64(SemanticConstants::low_bits(raw, 32, true));
            }
            return Arc::new(cloned);
        }
        Arc::new(as_int(&self.expression(value, Use::Low)))
    }

    fn expression(&self, expression: &SemanticExpression, use_: Use) -> Arc<SemanticExpression> {
        if !self.mentions(expression) {
            return Arc::new(expression.clone());
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if self.narrowed.contains(id) {
                    let mut cloned = expression.clone();
                    cloned.ty = int_type(&expression.ty);
                    Arc::new(cloned)
                } else {
                    Arc::new(expression.clone())
                }
            }
            SemanticExpressionKind::Unary { .. } if is_truncation(expression) => {
                let operand = match &expression.kind {
                    SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                    _ => unreachable!(),
                };
                let new_operand = self.expression(&operand, Use::Low);
                if matches!(
                    &expression.ty,
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        is_character: false,
                        ..
                    }
                ) && self.is_narrowed(&new_operand)
                {
                    new_operand
                } else {
                    replace_unary(expression, new_operand, None)
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "-" | "~") =>
            {
                let new_operand = self.expression(operand, use_);
                if matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. })
                    && self.is_narrowed(&new_operand)
                {
                    // `-int.MinValue` 在 64 位上是 +2147483648L 而 32 位上是 -2147483648；仅当只用低 32 位（或按位取反 ~）时才可收窄。
                    if operator.as_ref() == "~" || matches!(use_, Use::Low | Use::Flow) {
                        replace_unary(expression, new_operand, Some(int_type(&expression.ty)))
                    } else {
                        replace_unary(expression, self.as_long(&new_operand), None)
                    }
                } else {
                    replace_unary(expression, new_operand, None)
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "sign_extend" | "zero_extend") =>
            {
                replace_unary(expression, self.expression(operand, use_), None)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "float_convert"
                    && matches!(expression.ty, TypeConstraint::Float { .. }) =>
            {
                replace_unary(expression, self.expression(operand, Use::Value), None)
            }
            SemanticExpressionKind::Binary { operator, .. } if is_low_bits_operator(operator) => {
                self.arithmetic(expression, use_)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<<" | ">>" | ">>u") => {
                let can_narrow_left = operator.as_ref() == "<<"
                    && use_ == Use::Low
                    && (matches!(
                        &expression.ty,
                        TypeConstraint::Integer { width, .. } if *width <= 32
                    ) || SemanticConstants::try_int64(right)
                        .is_some_and(|sc| (0..32).contains(&sc)));
                let new_left =
                    self.expression(left, if can_narrow_left { Use::Low } else { Use::None });
                let new_right = self.expression(right, Use::Low);
                if matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. })
                    && !can_narrow_left
                {
                    replace_binary(expression, self.as_long(&new_left), new_right, None)
                } else {
                    replace_binary(expression, new_left, new_right, None)
                }
            }
            SemanticExpressionKind::Binary { left, right, .. }
                if is_comparison(match &expression.kind {
                    SemanticExpressionKind::Binary { operator, .. } => operator.as_ref(),
                    _ => unreachable!(),
                }) =>
            {
                let new_left = self.expression(left, Use::Value);
                let new_right = self.expression(right, Use::Value);
                if self.is_narrowed(&new_left) || self.is_narrowed(&new_right) {
                    replace_binary(
                        expression,
                        Arc::new(as_int(&new_left)),
                        Arc::new(as_int(&new_right)),
                        None,
                    )
                } else {
                    replace_binary(expression, new_left, new_right, None)
                }
            }
            SemanticExpressionKind::ArrayElement { .. } => Arc::new(self.element(expression)),
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                structure_return,
                ..
            } => {
                let mut cloned = expression.clone();
                if let SemanticExpressionKind::Call {
                    receiver: slot_receiver,
                    arguments: slot_arguments,
                    structure_return: slot_structure,
                    ..
                } = &mut cloned.kind
                {
                    *slot_receiver = receiver
                        .as_ref()
                        .map(|receiver| self.expression(receiver, Use::None));
                    *slot_arguments = self.arguments(arguments, parameter_types);
                    *slot_structure = structure_return
                        .as_ref()
                        .map(|structure| self.expression(structure, Use::None));
                }
                Arc::new(cloned)
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                let mut cloned = expression.clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: slot_arguments,
                    ..
                } = &mut cloned.kind
                {
                    *slot_arguments = self.arguments(arguments, parameter_types);
                }
                Arc::new(cloned)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                let arg_use = if is_narrow_integer(&underlying(&expression.ty, self.lookup)) {
                    Use::Low
                } else if matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. }) {
                    use_
                } else {
                    Use::None
                };
                let mut cloned = expression.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: slot, ..
                } = &mut cloned.kind
                {
                    *slot = Arc::from(vec![(*self.expression(&arguments[0], arg_use)).clone()]);
                }
                Arc::new(cloned)
            }
            // 与 Checker 一致：两臂跟着选择的用法改写；只用低 32 位、两臂又都是 int 值时整个选择按 int 写，否则保持 64 位、收窄的臂扩展回 long。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let test = self.expression(&arguments[0], Use::None);
                let yes = self.expression(&arguments[1], use_);
                let no = self.expression(&arguments[2], use_);
                let mut cloned = expression.clone();
                if !matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. }) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: slot, ..
                    } = &mut cloned.kind
                    {
                        *slot = Arc::from(vec![(*test).clone(), (*yes).clone(), (*no).clone()]);
                    }
                    return Arc::new(cloned);
                }
                if matches!(use_, Use::Low | Use::Flow)
                    && int_valued(&yes, self.narrowed)
                    && int_valued(&no, self.narrowed)
                {
                    cloned.ty = int_type(&expression.ty);
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: slot, ..
                    } = &mut cloned.kind
                    {
                        *slot = Arc::from(vec![(*test).clone(), as_int(&yes), as_int(&no)]);
                    }
                } else if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: slot, ..
                } = &mut cloned.kind
                {
                    *slot = Arc::from(vec![
                        (*test).clone(),
                        (*self.as_long(&yes)).clone(),
                        (*self.as_long(&no)).clone(),
                    ]);
                }
                Arc::new(cloned)
            }
            _ => self.children(expression, Use::None),
        }
    }

    fn arithmetic(&self, binary: &SemanticExpression, use_: Use) -> Arc<SemanticExpression> {
        let (operator, left, right) = match &binary.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => (operator.clone(), left.clone(), right.clone()),
            _ => unreachable!(),
        };
        let new_left = self.expression(&left, use_);
        let new_right = self.expression(&right, use_);
        if !matches!(&binary.ty, TypeConstraint::Integer { width: 64, .. }) {
            return replace_binary(binary, new_left, new_right, None);
        }

        let low = matches!(use_, Use::Low | Use::Flow);

        // 非负 32 位值的零扩展（x & 0xFFFFFFFF）就是 x：按 int 用时写 x，按 long 用时写它的扩展。
        if operator.as_ref() == "&"
            && let Some(kept) = masked_non_negative(&new_left, &new_right)
        {
            return if low {
                Arc::new(as_int(&kept))
            } else {
                self.as_long(&Arc::new(kept))
            };
        }

        let stepped = {
            let mut candidate = binary.clone();
            if let SemanticExpressionKind::Binary {
                left: slot_left,
                right: slot_right,
                ..
            } = &mut candidate.kind
            {
                *slot_left = new_left.clone();
                *slot_right = new_right.clone();
            }
            is_step_counter(&candidate, self.narrowed)
        };
        if (low && int_valued(&new_left, self.narrowed) && int_valued(&new_right, self.narrowed))
            || stepped
        {
            return replace_binary(
                binary,
                Arc::new(as_int(&new_left)),
                Arc::new(as_int(&new_right)),
                Some(int_type(&binary.ty)),
            );
        }

        // 用整个值的位置上的非步进运算：保持 64 位，收窄后的 int 操作数显式扩展回 long。
        replace_binary(
            binary,
            self.as_long(&new_left),
            self.as_long(&new_right),
            None,
        )
    }

    fn arguments(
        &self,
        arguments: &[SemanticExpression],
        parameters: &[TypeConstraint],
    ) -> Arc<[SemanticExpression]> {
        Arc::from(
            arguments
                .iter()
                .enumerate()
                .map(|(index, argument)| {
                    let use_ = if !parameters.is_empty() && index < parameters.len() {
                        storage_use(&underlying(&parameters[index], self.lookup))
                    } else {
                        Use::None
                    };
                    (*self.expression(argument, use_)).clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    /// <summary>只换直接子表达式（用法一律按「不能收」位置走——那里本来就没有收窄的局部，只为走到更深处的比较、下标）。</summary>
    fn children(&self, expression: &SemanticExpression, use_: Use) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let mut cloned = expression.clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut cloned.kind {
                    *slot = Some(self.expression(receiver, use_));
                }
                Arc::new(cloned)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left = self.expression(left, use_);
                let new_right = self.expression(right, use_);
                replace_binary(expression, new_left, new_right, None)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                replace_unary(expression, self.expression(operand, use_), None)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments,
                structure_return,
                ..
            } => {
                let mut cloned = expression.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: slot_arguments,
                    structure_return: slot_structure,
                    ..
                } = &mut cloned.kind
                {
                    *slot_arguments = Arc::from(
                        arguments
                            .iter()
                            .map(|argument| (*self.expression(argument, use_)).clone())
                            .collect::<Vec<_>>(),
                    );
                    *slot_structure = structure_return
                        .as_ref()
                        .map(|structure| self.expression(structure, use_));
                }
                Arc::new(cloned)
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let mut cloned = expression.clone();
                if let SemanticExpressionKind::Await { expression: slot } = &mut cloned.kind {
                    *slot = self.expression(inner, use_);
                }
                Arc::new(cloned)
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                let new_length = self.expression(length, use_);
                let new_extra: Arc<[SemanticExpression]> = if extra_lengths.is_empty() {
                    extra_lengths.clone()
                } else {
                    Arc::from(
                        extra_lengths
                            .iter()
                            .map(|item| (*self.expression(item, use_)).clone())
                            .collect::<Vec<_>>(),
                    )
                };
                let new_elements: Arc<[SemanticExpression]> = if elements.is_empty() {
                    elements.clone()
                } else {
                    Arc::from(
                        elements
                            .iter()
                            .map(|item| (*self.expression(item, use_)).clone())
                            .collect::<Vec<_>>(),
                    )
                };
                let mut cloned = expression.clone();
                if let SemanticExpressionKind::NewArray {
                    length: slot_length,
                    extra_lengths: slot_extra,
                    elements: slot_elements,
                    ..
                } = &mut cloned.kind
                {
                    *slot_length = new_length;
                    *slot_extra = new_extra;
                    *slot_elements = new_elements;
                }
                Arc::new(cloned)
            }
            _ => Arc::new(expression.clone()),
        }
    }

    /// <summary>保持 64 位的运算里，收窄后的 int 操作数扩展回 long。</summary>
    fn as_long(&self, operand: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if self.is_narrowed(operand) {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("sign_extend"),
                    operand: operand.clone(),
                },
                ty: TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Signed,
                    evidence: operand.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: operand.evidence.clone(),
            })
        } else {
            operand.clone()
        }
    }

    /// <summary>这个操作数是收窄后的 int（局部本身或按 int 算的运算）。</summary>
    fn is_narrowed(&self, operand: &SemanticExpression) -> bool {
        matches!(
            &operand.ty,
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                ..
            }
        ) && self.mentions(operand)
    }

    fn mentions(&self, expression: &SemanticExpression) -> bool {
        let wrapped = Arc::new(expression.clone());
        CoreExpressionWalk::all(Some(&wrapped)).iter().any(|item| {
            matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if self.narrowed.contains(id))
        })
    }
}

fn replace_binary(
    expression: &SemanticExpression,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: Option<TypeConstraint>,
) -> Arc<SemanticExpression> {
    let mut cloned = expression.clone();
    if let SemanticExpressionKind::Binary {
        left: slot_left,
        right: slot_right,
        ..
    } = &mut cloned.kind
    {
        *slot_left = left;
        *slot_right = right;
    }
    if let Some(ty) = ty {
        cloned.ty = ty;
    }
    Arc::new(cloned)
}

fn replace_unary(
    expression: &SemanticExpression,
    operand: Arc<SemanticExpression>,
    ty: Option<TypeConstraint>,
) -> Arc<SemanticExpression> {
    let mut cloned = expression.clone();
    if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut cloned.kind {
        *slot = operand;
    }
    if let Some(ty) = ty {
        cloned.ty = ty;
    }
    Arc::new(cloned)
}
