//! Port of `Khymics.Decompiler/Semantics/FloatBitPatternFolding.cs`.
//!
//! 浮点值的位型（IEEE 754）在整数指令里。`fmov w8, s0` 把 s0 的 32 位原样搬进通用寄存器，之后的 `mvn` / `and` / `tst` /
//! `cmp` / `tbz` 都作用在位上；降层把这次 fmov 当成拷贝，整数运算的操作数就留成了 float。
//! 1. 标志阶段（`MarkBitReads`，条件码折叠之前）：整数比较 / `tst` / `tbz` 的操作数里，浮点值作整数位运算的操作数、
//!    或直接被整数比较时，读的是它的位型——写成 `bit_cast`（同宽整数）。
//! 2. 位型上的 IEEE 谓词按位等价收回（`Apply`）：指数位全 1 与否就是 IsFinite、去掉符号位后大于 / 等于指数掩码是 IsNaN / IsInfinity。
//! 3. 剩下的位型写成 `BitConverter.SingleToInt32Bits(x)` / `DoubleToInt64Bits(x)`（同样要声明了）。
//! 另有 `FoldFloatBitPatternLocals`：跨分支合并后滞留为 Conflict / 整数位型的浮点局部常量，按位还原为精确浮点常量。
//!
//! NOTE(port): `IMethodDeclarationLookup` is defined here (agreed signature
//! from `OperatorDeclarations.cs`, foundation Wave 0) because F6 files
//! reference it and it has not landed in Rust yet; the lead should move it to
//! `operator_declarations.rs` at integration.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::{AbiLayoutClassifier, IInstanceFieldLookup};

/// metadata 里某个类型自己声明了某个方法（按名字、静态与否、各形参类型）。
pub trait IMethodDeclarationLookup {
    /// `owner` 上声明了名为 `name` 的方法，静态与否是 `is_static`，形参依次是
    /// `parameters`：浮点、整数按宽度比，值类型按命名空间和名字比，`None` 表示宿主类型本身。
    fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool;
}

pub const BIT_CAST: &str = "bit_cast";

fn single_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Single")
}

fn double_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Double")
}

fn bit_converter_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "BitConverter")
}

/// C# `record FloatBitPatternFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FloatBitPatternFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 形参的声明类型与 ABI 分类（HFA 形参按成员占 v 寄存器）。
struct OperandFacts<'a> {
    declared: HashMap<i32, TypeConstraint>,
    abi: Option<&'a dyn AbiLayoutClassifier>,
}

pub struct FloatBitPatternFolding;

impl FloatBitPatternFolding {
    /// 条件码折叠之前：读标志的整数指令（`compare`、`arm64.nzcv.*`、`arm64.tbz` / `tbnz`）的操作数里，
    /// 浮点值是整数运算的操作数（或直接被整数比较 / 测位）时，换成它的位型。
    pub fn mark_bit_reads(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> SemanticMethod {
        let parameters = OperandFacts {
            declared: method
                .parameters
                .iter()
                .filter_map(|parameter| match &parameter.kind {
                    SemanticExpressionKind::Parameter { index, .. } => {
                        Some((*index, parameter.ty.clone()))
                    }
                    _ => None,
                })
                .collect(),
            abi,
        };
        let mut local_defs: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut multi_def_locals: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && local_defs.insert(*id, value.clone()).is_some()
                {
                    multi_def_locals.insert(*id);
                }
            }
        }
        for id in &multi_def_locals {
            local_defs.remove(id);
        }

        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let mut next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::flag_consumer(&expression, &parameters)
                        .unwrap_or_else(|| expression.clone())
                });
                // 窄整数内存写（strb/strh 写 float 的低字节）：写入的是 IEEE-754 位型的低字节。
                // 但 SIMD 打包向量暂挂 f64/f128，其 4 字节写的是 0 号 lane，绝不是 DoubleToInt64Bits。
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &next.kind
                    && name.as_ref() == "store.unknown"
                    && *access_width > 0
                    && arguments.len() >= 2
                    && !matches!(&arguments[0].kind, SemanticExpressionKind::Constant { .. })
                    && !Self::is_packed_simd_vector(&Arc::new(arguments[0].clone()), &local_defs, 0)
                    && let Some(float_width) = Self::float_width_of_expr(
                        &Arc::new(arguments[0].clone()),
                        Some(&parameters),
                    )
                    && (*access_width as i32) * 8 < float_width
                {
                    let mut new_arguments = arguments.to_vec();
                    new_arguments[0] =
                        (*Self::bits_of_value(&Arc::new(arguments[0].clone()), float_width))
                            .clone();
                    next = SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: Arc::from(new_arguments),
                            access_width: *access_width,
                            value_count: 1,
                            zero_from: 0,
                        },
                        evidence: next.evidence.clone(),
                    };
                }
                if next != *statement {
                    let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                    builder[index] = next;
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

        if rewritten.is_empty() {
            method
        } else {
            let blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            AccessPathFolding::with_blocks(&method, blocks)
        }
    }

    /// 关系运算里的位型谓词收成 IEEE 谓词；`spell_leftovers` 时剩下的位型写成 BitConverter 调用。
    pub fn apply(
        method: SemanticMethod,
        methods: Option<&dyn IMethodDeclarationLookup>,
        spell_leftovers: bool,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> FloatBitPatternFoldingResult {
        let parameters = OperandFacts {
            declared: method
                .parameters
                .iter()
                .filter_map(|parameter| match &parameter.kind {
                    SemanticExpressionKind::Parameter { index, .. } => {
                        Some((*index, parameter.ty.clone()))
                    }
                    _ => None,
                })
                .collect(),
            abi,
        };
        let folded = Cell::new(0i32);
        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    let mut current = expression.clone();
                    if let Some(related) = Self::relation(&current, &parameters) {
                        current = related;
                    }
                    if let Some(predicate) = Self::predicate(&current, methods) {
                        folded.set(folded.get() + 1);
                        return predicate;
                    }
                    if spell_leftovers && let Some(spelled) = Self::spelled(&current, methods) {
                        folded.set(folded.get() + 1);
                        return spelled;
                    }
                    current
                });
                if next != *statement {
                    let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                    builder[index] = next;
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

        if rewritten.is_empty() {
            FloatBitPatternFoldingResult { method, folded: 0 }
        } else {
            let blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            FloatBitPatternFoldingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded: folded.get(),
            }
        }
    }

    /// 修复跨分支合并后滞留为 Conflict / 整数位型的浮点局部常量：按位还原为精确浮点常量并统一局部类型。
    pub fn fold_float_bit_pattern_locals(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> FloatBitPatternFoldingResult {
        let mut assigned_values: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        let mut target_has_conflict_or_fp_reg: HashMap<i32, bool> = HashMap::new();
        let mut expected_widths: HashMap<i32, HashSet<Option<i32>>> = HashMap::new();

        fn expect(
            expr: &Arc<SemanticExpression>,
            width: Option<i32>,
            expected_widths: &mut HashMap<i32, HashSet<Option<i32>>>,
        ) {
            if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                expected_widths.entry(*id).or_default().insert(width);
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local {
                        id, preferred_name, ..
                    } = &target.kind
                {
                    assigned_values.entry(*id).or_default().push(value.clone());
                    let eligible = matches!(&target.ty, TypeConstraint::Conflict { .. })
                        || Self::is_fp_register_name(preferred_name.as_deref());
                    let entry = target_has_conflict_or_fp_reg.entry(*id).or_insert(eligible);
                    *entry = *entry && eligible;
                }
                Self::collect_local_consumer_expectations(
                    statement,
                    &method.return_type,
                    &method.method.declaring_type,
                    lookup,
                    &mut expected_widths,
                );
                let _ = &expect;
            }
        }

        let mut resolved_width: HashMap<i32, i32> = HashMap::new();
        for (id, values) in &assigned_values {
            if !target_has_conflict_or_fp_reg
                .get(id)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let Some(widths) = expected_widths.get(id) else {
                continue;
            };
            if widths.len() != 1 {
                continue;
            }
            let Some(width) = widths.iter().next().copied().flatten() else {
                continue;
            };
            let mut has_int_constant = false;
            let mut all_valid = true;
            for val in values {
                if Self::float_width_of_type(&val.ty) == Some(width) {
                    continue;
                }
                if Self::try_decode_normal_float_bits(val, width).is_some() {
                    has_int_constant = true;
                    continue;
                }
                all_valid = false;
                break;
            }
            if all_valid && has_int_constant {
                resolved_width.insert(*id, width);
            }
        }

        if resolved_width.is_empty() {
            return FloatBitPatternFoldingResult { method, folded: 0 };
        }

        let mut folded = 0i32;
        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        for block in &method.blocks {
            let mut builder: Option<Vec<SemanticStatement>> = None;
            for (i, stmt) in block.statements.iter().enumerate() {
                let mut next = stmt.clone();
                if let SemanticStatementKind::Assign { target, value: rhs } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(w) = resolved_width.get(id)
                {
                    let float_type = TypeConstraint::Float {
                        width: *w,
                        evidence: rhs.evidence.clone(),
                    };
                    let next_rhs = Self::try_decode_normal_float_bits(rhs, *w)
                        .map(|decoded| {
                            Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: decoded,
                                    written_to_register: false,
                                },
                                ty: float_type.clone(),
                                evidence: rhs.evidence.clone(),
                            })
                        })
                        .unwrap_or_else(|| rhs.clone());
                    if !Arc::ptr_eq(&next_rhs, rhs) && *next_rhs != **rhs {
                        folded += 1;
                    }
                    let mut new_target = (**target).clone();
                    new_target.ty = TypeConstraint::Float {
                        width: *w,
                        evidence: target.evidence.clone(),
                    };
                    next = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(new_target),
                            value: next_rhs,
                        },
                        evidence: stmt.evidence.clone(),
                    };
                }

                next = SemanticExpressionMap::map_statement(&next, &|expr| {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                        && let Some(lw) = resolved_width.get(id)
                    {
                        return Arc::new(SemanticExpression {
                            kind: expr.kind.clone(),
                            ty: TypeConstraint::Float {
                                width: *lw,
                                evidence: expr.evidence.clone(),
                            },
                            evidence: expr.evidence.clone(),
                        });
                    }
                    expr
                });

                if next != *stmt {
                    let builder = builder.get_or_insert_with(|| block.statements.to_vec());
                    builder[i] = next;
                }
            }
            if let Some(builder) = builder {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(builder),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            FloatBitPatternFoldingResult { method, folded: 0 }
        } else {
            let blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            FloatBitPatternFoldingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded,
            }
        }
    }

    fn is_fp_register_name(name: Option<&str>) -> bool {
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            return false;
        };
        let bytes = name.as_bytes();
        bytes.len() >= 2
            && matches!(bytes[0], b'v' | b's' | b'd' | b'q')
            && bytes[1].is_ascii_digit()
    }

    fn try_decode_normal_float_bits(
        expr: &Arc<SemanticExpression>,
        width: i32,
    ) -> Option<ConstValue> {
        let SemanticExpressionKind::Constant { value, .. } = &expr.kind else {
            return None;
        };
        if matches!(value, ConstValue::F32(_) | ConstValue::F64(_)) {
            return None;
        }
        let raw = SemanticConstants::try_int64(expr)?;
        if width == 32 {
            if raw == 0 {
                return Some(ConstValue::F32(0.0));
            }
            if (raw as u64) > u32::MAX as u64 && raw < i32::MIN as i64 {
                return None;
            }
            let f = f32::from_bits(raw as u32);
            if !f.is_finite() || f.is_subnormal() {
                return None;
            }
            return Some(ConstValue::F32(f));
        }
        if width == 64 {
            if raw == 0 {
                return Some(ConstValue::F64(0.0));
            }
            let d = f64::from_bits(raw as u64);
            if !d.is_finite() || d.is_subnormal() {
                return None;
            }
            return Some(ConstValue::F64(d));
        }
        None
    }

    fn collect_local_consumer_expectations(
        stmt: &SemanticStatement,
        method_return_type: &TypeConstraint,
        context: &TypeKey,
        fields: Option<&dyn IInstanceFieldLookup>,
        expected_widths: &mut HashMap<i32, HashSet<Option<i32>>>,
    ) {
        let mut matched_pointers: HashSet<usize> = HashSet::new();
        fn mark(
            operand: &Arc<SemanticExpression>,
            width: Option<i32>,
            matched_pointers: &mut HashSet<usize>,
            expected_widths: &mut HashMap<i32, HashSet<Option<i32>>>,
        ) {
            if matches!(&operand.kind, SemanticExpressionKind::Local { id: _, .. }) {
                matched_pointers.insert(Arc::as_ptr(operand) as usize);
                if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                    expected_widths.entry(*id).or_default().insert(width);
                }
            }
        }

        match &stmt.kind {
            SemanticStatementKind::Assign { target, value } => {
                if let SemanticExpressionKind::Local { .. } = &target.kind {
                    matched_pointers.insert(Arc::as_ptr(target) as usize);
                    if let Some(tw) = Self::float_width_of_type(&target.ty) {
                        mark(value, Some(tw), &mut matched_pointers, expected_widths);
                    }
                } else {
                    mark(
                        value,
                        Self::float_width_of_type(&target.ty),
                        &mut matched_pointers,
                        expected_widths,
                    );
                }
            }
            SemanticStatementKind::Return {
                value: Some(returned),
            } => {
                mark(
                    returned,
                    Self::float_width_of_type(method_return_type),
                    &mut matched_pointers,
                    expected_widths,
                );
            }
            _ => {}
        }

        for expr in SemanticExpressionWalk::all_statement(stmt) {
            match &expr.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (i, argument) in arguments.iter().enumerate() {
                        let pw = if !parameter_types.is_empty() && i < parameter_types.len() {
                            Self::float_width_of_type(&parameter_types[i])
                        } else {
                            None
                        };
                        mark(
                            &Arc::new(argument.clone()),
                            pw,
                            &mut matched_pointers,
                            expected_widths,
                        );
                    }
                }
                SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    parameter_types,
                    members,
                    ..
                } => {
                    let mut uniform_float_struct_width: Option<i32> = None;
                    if (parameter_types.is_empty() || parameter_types.len() < arguments.len())
                        && let Some(fields_lookup) = fields
                        && let Some(struct_fields) =
                            fields_lookup.value_type_instance_fields(object_type, Some(context))
                        && !struct_fields.is_empty()
                        && struct_fields.len() == arguments.len()
                        && struct_fields
                            .iter()
                            .all(|f| Self::float_width_of_type(&f.ty).is_some())
                        && struct_fields
                            .iter()
                            .filter_map(|f| Self::float_width_of_type(&f.ty))
                            .collect::<HashSet<_>>()
                            .len()
                            == 1
                    {
                        uniform_float_struct_width =
                            Self::float_width_of_type(&struct_fields[0].ty);
                    }
                    for (i, argument) in arguments.iter().enumerate() {
                        let mut pw = if !parameter_types.is_empty() && i < parameter_types.len() {
                            Self::float_width_of_type(&parameter_types[i])
                        } else {
                            None
                        };
                        if pw.is_none()
                            && !members.is_empty()
                            && i < members.len()
                            && let Some(fields_lookup) = fields
                            && let Some(init_fields) =
                                fields_lookup.value_type_instance_fields(object_type, Some(context))
                            && let Some(matched_field) =
                                init_fields.iter().find(|f| f.key.name == members[i].name)
                        {
                            pw = Self::float_width_of_type(&matched_field.ty);
                        }
                        pw = pw.or(uniform_float_struct_width);
                        mark(
                            &Arc::new(argument.clone()),
                            pw,
                            &mut matched_pointers,
                            expected_widths,
                        );
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                    ..
                } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f" | "compare.f") => {
                    let bw = Self::float_width_of_type(&expr.ty)
                        .or_else(|| Self::float_width_of_type(&left.ty))
                        .or_else(|| Self::float_width_of_type(&right.ty));
                    mark(left, bw, &mut matched_pointers, expected_widths);
                    mark(right, bw, &mut matched_pointers, expected_widths);
                }
                SemanticExpressionKind::Unary {
                    operator, operand, ..
                } if matches!(operator.as_ref(), "-" | "neg.f" | "abs.f") => {
                    mark(
                        operand,
                        Self::float_width_of_type(&expr.ty),
                        &mut matched_pointers,
                        expected_widths,
                    );
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                    if let Some(sw) = Self::float_width_of_type(&expr.ty) {
                        mark(
                            &Arc::new(arguments[1].clone()),
                            Some(sw),
                            &mut matched_pointers,
                            expected_widths,
                        );
                        mark(
                            &Arc::new(arguments[2].clone()),
                            Some(sw),
                            &mut matched_pointers,
                            expected_widths,
                        );
                    }
                }
                _ => {}
            }
        }

        // 任何未落在明确浮点槽位上的读取都保守标 null。
        for expr in SemanticExpressionWalk::all_statement(stmt) {
            if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                && !matched_pointers.contains(&(Arc::as_ptr(&expr) as usize))
            {
                expected_widths.entry(*id).or_default().insert(None);
            }
        }
    }

    /// 读标志的整数指令：操作数里的浮点按位型读。浮点比较（compare.f / arm64.fcmp）不在此列。
    fn flag_consumer(
        expression: &Arc<SemanticExpression>,
        parameters: &OperandFacts<'_>,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "compare" => {
                let new_left = Self::integer_operand(left, parameters, true);
                let new_right = Self::integer_operand(right, parameters, true);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    None
                } else {
                    Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: new_left,
                            right: new_right,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    }))
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("arm64.nzcv.")
                || matches!(
                    name.as_ref(),
                    "arm64.cmp" | "arm64.cmn" | "arm64.tst" | "arm64.tbz" | "arm64.tbnz"
                ) =>
            {
                let count = if matches!(name.as_ref(), "arm64.tbz" | "arm64.tbnz") {
                    arguments.len().min(1)
                } else {
                    arguments.len()
                };
                let mut changed = false;
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                for index in 0..count {
                    let original = Arc::new(arguments[index].clone());
                    let operand = Self::integer_operand(&original, parameters, true);
                    if !Arc::ptr_eq(&operand, &original) {
                        changed = true;
                        new_arguments[index] = (*operand).clone();
                    }
                }
                if changed {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: args, ..
                    } = &mut kind
                    {
                        *args = Arc::from(new_arguments);
                    }
                    Some(Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    }))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 整数指令的一个操作数：浮点值本身（被整数比较 / 测位）或整数位运算里的浮点操作数换成位型。
    fn integer_operand(
        operand: &Arc<SemanticExpression>,
        parameters: &OperandFacts<'_>,
        direct: bool,
    ) -> Arc<SemanticExpression> {
        // 位运算结点本身不是浮点值，不管它被带成了什么型：往里改它的操作数。
        if !Self::is_bit_operation(operand)
            && let Some(width) = Self::float_width_of_expr(operand, Some(parameters))
        {
            return if direct && !matches!(&operand.kind, SemanticExpressionKind::Constant { .. }) {
                Self::bits_of_value(operand, width)
            } else {
                operand.clone()
            };
        }

        match &operand.kind {
            SemanticExpressionKind::Unary {
                operator,
                operand: inner,
            } if operator.as_ref() == "~" => {
                let new_inner = Self::bit_operand(inner, parameters);
                if Arc::ptr_eq(&new_inner, inner) {
                    operand.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: new_inner.clone(),
                        },
                        ty: Self::integer_result(&operand.ty, &new_inner.ty),
                        evidence: operand.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&" | "|" | "^") => {
                let mut new_left = Self::bit_operand(left, parameters);
                let mut new_right = Self::bit_operand(right, parameters);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    return operand.clone();
                }
                let width_source = if matches!(&new_left.ty, TypeConstraint::Integer { .. }) {
                    new_left.ty.clone()
                } else {
                    new_right.ty.clone()
                };
                new_left = Self::float_constant_bits(&new_left, &width_source);
                new_right = Self::float_constant_bits(&new_right, &width_source);
                // `orn w8, wzr, w8`（mvn 的另一种写法）降成 `0 | ~w8`：位型上或 0 就是它本身。
                if operator.as_ref() == "|" && Self::is_zero(&new_left) {
                    return new_right;
                }
                if operator.as_ref() == "|" && Self::is_zero(&new_right) {
                    return new_left;
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: new_left.clone(),
                        right: new_right.clone(),
                    },
                    ty: Self::integer_result(&operand.ty, &width_source),
                    evidence: operand.evidence.clone(),
                })
            }
            SemanticExpressionKind::Binary { operator, left, .. }
                if matches!(operator.as_ref(), "<<" | ">>" | ">>u") =>
            {
                let new_left = Self::bit_operand(left, parameters);
                if Arc::ptr_eq(&new_left, left) {
                    operand.clone()
                } else {
                    let mut kind = operand.kind.clone();
                    if let SemanticExpressionKind::Binary { left: l, .. } = &mut kind {
                        *l = new_left.clone();
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: Self::integer_result(&operand.ty, &new_left.ty),
                        evidence: operand.evidence.clone(),
                    })
                }
            }
            _ => operand.clone(),
        }
    }

    /// 整数位运算的操作数：浮点值换成位型，嵌套的位运算照样往里改。
    fn bit_operand(
        operand: &Arc<SemanticExpression>,
        parameters: &OperandFacts<'_>,
    ) -> Arc<SemanticExpression> {
        if !Self::is_bit_operation(operand)
            && let Some(width) = Self::float_width_of_expr(operand, Some(parameters))
            && !matches!(&operand.kind, SemanticExpressionKind::Constant { .. })
        {
            return Self::bits_of_value(operand, width);
        }

        // HFA 聚合值：整数指令经 fmov 读到的是首个成员那一条 lane。
        if matches!(
            &operand.kind,
            SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Call { .. }
        ) && let TypeConstraint::ManagedValue { .. } = &operand.ty
            && Self::float_width_of_type(&operand.ty).is_none()
            && let Some(abi) = parameters.abi
        {
            let layout = abi.classify(&operand.ty);
            if layout.is_homogeneous_floating_aggregate() {
                let lane_width =
                    if layout.homogeneous_element_kind == Some(Aapcs64TypeKind::Float32) {
                        32
                    } else {
                        64
                    };
                let lane = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("load.compound_part"),
                        arguments: Arc::from([
                            (**operand).clone(),
                            SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(0),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 32,
                                    signedness: Signedness::Signed,
                                    evidence: operand.evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: operand.evidence.clone(),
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
                    ty: TypeConstraint::Float {
                        width: lane_width,
                        evidence: operand.evidence.clone(),
                    },
                    evidence: operand.evidence.clone(),
                });
                return Self::bits_of_value(&lane, lane_width);
            }
        }

        Self::integer_operand(operand, parameters, false)
    }

    /// 关系运算（条件码折叠之后）：一侧是整数常数，另一侧是含浮点操作数的整数位运算——按位运算没有浮点的版本，比的是位型。
    fn relation(
        expression: &Arc<SemanticExpression>,
        parameters: &OperandFacts<'_>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
        ) {
            return None;
        }
        if Self::is_integer_constant(right) && Self::is_bit_operation(left) {
            let new_left = Self::integer_operand(left, parameters, false);
            if Arc::ptr_eq(&new_left, left) {
                return None;
            }
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: new_left.clone(),
                    right: Self::integer_zero(right, &new_left.ty),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }));
        }
        if Self::is_integer_constant(left) && Self::is_bit_operation(right) {
            let new_right = Self::integer_operand(right, parameters, false);
            if Arc::ptr_eq(&new_right, right) {
                return None;
            }
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::integer_zero(left, &new_right.ty),
                    right: new_right,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }));
        }
        None
    }

    fn is_bit_operation(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, .. } => operator.as_ref() == "~",
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "&" | "|" | "^" | "<<" | ">>" | ">>u")
            }
            _ => false,
        }
    }

    /// 整数常数；或者是 0 / null——同一个寄存器先前装过引用，常数 0 被带成了 null。和位运算比时它就是全 0 的位型。
    fn is_integer_constant(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        if matches!(
            &expression.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) {
            return SemanticConstants::try_int64(expression).is_some();
        }
        matches!(value, ConstValue::Null)
            || (matches!(
                &expression.ty,
                TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
                    | TypeConstraint::Unknown { .. }
            ) && SemanticConstants::try_int64(expression) == Some(0))
    }

    /// 被比较的常数：0 / null 写成与位运算同宽的整数 0，别的整数常数原样。
    fn integer_zero(
        constant: &Arc<SemanticExpression>,
        operand_ty: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        if !matches!(&constant.kind, SemanticExpressionKind::Constant { .. })
            || matches!(
                &constant.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
            )
        {
            return constant.clone();
        }
        if let TypeConstraint::Integer { width, .. } = operand_ty {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(0),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: *width,
                    signedness: Signedness::Signed,
                    evidence: constant.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: constant.evidence.clone(),
            })
        } else {
            constant.clone()
        }
    }

    /// IEEE 754 的位型谓词：`(b & M) < E` 是 IsFinite；`(b & M) > E` 是 IsNaN；`(b & M) == E` 是 IsInfinity。
    fn predicate(
        expression: &Arc<SemanticExpression>,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
        ) {
            return None;
        }

        let (mut masked, constant_side, op): (
            Option<Arc<SemanticExpression>>,
            Option<Arc<SemanticExpression>>,
            String,
        ) = if SemanticConstants::try_int64(right).is_some() {
            (
                Some(left.clone()),
                Some(right.clone()),
                operator.to_string(),
            )
        } else if SemanticConstants::try_int64(left).is_some() {
            (
                Some(right.clone()),
                Some(left.clone()),
                Self::mirror(operator),
            )
        } else {
            (None, None, operator.to_string())
        };
        while let Some(current) = masked.clone()
            && matches!(&current.kind, SemanticExpressionKind::Unary { operator: uop, operand, .. }
                if matches!(uop.as_ref(), "unsigned_view" | "signed_view" | "cast" | "zero_extend" | "sign_extend" | "truncate"))
        {
            masked = match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => Some(operand.clone()),
                _ => None,
            };
        }

        let masked = masked?;
        let SemanticExpressionKind::Binary {
            operator: mask_op,
            left: mask_left,
            right: mask_right,
        } = &masked.kind
        else {
            return None;
        };
        if mask_op.as_ref() != "&" {
            return None;
        }
        let constant_side = constant_side?;
        let compared_raw = SemanticConstants::try_int64(&constant_side)?;

        let (mask_side, mut value_side) = if SemanticConstants::try_int64(mask_right).is_some() {
            (mask_right.clone(), mask_left.clone())
        } else {
            (mask_left.clone(), mask_right.clone())
        };
        let mut mask = SemanticConstants::try_int64(&mask_side)?;

        let mut complemented = false;
        if let SemanticExpressionKind::Unary {
            operator: comp_op,
            operand: comp_operand,
        } = &value_side.kind
            && comp_op.as_ref() == "~"
        {
            complemented = true;
            value_side = comp_operand.clone();
        }
        while matches!(&value_side.kind, SemanticExpressionKind::Unary { operator: uop, operand, .. }
            if matches!(uop.as_ref(), "unsigned_view" | "signed_view"))
        {
            value_side = match &value_side.kind {
                SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                _ => unreachable!(),
            };
        }

        let (value, width) = Self::bits_of(&value_side)?;
        let exponent: i64 = if width == 32 {
            0x7F80_0000
        } else {
            0x7FF0_0000_0000_0000u64 as i64
        };
        let magnitude: i64 = if width == 32 {
            0x7FFF_FFFF
        } else {
            0x7FFF_FFFF_FFFF_FFFFu64 as i64
        };
        mask = SemanticConstants::low_bits(mask, width, false);
        let compared = SemanticConstants::low_bits(compared_raw, width, false);

        let mut predicate_name: Option<&str> = None;
        let mut negated = false;
        if complemented && mask == exponent && compared == 0 && matches!(op.as_str(), "==" | "!=") {
            predicate_name = Some("IsFinite");
            negated = op == "==";
        } else if !complemented
            && mask == exponent
            && compared == exponent
            && matches!(op.as_str(), "==" | "!=")
        {
            predicate_name = Some("IsFinite");
            negated = op == "==";
        } else if !complemented && mask == magnitude && compared == exponent {
            let (name, neg) = match op.as_str() {
                "<" | "<u" => (Some("IsFinite"), false),
                ">=" | ">=u" => (Some("IsFinite"), true),
                ">" | ">u" => (Some("IsNaN"), false),
                "<=" | "<=u" => (Some("IsNaN"), true),
                "==" => (Some("IsInfinity"), false),
                "!=" => (Some("IsInfinity"), true),
                _ => (None, false),
            };
            predicate_name = name;
            negated = neg;
        }

        let predicate_name = predicate_name?;
        let owner = if width == 32 {
            single_type()
        } else {
            double_type()
        };
        let float_type = TypeConstraint::Float {
            width,
            evidence: expression.evidence.clone(),
        };
        let boolean = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: expression.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let call = if Self::declared(methods, &owner, predicate_name, &float_type) {
            Some(Self::static_call(
                &owner,
                predicate_name,
                &value,
                &float_type,
                boolean.clone(),
                &expression.evidence,
            ))
        } else if predicate_name == "IsFinite"
            && Self::declared(methods, &owner, "IsNaN", &float_type)
            && Self::declared(methods, &owner, "IsInfinity", &float_type)
        {
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("||"),
                            left: Self::static_call(
                                &owner,
                                "IsNaN",
                                &value,
                                &float_type,
                                boolean.clone(),
                                &expression.evidence,
                            ),
                            right: Self::static_call(
                                &owner,
                                "IsInfinity",
                                &value,
                                &float_type,
                                boolean.clone(),
                                &expression.evidence,
                            ),
                        },
                        ty: boolean.clone(),
                        evidence: expression.evidence.clone(),
                    }),
                },
                ty: boolean.clone(),
                evidence: expression.evidence.clone(),
            }))
        } else {
            None
        }?;
        Some(if negated {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: call,
                },
                ty: boolean,
                evidence: expression.evidence.clone(),
            })
        } else {
            call
        })
    }

    /// 剩下的位型：`BitConverter.SingleToInt32Bits(x)` / `DoubleToInt64Bits(x)`，本游戏声明了才写。
    fn spelled(
        expression: &Arc<SemanticExpression>,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Unary { operator, .. } = &expression.kind else {
            return None;
        };
        if operator.as_ref() != BIT_CAST {
            return None;
        }
        let (value, width) = Self::bits_of(expression)?;
        let name = if width == 32 {
            "SingleToInt32Bits"
        } else {
            "DoubleToInt64Bits"
        };
        let float_type = TypeConstraint::Float {
            width,
            evidence: expression.evidence.clone(),
        };
        Self::declared(methods, &bit_converter_type(), name, &float_type).then(|| {
            Self::static_call(
                &bit_converter_type(),
                name,
                &value,
                &float_type,
                TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Signed,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                &expression.evidence,
            )
        })
    }

    fn declared(
        methods: Option<&dyn IMethodDeclarationLookup>,
        owner: &TypeKey,
        name: &str,
        parameter: &TypeConstraint,
    ) -> bool {
        match methods {
            None => true,
            Some(methods) => methods.declares_method(owner, name, true, &[Some(parameter.clone())]),
        }
    }

    fn static_call(
        owner: &TypeKey,
        name: &str,
        argument: &Arc<SemanticExpression>,
        parameter: &TypeConstraint,
        result: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner.clone(), name)),
                display_name: Arc::from(name),
                receiver: None,
                arguments: Arc::from([(**argument).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from([parameter.clone()]),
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
            ty: result,
            evidence: evidence.clone(),
        })
    }

    /// 位型结点（`bit_cast` 或已经写成的 BitConverter 调用）的浮点操作数与宽度。
    fn bits_of(expression: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, i32)> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == BIT_CAST
                    && matches!(
                        &expression.ty,
                        TypeConstraint::Integer { width: 32 | 64, .. }
                    )
                    && Self::float_width_of_expr(operand, None)
                        == match &expression.ty {
                            TypeConstraint::Integer { width, .. } => Some(*width),
                            _ => None,
                        } =>
            {
                match &expression.ty {
                    TypeConstraint::Integer { width, .. } => Some((operand.clone(), *width)),
                    _ => None,
                }
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                arguments,
                ..
            } if matches!(
                method.name.as_ref(),
                "SingleToInt32Bits" | "DoubleToInt64Bits"
            ) && method.declaring_type.namespace.as_ref() == "System"
                && method.declaring_type.name.as_ref() == "BitConverter"
                && arguments.len() == 1 =>
            {
                Some((
                    Arc::new(arguments[0].clone()),
                    if method.name.as_ref() == "SingleToInt32Bits" {
                        32
                    } else {
                        64
                    },
                ))
            }
            _ => None,
        }
    }

    fn bits_of_value(value: &Arc<SemanticExpression>, width: i32) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from(BIT_CAST),
                operand: value.clone(),
            },
            ty: TypeConstraint::Integer {
                width,
                signedness: Signedness::Signed,
                evidence: value.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: value.evidence.clone(),
        })
    }

    /// 值的浮点宽度：定成 float / double（或 System.Single / Double 值类型）；形参按声明。
    fn float_width_of_expr(
        expression: &Arc<SemanticExpression>,
        parameters: Option<&OperandFacts<'_>>,
    ) -> Option<i32> {
        Self::float_width_of_type(&expression.ty).or_else(|| {
            if let SemanticExpressionKind::Parameter { index, .. } = &expression.kind {
                parameters.and_then(|parameters| {
                    parameters
                        .declared
                        .get(index)
                        .and_then(Self::float_width_of_type)
                })
            } else {
                None
            }
        })
    }

    fn float_width_of_type(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Float { width: 32 | 64, .. } => match ty {
                TypeConstraint::Float { width, .. } => Some(*width),
                _ => unreachable!(),
            },
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && ty.generic_arguments.is_empty() =>
            {
                match ty.name.as_ref() {
                    "Single" => Some(32),
                    "Double" => Some(64),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// 位运算另一侧的常数若已被读成浮点，换回它的位型。
    fn float_constant_bits(
        expression: &Arc<SemanticExpression>,
        width_source: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return expression.clone();
        };
        let TypeConstraint::Integer { width, .. } = width_source else {
            return expression.clone();
        };
        if !matches!(width, 32 | 64) {
            return expression.clone();
        }
        // 非有限值、次正规数、负零或非整数小数均是 IEEE 位型而非整数小常量。
        let bits: Option<i64> = match value {
            ConstValue::F32(single)
                if *width == 32
                    && (!single.is_finite()
                        || single.is_subnormal()
                        || single.to_bits() == 0x8000_0000
                        || *single != single.trunc()) =>
            {
                Some(single.to_bits() as i32 as i64)
            }
            ConstValue::F64(real)
                if *width == 64
                    && (!real.is_finite()
                        || real.is_subnormal()
                        || real.to_bits() == 0x8000_0000_0000_0000
                        || *real != real.trunc()) =>
            {
                Some(real.to_bits() as i64)
            }
            _ => None,
        };
        match bits {
            Some(word) => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(word),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: *width,
                    signedness: Signedness::Unsigned,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: expression.evidence.clone(),
            }),
            None => expression.clone(),
        }
    }

    /// 位运算的结果是操作数那么宽的整数。
    fn integer_result(current: &TypeConstraint, operand: &TypeConstraint) -> TypeConstraint {
        let TypeConstraint::Integer { width, .. } = operand else {
            return current.clone();
        };
        match current {
            TypeConstraint::Integer {
                width: existing, ..
            } if existing == width => current.clone(),
            _ => TypeConstraint::Integer {
                width: *width,
                signedness: Signedness::Signed,
                evidence: current.evidence().clone(),
                is_character: false,
                is_zero_literal: false,
            },
        }
    }

    fn is_zero(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { .. })
            && SemanticConstants::try_int64(expression) == Some(0)
    }

    /// SIMD 向量寄存器的打包值在降层阶段暂挂 f64/f128，并非标量 IEEE-754 浮点。
    fn is_packed_simd_vector(
        expression: &Arc<SemanticExpression>,
        local_defs: &HashMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        if depth > 4 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => matches!(
                name.as_ref(),
                "arm64.lane_splat" | "arm64.dup" | "insert.compound_part" | "load.compound"
            ),
            SemanticExpressionKind::Local { id, .. } => local_defs
                .get(id)
                .is_some_and(|def| Self::is_packed_simd_vector(def, local_defs, depth + 1)),
            _ => false,
        }
    }

    fn mirror(op: &str) -> String {
        match op {
            "<" => ">".to_string(),
            "<=" => ">=".to_string(),
            ">" => "<".to_string(),
            ">=" => "<=".to_string(),
            "<u" => ">u".to_string(),
            "<=u" => ">=u".to_string(),
            ">u" => "<u".to_string(),
            ">=u" => "<=u".to_string(),
            _ => op.to_string(),
        }
    }
}
