//! Port of `Khymics.Decompiler/Semantics/LaneBroadcastFolding.cs`.
//!
//! 晚一拍的广播折叠：`load.compound_part(<lane 一致的聚合>, k)` ⇒ 那个标量。
//! 判据只看语义 IR 自身：
//! - `arm64.lane_splat(x)` / `arm64.dup` ⇒ x（每一条 lane 都是它）；
//! - lane 级 intrinsic（`arm64.smax/fmax/add/mul/scvtf/…`）的实参全都拿得到广播值 ⇒ 同一串作用在标量上的运算；
//! - 常量、以及语义类型已经是标量的值，本身即自己的广播值；
//! - 局部沿到达定义追（同一局部号会被多次赋值，不能用全局唯一写）。
//! lane 读聚合是一颗从内存读出来的值时：这一条 lane 就是"在同一个地址上按 lane 宽度再读一次"。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::proposal_verifier::ProposalVerifier;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

const BROADCAST_NAMES: &[&str] = &["arm64.lane_splat", "arm64.dup"];
const LANE_WISE_NAMES: &[&str] = &[
    "float_convert",
    "int_convert",
    "uint_convert",
    "arm64.smax",
    "arm64.smin",
    "arm64.umax",
    "arm64.umin",
    "arm64.max",
    "arm64.min",
    "arm64.fmax",
    "arm64.fmin",
    "arm64.fmaxnm",
    "arm64.fminnm",
    "arm64.add",
    "arm64.sub",
    "arm64.mul",
    "arm64.and",
    "arm64.orr",
    "arm64.eor",
    "arm64.abs",
    "arm64.neg",
    "arm64.sqrt",
    "arm64.fabs",
    "arm64.fneg",
];

/// C# `record LaneBroadcastFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct LaneBroadcastFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

struct LaneContext<'a> {
    method: &'a SemanticMethod,
    block: &'a SemanticBlock,
    statement_index: usize,
    definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
    #[allow(dead_code)]
    address_locals: &'a HashSet<i32>,
}

pub struct LaneBroadcastFolding;

impl LaneBroadcastFolding {
    pub fn apply(method: SemanticMethod) -> LaneBroadcastFoldingResult {
        let definitions = SemanticDefinitions::collect_seeing_through_copies(&method);
        // 当访存基址用过的局部：它装的是地址，不是值。lanes 一致那一套判据不能拿它当广播值。
        let address_locals = Self::memory_bases(&method);
        if definitions.is_empty() {
            return LaneBroadcastFoldingResult { method, folded: 0 };
        }

        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                let context = LaneContext {
                    method: &method,
                    block,
                    statement_index: index,
                    definitions: &definitions,
                    address_locals: &address_locals,
                };
                let next = Self::rewrite_statement(statement, &context, &folded);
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
            LaneBroadcastFoldingResult { method, folded: 0 }
        } else {
            LaneBroadcastFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        context: &LaneContext<'_>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { .. } | SemanticStatementKind::Expression { .. } => {
                SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::rewrite(expression, context, folded)
                })
            }
            SemanticStatementKind::Return { value: Some(_) } => {
                SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::rewrite(expression, context, folded)
                })
            }
            SemanticStatementKind::Throw { .. } => {
                SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::rewrite(expression, context, folded)
                })
            }
            _ => statement.clone(),
        }
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        context: &LaneContext<'_>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        // 子表达式已由 Map 先折（C# 手工重建在前、lane 折在后）。
        let rebuilt = expression.clone();

        // lane 读聚合是一颗从内存读出来的值：这一条 lane 就是"在同一个地址上按 lane 宽度再读一次"。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &rebuilt.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1])
                .is_some_and(|index| (0..4).contains(&index))
            && let Some(raw) = Self::raw_load_of(&Arc::new(arguments[0].clone()), context)
        {
            let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: raw_args,
                ..
            } = &raw.kind
            else {
                unreachable!()
            };
            let lane_evidence = rebuilt.evidence.clone();
            let raw_evidence = raw.evidence.clone();
            if raw_args.len() == 1 || SemanticConstants::try_int64(&raw_args[1]).is_some() {
                let index = SemanticConstants::try_int64(&arguments[1]).unwrap_or(0);
                let base_offset = if raw_args.len() >= 2 {
                    SemanticConstants::try_int64(&raw_args[1]).unwrap_or(0)
                } else {
                    0
                };
                let offset_type = if raw_args.len() >= 2 {
                    raw_args[1].ty.clone()
                } else {
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Unknown,
                        evidence: raw_evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    }
                };
                let offset_evidence = if raw_args.len() >= 2 {
                    raw_args[1].evidence.clone()
                } else {
                    raw_evidence.clone()
                };
                let width = if *access_width > 0 {
                    *access_width as i64
                } else {
                    Self::lane_width(&rebuilt.ty)
                };
                // 未知 lane 宽度（width == 0）且 index > 0 时无法确定字节偏移：不可猜测，保持原状。
                if width != 0 || index == 0 {
                    folded.set(folded.get() + 1);
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("load.unknown"),
                            arguments: Arc::from([
                                raw_args[0].clone(),
                                SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::I64(base_offset + index * width),
                                        written_to_register: false,
                                    },
                                    ty: offset_type,
                                    evidence: offset_evidence,
                                },
                            ]),
                            access: None,
                            is_slot_address: false,
                            access_width: if *access_width > 0 {
                                *access_width
                            } else {
                                Self::exact_lane_width(&rebuilt.ty)
                            },
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        ty: rebuilt.ty.clone(),
                        evidence: lane_evidence.union(&raw_evidence),
                    });
                }
                return rebuilt;
            }
        }

        // lane 读：聚合证明得了"每条 lane 同值"就换成那个标量。
        // `load.compound(X)` 始终是从内存地址读取，绝不是广播聚合值。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &rebuilt.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let Some(broadcast) = Self::try_prove(&Arc::new(arguments[0].clone()), context, 0)
            && Self::fits_lane(&broadcast, &rebuilt)
            && (SemanticConstants::try_int64(&arguments[1]) == Some(0)
                || Self::is_splat(&Arc::new(arguments[0].clone()), context, 0))
        {
            folded.set(folded.get() + 1);
            return Arc::new(SemanticExpression {
                kind: broadcast.kind.clone(),
                ty: broadcast.ty.clone(),
                evidence: broadcast.evidence.union(&rebuilt.evidence),
            });
        }

        rebuilt
    }

    /// 折出来的"广播值"其实是一枚地址：它自己就是丢失的入口 sp 开槽，或它的到达定义是。
    /// NOTE(port): 仅供诊断（C# 在 trace 时打印）；保留完整逻辑供调用方复用。
    #[allow(dead_code)]
    fn is_address_like(expression: &Arc<SemanticExpression>, context: &LaneContext<'_>) -> bool {
        if FramePointerAddressFolding::is_lost_stack_allocation(expression) {
            return true;
        }
        let SemanticExpressionKind::Local { .. } = &expression.kind else {
            return false;
        };
        let reaching = SemanticDefinitions::reaching(
            expression,
            context.method,
            context.block,
            context.statement_index,
            None,
        );
        if !Arc::ptr_eq(&reaching, expression)
            && (FramePointerAddressFolding::is_lost_stack_allocation(&reaching)
                || matches!(&reaching.kind, SemanticExpressionKind::Local { .. })
                    && FramePointerAddressFolding::is_lost_stack_allocation(
                        &SemanticDefinitions::deref(&reaching, context.definitions),
                    ))
        {
            return true;
        }
        let direct = SemanticDefinitions::deref(expression, context.definitions);
        !Arc::ptr_eq(&direct, expression)
            && FramePointerAddressFolding::is_lost_stack_allocation(&direct)
    }

    /// 每条 lane 同值确实是显式广播造出来的（dup / lane_splat，或全由广播与 0 组成的逐 lane 运算）。
    /// 标量本身只占第 0 条 lane，第 k>0 条不是它；0 在每条 lane 上都是 0。
    fn is_splat(
        expression: &Arc<SemanticExpression>,
        context: &LaneContext<'_>,
        depth: i32,
    ) -> bool {
        if depth > 6 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => {
                SemanticConstants::try_int64(expression) == Some(0)
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if BROADCAST_NAMES.contains(&name.as_ref()) =>
            {
                true
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if LANE_WISE_NAMES.contains(&name.as_ref()) && !arguments.is_empty() => arguments
                .iter()
                .all(|argument| Self::is_splat(&Arc::new(argument.clone()), context, depth + 1)),
            SemanticExpressionKind::Local { .. } => {
                let reached = SemanticDefinitions::reaching(
                    expression,
                    context.method,
                    context.block,
                    context.statement_index,
                    None,
                );
                let reaching = if !Arc::ptr_eq(&reached, expression) {
                    reached
                } else {
                    SemanticDefinitions::deref(expression, context.definitions)
                };
                !Arc::ptr_eq(&reaching, expression) && Self::is_splat(&reaching, context, depth + 1)
            }
            _ => false,
        }
    }

    /// 证明"每条 lane 都是同一个标量"，给出那个标量；证不出就 null。局部沿到达定义追，深度封顶防环。
    fn try_prove(
        expression: &Arc<SemanticExpression>,
        context: &LaneContext<'_>,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 6 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => Some(expression.clone()),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if BROADCAST_NAMES.contains(&name.as_ref()) && !arguments.is_empty() => {
                let source = Arc::new(arguments[0].clone());
                Self::try_prove(&source, context, depth + 1)
                    .or_else(|| Self::as_value(&source, context))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if LANE_WISE_NAMES.contains(&name.as_ref()) && !arguments.is_empty() => {
                let mut scalars: Vec<SemanticExpression> = Vec::new();
                for argument in arguments.iter() {
                    let argument_arc = Arc::new(argument.clone());
                    let scalar = Self::try_prove(&argument_arc, context, depth + 1)
                        .or_else(|| Self::as_value(&argument_arc, context))?;
                    scalars.push((*scalar).clone());
                }
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut kind
                {
                    *args = Arc::from(scalars.clone());
                }
                Some(Arc::new(SemanticExpression {
                    kind,
                    ty: Self::sum_type(&scalars, &expression.evidence),
                    evidence: expression.evidence.clone(),
                }))
            }
            SemanticExpressionKind::Local { .. } => {
                if let Some(direct) = Self::as_value(expression, context) {
                    return Some(direct);
                }
                let reached = SemanticDefinitions::reaching(
                    expression,
                    context.method,
                    context.block,
                    context.statement_index,
                    None,
                );
                let reaching = if !Arc::ptr_eq(&reached, expression) {
                    reached
                } else {
                    SemanticDefinitions::deref(expression, context.definitions)
                };
                if Arc::ptr_eq(&reaching, expression) {
                    return None;
                }
                Self::try_prove(&reaching, context, depth + 1)
            }
            _ => Self::as_value(expression, context),
        }
    }

    /// 这个值是不是"直接从内存读出来的"（沿到达定义 / Deref 各追一层）。只认 load.compound / load.unknown 且位移是常量。
    fn raw_load_of(
        expression: &Arc<SemanticExpression>,
        context: &LaneContext<'_>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = expression.clone();
        let mut seen: HashSet<i32> = HashSet::new();
        for _depth in 0..4 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            if !seen.insert(*id) {
                return None;
            }
            let reached = SemanticDefinitions::reaching(
                &current,
                context.method,
                context.block,
                context.statement_index,
                None,
            );
            if !Arc::ptr_eq(&reached, &current) {
                current = reached;
                continue;
            }
            let derefed = SemanticDefinitions::deref(&current, context.definitions);
            if !Arc::ptr_eq(&derefed, &current) {
                current = derefed;
                continue;
            }
            return None;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "load.compound" | "load.unknown")
            && (arguments.len() == 1
                || (arguments.len() == 2 && SemanticConstants::try_int64(&arguments[1]).is_some()))
        {
            Some(current)
        } else {
            None
        }
    }

    /// 广播出来的标量和 lane 一样宽：比 lane 宽的值不是这条 lane 的广播。全零的常量每条 lane 都是 0，不受这条限制。
    fn fits_lane(broadcast: &Arc<SemanticExpression>, lane: &Arc<SemanticExpression>) -> bool {
        if matches!(&broadcast.kind, SemanticExpressionKind::Constant { .. })
            && SemanticConstants::try_int64(broadcast) == Some(0)
        {
            return true;
        }
        let lane_width = match &lane.kind {
            SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } if *access_width > 0 => {
                *access_width as i64
            }
            _ => Self::lane_width(&lane.ty),
        };
        let width = ProposalVerifier::width_of(&broadcast.ty) as i64;
        if lane_width == 0 {
            return width == 0;
        }
        width == 0 || width <= lane_width
    }

    /// lane 宽度（指令没记时按类型）。
    fn exact_lane_width(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => width / 8,
            TypeConstraint::Integer { width, .. } if matches!(width, 32 | 64) => width / 8,
            _ => 0,
        }
    }

    fn lane_width(ty: &TypeConstraint) -> i64 {
        match ty {
            TypeConstraint::Float { width, .. } if *width <= 32 => 4,
            TypeConstraint::Float { width: 64, .. } => 8,
            TypeConstraint::Integer { width, .. } if *width <= 32 => 4,
            TypeConstraint::Integer { width: 64, .. } => 8,
            TypeConstraint::Enum { underlying, .. } => Self::lane_width(underlying),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            _ => 0,
        }
    }

    /// 宽度 ≤ 64 的整数 / 浮点即标量——但当访存基址用过的局部与丢失的 sp 开槽不算：那是地址。
    fn as_value(
        expression: &Arc<SemanticExpression>,
        context: &LaneContext<'_>,
    ) -> Option<Arc<SemanticExpression>> {
        if FramePointerAddressFolding::is_lost_stack_allocation(expression) {
            return None;
        }
        if matches!(&expression.kind, SemanticExpressionKind::Local { .. }) {
            let derefed = SemanticDefinitions::deref(expression, context.definitions);
            if !Arc::ptr_eq(&derefed, expression)
                && FramePointerAddressFolding::is_lost_stack_allocation(&derefed)
            {
                return None;
            }
        }
        Self::as_scalar(expression)
    }

    /// 方法里被当访存基址用过的局部号：`load.*` 的第 0 路、`store.*` 的目标路。
    fn memory_bases(method: &SemanticMethod) -> HashSet<i32> {
        let mut bases: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                else {
                    continue;
                };
                if arguments.is_empty() {
                    continue;
                }
                let mut index: i64 = -1;
                if name.starts_with("load.") {
                    index = 0;
                } else if name.starts_with("store.") {
                    index = match arguments.len() {
                        4 if name.as_ref() == "store.compound" => 2,
                        3 if name.as_ref() == "store.compound"
                            && SemanticConstants::try_int64(&arguments[2]).is_some() =>
                        {
                            1
                        }
                        _ => (arguments.len() - 1) as i64,
                    };
                }
                if index >= 0
                    && (index as usize) < arguments.len()
                    && let SemanticExpressionKind::Local { id, .. } =
                        &arguments[index as usize].kind
                {
                    bases.insert(*id);
                }
            }
        }
        bases
    }

    /// 宽度 ≤ 64 位的整数 / 浮点即标量。
    fn as_scalar(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &expression.ty {
            TypeConstraint::Integer { width, .. } if *width <= 64 => Some(expression.clone()),
            TypeConstraint::Float { width, .. } if *width <= 64 => Some(expression.clone()),
            TypeConstraint::Enum { .. } => Some(expression.clone()),
            _ => None,
        }
    }

    /// 折出来的标量类型：更宽的整数 / 浮点；整数与浮点混合取浮点。
    fn sum_type(operands: &[SemanticExpression], evidence: &EvidenceSet) -> TypeConstraint {
        let mut width = 0i32;
        let mut is_float = false;
        for operand in operands {
            match &operand.ty {
                TypeConstraint::Float {
                    width: float_width, ..
                } => {
                    is_float = true;
                    width = width.max(*float_width);
                }
                TypeConstraint::Integer {
                    width: integer_width,
                    ..
                } => {
                    width = width.max(*integer_width);
                }
                TypeConstraint::Enum { underlying, .. } => {
                    if let TypeConstraint::Integer {
                        width: underlying_width,
                        ..
                    } = underlying.as_ref()
                    {
                        width = width.max(*underlying_width);
                    }
                }
                _ => {}
            }
        }
        if width == 0 {
            return operands
                .first()
                .map(|operand| operand.ty.clone())
                .unwrap_or_else(|| TypeConstraint::unknown(evidence.clone()));
        }
        if is_float {
            TypeConstraint::Float {
                width,
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::Integer {
                width,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        }
    }
}
