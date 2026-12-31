//! Port of `Khymics.Decompiler/Semantics/AccessPaths/FrameSlotPromotion.Scan.cs`.
//!
//! NOTE(port): `FrameByteIntervals::call_may_retain_frame_pointer`（F2）按 C# 签名引用。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::frame_slot_promotion::{Access, FrameSlotPromotion};
use super::linear_address::AddressEvaluator;
use super::semantic_resolvers::IInstanceFieldLookup;

/// 帧上成对读的令牌：读点的帧偏移、每条 lane 的宽度，以及被用到的 lane 与其类型。
#[derive(Clone, Debug)]
pub(crate) struct PairToken {
    pub(crate) base: i32,
    pub(crate) offset: i64,
    pub(crate) lane_width: i32,
    pub(crate) lanes: Vec<(i64, TypeConstraint)>,
}

/// 帧上的宽写：值、起点，以及按指令宽度均分的 lane 宽（分不匀时为 0）。
#[derive(Clone, Debug)]
pub(crate) struct WideStore {
    pub(crate) base: i32,
    pub(crate) offset: i64,
    pub(crate) values: Vec<Arc<SemanticExpression>>,
    pub(crate) lane_width: i32,
}

/// 收集帧访问的扫描器（C# `Scanner` sealed class）。
pub(crate) struct FrameSlotScanner<'a> {
    bases: HashSet<i32>,
    base_offsets: IndexMap<i32, i64>,
    evaluator: AddressEvaluator,
    facts: Arc<AccessPathFacts>,
    accesses: Vec<Access>,
    escapes: IndexMap<i32, Vec<(i64, i64)>>,
    derived_ceiling: IndexMap<i32, i64>,
    lookup: Option<&'a dyn IInstanceFieldLookup>,
    context: TypeKey,
    tokens: IndexMap<i32, PairToken>,
}

impl<'a> FrameSlotScanner<'a> {
    pub(crate) fn new(
        bases: HashSet<i32>,
        base_offsets: IndexMap<i32, i64>,
        evaluator: AddressEvaluator,
        facts: Arc<AccessPathFacts>,
        lookup: Option<&'a dyn IInstanceFieldLookup>,
        context: TypeKey,
        tokens: IndexMap<i32, PairToken>,
    ) -> Self {
        Self {
            bases,
            base_offsets,
            evaluator,
            facts,
            accesses: Vec::new(),
            escapes: IndexMap::new(),
            derived_ceiling: IndexMap::new(),
            lookup,
            context,
            tokens,
        }
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        Vec<Access>,
        IndexMap<i32, Vec<(i64, i64)>>,
        IndexMap<i32, i64>,
    ) {
        (self.accesses, self.escapes, self.derived_ceiling)
    }

    pub(crate) fn statement(&mut self, statement: &SemanticStatement) {
        // ldp：令牌那一刻读了 [o + k·w, o + (k+1)·w)，每条被 compound_part 用到的 lane 是一次宽 w 的读。
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && let Some(pair) = self.tokens.get(id).cloned()
        {
            for (lane, ty) in &pair.lanes {
                self.accesses.push(Access::new(
                    pair.base,
                    pair.offset + lane * pair.lane_width as i64,
                    Some(pair.lane_width),
                    true,
                    false,
                    ty.clone(),
                    statement.evidence.clone(),
                ));
            }
            return;
        }
        // stp / str q：n 个值按指令宽度 W 均分。
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            ..
        } = &statement.kind
            && name.as_ref() == "store.compound"
        {
            let fake_store = (*statement).clone();
            if let Some(wide) = FrameSlotPromotion::compound_store(
                &fake_store,
                &self.bases,
                &self.base_offsets,
                &mut self.evaluator,
            ) {
                if wide.lane_width == 0 {
                    self.accesses.push(Access {
                        base: wide.base,
                        offset: wide.offset,
                        width: if *access_width > 0 {
                            Some(*access_width)
                        } else {
                            None
                        },
                        is_load: false,
                        is_zero_store: false,
                        ty: TypeConstraint::unknown(statement.evidence.clone()),
                        evidence: statement.evidence.clone(),
                        can_rewrite: false,
                    });
                }
                for lane in 0..wide.values.len() {
                    let lane_value = wide.values[lane].clone();
                    if wide.lane_width > 0 {
                        let lane_zero = AccessPathFacts::try_integer(&lane_value) == Some(0);
                        self.accesses.push(Access::new(
                            wide.base,
                            wide.offset + lane as i64 * wide.lane_width as i64,
                            Some(wide.lane_width),
                            false,
                            lane_zero,
                            lane_value.ty.clone(),
                            statement.evidence.clone(),
                        ));
                    }
                    self.visit(&lane_value);
                }
                let _ = (arguments, value_count);
                return;
            }
        }
        if let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind
            && name.as_ref() == "store.unknown"
            && let Some((value, slot)) = FrameSlotPromotion::store_slot(
                statement,
                &self.bases,
                &self.base_offsets,
                &mut self.evaluator,
            )
        {
            let zero = AccessPathFacts::try_integer(&value) == Some(0);
            let width = FrameSlotPromotion::store_width(statement, &value);
            self.accesses.push(Access::new(
                slot.0,
                slot.1,
                width,
                false,
                zero,
                value.ty.clone(),
                statement.evidence.clone(),
            ));
            self.visit(&value);
            return;
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && self.facts.try_pure_definition(*id).is_some()
            && FrameSlotPromotion::try_frame_relative(
                self.evaluator.evaluate(value).0.as_ref(),
                &self.bases,
                Some(&self.base_offsets),
            )
            .is_some()
        {
            return;
        }
        if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
            self.visit(value);
            return;
        }
        // 地址解不成「帧基址 + 常数」的写（位移是变量）：地址操作数上的帧地址是加减过变量的。
        if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            let operands: Vec<Arc<SemanticExpression>> = arguments
                .iter()
                .skip(1)
                .map(|a| Arc::new(a.clone()))
                .collect();
            for operand in &operands {
                self.derived(operand);
            }
            for root in SemanticExpressionWalk::roots(statement) {
                self.visit(&root);
            }
            return;
        }
        for root in SemanticExpressionWalk::roots(statement) {
            self.visit(&root);
        }
    }

    fn escape(&mut self, frame: i32, start: i64, end: i64) {
        self.escapes.entry(frame).or_default().push((start, end));
    }

    fn frame_of(&mut self, expression: &Arc<SemanticExpression>) -> Option<(i32, i64)> {
        let evaluated = self.evaluator.evaluate(expression).0;
        FrameSlotPromotion::try_frame_relative(
            evaluated.as_ref(),
            &self.bases,
            Some(&self.base_offsets),
        )
    }

    /// 帧地址交给被调方当一颗值类型 T 的地址：外泄范围就是 `[o, o + sizeof(T))`。
    fn bounded(
        &mut self,
        call: &SemanticExpression,
        address: &Arc<SemanticExpression>,
        pointee: Option<&TypeConstraint>,
    ) -> bool {
        if self.is_unbounded_pointer_or_span_call(call) {
            return false;
        }
        let Some(TypeConstraint::ManagedValue { ty, .. }) = pointee else {
            return false;
        };
        let Some(lookup) = self.lookup else {
            return false;
        };
        if lookup.is_value_type(ty, Some(&self.context)) != Some(true) {
            return false;
        }
        let Some(size) = lookup.unboxed_instance_size(ty, Some(&self.context)) else {
            return false;
        };
        if size <= 0 {
            return false;
        }
        let Some(start) = self.frame_of(address) else {
            return false;
        };
        self.escape(start.0, start.1, start.1 + size as i64);
        true
    }

    fn is_unbounded_pointer_or_span_call(&self, call: &SemanticExpression) -> bool {
        // NOTE(port): `FrameByteIntervals::call_may_retain_frame_pointer`（F2）。
        if super::frame_byte_intervals::FrameByteIntervals::call_may_retain_frame_pointer(
            call,
            self.lookup,
        ) {
            return true;
        }
        if let TypeConstraint::ManagedValue { ty, .. } = &call.ty
            && ty.name.starts_with("ByReference")
        {
            return true;
        }
        if let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
        {
            return matches!(
                method.declaring_type.name.as_ref(),
                "Unsafe" | "MemoryMarshal" | "MemoryExtensions"
            );
        }
        false
    }

    fn visit(&mut self, expression: &Arc<SemanticExpression>) {
        // &slot 传给已解析调用的引用类型 ref / out 形参：算一次整槽访问，不是外泄。
        if let SemanticExpressionKind::Call {
            method,
            receiver,
            arguments,
            parameter_types,
            structure_return,
            ..
        } = &expression.kind
            && (!parameter_types.is_empty() || method.is_some())
        {
            let unbounded_escape = self.is_unbounded_pointer_or_span_call(expression);
            if !unbounded_escape
                && let Some(self_slot) = FrameSlotPromotion::receiver_slot(
                    expression,
                    &self.bases,
                    &self.base_offsets,
                    &mut self.evaluator,
                )
            {
                let width = FrameSlotPromotion::width(&self_slot.2);
                self.accesses.push(Access::new(
                    self_slot.0,
                    self_slot.1,
                    width,
                    true,
                    false,
                    self_slot.2.clone(),
                    expression.evidence.clone(),
                ));
            } else if let Some(receiver) = receiver {
                let pointee = method.as_ref().map(|m| TypeConstraint::ManagedValue {
                    ty: m.declaring_type.clone(),
                    evidence: expression.evidence.clone(),
                });
                if !self.bounded(expression, receiver, pointee.as_ref()) {
                    if unbounded_escape && let Some(escaped) = self.frame_of(receiver) {
                        self.escape(escaped.0, i64::MIN, i64::MAX);
                    } else {
                        self.visit(receiver);
                    }
                }
            }
            // sret 缓冲（x8）：被调方往里写返回值，够得着的是返回类型那么多字节。
            if let Some(sret) = structure_return
                && !self.bounded(expression, sret, Some(&expression.ty))
            {
                self.visit(sret);
            }
            for index in 0..arguments.len() {
                let arg = Arc::new(arguments[index].clone());
                if unbounded_escape && let Some(escaped) = self.frame_of(&arg) {
                    self.escape(escaped.0, i64::MIN, i64::MAX);
                    continue;
                }
                if parameter_types.is_empty() {
                    self.visit(&arg);
                    continue;
                }
                if !unbounded_escape
                    && let Some(by_ref) = FrameSlotPromotion::by_ref_slot(
                        expression,
                        index,
                        &self.bases,
                        &self.base_offsets,
                        &mut self.evaluator,
                        self.lookup,
                        &self.context,
                    )
                {
                    self.accesses.push(Access::new(
                        by_ref.0,
                        by_ref.1,
                        Some(8),
                        true,
                        false,
                        by_ref.2.clone(),
                        expression.evidence.clone(),
                    ));
                    continue;
                }
                // `ref byte` 广泛用作无界缓冲区首元素指针，不能按单字节外泄处理。
                let bounded_ref_byte = index < parameter_types.len()
                    && matches!(&parameter_types[index], TypeConstraint::ManagedByRef { ty: Some(referenced), evidence, .. } if !(referenced.namespace.as_ref() == "System" && referenced.name.as_ref() == "Byte" && !matches!(method, Some(m) if m.declaring_type.namespace.as_ref() == "System" && m.declaring_type.name.as_ref() == "Byte")) && {
                        let pointee = TypeConstraint::ManagedValue { ty: referenced.clone(), evidence: evidence.clone() };
                        self.bounded(expression, &arg, Some(&pointee))
                    });
                if bounded_ref_byte {
                    continue;
                }
                self.visit(&arg);
            }
            return;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && name.as_ref() == "load.unknown"
            && let Some(slot) = AccessPathFolding::load_slot(
                expression,
                &mut self.evaluator,
                &self.bases,
                &self.base_offsets,
            )
        {
            self.accesses.push(Access::new(
                slot.0,
                slot.1,
                FrameSlotPromotion::load_width(expression),
                true,
                false,
                expression.ty.clone(),
                expression.evidence.clone(),
            ));
            return;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && name.as_ref() == "load.compound"
            && let Some(whole) = AccessPathFolding::load_slot(
                expression,
                &mut self.evaluator,
                &self.bases,
                &self.base_offsets,
            )
        {
            let wide_width = FrameSlotPromotion::load_width(expression);
            self.accesses.push(Access {
                base: whole.0,
                offset: whole.1,
                width: wide_width,
                is_load: true,
                is_zero_store: false,
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
                can_rewrite: wide_width.is_some_and(|w| w > 0),
            });
            return;
        }
        if matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) && let Some(escaped) = self.frame_of(expression)
        {
            self.escape(escaped.0, escaped.1, i64::MAX);
            return;
        }
        // 帧地址再加减一个变量：结果可能落在基址以下。
        let addressing = match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "+" | "-")
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                matches!(
                    name.as_ref(),
                    "ptr.add"
                        | "ptr.sub"
                        | "arm64.add"
                        | "arm64.sub"
                        | "arm64.store_writeback"
                        | "arm64.address_writeback"
                ) || name.starts_with("load.")
            }
            _ => false,
        };
        for child in SemanticExpressionWalk::children(expression) {
            if addressing {
                self.derived(&child);
            }
            self.visit(&child);
        }
    }

    /// 这颗帧地址被拿去和变量做了加减：它的基址记成「够得着该偏移以下」。
    fn derived(&mut self, address: &Arc<SemanticExpression>) {
        if matches!(
            address.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) && let Some(moved) = self.frame_of(address)
        {
            let entry = self.derived_ceiling.entry(moved.0).or_insert(moved.1);
            *entry = (*entry).max(moved.1);
        }
    }
}

impl FrameSlotPromotion {
    /// 帧上成对读的令牌（C# `PairTokens`）。
    pub(crate) fn pair_tokens(
        method: &SemanticMethod,
        bases: &HashSet<i32>,
        base_offsets: &IndexMap<i32, i64>,
        evaluator: &mut AddressEvaluator,
        facts: &AccessPathFacts,
    ) -> IndexMap<i32, PairToken> {
        let mut reads: IndexMap<i32, (i32, i64, i32)> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        name, access_width, ..
                    } = &value.kind
                    && name.as_ref() == "load.compound"
                    && *access_width > 0
                    && facts.assign_count(*id) == 1
                    && let Some(slot) =
                        AccessPathFolding::load_slot(value, evaluator, bases, base_offsets)
                {
                    reads.insert(*id, (slot.0, slot.1, *access_width));
                }
            }
        }
        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        let mut parts: IndexMap<i32, Vec<(i64, i32, TypeConstraint)>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let expressions =
                    if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
                        SemanticExpressionWalk::all(Some(value))
                    } else {
                        SemanticExpressionWalk::all_statement(statement)
                    };
                for expression in expressions {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && reads.contains_key(id)
                    {
                        *uses.entry(*id).or_insert(0) += 1;
                    }
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &expression.kind
                        && name.as_ref() == "load.compound_part"
                        && arguments.len() == 2
                        && *access_width > 0
                        && let SemanticExpressionKind::Local { id: part, .. } = &arguments[0].kind
                        && reads.contains_key(part)
                        && let Some(k) = AccessPathFacts::try_integer(&arguments[1])
                        && k >= 0
                    {
                        parts.entry(*part).or_default().push((
                            k,
                            *access_width,
                            expression.ty.clone(),
                        ));
                    }
                }
            }
        }
        let mut tokens: IndexMap<i32, PairToken> = IndexMap::new();
        for (token, read) in &reads {
            let Some(lanes) = parts.get(token) else {
                continue;
            };
            if lanes.len() as i32 != uses.get(token).copied().unwrap_or(0) {
                continue;
            }
            let distinct_widths: HashSet<i32> = lanes.iter().map(|l| l.1).collect();
            if distinct_widths.len() != 1 {
                continue;
            }
            if lanes
                .iter()
                .any(|(lane, width, _)| (lane + 1) * (*width as i64) > read.2 as i64)
            {
                continue;
            }
            // 按 lane 分组取首个类型（C# GroupBy 顺序）。
            let mut grouped: IndexMap<i64, TypeConstraint> = IndexMap::new();
            for (lane, _, ty) in lanes {
                grouped.entry(*lane).or_insert_with(|| ty.clone());
            }
            tokens.insert(
                *token,
                PairToken {
                    base: read.0,
                    offset: read.1,
                    lane_width: lanes[0].1,
                    lanes: grouped.into_iter().collect(),
                },
            );
        }
        tokens
    }

    /// `store.compound(v₀ … vₙ₋₁, 基址[, 偏移])`：地址在最后（无位移）或倒数第二（带常量位移）。
    pub(crate) fn compound_store(
        store: &SemanticStatement,
        bases: &HashSet<i32>,
        base_offsets: &IndexMap<i32, i64>,
        evaluator: &mut AddressEvaluator,
    ) -> Option<WideStore> {
        let SemanticStatementKind::StoreIntrinsic {
            arguments,
            access_width,
            ..
        } = &store.kind
        else {
            return None;
        };
        let wide = |frame: i32, offset: i64, values: &[SemanticExpression]| {
            let lane_width = if *access_width > 0
                && !values.is_empty()
                && access_width % values.len() as i32 == 0
            {
                access_width / values.len() as i32
            } else {
                0
            };
            WideStore {
                base: frame,
                offset,
                values: values.iter().map(|v| Arc::new(v.clone())).collect(),
                lane_width,
            }
        };
        if arguments.len() >= 3
            && let Some(displacement) =
                AccessPathFacts::try_integer(&arguments[arguments.len() - 1])
        {
            let base_expr = Arc::new(arguments[arguments.len() - 2].clone());
            let evaluated = evaluator.evaluate(&base_expr).0;
            if let Some(with_offset) =
                Self::try_frame_relative(evaluated.as_ref(), bases, Some(base_offsets))
            {
                return Some(wide(
                    with_offset.0,
                    with_offset.1 + displacement,
                    &arguments[..arguments.len() - 2],
                ));
            }
        }
        if arguments.len() >= 2 {
            let base_expr = Arc::new(arguments[arguments.len() - 1].clone());
            let evaluated = evaluator.evaluate(&base_expr).0;
            if let Some(bare) =
                Self::try_frame_relative(evaluated.as_ref(), bases, Some(base_offsets))
            {
                return Some(wide(bare.0, bare.1, &arguments[..arguments.len() - 1]));
            }
        }
        None
    }

    /// 接收者是帧基址 + 常量、方法声明在基元值类型上：返回槽与那个基元的类型。
    pub(crate) fn receiver_slot(
        call: &SemanticExpression,
        bases: &HashSet<i32>,
        base_offsets: &IndexMap<i32, i64>,
        evaluator: &mut AddressEvaluator,
    ) -> Option<(i32, i64, TypeConstraint)> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver: Some(receiver),
            ..
        } = &call.kind
        else {
            return None;
        };
        if method.declaring_type.namespace.as_ref() != "System" {
            return None;
        }
        let ty = Self::primitive(&method.declaring_type.name, call.evidence.clone())?;
        let evaluated = evaluator.evaluate(receiver).0;
        let slot = Self::try_frame_relative(evaluated.as_ref(), bases, Some(base_offsets))?;
        Some((slot.0, slot.1, ty))
    }

    fn primitive(name: &str, evidence: EvidenceSet) -> Option<TypeConstraint> {
        let int = |width, signedness, is_character| TypeConstraint::Integer {
            width,
            signedness,
            evidence: evidence.clone(),
            is_character,
            is_zero_literal: false,
        };
        Some(match name {
            "Boolean" => int(1, Signedness::Unsigned, false),
            "Byte" => int(8, Signedness::Unsigned, false),
            "SByte" => int(8, Signedness::Signed, false),
            "Char" => int(16, Signedness::Signed, true),
            "Int16" => int(16, Signedness::Signed, false),
            "UInt16" => int(16, Signedness::Unsigned, false),
            "Int32" => int(32, Signedness::Signed, false),
            "UInt32" => int(32, Signedness::Unsigned, false),
            "Int64" => int(64, Signedness::Signed, false),
            "UInt64" => int(64, Signedness::Unsigned, false),
            "Single" => TypeConstraint::Float {
                width: 32,
                evidence,
            },
            "Double" => TypeConstraint::Float {
                width: 64,
                evidence,
            },
            _ => return None,
        })
    }

    /// 实参是帧基址 + 常量、形参是引用类型（非值类型）的 ref / out：返回槽与被引用的类型。
    pub(crate) fn by_ref_slot(
        call: &SemanticExpression,
        index: usize,
        bases: &HashSet<i32>,
        base_offsets: &IndexMap<i32, i64>,
        evaluator: &mut AddressEvaluator,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<(i32, i64, TypeConstraint)> {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return None;
        };
        if index >= parameter_types.len() {
            return None;
        }
        let TypeConstraint::ManagedByRef {
            ty: Some(referenced),
            evidence,
            ..
        } = &parameter_types[index]
        else {
            return None;
        };
        let is_reference_like = ManagedArrayType::is_array_key(referenced)
            || lookup.is_none_or(|l| l.is_value_type(referenced, Some(context)) == Some(false));
        if !is_reference_like {
            return None;
        }
        let arg = Arc::new(arguments[index].clone());
        let evaluated = evaluator.evaluate(&arg).0;
        let slot = Self::try_frame_relative(evaluated.as_ref(), bases, Some(base_offsets))?;
        Some((
            slot.0,
            slot.1,
            TypeConstraint::ManagedReference {
                ty: Some(referenced.clone()),
                evidence: evidence.clone(),
            },
        ))
    }

    /// 读的宽度：指令给的为准，不知道时才按值类型猜。
    pub(crate) fn load_width(load: &SemanticExpression) -> Option<i32> {
        if let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &load.kind
            && *access_width > 0
        {
            Some(*access_width)
        } else {
            FrameSlotPromotion::width(&load.ty)
        }
    }

    pub(crate) fn store_width(
        store: &SemanticStatement,
        value: &SemanticExpression,
    ) -> Option<i32> {
        if let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &store.kind
            && *access_width > 0
        {
            Some(*access_width)
        } else {
            FrameSlotPromotion::width(&value.ty)
        }
    }

    /// `store.unknown` 的（值，槽）——供 Scan/Rewrite 共用（C# 的 `StoreAddress` out 组合）。
    pub(crate) fn store_slot(
        statement: &SemanticStatement,
        bases: &HashSet<i32>,
        base_offsets: &IndexMap<i32, i64>,
        evaluator: &mut AddressEvaluator,
    ) -> Option<(Arc<SemanticExpression>, (i32, i64))> {
        let (value, address) = AccessPathFolding::store_address(statement, evaluator)?;
        let slot = Self::try_frame_relative(Some(&address), bases, Some(base_offsets))?;
        Some((value, slot))
    }
}
