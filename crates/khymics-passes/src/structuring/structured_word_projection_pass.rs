//! Port of `Khymics.Decompiler/Structuring/StructuredWordProjectionPass.cs`
//! (346 lines): 结构体在整数寄存器里的 SWAR 运算按位投影回字段。
//!
//! 8 字节以内的结构体在整数寄存器里算：掩码、移位、按位或拼回去，LLVM 把
//! `new Range(r.lower, r.higher)`、`a + b`（Vector2Int）、循环计数器都合进了同一个字（SWAR）。
//! 这里按位算出一段比特是什么：`(short)((ulong)(word & 0xFFFFFFFF) >> 16)` 是结构体位移 2 处的字段，
//! `(int)((a.x + b.x) | ((a + (b & H)) & H))` 的低 32 位是 `a.x + b.x`，高 32 位是 `a.y + b.y`。
//! 只看位运算和 metadata 布局。整数上下文里写不出结构体（CS0030），这些式子不改写就编不过；
//! 读字段和读字必须对得上（字段宽度、位移），对不上的不动。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_dump;
use crate::semantics::semantic_resolvers::{IInstanceFieldLookup, ValueTypeField};

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredWordProjectionPass : IStructuredResugaringPass`。
pub struct StructuredWordProjectionPass;

impl Default for StructuredWordProjectionPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredWordProjectionPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredWordProjectionPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let Some(lookup) = context.field_lookup.as_deref() else {
            return body;
        };

        let projector = Projector {
            lookup,
            method: &context.semantic,
            locals: Self::local_types(&body, &context.semantic),
            declaring: context.semantic.method.declaring_type.clone(),
        };
        if !StructuredExpressionWalk::all(&body).iter().any(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Unary { .. } | SemanticExpressionKind::Binary { .. }
            ) && Self::operands(node)
                .iter()
                .any(|operand| projector.struct_of(operand).is_some())
        }) {
            return body;
        }

        let root = |node: Arc<SemanticExpression>| projector.root(node);
        let semantic = |statement: &SemanticStatement| {
            let stepped = projector.step(statement);
            SemanticExpressionMap::map_statement(&stepped, &root)
        };
        Box::new(StructuredExpressionMap::map_block(
            &body,
            &root,
            Some(&semantic),
        ))
    }
}

impl StructuredWordProjectionPass {
    fn operands(node: &SemanticExpression) -> Vec<&SemanticExpression> {
        match &node.kind {
            SemanticExpressionKind::Unary { operand, .. } => vec![operand],
            SemanticExpressionKind::Binary { left, right, .. } => vec![left, right],
            _ => Vec::new(),
        }
    }

    /// NOTE(port): C# 用 Emit 层 `DeclaredMemberCollector.LocalTypes(body)`——
    /// 观察全部局部出现、Conflict 时用种子表、再吸收赋值右值与 char/float 收敛规则。
    /// 该收集器属 Emit 层、此处不移植；这里只做前两步的观察与种子升级：
    /// 非 Conflict 的出现类型不一致时记为 Conflict（StructOf 对 Conflict 返回 null，
    /// 与统一失败一致），Unknown 时以种子表的声明类型升级。
    fn local_types(
        body: &StructuredStatement,
        method: &SemanticMethod,
    ) -> HashMap<i32, TypeConstraint> {
        fn observe(
            joined: &mut HashMap<i32, TypeConstraint>,
            conflicting: &mut HashSet<i32>,
            id: i32,
            ty: &TypeConstraint,
        ) {
            if conflicting.contains(&id) {
                return;
            }
            match joined.get(&id) {
                None => {
                    joined.insert(id, ty.clone());
                }
                Some(existing) if existing == ty => {}
                Some(existing) => {
                    let conflict = TypeConstraint::Conflict {
                        left: Box::new(existing.clone()),
                        right: Box::new(ty.clone()),
                        evidence: ty.evidence().clone(),
                    };
                    joined.insert(id, conflict);
                    conflicting.insert(id);
                }
            }
        }

        let mut joined: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut conflicting: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                let id = *id;
                if matches!(node.ty, TypeConstraint::Conflict { .. }) {
                    if let Some(symbol) = method.locals.try_get(id)
                        && !matches!(
                            symbol.declared_type,
                            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                        )
                    {
                        let seeded = symbol.declared_type.clone();
                        observe(&mut joined, &mut conflicting, id, &seeded);
                    }
                } else {
                    observe(&mut joined, &mut conflicting, id, &node.ty.clone());
                }
            }
        }

        for (id, symbol) in method.locals.symbols().iter() {
            if !matches!(
                symbol.declared_type,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            ) && matches!(joined.get(id), Some(TypeConstraint::Unknown { .. }))
            {
                joined.insert(*id, symbol.declared_type.clone());
            }
        }

        joined
    }
}

struct Projector<'a> {
    lookup: &'a dyn IInstanceFieldLookup,
    method: &'a SemanticMethod,
    locals: HashMap<i32, TypeConstraint>,
    declaring: TypeKey,
}

impl Projector<'_> {
    /// 写出来时是结构体的值：节点自己定的类型可能已经按用法收窄成整数，
    /// 发射时局部 / 形参 / 字段按声明写，所以看声明。
    fn struct_of(&self, node: &SemanticExpression) -> Option<TypeKey> {
        let declared: TypeConstraint = match &node.kind {
            SemanticExpressionKind::Local { id, .. } => match self.locals.get(id) {
                Some(ty) => ty.clone(),
                None => node.ty.clone(),
            },
            SemanticExpressionKind::Parameter { index, .. } => self
                .method
                .parameters
                .iter()
                .find(|parameter| {
                    matches!(&parameter.kind, SemanticExpressionKind::Parameter { index: parameter_index, .. } if parameter_index == index)
                })
                .map(|parameter| parameter.ty.clone())
                .unwrap_or_else(|| node.ty.clone()),
            _ => node.ty.clone(),
        };
        // 枚举（布局只有 value__）的位运算本来就是源码写法（`(a & WheelAlignment.Front) == 0`），
        // 不是结构体当整数用。
        match &declared {
            TypeConstraint::ManagedValue { ty: key, .. }
                if !(key.namespace.as_ref() == "System"
                    && key.name.as_ref().starts_with("Nullable"))
                    && !self.is_single_value_field(key) =>
            {
                Some(key.clone())
            }
            _ => None,
        }
    }

    fn is_single_value_field(&self, key: &TypeKey) -> bool {
        match self
            .lookup
            .value_type_instance_fields(key, Some(&self.declaring))
        {
            Some(fields) => fields.len() == 1 && fields[0].key.name.as_ref() == "value__",
            None => false,
        }
    }

    /// 沿算术节点往下，有没有碰到结构体当整数用。
    fn mentions_struct(&self, node: &SemanticExpression) -> bool {
        self.struct_of(node).is_some()
            || StructuredWordProjectionPass::operands(node)
                .iter()
                .any(|operand| self.mentions_struct(operand))
    }

    fn root(&self, node: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        // (cast/truncate/int_convert) word -> 低宽字段
        if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
            && matches!(operator.as_ref(), "cast" | "truncate" | "int_convert")
            && let TypeConstraint::Integer { width, .. } = &node.ty
            && matches!(*width, 8 | 16 | 32 | 64)
            && self.mentions_struct(operand)
            && let Some(low) = self.project(operand, 0, *width)
        {
            return Self::typed(Arc::new(low), &node.ty);
        }

        // (word >>u shift) -> 高段字段
        if let SemanticExpressionKind::Binary {
            operator,
            left: word,
            right: amount,
        } = &node.kind
            && operator.as_ref() == ">>u"
            && self.mentions_struct(word)
            && let Some(shift) = SemanticConstants::try_int64(amount)
            && shift > 0
            && shift < Self::word_bits(word) as i64
            && let Some(high) =
                self.project(word, shift as i32, Self::word_bits(word) - shift as i32)
        {
            return Self::typed(Arc::new(high), &node.ty);
        }

        // (word & mask) 比较 c
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right: compared,
        } = &node.kind
            && matches!(
                operator.as_ref(),
                "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
            )
            && let Some((masked, bits)) = Self::masked(Self::peeled(left))
            && self.mentions_struct(&masked)
            && let Some(value) = SemanticConstants::try_int64(compared)
            && let Some((start, length)) = Self::contiguous(bits as u64)
            && (value as u64 & !(bits as u64)) == 0
            && let Some((subject, against)) =
                self.compared(&masked, start, length, bits as u64, value as u64, compared)
        {
            let mut rewritten = (*node).clone();
            if let SemanticExpressionKind::Binary {
                left: rewritten_left,
                right: rewritten_right,
                ..
            } = &mut rewritten.kind
            {
                *rewritten_left = Arc::new(subject);
                *rewritten_right = Arc::new(against);
            }
            return Arc::new(rewritten);
        }

        // word & mask（掩码正好是一个字段）
        if let SemanticExpressionKind::Binary { operator, .. } = &node.kind
            && operator.as_ref() == "&"
            && let Some((masked_target, mask_bits)) = Self::masked(&node)
            && self.mentions_struct(&masked_target)
            && let Some((mask_start, mask_length)) = Self::contiguous(mask_bits as u64)
            && mask_start == 0
            && let Some(masked_field) = self.project(&masked_target, 0, mask_length)
            && !matches!(masked_field.ty, TypeConstraint::Integer { width: 1, .. })
            && self.bits(&masked_field.ty) == mask_length
        {
            let field_ty = masked_field.ty.clone();
            if matches!(
                field_ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            ) || matches!(
                field_ty,
                TypeConstraint::Integer {
                    is_character: true,
                    ..
                }
            ) {
                return Self::typed(Arc::new(masked_field), &node.ty);
            }
            let mut rewritten = (*node).clone();
            if let SemanticExpressionKind::Binary {
                left: rewritten_left,
                right: rewritten_right,
                ..
            } = &mut rewritten.kind
            {
                *rewritten_left = Self::typed(Arc::new(masked_field), &node.ty);
                *rewritten_right = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Constant {
                        value: ConstValue::I64(mask_bits),
                        written_to_register: false,
                    },
                    node.ty.clone(),
                    node.evidence.clone(),
                ));
            }
            return Arc::new(rewritten);
        }

        node
    }

    /// `(word & mask) 比 c`：掩码正好是一个字段时比这个字段；
    /// 掩码落在字段里（`x >= 65526` 被优化成只看高 15 位）时比字段上那段掩码。
    fn compared(
        &self,
        masked: &SemanticExpression,
        start: i32,
        length: i32,
        mask: u64,
        value: u64,
        compared: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        // 投出来的那一段要正好是掩码那么宽：字段比掩码宽（32 位的字段对 1 位的掩码）时比的是字段上那几位，不能把掩码丢了。
        if let Some(field) = self.project(masked, start, length)
            && self.bits(&field.ty) == length
        {
            let against = SemanticExpression::new(
                SemanticExpressionKind::Constant {
                    value: ConstValue::I64((value >> start) as i64),
                    written_to_register: false,
                },
                field.ty.clone(),
                compared.evidence.clone(),
            );
            return Some((field, against));
        }

        let aligned = start & !7;
        let mut low = aligned;
        while low >= 0 {
            if self.struct_of(masked).is_some()
                && let Some(wider) = self.field(masked, low, None)
                && low + self.bits(&wider.ty) >= start + length
            {
                let wider_ty = wider.ty.clone();
                let subject = SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: "&".into(),
                        left: Arc::new(wider.clone()),
                        right: Arc::new(SemanticExpression::new(
                            SemanticExpressionKind::Constant {
                                value: ConstValue::I64((mask >> low) as i64),
                                written_to_register: false,
                            },
                            wider_ty.clone(),
                            compared.evidence.clone(),
                        )),
                    },
                    wider_ty.clone(),
                    compared.evidence.clone(),
                );
                let against = SemanticExpression::new(
                    SemanticExpressionKind::Constant {
                        value: ConstValue::I64((value >> low) as i64),
                        written_to_register: false,
                    },
                    wider_ty,
                    compared.evidence.clone(),
                );
                return Some((subject, against));
            }
            low -= 8;
        }

        None
    }

    /// `x & 常量`，常量在哪边都行。
    fn masked(value: &SemanticExpression) -> Option<(SemanticExpression, i64)> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
            && operator.as_ref() == "&"
        {
            if let Some(low) = SemanticConstants::try_int64(right) {
                return Some(((**left).clone(), low));
            }
            if let Some(high) = SemanticConstants::try_int64(left) {
                return Some(((**right).clone(), high));
            }
        }
        None
    }

    fn word_bits(word: &SemanticExpression) -> i32 {
        match &word.ty {
            TypeConstraint::Integer { width, .. } if matches!(*width, 32 | 64) => *width,
            _ => 64,
        }
    }

    fn peeled(value: &SemanticExpression) -> &SemanticExpression {
        match &value.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "cast" | "int_convert" | "zero_extend") =>
            {
                Self::peeled(operand)
            }
            _ => value,
        }
    }

    /// 结构体局部当计数器：`z = z + 1`（`add w8, w8, #1`，高半字不用）是首字段加一。
    fn step(&self, statement: &SemanticStatement) -> SemanticStatement {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &value.kind
            && matches!(operator.as_ref(), "+" | "-")
            && self.struct_of(target).is_some()
            && ((StructuralEquality::equal_expression(left, target)
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }))
                || (StructuralEquality::equal_expression(right, target)
                    && matches!(left.kind, SemanticExpressionKind::Constant { .. })))
            && let Some(first) = self.field(target, 0, None)
        {
            let left_equals = StructuralEquality::equal_expression(left, target);
            let right_equals = StructuralEquality::equal_expression(right, target);
            let mut rewritten = statement.clone();
            if let SemanticStatementKind::Assign {
                target: rewritten_target,
                value: rewritten_value,
            } = &mut rewritten.kind
            {
                *rewritten_target = Arc::new(first.clone());
                let mut owned_value = (**rewritten_value).clone();
                if let SemanticExpressionKind::Binary {
                    left: rewritten_left,
                    right: rewritten_right,
                    ..
                } = &mut owned_value.kind
                {
                    if left_equals {
                        *rewritten_left = Arc::new(first.clone());
                    }
                    if right_equals {
                        *rewritten_right = Arc::new(first.clone());
                    }
                }
                owned_value.ty = first.ty.clone();
                *rewritten_value = Arc::new(owned_value);
            }
            return rewritten;
        }

        statement.clone()
    }

    /// NOTE(port): `Emit.CSharpTypeRenderer.RenderName` 未移植到 Rust，
    /// 同 `pass_hits.rs` / `structured_guard_constant_pass.rs` 的既有做法用
    /// `semantic_dump::type_name` 近似渲染名比较。
    fn typed(value: Arc<SemanticExpression>, ty: &TypeConstraint) -> Arc<SemanticExpression> {
        if semantic_dump::type_name(&value.ty) == semantic_dump::type_name(ty) {
            value
        } else {
            let evidence = value.evidence.clone();
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: "cast".into(),
                    operand: value,
                },
                ty.clone(),
                evidence,
            ))
        }
    }

    fn contiguous(mask: u64) -> Option<(i32, i32)> {
        if mask == 0 {
            return None;
        }

        let start = mask.trailing_zeros() as i32;
        let length = 64 - mask.leading_zeros() as i32 - start;
        if mask.count_ones() as i32 == length {
            Some((start, length))
        } else {
            None
        }
    }

    fn zero(at: &SemanticExpression) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::I64(0),
                written_to_register: false,
            },
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                evidence: at.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            at.evidence.clone(),
        )
    }

    fn is_zero(value: Option<&SemanticExpression>) -> bool {
        match value {
            Some(expression) => {
                matches!(expression.kind, SemanticExpressionKind::Constant { .. })
                    && SemanticConstants::try_int64(expression) == Some(0)
            }
            None => false,
        }
    }

    /// `word` 的比特 [offset, offset + width) 是什么；算不出来时 null，确定是 0 时是常量 0。
    fn project(
        &self,
        word: &SemanticExpression,
        offset: i32,
        width: i32,
    ) -> Option<SemanticExpression> {
        // 32 位运算写的是 w 寄存器，高半一定是 0。
        if matches!(&word.kind, SemanticExpressionKind::Binary { .. })
            && matches!(&word.ty, TypeConstraint::Integer { width: 32, .. })
            && offset >= 32
        {
            return Some(Self::zero(word));
        }

        // 常量
        if let SemanticExpressionKind::Constant { .. } = &word.kind
            && let Some(bits) = SemanticConstants::try_int64(word)
        {
            let shifted = if offset >= 64 {
                0
            } else {
                (bits as u64) >> offset
            };
            let kept = if width >= 64 {
                shifted
            } else {
                shifted & ((1u64 << width) - 1)
            };
            if kept == 0 {
                return Some(Self::zero(word));
            }
            let mut rewritten = word.clone();
            if let SemanticExpressionKind::Constant {
                value: rewritten_value,
                ..
            } = &mut rewritten.kind
            {
                *rewritten_value = ConstValue::I64(kept as i64);
            }
            return Some(rewritten);
        }

        // 窄化转换
        if let SemanticExpressionKind::Unary { operator, operand } = &word.kind
            && matches!(
                operator.as_ref(),
                "cast" | "int_convert" | "zero_extend" | "truncate"
            )
            && let TypeConstraint::Integer { width: narrow, .. } = &word.ty
        {
            if offset >= *narrow {
                return Some(Self::zero(word));
            }
            return if offset + width <= *narrow {
                self.project(operand, offset, width)
            } else {
                None
            };
        }

        // sign_extend
        if let SemanticExpressionKind::Unary { operator, operand } = &word.kind
            && operator.as_ref() == "sign_extend"
            && let TypeConstraint::Integer { width: from, .. } = &operand.ty
        {
            return if offset + width <= *from {
                self.project(operand, offset, width)
            } else {
                None
            };
        }

        // word & mask
        if let SemanticExpressionKind::Binary { operator, .. } = &word.kind
            && operator.as_ref() == "&"
            && let Some((masked, bits)) = Self::masked(word)
        {
            let range = (if offset + width >= 64 {
                u64::MAX
            } else {
                (1u64 << (offset + width)) - 1
            }) & (if offset >= 64 { 0 } else { u64::MAX << offset });
            let kept = range & bits as u64;
            if kept == 0 {
                return Some(Self::zero(word));
            }

            // 这段的高位被掩成 0：只要算低位那一段（`(w & 0xFFFFFFFF) >> 16` 比特 [16, 64) 其实只有 [16, 32)）。
            return if kept.trailing_zeros() as i32 == offset
                && kept.count_ones() as i32 == 64 - kept.leading_zeros() as i32 - offset
            {
                self.project(&masked, offset, kept.count_ones() as i32)
            } else {
                None
            };
        }

        // a | b
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &word.kind
            && operator.as_ref() == "|"
        {
            let a = self.project(left, offset, width);
            let b = self.project(right, offset, width);
            return if Self::is_zero(a.as_ref()) {
                b
            } else if Self::is_zero(b.as_ref()) {
                a
            } else {
                None
            };
        }

        // value << shift
        if let SemanticExpressionKind::Binary {
            operator,
            left: value,
            right: amount,
        } = &word.kind
            && operator.as_ref() == "<<"
            && let Some(shift) = SemanticConstants::try_int64(amount)
        {
            if offset + width <= shift as i32 {
                return Some(Self::zero(word));
            }
            return if offset >= shift as i32 {
                self.project(value, offset - shift as i32, width)
            } else {
                None
            };
        }

        // value >>u shift
        if let SemanticExpressionKind::Binary {
            operator,
            left: value,
            right: amount,
        } = &word.kind
            && operator.as_ref() == ">>u"
            && let Some(shift) = SemanticConstants::try_int64(amount)
        {
            return self.project(value, offset + shift as i32, width);
        }

        // left + right / left - right
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &word.kind
            && matches!(operator.as_ref(), "+" | "-")
        {
            // 高位的和不受低位进位影响：低半段有一边是 0。
            if offset > 0
                && !Self::is_zero(self.project(left, 0, offset).as_ref())
                && !Self::is_zero(self.project(right, 0, offset).as_ref())
            {
                return None;
            }

            let a = self.project(left, offset, width)?;
            let b = self.project(right, offset, width)?;
            if Self::is_zero(Some(&b)) {
                return Some(a);
            }
            if Self::is_zero(Some(&a)) && operator.as_ref() == "+" {
                return Some(b);
            }
            let ty = if matches!(a.ty, TypeConstraint::Integer { .. }) {
                a.ty.clone()
            } else {
                word.ty.clone()
            };
            let mut rewritten = word.clone();
            if let SemanticExpressionKind::Binary {
                left: rewritten_left,
                right: rewritten_right,
                ..
            } = &mut rewritten.kind
            {
                *rewritten_left = Arc::new(a);
                *rewritten_right = Arc::new(b);
            }
            rewritten.ty = ty;
            return Some(rewritten);
        }

        // 结构体本身：取字段
        if self.struct_of(word).is_some() {
            return self.field(word, offset, Some(width));
        }

        // 整数类型的字
        if let TypeConstraint::Integer { width: wide, .. } = &word.ty {
            return if offset == 0 {
                Some(word.clone())
            } else if offset >= *wide {
                Some(Self::zero(word))
            } else {
                None
            };
        }

        match &word.kind {
            SemanticExpressionKind::RuntimeIntrinsic { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::Call { .. } => {
                if offset == 0 {
                    Some(word.clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 结构体比特 [offset, offset + width) 上的那个整数字段（嵌套的结构体字段往里走）；
    /// `width` 为空时取偏移 0 处的整数字段。这段只是填充时是 0。
    fn field(
        &self,
        value: &SemanticExpression,
        offset: i32,
        width: Option<i32>,
    ) -> Option<SemanticExpression> {
        let mut current = value.clone();
        let mut offset = offset;
        for _depth in 0..6 {
            let ty = self.struct_of(&current)?;
            let fields = self
                .lookup
                .value_type_instance_fields(&ty, Some(&self.declaring))?;
            if fields.is_empty() {
                return None;
            }

            let byte_offset = offset / 8;
            // 显式布局联合（如 Color32：偏移 0 同时声明 int rgba 与 byte r，偏移 2 为 byte b）优先取起点与宽度都完全吻合的成员，
            // 其次取覆盖该字节的嵌套值类型或最窄覆盖字段。
            let exact: Option<&ValueTypeField> = fields.iter().find(|field| {
                field.offset * 8 == offset
                    && matches!(
                        field.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                    )
                    && width.is_none_or(|expected| self.bits(&field.ty) == expected)
            });
            let nested: Option<&ValueTypeField> = fields.iter().find(|field| {
                matches!(field.ty, TypeConstraint::ManagedValue { .. })
                    && field.offset <= byte_offset
                    && byte_offset < field.offset + self.bits(&field.ty) / 8
            });
            let narrowest: Option<&ValueTypeField> = {
                let mut covering: Vec<&ValueTypeField> = fields
                    .iter()
                    .filter(|field| {
                        field.offset <= byte_offset
                            && byte_offset < field.offset + self.bits(&field.ty) / 8
                    })
                    .collect();
                covering.sort_by_key(|field| self.bits(&field.ty));
                covering.into_iter().next()
            };
            let covering = exact.or(nested).or(narrowest);
            let Some(covering) = covering else {
                return if width.is_some() && offset % 8 == 0 {
                    Some(Self::zero(&current))
                } else {
                    None
                };
            };

            let read = SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: covering.key.clone(),
                    receiver: Some(Arc::new(current.clone())),
                    is_static: false,
                },
                covering.ty.clone(),
                current.evidence.clone(),
            );
            if matches!(covering.ty, TypeConstraint::ManagedValue { .. }) {
                offset -= covering.offset * 8;
                current = read;
                continue;
            }

            return if matches!(
                covering.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
            ) && covering.offset * 8 == offset
                && width.is_none_or(|expected| expected <= self.bits(&covering.ty))
            {
                Some(read)
            } else {
                None
            };
        }

        None
    }

    fn bits(&self, ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => 8,
            TypeConstraint::Integer { width, .. } => *width,
            TypeConstraint::Enum { underlying, .. } => self.bits(underlying),
            TypeConstraint::Float { width, .. } => *width,
            TypeConstraint::ManagedValue { ty: nested, .. } => {
                self.lookup
                    .unboxed_instance_size(nested, Some(&self.declaring))
                    .unwrap_or(0)
                    * 8
            }
            _ => 64,
        }
    }
}
