//! Port of `Khymics.Decompiler/Semantics/AccessPaths/LinearAddress.cs`.
//!
//! 依赖 `AccessPathFacts` 的完整 C# API（均已落地）；
//! `WritebackFolding.AddressWriteback/StoreWriteback` 常量与
//! `ByRefParameterAccessFolding.IsByRef` 均已落地并直接引用。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticStatement, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use crate::analysis::origins::{OriginScope, RuntimeKind};

/// 下标项 `Scale·Index`。`Index` 是整数值（局部、形参、字段读等）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScaledTerm {
    pub index: Arc<SemanticExpression>,
    pub scale: i64,
}

impl ScaledTerm {
    pub fn new(index: Arc<SemanticExpression>, scale: i64) -> Self {
        Self { index, scale }
    }
}

/// 引擎一（访问路径）的地址抽象：`Base + Σ(Scale·Index) + Offset`。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LinearAddress {
    pub base: Option<Arc<SemanticExpression>>,
    pub terms: Arc<[ScaledTerm]>,
    pub offset: i64,
    pub runtime_descriptor_only: bool,
}

impl LinearAddress {
    pub fn constant(value: i64) -> Self {
        Self {
            base: None,
            terms: Arc::from(Vec::<ScaledTerm>::new()),
            offset: value,
            runtime_descriptor_only: false,
        }
    }

    pub fn of_base(value: Arc<SemanticExpression>) -> Self {
        Self {
            base: Some(value),
            terms: Arc::from(Vec::<ScaledTerm>::new()),
            offset: 0,
            runtime_descriptor_only: false,
        }
    }

    /// 运行时描述符基址（Il2CppClass* / Il2CppArrayBounds* / 静态存储块 / TLS 块）：只走运行时结构解析，绝不当托管对象实例查字段。
    pub fn of_runtime_descriptor(value: Arc<SemanticExpression>) -> Self {
        Self {
            base: Some(value),
            terms: Arc::from(Vec::<ScaledTerm>::new()),
            offset: 0,
            runtime_descriptor_only: true,
        }
    }

    pub fn of_index(value: Arc<SemanticExpression>) -> Self {
        Self {
            base: None,
            terms: Arc::from(vec![ScaledTerm::new(value, 1)]),
            offset: 0,
            runtime_descriptor_only: false,
        }
    }

    pub fn with_offset(&self, offset: i64) -> Self {
        Self {
            base: self.base.clone(),
            terms: self.terms.clone(),
            offset,
            runtime_descriptor_only: self.runtime_descriptor_only,
        }
    }
}

use super::writeback_folding::{ADDRESS_WRITEBACK, STORE_WRITEBACK};

fn is_by_ref_parameter(expression: &SemanticExpression) -> bool {
    super::by_ref_parameter_access_folding::ByRefParameterAccessFolding::is_by_ref(expression)
}

fn with_ty(expression: &Arc<SemanticExpression>, ty: TypeConstraint) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: expression.kind.clone(),
        ty,
        evidence: expression.evidence.clone(),
    })
}

/// 把地址表达式求成 `LinearAddress`。只穿过纯整数运算与写一次的纯算术局部。
pub struct AddressEvaluator {
    facts: Arc<AccessPathFacts>,
    /// 当前求值所在的语句位置；设了才会对写多次的局部查到达定义。
    pub use_site: Option<(i32, i32)>,
    /// 当前正在改写的语句（只读上下文）。
    pub statement: Option<SemanticStatement>,
    /// 读进来只为整条写走的 q 局部（见 `AccessPathFolding.ChunkCopiedLocals`）。
    pub chunk_copied: HashSet<i32>,
    in_reaching: bool,
    pure_local_memo: Option<HashMap<i32, (Option<LinearAddress>, Option<String>)>>,
    pure_local_visiting: Option<HashSet<i32>>,
}

const MAX_DEPTH: i32 = 32;

impl AddressEvaluator {
    pub fn new(facts: Arc<AccessPathFacts>) -> Self {
        Self {
            facts,
            use_site: None,
            statement: None,
            chunk_copied: HashSet::new(),
            in_reaching: false,
            pure_local_memo: None,
            pure_local_visiting: None,
        }
    }

    pub fn facts(&self) -> &AccessPathFacts {
        &self.facts
    }

    pub fn evaluate(
        &mut self,
        expression: &Arc<SemanticExpression>,
    ) -> (Option<LinearAddress>, Option<String>) {
        let mut failure: Option<String> = None;
        let value = Self::rebased(self.eval(expression, 0, &mut failure));
        (value, failure)
    }

    /// 求值并在静态存储块重定基之前叠加上访存指令自带的常量位移。
    pub fn evaluate_with_displacement(
        &mut self,
        expression: &Arc<SemanticExpression>,
        displacement: i64,
    ) -> (Option<LinearAddress>, Option<String>) {
        let mut failure: Option<String> = None;
        let raw = self.eval(expression, 0, &mut failure);
        let value = raw
            .as_ref()
            .map(|r| Self::rebased(Some(r.with_offset(r.offset.wrapping_add(displacement)))));
        (value.flatten(), failure)
    }

    pub fn evaluate_raw(
        &mut self,
        expression: &Arc<SemanticExpression>,
    ) -> (Option<LinearAddress>, Option<String>) {
        let mut failure: Option<String> = None;
        let value = self.eval(expression, 0, &mut failure);
        (value, failure)
    }

    pub fn rebase(address: Option<LinearAddress>) -> Option<LinearAddress> {
        Self::rebased(address)
    }

    /// 基址是静态存储块（来源引擎定的）、位移落在一个值类型静态字段里：地址就是那个字段的存储加字段内位移。
    fn rebased(address: Option<LinearAddress>) -> Option<LinearAddress> {
        let address = address?;
        if address.terms.is_empty()
            && let Some(leaf) = &address.base
            && let Some(kind) = OriginScope::kind_of(leaf)
            && kind.runtime == Some(RuntimeKind::StaticStorage)
            && let Some(holder) = &kind.subject
            && let Some(types) = OriginScope::current_types()
            && let Some((field, inner)) = types.static_field_covering(holder, address.offset)
            && matches!(field.ty, TypeConstraint::ManagedValue { .. })
        {
            let base = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: None,
                    is_static: true,
                },
                ty: field.ty.clone(),
                evidence: leaf.evidence.clone(),
            });
            return Some(LinearAddress {
                base: Some(base),
                terms: Arc::from(Vec::<ScaledTerm>::new()),
                offset: inner,
                runtime_descriptor_only: false,
            });
        }
        Some(address)
    }

    fn eval(
        &mut self,
        expression: &Arc<SemanticExpression>,
        depth: i32,
        failure: &mut Option<String>,
    ) -> Option<LinearAddress> {
        if depth > MAX_DEPTH {
            if failure.is_none() {
                *failure = Some("depth".to_string());
            }
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => {
                match AccessPathFacts::try_integer(expression) {
                    Some(value) => Some(LinearAddress::constant(value)),
                    None => self.leaf(expression, depth, failure),
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                let l = self.eval(left, depth + 1, failure);
                let r = self.eval(right, depth + 1, failure);
                Self::add(l, r, failure)
            }
            // (x << k) | c，0 <= c < 2^k：低位全零，按位或就是加法。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "|" || operator.as_ref() == "or" => {
                let merged = self.eval_merged_or(expression, left, right, depth, failure);
                match merged {
                    Some(v) => v,
                    None => self.leaf(expression, depth, failure),
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                let l = self.eval(left, depth + 1, failure);
                let r = self.eval(right, depth + 1, failure);
                let scaled = Self::scale(r, -1, failure);
                Self::add(l, scaled, failure)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => match AccessPathFacts::try_integer(right) {
                Some(amount) if (0..=16).contains(&amount) => {
                    let v = self.eval(left, depth + 1, failure);
                    Self::scale(v, 1i64 << amount, failure)
                }
                _ => self.leaf(expression, depth, failure),
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == ">>" || operator.as_ref() == ">>u" => {
                if operator.as_ref() == ">>"
                    && let Some(v) = self.eval_narrow_shift(expression, left, right, depth, failure)
                {
                    return v;
                }
                // 高位 64 位归纳变量（Clang LSR 把 32 位下标左移 32 位维护，低 32 位恒为 0）
                match AccessPathFacts::try_integer(right) {
                    Some(down_shift)
                        if (16..=31).contains(&down_shift) && self.facts.has_zero_low32(left) =>
                    {
                        let unsigned = operator.as_ref() == ">>u";
                        let logical = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: operator.clone(),
                                left: left.clone(),
                                right: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: khymics_core::ir::ConstValue::I32(32),
                                        written_to_register: false,
                                    },
                                    ty: TypeConstraint::Integer {
                                        width: 32,
                                        signedness: Signedness::Signed,
                                        evidence: expression.evidence.clone(),
                                        is_character: false,
                                        is_zero_literal: false,
                                    },
                                    evidence: expression.evidence.clone(),
                                }),
                            },
                            ty: TypeConstraint::Integer {
                                width: 32,
                                signedness: if unsigned {
                                    Signedness::Unsigned
                                } else {
                                    Signedness::Signed
                                },
                                evidence: expression.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            evidence: expression.evidence.clone(),
                        });
                        return Self::scale(
                            Some(LinearAddress::of_index(logical)),
                            1i64 << (32 - down_shift),
                            failure,
                        );
                    }
                    _ => self.leaf(expression, depth, failure),
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "arm64.sbfiz" || name.as_ref() == "arm64.ubfiz")
                && arguments.len() == 3 =>
            {
                let lsb = AccessPathFacts::try_integer(&arguments[1]);
                let bit_width = AccessPathFacts::try_integer(&arguments[2]);
                match (lsb, bit_width) {
                    (Some(lsb), Some(32)) if (0..=16).contains(&lsb) => {
                        let v = self.eval(&Arc::new(arguments[0].clone()), depth + 1, failure);
                        Self::scale(v, 1i64 << lsb, failure)
                    }
                    _ => self.leaf(expression, depth, failure),
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                if let Some(factor) = AccessPathFacts::try_integer(right) {
                    let v = self.eval(left, depth + 1, failure);
                    return Self::scale(v, factor, failure);
                }
                if let Some(factor) = AccessPathFacts::try_integer(left) {
                    let v = self.eval(right, depth + 1, failure);
                    return Self::scale(v, factor, failure);
                }
                // 结合律：a * (b * c) / (a * c) * b
                if let Some((inner, scale_factor)) = self.try_extract_scale_factor(right, depth + 1)
                {
                    let rebuilt: Arc<SemanticExpression> = {
                        let mut e = (**expression).clone();
                        if let SemanticExpressionKind::Binary { right: r, .. } = &mut e.kind {
                            *r = inner;
                        }
                        Arc::new(e)
                    };
                    return Self::scale(
                        Some(LinearAddress::of_index(rebuilt)),
                        scale_factor,
                        failure,
                    );
                }
                if let Some((inner, scale_factor)) = self.try_extract_scale_factor(left, depth + 1)
                {
                    let rebuilt: Arc<SemanticExpression> = {
                        let mut e = (**expression).clone();
                        if let SemanticExpressionKind::Binary { left: l, .. } = &mut e.kind {
                            *l = inner;
                        }
                        Arc::new(e)
                    };
                    return Self::scale(
                        Some(LinearAddress::of_index(rebuilt)),
                        scale_factor,
                        failure,
                    );
                }
                self.leaf(expression, depth, failure)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ptr.add"
                || name.as_ref() == "arm64.add"
                || name.as_ref() == ADDRESS_WRITEBACK
                || name.as_ref() == STORE_WRITEBACK)
                && arguments.len() == 2 =>
            {
                let l = self.eval(&Arc::new(arguments[0].clone()), depth + 1, failure);
                let r = self.eval(&Arc::new(arguments[1].clone()), depth + 1, failure);
                Self::add(l, r, failure)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ptr.subtract" || name.as_ref() == "arm64.sub")
                && arguments.len() == 2 =>
            {
                let l = self.eval(&Arc::new(arguments[0].clone()), depth + 1, failure);
                let r = self.eval(&Arc::new(arguments[1].clone()), depth + 1, failure);
                let scaled = Self::scale(r, -1, failure);
                Self::add(l, scaled, failure)
            }
            // C# fixed (T* p = arr)：select 的 null 臂对有效解引用不可能走，取非空臂。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
                && arguments.len() == 3 =>
            {
                let when_true = Arc::new(arguments[1].clone());
                let when_false = Arc::new(arguments[2].clone());
                if AccessPathFacts::try_integer(&when_true) == Some(0)
                    && let Some(non_null) = self.eval(&when_false, depth + 1, failure)
                    && let Some(arr) = &non_null.base
                    && non_null.offset >= ManagedArrayType::VECTOR_OFFSET as i64
                    && ManagedArrayType::is_single_dimensional(&arr.ty)
                {
                    return Some(non_null);
                }
                if AccessPathFacts::try_integer(&when_false) == Some(0)
                    && let Some(non_null) = self.eval(&when_true, depth + 1, failure)
                    && let Some(arr) = &non_null.base
                    && non_null.offset >= ManagedArrayType::VECTOR_OFFSET as i64
                    && ManagedArrayType::is_single_dimensional(&arr.ty)
                {
                    return Some(non_null);
                }
                self.leaf(expression, depth, failure)
            }
            // 寻址前的抬宽是 ABI，不是源码里的转换；下标取被抬宽的那个值。
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
                ) && matches!(
                    operand.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Enum { .. }
                        | TypeConstraint::Unknown { .. }
                ) =>
            {
                self.eval(operand, depth + 1, failure)
            }
            // ARM64 uxtw 零扩展 32 位下标到 64 位（and x, x, #0xffffffff）
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&" => {
                if AccessPathFacts::try_integer(right) == Some(4294967295i64)
                    && matches!(
                        left.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Enum { .. }
                            | TypeConstraint::Unknown { .. }
                    )
                {
                    return self.eval(left, depth + 1, failure);
                }
                if AccessPathFacts::try_integer(left) == Some(4294967295i64)
                    && matches!(
                        right.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Enum { .. }
                            | TypeConstraint::Unknown { .. }
                    )
                {
                    return self.eval(right, depth + 1, failure);
                }
                self.leaf(expression, depth, failure)
            }
            SemanticExpressionKind::AddressOf { target } => {
                if matches!(
                    target.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                ) && let TypeConstraint::ManagedValue { ty: key, .. } = &target.ty
                    && !ManagedArrayType::is_array_key(key)
                {
                    Some(LinearAddress::of_base(target.clone()))
                } else {
                    self.eval(target, depth + 1, failure)
                }
            }
            // 值类型的左值出现在地址位置上：不展开它的定义。
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
                if matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if !ManagedArrayType::is_array_key(ty)) =>
            {
                Some(LinearAddress::of_base(expression.clone()))
            }
            SemanticExpressionKind::Local { id, .. } => {
                self.eval_local(expression, *id, depth, failure)
            }
            _ => self.leaf(expression, depth, failure),
        }
    }

    fn eval_merged_or(
        &mut self,
        _expression: &Arc<SemanticExpression>,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        depth: i32,
        failure: &mut Option<String>,
    ) -> Option<Option<LinearAddress>> {
        let SemanticExpressionKind::Binary {
            operator: lop,
            left: high_left,
            right: high_right,
        } = &left.kind
        else {
            return None;
        };
        if lop.as_ref() != "<<" {
            return None;
        }
        let high_bits = AccessPathFacts::try_integer(high_right)?;
        let low = AccessPathFacts::try_integer(right)?;
        if !(high_bits > 0 && high_bits <= 32 && low >= 0 && low < (1i64 << high_bits)) {
            return None;
        }
        let _ = high_left;
        let high_value = self.eval(left, depth + 1, failure);
        Some(Self::add(
            high_value,
            Some(LinearAddress::constant(low)),
            failure,
        ))
    }

    fn eval_narrow_shift(
        &mut self,
        _expression: &Arc<SemanticExpression>,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        depth: i32,
        failure: &mut Option<String>,
    ) -> Option<Option<LinearAddress>> {
        let SemanticExpressionKind::Binary {
            operator: lop,
            left: widened_left,
            right: widened_right,
        } = &left.kind
        else {
            return None;
        };
        if lop.as_ref() != "<<" {
            return None;
        }
        let up = AccessPathFacts::try_integer(widened_right)?;
        let down = AccessPathFacts::try_integer(right)?;
        if !(up == 32 && (16..=32).contains(&down)) {
            return None;
        }
        let v = self.eval(widened_left, depth + 1, failure);
        Some(Self::scale(v, 1i64 << (32 - down), failure))
    }

    fn eval_local(
        &mut self,
        expression: &Arc<SemanticExpression>,
        id: i32,
        depth: i32,
        failure: &mut Option<String>,
    ) -> Option<LinearAddress> {
        // C# fixed (T* p = arr) 产生的可空数组数据指针局部
        if let Some((pinned_array, pinned_offset)) = self.facts.try_pinned_array_base(id) {
            return Some(LinearAddress {
                base: Some(pinned_array),
                terms: Arc::from(Vec::<ScaledTerm>::new()),
                offset: pinned_offset,
                runtime_descriptor_only: false,
            });
        }
        if !AccessPathFacts::is_base_type(&expression.ty)
            && let Some(definition) = self.facts.try_pure_definition(id)
        {
            if let Some(memo) = &self.pure_local_memo
                && let Some((value, cached_failure)) = memo.get(&id)
            {
                if value.is_none()
                    && failure.is_none()
                    && let Some(f) = cached_failure
                {
                    *failure = Some(f.clone());
                }
                return value.clone();
            }
            let visiting = self.pure_local_visiting.get_or_insert_with(HashSet::new);
            if !visiting.insert(id) {
                return self.leaf(expression, depth, failure);
            }
            let mut local_failure: Option<String> = None;
            let computed = self.eval(&definition, depth + 1, &mut local_failure);
            if failure.is_none() && local_failure.is_some() {
                *failure = local_failure.clone();
            }
            if local_failure.as_deref() != Some("depth") {
                self.pure_local_memo
                    .get_or_insert_with(HashMap::new)
                    .insert(id, (computed.clone(), local_failure));
            }
            self.pure_local_visiting
                .as_mut()
                .expect("visiting")
                .remove(&id);
            return computed;
        }
        if let Some(stable_at) = self.use_site
            && !AccessPathFacts::is_base_type(&expression.ty)
            && let Some(definition) = self.facts.try_register_stable_definition(id, stable_at)
        {
            return self.eval(&definition, depth + 1, failure);
        }
        // 带基址类型、定义却是 base + 非零常量 / 下标的局部是内部指针：按定义求。
        if AccessPathFacts::is_base_type(&expression.ty) {
            if let Some(interior) = self.try_interior_pointer(id, depth) {
                return Some(interior);
            }
        }
        // 写多次的地址局部：在这个使用点上唯一到达、且一路透明的那次定义。只展开一层。
        if !self.in_reaching
            && let Some(use_site) = self.use_site
            && !AccessPathFacts::is_base_type(&expression.ty)
            && self.facts.assign_count(id) >= 2
            && let Some(reached) = self.facts.reaching().try_resolve(id, use_site)
            && AccessPathFacts::is_loose_pure(&reached, 0)
        {
            self.in_reaching = true;
            let result = self.eval(&reached, depth + 1, failure);
            self.in_reaching = false;
            return result;
        }
        self.leaf(expression, depth, failure)
    }

    fn try_interior_pointer(&mut self, local: i32, depth: i32) -> Option<LinearAddress> {
        let definition = self.facts.try_pure_definition(local).or_else(|| {
            self.use_site
                .and_then(|at| self.facts.try_register_stable_definition(local, at))
        })?;
        if matches!(
            definition.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return None;
        }
        let mut ignored: Option<String> = None;
        let inner = self.eval(&definition, depth + 1, &mut ignored)?;
        if inner.base.is_some() && (inner.offset != 0 || !inner.terms.is_empty()) {
            Some(inner)
        } else {
            None
        }
    }

    fn leaf(
        &mut self,
        expression: &Arc<SemanticExpression>,
        depth: i32,
        failure: &mut Option<String>,
    ) -> Option<LinearAddress> {
        // 方法自身的 ref / out 形参（param.byref）
        if matches!(expression.kind, SemanticExpressionKind::Parameter { .. })
            && is_by_ref_parameter(expression)
        {
            return Some(LinearAddress::of_base(expression.clone()));
        }
        // AAPCS64 B.4：大于 16 字节的非 HFA 复合类型按「调用方拷贝的地址」传
        if let SemanticExpressionKind::Parameter { .. } = &expression.kind
            && let TypeConstraint::ManagedValue { ty: passed, .. } = &expression.ty
            && self.facts.passed_by_reference(passed)
        {
            let ty = TypeConstraint::ManagedByRef {
                ty: Some(passed.clone()),
                evidence: expression.ty.evidence().clone(),
                direction: khymics_core::ir::ByRefDirection::Ref,
                erased_reference: false,
            };
            return Some(LinearAddress::of_base(with_ty(expression, ty)));
        }
        // AAPCS64 C.12：≤16 字节的非共享值类型按值形参装在内存基址里才作基址
        if let SemanticExpressionKind::Parameter { index, .. } = &expression.kind
            && *index >= 0
            && let TypeConstraint::ManagedValue {
                ty: value_param, ..
            } = &expression.ty
            && !self.facts.layout_varies_with_shared(value_param)
            && self.facts.is_small_value_param(value_param)
        {
            return Some(LinearAddress::of_base(expression.clone()));
        }
        // 数组永远是引用类型
        let expression_owned: Arc<SemanticExpression> =
            if let TypeConstraint::ManagedValue { ty: array_key, .. } = &expression.ty
                && ManagedArrayType::is_array_key(array_key)
            {
                let ty = TypeConstraint::ManagedReference {
                    ty: Some(array_key.clone()),
                    evidence: expression.ty.evidence().clone(),
                };
                with_ty(expression, ty)
            } else {
                expression.clone()
            };
        let expression = &expression_owned;
        // 基址是什么先问来源引擎：静态存储块
        let is_static_storage = OriginScope::kind_of(expression)
            .is_some_and(|k| k.runtime == Some(RuntimeKind::StaticStorage))
            || Self::is_static_storage_like(expression, &self.facts);
        if is_static_storage {
            return Some(LinearAddress::of_base(expression.clone()));
        }
        // 指向值类型的值的指针
        if matches!(expression.kind, SemanticExpressionKind::Local { .. })
            && let Some(kind) = OriginScope::kind_of(expression)
            && kind.runtime == Some(RuntimeKind::ValuePointer)
            && let Some(pointee) = &kind.subject
        {
            let base = if let Some(origin) = OriginScope::parameter_of(expression) {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Parameter {
                        index: origin.index,
                        name: origin.name.clone(),
                    },
                    ty: TypeConstraint::ManagedByRef {
                        ty: Some(pointee.clone()),
                        evidence: expression.evidence.clone(),
                        direction: khymics_core::ir::ByRefDirection::Ref,
                        erased_reference: false,
                    },
                    evidence: expression.evidence.clone(),
                })
            } else {
                with_ty(
                    expression,
                    TypeConstraint::ManagedByRef {
                        ty: Some(pointee.clone()),
                        evidence: expression.ty.evidence().clone(),
                        direction: khymics_core::ir::ByRefDirection::Ref,
                        erased_reference: false,
                    },
                )
            };
            return Some(LinearAddress::of_base(base));
        }
        if AccessPathFacts::is_base_type(&expression.ty) {
            let (trusted, reason) = self.facts.is_trusted_base(expression);
            if trusted {
                return Some(LinearAddress::of_base(expression.clone()));
            }
            if Self::is_runtime_descriptor_base(expression, &self.facts, depth == 0) {
                return Some(LinearAddress::of_runtime_descriptor(expression.clone()));
            }
            if failure.is_none() {
                *failure = Some(reason);
            }
            return None;
        }
        // 未定型局部：借其单一/外层可信定义的类型作托管基址
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && matches!(expression.ty, TypeConstraint::Unknown { .. })
            && let Some(outer_def) = self.facts.single_definition(*id)
            && AccessPathFacts::is_base_type(&outer_def.ty)
            && self.facts.is_trusted_base(&outer_def).0
        {
            return Some(LinearAddress::of_base(with_ty(
                expression,
                outer_def.ty.clone(),
            )));
        }
        if Self::is_runtime_descriptor_base(expression, &self.facts, depth == 0) {
            return Some(LinearAddress::of_runtime_descriptor(expression.clone()));
        }
        if matches!(
            expression.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::Unknown { .. }
        ) && matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. }
        ) {
            return Some(LinearAddress::of_index(expression.clone()));
        }
        if failure.is_none() {
            *failure = Some(format!("leaf:{}", expression.kind.variant_name(expression)));
        }
        None
    }

    fn is_runtime_descriptor_base(
        expression: &SemanticExpression,
        facts: &AccessPathFacts,
        is_root: bool,
    ) -> bool {
        let current = Self::deref_single(expression, facts);
        Self::is_type_info_like(&current, facts, 0)
            || Self::is_array_bounds_like(&current, facts, 0)
            || Self::is_static_storage_like(&current, facts)
            || Self::is_thread_static_block_like(expression, &current, facts, is_root)
    }

    fn deref_single(
        expression: &SemanticExpression,
        facts: &AccessPathFacts,
    ) -> Arc<SemanticExpression> {
        let mut current = Arc::new(expression.clone());
        for _ in 0..4 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let Some(def) = facts.single_definition(*id) else {
                break;
            };
            if Arc::ptr_eq(&def, &current) {
                break;
            }
            current = def;
        }
        current
    }

    fn is_type_info_like(
        expression: &Arc<SemanticExpression>,
        facts: &AccessPathFacts,
        depth: i32,
    ) -> bool {
        if depth > 4 {
            return false;
        }
        let current = Self::deref_single(expression, facts);
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
            && (name.starts_with("metadata.type:") || name.starts_with("typeof:"))
        {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            && (arguments.len() == 1
                || (arguments.len() == 2 && AccessPathFacts::try_integer(&arguments[1]) == Some(0)))
            && !arguments.is_empty()
        {
            let first = Arc::new(arguments[0].clone());
            return Self::is_type_info_like(&first, facts, depth + 1);
        }
        false
    }

    fn is_static_storage_like(expression: &SemanticExpression, facts: &AccessPathFacts) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            && arguments.len() >= 2
            && let Some(offset) = AccessPathFacts::try_integer(&arguments[1])
            && offset > 0
        {
            let owner = Arc::new(arguments[0].clone());
            return Self::is_type_info_like(&owner, facts, 0);
        }
        false
    }

    fn is_array_bounds_like(
        expression: &Arc<SemanticExpression>,
        facts: &AccessPathFacts,
        depth: i32,
    ) -> bool {
        if depth > 2 {
            return false;
        }
        // 自底向上改写时，load(bounds, k*16) 已先收成 arr.GetLength(k)
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(len_arr),
            arguments,
            ..
        } = &expression.kind
        {
            if display_name.as_ref() == "GetLength"
                && !arguments.is_empty()
                && let Some(dim) = AccessPathFacts::try_integer(&arguments[0])
                && (0..32).contains(&dim)
            {
                let deref = Self::deref_single(len_arr, facts);
                if ManagedArrayType::is_array(&len_arr.ty) || ManagedArrayType::is_array(&deref.ty)
                {
                    return true;
                }
            }
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if !(name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            || arguments.len() < 2
        {
            return false;
        }
        let Some(offset) = AccessPathFacts::try_integer(&arguments[1]) else {
            return false;
        };
        let owner = Arc::new(arguments[0].clone());
        if offset == ManagedArrayType::BOUNDS_OFFSET as i64 {
            let deref_owner = Self::deref_single(&owner, facts);
            if ManagedArrayType::is_array(&owner.ty) || ManagedArrayType::is_array(&deref_owner.ty)
            {
                return true;
            }
        }
        offset >= 0
            && offset % ManagedArrayType::BOUNDS_STRIDE as i64 == 0
            && offset <= ManagedArrayType::BOUNDS_STRIDE as i64 * 32
            && Self::is_array_bounds_like(&Self::deref_single(&owner, facts), facts, depth + 1)
    }

    fn is_thread_static_block_like(
        original: &SemanticExpression,
        current: &Arc<SemanticExpression>,
        facts: &AccessPathFacts,
        is_root: bool,
    ) -> bool {
        match &current.kind {
            SemanticExpressionKind::NewObject {
                arguments,
                members,
                collection_items,
                ..
            } => {
                arguments.is_empty()
                    && members.is_empty()
                    && collection_items.is_empty()
                    && matches!(original.kind, SemanticExpressionKind::NewObject { .. })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                (name.as_ref() == "call.unknown"
                    || name.as_ref() == "call.indirect"
                    || name.as_ref() == "object_new")
                    && (arguments
                        .iter()
                        .any(|arg| Self::is_type_info_like(&Arc::new(arg.clone()), facts, 0))
                        || (is_root
                            && matches!(current.ty, TypeConstraint::Unknown { .. })
                            && arguments.is_empty()))
            }
            _ => false,
        }
    }

    fn add(
        left: Option<LinearAddress>,
        right: Option<LinearAddress>,
        failure: &mut Option<String>,
    ) -> Option<LinearAddress> {
        let (left, right) = (left?, right?);
        if left.base.is_some() && right.base.is_some() {
            if failure.is_none() {
                *failure = Some("two-bases".to_string());
            }
            return None;
        }
        let mut terms: Vec<ScaledTerm> = left.terms.to_vec();
        for term in right.terms.iter() {
            if let Some(existing) = terms
                .iter_mut()
                .find(|t| AccessPathFacts::same_value(&t.index, &term.index))
            {
                existing.scale = existing.scale.wrapping_add(term.scale);
            } else {
                terms.push(term.clone());
            }
        }
        terms.retain(|t| t.scale != 0);
        let runtime_only = if left.base.is_some() {
            left.runtime_descriptor_only
        } else {
            right.runtime_descriptor_only
        };
        Some(LinearAddress {
            base: left.base.clone().or_else(|| right.base.clone()),
            terms: Arc::from(terms),
            offset: left.offset.wrapping_add(right.offset),
            runtime_descriptor_only: runtime_only,
        })
    }

    fn scale(
        value: Option<LinearAddress>,
        factor: i64,
        failure: &mut Option<String>,
    ) -> Option<LinearAddress> {
        let value = value?;
        if value.base.is_some() {
            if failure.is_none() {
                *failure = Some(
                    if factor == -1 {
                        "negated-base"
                    } else {
                        "scaled-base"
                    }
                    .to_string(),
                );
            }
            return None;
        }
        Some(LinearAddress {
            base: None,
            terms: Arc::from(
                value
                    .terms
                    .iter()
                    .map(|t| ScaledTerm::new(t.index.clone(), t.scale.wrapping_mul(factor)))
                    .collect::<Vec<_>>(),
            ),
            offset: value.offset.wrapping_mul(factor),
            runtime_descriptor_only: false,
        })
    }

    fn try_extract_scale_factor(
        &mut self,
        expression: &Arc<SemanticExpression>,
        depth: i32,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        if depth > MAX_DEPTH {
            return None;
        }
        let mut current = expression.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
            ) && matches!(
                operand.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::Unknown { .. }
            ) {
                current = operand.clone();
            } else {
                break;
            }
        }
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                if let Some(r) = AccessPathFacts::try_integer(right)
                    && r != 0
                    && r != 1
                {
                    return Some((left.clone(), r));
                }
                if let Some(l) = AccessPathFacts::try_integer(left)
                    && l != 0
                    && l != 1
                {
                    return Some((right.clone(), l));
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => {
                let shift = AccessPathFacts::try_integer(right)?;
                if shift > 0 && shift <= 16 {
                    Some((left.clone(), 1i64 << shift))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Local { id, .. } => {
                let def = self.facts.try_pure_definition(*id)?;
                self.try_extract_scale_factor(&def, depth + 1)
            }
            _ => None,
        }
    }
}

// NOTE(port): `SemanticExpressionKind` 无 C# `GetType().Name`；叶子失败原因等价于
// 变体名（见 `leaf` 尾部调用处，经扩展 trait 取得）。
trait KindName {
    fn variant_name(&self, _e: &SemanticExpression) -> String;
}
impl KindName for SemanticExpressionKind {
    fn variant_name(&self, _e: &SemanticExpression) -> String {
        match self {
            SemanticExpressionKind::Constant { .. } => "Constant",
            SemanticExpressionKind::Parameter { .. } => "Parameter",
            SemanticExpressionKind::Local { .. } => "Local",
            SemanticExpressionKind::Binary { .. } => "Binary",
            SemanticExpressionKind::Unary { .. } => "Unary",
            SemanticExpressionKind::Call { .. } => "Call",
            SemanticExpressionKind::Field { .. } => "Field",
            SemanticExpressionKind::ArrayElement { .. } => "ArrayElement",
            SemanticExpressionKind::StackAlloc { .. } => "StackAlloc",
            SemanticExpressionKind::Dereference { .. } => "Dereference",
            SemanticExpressionKind::AddressOf { .. } => "AddressOf",
            SemanticExpressionKind::NewObject { .. } => "NewObject",
            SemanticExpressionKind::NewArray { .. } => "NewArray",
            SemanticExpressionKind::Lambda { .. } => "Lambda",
            SemanticExpressionKind::Await { .. } => "Await",
            SemanticExpressionKind::RuntimeIntrinsic { .. } => "RuntimeIntrinsic",
            SemanticExpressionKind::Unknown { .. } => "Unknown",
        }
        .to_string()
    }
}

// 供其它文件按需引用的类型键别名（C# `TypeKey?` 在 out 位置的等价）。
pub type TypeKeyRef = TypeKey;
