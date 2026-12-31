//! Port of `Khymics.Decompiler/Semantics/QuaternionMultiplyFolding.cs`.
//!
//! 把 Hamilton 积的标量展开、以及 ARM64 NEON 洗牌积，收回 `a * b`。
//! Unity 的 `Quaternion.operator *(lhs, rhs)` 就是
//! `new Quaternion(lhs.w*rhs.x + lhs.x*rhs.w + lhs.y*rhs.z - lhs.z*rhs.y, …)`。
//! ARM64 常拆成一串 fmul/fadd/fsub，或 zip1/ext/uzp 的 SIMD 图，再 `new Quaternion`。
//! 分量名必须是 `x`/`y`/`z`/`w`——这是 Quaternion 的布局约定。对不上就不动。
//! 同一颗 Quaternion 四个字段的连续四句赋值也收成一次 `target = lhs * rhs`
//! （借助 SemanticValueStability 校验四条右值在写串起点处的定义稳定）。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_value_stability::SemanticValueStability;

fn quaternion_type() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Quaternion")
}

const EXPECTED: [[&str; 4]; 4] = [
    ["+wx", "+xw", "+yz", "-zy"],
    ["+wy", "+yw", "+zx", "-xz"],
    ["+wz", "+zw", "+xy", "-yx"],
    ["+ww", "-xx", "-yy", "-zz"],
];

/// C# `record QuaternionMultiplyFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct QuaternionMultiplyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

#[derive(Clone)]
struct Term {
    sign: i32,
    left_component: String,
    left_receiver: Arc<SemanticExpression>,
    right_component: String,
    right_receiver: Arc<SemanticExpression>,
}

pub struct QuaternionMultiplyFolding;

impl QuaternionMultiplyFolding {
    pub fn apply(method: SemanticMethod) -> QuaternionMultiplyFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::MATH_VECTOR) {
            return QuaternionMultiplyFoldingResult {
                method,
                folded: 0,
            };
        }
        // 运算符自己的体就是这个式子：收了就成了调自己。
        if method.method.name.as_ref() == "op_Multiply"
            && TypeKey::same_definition(&method.method.declaring_type, &quaternion_type())
        {
            return QuaternionMultiplyFoldingResult { method, folded: 0 };
        }

        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten_locals: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    match Self::try_fold(&expression, &definitions, &rewritten_locals) {
                        Some(product) => {
                            folded.set(folded.get() + 1);
                            product
                        }
                        None => expression.clone(),
                    }
                });
                // 源码不会把四元数乘法写成一条丢掉结果的语句：NEON 图收成 a*b 之后多出来的路是 leftover。
                if Self::is_unused_product(&next) {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }
                if next != *statement {
                    changed = true;
                }
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    rewritten_locals.insert(*id, value.clone());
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

        let mut current = if folded.get() == 0 {
            method.clone()
        } else {
            Self::retype_quaternion_locals(SemanticReachability::keep_reachable(
                &method, &rewritten,
            ))
        };
        let mut component_folded = 0i32;
        current = Self::fold_component_writes(current, &mut component_folded);
        folded.set(folded.get() + component_folded);
        if folded.get() == 0 {
            QuaternionMultiplyFoldingResult { method, folded: 0 }
        } else {
            QuaternionMultiplyFoldingResult {
                method: if component_folded > 0 {
                    Self::retype_quaternion_locals(current)
                } else {
                    current
                },
                folded: folded.get(),
            }
        }
    }

    /// 把同一颗 Quaternion 四个字段（x/y/z/w，顺序无关）的连续四句赋值收成一次 `target = lhs * rhs`。
    fn fold_component_writes(method: SemanticMethod, folded: &mut i32) -> SemanticMethod {
        let mut has_candidate = false;
        for block in &method.blocks {
            let mut run = 0i32;
            for statement in block.statements.iter() {
                if Self::is_quaternion_field_assign(statement).is_some() {
                    run += 1;
                    if run >= 4 {
                        has_candidate = true;
                        break;
                    }
                } else {
                    run = 0;
                }
            }
            if has_candidate {
                break;
            }
        }
        if !has_candidate {
            return method;
        }

        let definitions = SemanticDefinitions::collect(&method);
        let stability = SemanticValueStability::new(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            let mut index = 0usize;
            while index < block.statements.len() {
                if index + 3 < block.statements.len()
                    && let Some(assignment) =
                        Self::try_fold_four_component_writes(block, index, &definitions, &stability)
                {
                    statements.push(assignment);
                    index += 3;
                    *folded += 1;
                    changed = true;
                    continue;
                }
                statements.push(block.statements[index].clone());
                index += 1;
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

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn try_fold_four_component_writes(
        block: &SemanticBlock,
        start: usize,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
    ) -> Option<SemanticStatement> {
        let mut target: Option<Arc<SemanticExpression>> = None;
        let mut by_slot: [Option<Arc<SemanticExpression>>; 4] = [None, None, None, None];
        let mut written_fields: HashSet<String> = HashSet::new();
        for offset in 0..4 {
            let (field, value) =
                Self::is_quaternion_field_assign(&block.statements[start + offset])?;
            let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } = &field.kind
            else {
                return None;
            };
            let slot = Self::component_slot(&key.name);
            if slot < 0 || by_slot[slot as usize].is_some() {
                return None;
            }
            if target.is_none() {
                if !Self::is_pure_target(receiver) {
                    return None;
                }
                target = Some(receiver.clone());
            } else if !Self::same(target.as_ref().unwrap(), receiver) {
                return None;
            }
            if !written_fields.is_empty()
                && Self::reads_written_component_directly(
                    &value,
                    target.as_ref().unwrap(),
                    &written_fields,
                )
            {
                return None;
            }
            by_slot[slot as usize] = Some(value.clone());
            written_fields.insert(key.name.to_string());
        }

        let target = target?;
        if by_slot.iter().any(|item| item.is_none()) {
            return None;
        }

        let stable_at_start = stability.definitions_at(definitions, block.id, start as i32);
        let stable_snapshot: IndexMap<i32, Arc<SemanticExpression>> = stable_at_start
            .keys()
            .iter()
            .filter_map(|id| stable_at_start.get(*id).map(|value| (*id, value)))
            .collect();
        let mut components: Vec<Vec<Term>> = Vec::new();
        for slot in 0..4 {
            let mut terms: Vec<Term> = Vec::new();
            if !Self::try_terms(
                by_slot[slot].as_ref().unwrap(),
                &stable_snapshot,
                1,
                &mut terms,
            ) || terms.len() != 4
            {
                return None;
            }
            components.push(terms);
        }

        let (left, right) = Self::try_receivers(&components)?;
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: Self::multiply(&left, &right, &target),
            },
            evidence: block.statements[start].evidence.clone(),
        })
    }

    fn is_quaternion_field_assign(
        statement: &SemanticStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(_),
            is_static: false,
        } = &target.kind
        else {
            return None;
        };
        if !matches!(key.name.as_ref(), "x" | "y" | "z" | "w") {
            return None;
        }
        Self::is_quaternion_component(target).then(|| (target.clone(), value.clone()))
    }

    fn component_slot(name: &str) -> i32 {
        match name {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            "w" => 3,
            _ => -1,
        }
    }

    fn is_pure_target(target: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(target))
            .iter()
            .all(|node| {
                matches!(
                    &node.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                        | SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Binary { .. }
                        | SemanticExpressionKind::Unary { .. }
                )
            })
    }

    fn reads_written_component_directly(
        expression: &Arc<SemanticExpression>,
        target: &Arc<SemanticExpression>,
        written_fields: &HashSet<String>,
    ) -> bool {
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
            && Self::same(receiver, target)
        {
            return written_fields.contains(key.name.as_ref());
        }
        if Self::same(expression, target) {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(inner),
                ..
            } => Self::reads_written_component_directly(inner, target, written_fields),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::reads_written_component_directly(left, target, written_fields)
                    || Self::reads_written_component_directly(right, target, written_fields)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::reads_written_component_directly(operand, target, written_fields)
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                receiver.as_ref().is_some_and(|receiver| {
                    Self::reads_written_component_directly(receiver, target, written_fields)
                }) || arguments.iter().any(|arg| {
                    Self::reads_written_component_directly(
                        &Arc::new(arg.clone()),
                        target,
                        written_fields,
                    )
                })
            }
            SemanticExpressionKind::NewObject { arguments, .. } => arguments.iter().any(|arg| {
                Self::reads_written_component_directly(
                    &Arc::new(arg.clone()),
                    target,
                    written_fields,
                )
            }),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                arguments.iter().any(|arg| {
                    Self::reads_written_component_directly(
                        &Arc::new(arg.clone()),
                        target,
                        written_fields,
                    )
                })
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::reads_written_component_directly(array, target, written_fields)
                    || Self::reads_written_component_directly(index, target, written_fields)
                    || second.as_ref().is_some_and(|second| {
                        Self::reads_written_component_directly(second, target, written_fields)
                    })
            }
            _ => false,
        }
    }

    /// 积收成 `a * b` 之后，承接它的 SIMD 局部还停在 f128：按 Quaternion 类型统一。
    fn retype_quaternion_locals(method: SemanticMethod) -> SemanticMethod {
        let mut types: HashMap<i32, TypeConstraint> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&value.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Quaternion")
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    if let TypeConstraint::ManagedValue { ty, .. } = &value.ty {
                        types.insert(
                            *id,
                            TypeConstraint::ManagedValue {
                                ty: ty.clone(),
                                evidence: method.return_type.evidence().clone(),
                            },
                        );
                    }
                }
            }
        }
        if types.is_empty() {
            return method;
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && let Some(ty) = types.get(id)
                        && !khymics_core::ir::TypeConstraintShape::same(
                            Some(ty),
                            Some(&expression.ty),
                        )
                    {
                        return Arc::new(SemanticExpression {
                            kind: expression.kind.clone(),
                            ty: ty.clone(),
                            evidence: expression.evidence.clone(),
                        });
                    }
                    expression
                });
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn try_fold(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } = &expression.kind
            && display_name.as_ref() == "op_Multiply"
            && arguments.len() == 2
            && !matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() != "Quaternion")
        {
            let stripped_left = Self::strip_lane_noise(
                &Arc::new(arguments[0].clone()),
                definitions,
                rewritten_locals,
            );
            let stripped_right = Self::strip_lane_noise(
                &Arc::new(arguments[1].clone()),
                definitions,
                rewritten_locals,
            );
            if Self::is_quaternion_value(&stripped_left) && Self::is_lane_noise(&stripped_right) {
                return Some(stripped_left);
            }
            if Self::is_lane_noise(&stripped_left) && Self::is_quaternion_value(&stripped_right) {
                return Some(stripped_right);
            }
            if (!Self::same(&stripped_left, &Arc::new(arguments[0].clone()))
                || !Self::same(&stripped_right, &Arc::new(arguments[1].clone())))
                && Self::is_quaternion_value(&stripped_left)
                && Self::is_quaternion_value(&stripped_right)
            {
                return Some(Self::multiply(&stripped_left, &stripped_right, expression));
            }
            if let Some(commuting) = Self::try_commuting_product(
                &Self::peel(&stripped_left, definitions, rewritten_locals),
                &Self::peel(&stripped_right, definitions, rewritten_locals),
            ) {
                return Some(commuting);
            }
        }

        if let Some(overlay) =
            Self::try_scalar_overlay(expression, definitions, rewritten_locals, 0)
        {
            return Some(overlay);
        }
        if let Some(packed) = Self::try_packed_product(expression, definitions, rewritten_locals) {
            return Some(packed);
        }
        if let Some(neon) = Self::try_neon_product(expression, definitions, rewritten_locals) {
            return Some(neon);
        }

        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if object_type.name.as_ref() != "Quaternion" || arguments.len() != 4 {
            return None;
        }
        let mut components: Vec<Vec<Term>> = Vec::new();
        for index in 0..4 {
            let mut terms: Vec<Term> = Vec::new();
            if !Self::try_terms(
                &Arc::new(arguments[index].clone()),
                definitions,
                1,
                &mut terms,
            ) || terms.len() != 4
            {
                return None;
            }
            components.push(terms);
        }
        let (left, right) = Self::try_receivers(&components)?;
        Some(Self::multiply(&left, &right, expression))
    }

    /// `new Quaternion(p, p.y, p.z, p.w)` 在 p 已经是一次乘法时收成 p。
    fn try_packed_product(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if object_type.name.as_ref() != "Quaternion" || arguments.len() != 4 {
            return None;
        }
        let inner = Self::peel(
            &Arc::new(arguments[0].clone()),
            definitions,
            rewritten_locals,
        );
        let mut packed = inner.clone();
        if !Self::is_quaternion_value(&packed)
            && let Some(neon) = Self::try_neon_product(&packed, definitions, rewritten_locals)
        {
            packed = neon;
        }
        if !Self::is_quaternion_value(&packed) {
            return None;
        }
        for index in 1..4usize {
            if !Self::is_lane_of(
                &Arc::new(arguments[index].clone()),
                &packed,
                index as i32,
                definitions,
                rewritten_locals,
            ) && !Self::is_lane_of(
                &Arc::new(arguments[index].clone()),
                &inner,
                index as i32,
                definitions,
                rewritten_locals,
            ) {
                return None;
            }
        }
        Some(packed)
    }

    fn try_neon_product(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let root = Self::peel(expression, definitions, rewritten_locals);
        if matches!(&root.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.compound_part" | "load.compound" | "load.unknown"))
            || matches!(&root.kind, SemanticExpressionKind::Field { .. })
        {
            return None;
        }
        // 整颗积是两条向量寄存器的 shuffle/mul。标量 Hamilton 单项不是那次乘法。
        if !Self::is_vector_product_root(&root) {
            return None;
        }

        let mut leaves: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut shuffled = false;
        let mut multiplied = false;
        let mut seen: Vec<Arc<SemanticExpression>> = Vec::new();
        if !Self::walk_neon(
            expression,
            definitions,
            rewritten_locals,
            &mut leaves,
            &mut seen,
            &mut shuffled,
            &mut multiplied,
        ) || !shuffled
            || !multiplied
        {
            return None;
        }

        Self::subsume_product_operands(&mut leaves);
        if leaves.len() == 1 && Self::is_quaternion_value(&leaves[0]) {
            return Some(leaves[0].clone());
        }
        if leaves.len() != 2
            || !Self::is_quaternion_value(&leaves[0])
            || !Self::is_quaternion_value(&leaves[1])
        {
            return None;
        }

        let (left, right) = Self::order_operands(
            expression,
            definitions,
            rewritten_locals,
            &leaves[0],
            &leaves[1],
        );
        Some(Self::multiply(&left, &right, expression))
    }

    fn walk_neon(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
        leaves: &mut Vec<Arc<SemanticExpression>>,
        seen: &mut Vec<Arc<SemanticExpression>>,
        shuffled: &mut bool,
        multiplied: &mut bool,
    ) -> bool {
        let current = Self::peel(expression, definitions, rewritten_locals);
        if seen.iter().any(|existing| Self::same(existing, &current)) {
            return true;
        }
        seen.push(current.clone());

        if Self::is_quaternion_value(&current) {
            Self::add_leaf(leaves, current);
            return true;
        }

        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &current.kind
            && matches!(key.name.as_ref(), "x" | "y" | "z" | "w")
            && Self::is_quaternion_component(&current)
        {
            Self::add_leaf(leaves, Self::peel(receiver, definitions, rewritten_locals));
            return true;
        }

        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_neon_permute(name) || Self::is_neon_arith(name) => {
                *shuffled |= Self::is_shuffle_mnemonic(name);
                *multiplied |= Self::is_neon_arith(name) && name.contains("mul");
                for argument in arguments.iter() {
                    if SemanticConstants::try_int64(&Arc::new(argument.clone())).is_some() {
                        continue;
                    }
                    if !Self::walk_neon(
                        &Arc::new(argument.clone()),
                        definitions,
                        rewritten_locals,
                        leaves,
                        seen,
                        shuffled,
                        multiplied,
                    ) {
                        return false;
                    }
                }
                true
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(
                operator.as_ref(),
                "*" | "mul"
                    | "fmul"
                    | "*f"
                    | "+"
                    | "add"
                    | "fadd"
                    | "+f"
                    | "-"
                    | "sub"
                    | "fsub"
                    | "-f"
            ) =>
            {
                *multiplied |= matches!(operator.as_ref(), "*" | "mul" | "fmul" | "*f");
                Self::walk_neon(
                    left,
                    definitions,
                    rewritten_locals,
                    leaves,
                    seen,
                    shuffled,
                    multiplied,
                ) && Self::walk_neon(
                    right,
                    definitions,
                    rewritten_locals,
                    leaves,
                    seen,
                    shuffled,
                    multiplied,
                )
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "-" | "neg" | "fneg") => Self::walk_neon(
                operand,
                definitions,
                rewritten_locals,
                leaves,
                seen,
                shuffled,
                multiplied,
            ),
            SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Unknown { .. } => {
                true
            }
            _ => false,
        }
    }

    /// NEON 图里 acl、b 的 insert/lane 不是第三颗四元数，是同一次乘法的操作数。
    fn subsume_product_operands(leaves: &mut Vec<Arc<SemanticExpression>>) {
        let products: Vec<Arc<SemanticExpression>> = leaves
            .iter()
            .filter(|leaf| {
                matches!(&leaf.kind, SemanticExpressionKind::Call { display_name, arguments, .. }
                    if display_name.as_ref() == "op_Multiply" && arguments.len() == 2)
            })
            .cloned()
            .collect();
        if products.is_empty() {
            return;
        }
        leaves.retain(|leaf| {
            !products.iter().any(|product| {
                if Arc::ptr_eq(leaf, product) {
                    return false;
                }
                let SemanticExpressionKind::Call { arguments, .. } = &product.kind else {
                    return false;
                };
                Self::same(leaf, &Arc::new(arguments[0].clone()))
                    || Self::same(leaf, &Arc::new(arguments[1].clone()))
                    || Self::insert_mentions(leaf, &Arc::new(arguments[0].clone()))
                    || Self::insert_mentions(leaf, &Arc::new(arguments[1].clone()))
            })
        });
    }

    fn insert_mentions(leaf: &Arc<SemanticExpression>, operand: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &leaf.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "insert.compound_part" | "load.compound_part")
            || arguments.is_empty()
        {
            return false;
        }
        arguments
            .iter()
            .any(|argument| Self::same(&Arc::new(argument.clone()), operand))
    }

    fn order_operands(
        graph: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
        first: &Arc<SemanticExpression>,
        second: &Arc<SemanticExpression>,
    ) -> (Arc<SemanticExpression>, Arc<SemanticExpression>) {
        // Unity.Mathematics：a.wwww * b，被整段 ext(q,q,imm) 的是 b（rhs）。
        let first_ext =
            Self::has_self_ext(graph, first, definitions, rewritten_locals, &mut Vec::new());
        let second_ext = Self::has_self_ext(
            graph,
            second,
            definitions,
            rewritten_locals,
            &mut Vec::new(),
        );
        if second_ext && !first_ext {
            (first.clone(), second.clone())
        } else if first_ext && !second_ext {
            (second.clone(), first.clone())
        } else {
            (first.clone(), second.clone())
        }
    }

    fn has_self_ext(
        expression: &Arc<SemanticExpression>,
        leaf: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
        seen: &mut Vec<Arc<SemanticExpression>>,
    ) -> bool {
        let current = Self::peel(expression, definitions, rewritten_locals);
        if seen.iter().any(|existing| Self::same(existing, &current)) {
            return false;
        }
        seen.push(current.clone());

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "arm64.ext"
            && arguments.len() >= 2
            && Self::same(
                &Self::peel(
                    &Arc::new(arguments[0].clone()),
                    definitions,
                    rewritten_locals,
                ),
                leaf,
            )
            && Self::same(
                &Self::peel(
                    &Arc::new(arguments[1].clone()),
                    definitions,
                    rewritten_locals,
                ),
                leaf,
            )
        {
            return true;
        }

        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                arguments.iter().any(|argument| {
                    Self::has_self_ext(
                        &Arc::new(argument.clone()),
                        leaf,
                        definitions,
                        rewritten_locals,
                        seen,
                    )
                })
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::has_self_ext(left, leaf, definitions, rewritten_locals, seen)
                    || Self::has_self_ext(right, leaf, definitions, rewritten_locals, seen)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::has_self_ext(operand, leaf, definitions, rewritten_locals, seen)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                arguments.iter().any(|argument| {
                    Self::has_self_ext(
                        &Arc::new(argument.clone()),
                        leaf,
                        definitions,
                        rewritten_locals,
                        seen,
                    )
                })
            }
            _ => false,
        }
    }

    fn peel(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(rewritten) = rewritten_locals.get(id)
            {
                current = rewritten.clone();
                continue;
            }
            let dereferenced = SemanticDefinitions::deref(&current, definitions);
            if Arc::ptr_eq(&dereferenced, &current) {
                return current;
            }
            current = dereferenced;
        }
        current
    }

    fn add_leaf(leaves: &mut Vec<Arc<SemanticExpression>>, leaf: Arc<SemanticExpression>) {
        if leaves.iter().any(|existing| Self::same(existing, &leaf)) {
            return;
        }
        leaves.push(leaf);
    }

    fn is_lane_of(
        expression: &Arc<SemanticExpression>,
        inner: &Arc<SemanticExpression>,
        index: i32,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = Self::peel(expression, definitions, rewritten_locals);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(index as i64)
            && Self::same(
                &Self::peel(
                    &Arc::new(arguments[0].clone()),
                    definitions,
                    rewritten_locals,
                ),
                inner,
            )
        {
            return true;
        }
        let name = match index {
            0 => "x",
            1 => "y",
            2 => "z",
            _ => "w",
        };
        matches!(&current.kind, SemanticExpressionKind::Field { key, receiver: Some(receiver), .. }
            if key.name.as_ref() == name
                && Self::same(&Self::peel(receiver, definitions, rewritten_locals), inner))
    }

    fn is_quaternion_value(expression: &Arc<SemanticExpression>) -> bool {
        if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "insert.compound_part" | "load.compound_part"))
        {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::NewObject { object_type, .. } => {
                object_type.name.as_ref() == "Quaternion"
            }
            SemanticExpressionKind::Call {
                display_name,
                method,
                ..
            } => {
                display_name.as_ref() == "op_Multiply"
                    && matches!(&expression.ty, TypeConstraint::Unknown { .. })
                    && method
                        .as_ref()
                        .is_some_and(|m| m.declaring_type.name.as_ref() == "Quaternion")
            }
            _ => {
                matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Quaternion")
            }
        }
    }

    fn is_lane_noise(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "insert.compound_part" | "load.compound_part"))
    }

    /// NEON 积会同时长出 `a*b` 和 `b*a`，再把两路乘在一起。源码只有一次 `a * b`。
    fn try_commuting_product(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let (
            SemanticExpressionKind::Call {
                display_name: dl,
                arguments: al,
                ..
            },
            SemanticExpressionKind::Call {
                display_name: dr,
                arguments: ar,
                ..
            },
        ) = (&left.kind, &right.kind)
        else {
            return None;
        };
        if dl.as_ref() != "op_Multiply"
            || dr.as_ref() != "op_Multiply"
            || al.len() != 2
            || ar.len() != 2
        {
            return None;
        }
        let (left_first, left_second) = (Arc::new(al[0].clone()), Arc::new(al[1].clone()));
        let (right_first, right_second) = (Arc::new(ar[0].clone()), Arc::new(ar[1].clone()));
        if !Self::is_quaternion_value(&left_first)
            || !Self::is_quaternion_value(&left_second)
            || !Self::same(&left_first, &right_second)
            || !Self::same(&left_second, &right_first)
        {
            return None;
        }
        Some(left.clone())
    }

    /// ARM64 把整颗四元数和它的 `.x` 叠在同一枚标量视图上：都还是那颗四元数，不是一次减法。
    fn try_scalar_overlay(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "insert.compound_part"
            && arguments.len() == 3
            && SemanticConstants::try_int64(&arguments[1]) == Some(3)
            && let Some(inserted) = Self::quaternion_of_repeated_x(
                &Arc::new(arguments[0].clone()),
                definitions,
                rewritten_locals,
            )
        {
            return Some(inserted);
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "-" | "-f" | "fsub" | "sub") {
            return None;
        }
        let peeled_left = Self::peel(left, definitions, rewritten_locals);
        let peeled_right = Self::peel(right, definitions, rewritten_locals);

        if let Some(right_quaternion) = Self::is_x_of(&peeled_right, definitions, rewritten_locals)
            && Self::is_quaternion_value(&right_quaternion)
            && Self::same(&peeled_left, &right_quaternion)
        {
            return Some(right_quaternion);
        }

        if let (Some(left_quaternion), Some(other)) = (
            Self::is_x_of(&peeled_left, definitions, rewritten_locals),
            Self::is_x_of(&peeled_right, definitions, rewritten_locals),
        ) && let Some(commuting) = Self::try_commuting_product(&left_quaternion, &other)
        {
            return Some(commuting);
        }

        if depth < 8
            && let Some(overlay) =
                Self::try_scalar_overlay(&peeled_left, definitions, rewritten_locals, depth + 1)
            && let Some(overlay_x) = Self::is_x_of(&peeled_right, definitions, rewritten_locals)
            && Self::same(&overlay, &overlay_x)
        {
            return Some(overlay);
        }
        None
    }

    fn quaternion_of_repeated_x(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut found: Option<Arc<SemanticExpression>> = None;
        Self::walk_repeated_x(expression, definitions, rewritten_locals, &mut found)
            .then(|| found.unwrap())
    }

    fn walk_repeated_x(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
        found: &mut Option<Arc<SemanticExpression>>,
    ) -> bool {
        let current = Self::peel(expression, definitions, rewritten_locals);
        if let Some(quaternion) = Self::is_x_of(&current, definitions, rewritten_locals) {
            match found {
                None => {
                    *found = Some(quaternion);
                    return true;
                }
                Some(existing) => return Self::same(existing, &quaternion),
            }
        }
        matches!(&current.kind, SemanticExpressionKind::Binary { operator, left, right, .. }
            if matches!(operator.as_ref(), "+" | "+f" | "fadd" | "add")
                && Self::walk_repeated_x(left, definitions, rewritten_locals, found)
                && Self::walk_repeated_x(right, definitions, rewritten_locals, found))
    }

    fn is_x_of(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let current = Self::peel(expression, definitions, rewritten_locals);
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(owner),
            ..
        } = &current.kind
            && key.name.as_ref() == "x"
            && Self::is_quaternion_value(&Self::peel(owner, definitions, rewritten_locals))
        {
            return Some(Self::peel(owner, definitions, rewritten_locals));
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
        {
            let inner = Self::peel(
                &Arc::new(arguments[0].clone()),
                definitions,
                rewritten_locals,
            );
            if Self::is_quaternion_value(&inner) {
                return Some(inner);
            }
        }
        None
    }

    /// 源码不会把四元数乘法写成一条丢掉结果的语句。
    fn is_unused_product(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Expression { value }
            if matches!(&value.kind, SemanticExpressionKind::Call { display_name, .. } if display_name.as_ref() == "op_Multiply"))
    }

    /// NEON 积收成 `a * b` 之后，操作数上还会挂着 insert/lane。那是同一颗四元数，不是又一次乘法。
    fn strip_lane_noise(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        rewritten_locals: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = Self::peel(expression, definitions, rewritten_locals);
        let mut stripped = false;
        for _depth in 0..4 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            else {
                return if stripped || Self::is_lane_noise(&current) {
                    current
                } else {
                    expression.clone()
                };
            };
            if name.as_ref() != "insert.compound_part" || arguments.is_empty() {
                return if stripped || Self::is_lane_noise(&current) {
                    current
                } else {
                    expression.clone()
                };
            }
            let mut found: Option<Arc<SemanticExpression>> = None;
            for argument in arguments.iter() {
                if SemanticConstants::try_int64(argument).is_some() {
                    continue;
                }
                let peeled = Self::peel(&Arc::new(argument.clone()), definitions, rewritten_locals);
                if !Self::is_quaternion_value(&peeled) {
                    continue;
                }
                found = Some(peeled);
                break;
            }
            let Some(found) = found else {
                return current;
            };
            current = found;
            stripped = true;
        }
        if stripped || Self::is_lane_noise(&current) {
            current
        } else {
            expression.clone()
        }
    }

    /// 向量积的根是 shuffle / 向量算术，或两侧都已经是向量的加减乘。
    fn is_vector_product_root(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                Self::is_shuffle_mnemonic(name) || Self::is_neon_arith(name)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(
                operator.as_ref(),
                "*" | "mul"
                    | "fmul"
                    | "*f"
                    | "+"
                    | "add"
                    | "fadd"
                    | "+f"
                    | "-"
                    | "sub"
                    | "fsub"
                    | "-f"
            ) =>
            {
                Self::is_vector_product_root(left) && Self::is_vector_product_root(right)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "-" | "neg" | "fneg") => {
                Self::is_vector_product_root(operand)
            }
            SemanticExpressionKind::Call { display_name, .. } => {
                display_name.as_ref() == "op_Multiply"
            }
            _ => Self::is_quaternion_value(expression),
        }
    }

    fn is_neon_permute(name: &str) -> bool {
        matches!(
            name,
            "insert.compound_part" | "load.compound_part" | "load.compound"
        ) || Self::is_shuffle_mnemonic(name)
    }

    fn is_neon_arith(name: &str) -> bool {
        matches!(
            name,
            "arm64.fmul"
                | "arm64.fadd"
                | "arm64.fsub"
                | "arm64.fmla"
                | "arm64.fmls"
                | "arm64.mul"
                | "arm64.add"
                | "arm64.sub"
        )
    }

    fn is_shuffle_mnemonic(name: &str) -> bool {
        matches!(
            name,
            "arm64.zip1"
                | "arm64.zip2"
                | "arm64.uzp1"
                | "arm64.uzp2"
                | "arm64.ext"
                | "arm64.trn1"
                | "arm64.trn2"
                | "arm64.rev64"
                | "arm64.dup"
                | "arm64.ins"
        )
    }

    fn multiply(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        template: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let ty = if matches!(&template.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Quaternion")
        {
            template.ty.clone()
        } else {
            TypeConstraint::ManagedValue {
                ty: quaternion_type(),
                evidence: template.evidence.clone(),
            }
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(quaternion_type(), "op_Multiply")),
                display_name: Arc::from("op_Multiply"),
                receiver: None,
                arguments: Arc::from([(**left).clone(), (**right).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from([left.ty.clone(), right.ty.clone()]),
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
            evidence: template.evidence.clone(),
        })
    }

    fn try_receivers(
        components: &[Vec<Term>],
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let mut receivers: Vec<Arc<SemanticExpression>> = Vec::new();
        for terms in components {
            for term in terms {
                Self::add_receiver(&mut receivers, &term.left_receiver);
                Self::add_receiver(&mut receivers, &term.right_receiver);
            }
        }
        if receivers.len() != 2 {
            return None;
        }
        if Self::matches(components, &receivers[0], &receivers[1]) {
            Some((receivers[0].clone(), receivers[1].clone()))
        } else if Self::matches(components, &receivers[1], &receivers[0]) {
            Some((receivers[1].clone(), receivers[0].clone()))
        } else {
            None
        }
    }

    fn add_receiver(
        receivers: &mut Vec<Arc<SemanticExpression>>,
        receiver: &Arc<SemanticExpression>,
    ) {
        if receivers
            .iter()
            .any(|existing| Self::same(existing, receiver))
        {
            return;
        }
        receivers.push(receiver.clone());
    }

    fn matches(
        components: &[Vec<Term>],
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> bool {
        for index in 0..4 {
            let mut seen: HashSet<String> = HashSet::new();
            for term in &components[index] {
                let Some(code) = Self::try_encode(term, left, right) else {
                    return false;
                };
                if !seen.insert(code) {
                    return false;
                }
            }
            let expected: HashSet<&str> = EXPECTED[index].iter().copied().collect();
            if seen.len() != 4
                || seen.iter().map(|s| s.as_str()).collect::<HashSet<_>>() != expected
            {
                return false;
            }
        }
        true
    }

    fn try_encode(
        term: &Term,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> Option<String> {
        let sign = if term.sign > 0 { "+" } else { "-" };
        if Self::same(&term.left_receiver, left) && Self::same(&term.right_receiver, right) {
            return Some(format!(
                "{}{}{}",
                sign, term.left_component, term.right_component
            ));
        }
        if Self::same(&term.left_receiver, right) && Self::same(&term.right_receiver, left) {
            return Some(format!(
                "{}{}{}",
                sign, term.right_component, term.left_component
            ));
        }
        None
    }

    fn try_terms(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        sign: i32,
        terms: &mut Vec<Term>,
    ) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && Self::is_add_op(operator)
        {
            return Self::try_terms(left, definitions, sign, terms)
                && Self::try_terms(right, definitions, sign, terms);
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && Self::is_sub_op(operator)
        {
            return Self::try_terms(left, definitions, sign, terms)
                && Self::try_terms(right, definitions, -sign, terms);
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
            && matches!(operator.as_ref(), "-" | "neg" | "fneg")
        {
            return Self::try_terms(operand, definitions, -sign, terms);
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && Self::is_mul_op(operator)
            && let Some((left_name, left_receiver)) = Self::try_component(left, definitions)
            && let Some((right_name, right_receiver)) = Self::try_component(right, definitions)
        {
            terms.push(Term {
                sign,
                left_component: left_name,
                left_receiver,
                right_component: right_name,
                right_receiver,
            });
            return true;
        }
        false
    }

    fn try_component(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(String, Arc<SemanticExpression>)> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &derefed.kind
        else {
            return None;
        };
        if !matches!(key.name.as_ref(), "x" | "y" | "z" | "w")
            || !Self::is_quaternion_component(&derefed)
        {
            return None;
        }
        Some((key.name.to_string(), receiver.clone()))
    }

    fn is_quaternion_component(field: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Field { key, receiver, .. } = &field.kind else {
            return false;
        };
        key.declaring_type.name.as_ref() == "Quaternion"
            || receiver
                .as_ref()
                .is_some_and(|receiver| matches!(&receiver.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Quaternion"))
    }

    fn same(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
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
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: aa,
                    index: ia,
                    second: sa,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: ab,
                    index: ib,
                    second: sb,
                    ..
                },
            ) => {
                Self::same(aa, ab)
                    && Self::same(ia, ib)
                    && match (sa, sb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Binary {
                    operator: oa,
                    left: la,
                    right: ra,
                },
                SemanticExpressionKind::Binary {
                    operator: ob,
                    left: lb,
                    right: rb,
                },
            ) => oa == ob && Self::same(la, lb) && Self::same(ra, rb),
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Call {
                    display_name: da,
                    receiver: ra,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: db,
                    receiver: rb,
                    arguments: ab,
                    ..
                },
            ) => {
                da == db
                    && aa.len() == ab.len()
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
                    && aa
                        .iter()
                        .zip(ab.iter())
                        .all(|(a, b)| Self::same(&Arc::new(a.clone()), &Arc::new(b.clone())))
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: na,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: nb,
                    arguments: ab,
                    ..
                },
            ) => {
                na == nb
                    && aa.len() == ab.len()
                    && aa
                        .iter()
                        .zip(ab.iter())
                        .all(|(a, b)| Self::same(&Arc::new(a.clone()), &Arc::new(b.clone())))
            }
            _ => false,
        }
    }

    fn is_add_op(operator: &str) -> bool {
        matches!(operator, "+" | "add" | "fadd" | "+f")
    }

    fn is_sub_op(operator: &str) -> bool {
        matches!(operator, "-" | "sub" | "fsub" | "-f")
    }

    fn is_mul_op(operator: &str) -> bool {
        matches!(operator, "*" | "mul" | "fmul" | "*f")
    }
}
