//! Port of `Khymics.Decompiler/Semantics/RegisterValueLocalTyping.cs`.
//!
//! 通用寄存器里整颗装着的小值类型。局部的每次赋值都是同一个按字段组成的值类型 T（体积不超过寄存器宽）的一颗值、0（default(T））
//! 或同型候选的拷贝，每次使用都是对它的切片，或者整颗交给 / 存进 / 返回成声明为 T 的地方、在它上面调 T 的方法时，定成 T，0 写成 default(T）。
//! 有一次赋值或使用认不出就不动；非严格 SSA、入口处可能未定义的局部不按定义定型。判据只用 ABI 与 metadata 布局。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::definition_coverage::DefinitionCoverage;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::value_image_decoding::ValueImageDecoding;

/// C# `record RegisterValueLocalTypingResult(SemanticMethod Method, int Retyped)`.
#[derive(Debug)]
pub struct RegisterValueLocalTypingResult {
    pub method: SemanticMethod,
    pub retyped: i32,
}

pub struct RegisterValueLocalTyping;

impl RegisterValueLocalTyping {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> RegisterValueLocalTypingResult {
        let Some(lookup) = lookup else {
            return RegisterValueLocalTypingResult { method, retyped: 0 };
        };
        let context = method.method.declaring_type.clone();

        let mut definitions: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        let mut widths: HashMap<i32, i32> = HashMap::new();
        let mut mixed: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let TypeConstraint::Integer { width, .. } = &target.ty else {
                    mixed.insert(*id);
                    continue;
                };
                if !matches!(width, 32 | 64) {
                    mixed.insert(*id);
                    continue;
                }
                definitions.entry(*id).or_default().push(value.clone());
                let entry = widths.entry(*id).or_insert(*width);
                *entry = (*entry).min(*width);
            }
        }
        if definitions.is_empty() {
            return RegisterValueLocalTypingResult { method, retyped: 0 };
        }

        // 乐观起点：每次赋值都是 0、某个值类型 T 的一颗值，或别的局部的拷贝。之后只删不加。
        let uncovered = DefinitionCoverage::uncovered(&method);
        let mut candidates: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
        for (id, values) in &definitions {
            if mixed.contains(id) || uncovered.contains(id) {
                continue;
            }
            let mut candidate_type: Option<TypeConstraint> = None;
            let mut held = true;
            for value in values {
                if Self::is_zero(value)
                    || matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if definitions.contains_key(source))
                {
                    continue;
                }
                match Self::image(&value.ty, widths[id], lookup, &context) {
                    Some(image)
                        if candidate_type.as_ref().is_none_or(|existing| {
                            TypeConstraintShape::same(Some(existing), Some(&image))
                        }) =>
                    {
                        candidate_type = Some(image);
                    }
                    _ => {
                        held = false;
                        break;
                    }
                }
            }
            if held {
                candidates.insert(*id, candidate_type);
            }
        }

        while !candidates.is_empty() {
            let mut changed = Self::propagate_copies(&definitions, &mut candidates);
            for stray in Self::strays(&method, &candidates) {
                if candidates.remove(&stray).is_some() {
                    changed = true;
                }
            }
            if changed {
                continue;
            }
            let untyped: Vec<i32> = candidates
                .iter()
                .filter(|(_, ty)| ty.is_none())
                .map(|(id, _)| *id)
                .collect();
            if untyped.is_empty() {
                break;
            }
            for id in untyped {
                candidates.remove(&id);
            }
        }

        if candidates.is_empty() {
            return RegisterValueLocalTypingResult { method, retyped: 0 };
        }

        let types: HashMap<i32, TypeConstraint> = candidates
            .into_iter()
            .map(|(id, ty)| (id, ty.expect("remaining candidates are typed")))
            .collect();
        let retyped = Cell::new(0i32);
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        if let SemanticStatementKind::Assign { target, value } = &statement.kind
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                            && let Some(ty) = types.get(id)
                            && Self::is_zero(value)
                        {
                            let mut new_target = (**target).clone();
                            new_target.ty = ty.clone();
                            return SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(new_target),
                                    value: Self::default_value(ty, &value.evidence),
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                        SemanticExpressionMap::map_statement(statement, &|expression| {
                            Self::retype(expression, &types, &retyped)
                        })
                    })
                    .collect();
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        RegisterValueLocalTypingResult {
            method: AccessPathFolding::with_blocks(&method, blocks),
            retyped: retyped.get(),
        }
    }

    fn retype(
        expression: Arc<SemanticExpression>,
        types: &HashMap<i32, TypeConstraint>,
        retyped: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(ty) = types.get(id)
        {
            retyped.set(retyped.get() + 1);
            return Arc::new(SemanticExpression {
                kind: expression.kind.clone(),
                ty: ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "==" | "!=")
        {
            // Nullable 的全零像是 null：与 0 比就是与 null 比。
            if let Some(left_type) = Self::held(left, types)
                && Self::is_zero(right)
            {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: left.clone(),
                        right: Arc::new(Self::zero(right, &left_type)),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            if let Some(right_type) = Self::held(right, types)
                && Self::is_zero(left)
            {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: Arc::new(Self::zero(left, &right_type)),
                        right: right.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        expression
    }

    /// 值类型 T 的一颗值能整颗装进这个宽度的通用寄存器：T 是按字段组成的结构体，体积不超过寄存器。
    fn image(
        ty: &TypeConstraint,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<TypeConstraint> {
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return None;
        };
        if !ValueImageDecoding::is_aggregate(key, lookup, Some(context)) {
            return None;
        }
        let size = lookup.unboxed_instance_size(key, Some(context))?;
        if size * 8 <= width {
            Some(ty.clone())
        } else {
            None
        }
    }

    /// 拷贝的源头也得是候选、T 一致；T 沿拷贝传给还没定型的候选。
    fn propagate_copies(
        definitions: &HashMap<i32, Vec<Arc<SemanticExpression>>>,
        candidates: &mut HashMap<i32, Option<TypeConstraint>>,
    ) -> bool {
        let mut changed = false;
        for (id, values) in definitions {
            for value in values {
                let Some(candidate_type) = candidates.get(id).cloned() else {
                    break;
                };
                let SemanticExpressionKind::Local { id: source, .. } = &value.kind else {
                    continue;
                };
                if !definitions.contains_key(source) {
                    continue;
                }
                if !candidates.contains_key(source)
                    || (candidate_type.is_some()
                        && candidates[source].is_some()
                        && !TypeConstraintShape::same(
                            Some(candidate_type.as_ref().unwrap()),
                            candidates[source].as_ref(),
                        ))
                {
                    candidates.remove(id);
                    changed = true;
                    break;
                }
                if candidate_type.is_none()
                    && let Some(copied) = candidates[source].clone()
                {
                    candidates.insert(*id, Some(copied));
                    changed = true;
                }
            }
        }
        changed
    }

    /// 以认不出的方式用到的候选。
    fn strays(
        method: &SemanticMethod,
        candidates: &HashMap<i32, Option<TypeConstraint>>,
    ) -> HashSet<i32> {
        let mut strays: HashSet<i32> = HashSet::new();
        fn visit(
            expression: &Arc<SemanticExpression>,
            parent: Option<&Arc<SemanticExpression>>,
            candidates: &HashMap<i32, Option<TypeConstraint>>,
            strays: &mut HashSet<i32>,
        ) {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && candidates.contains_key(id)
            {
                let candidate_type = candidates[id].clone();
                if parent.is_none_or(|parent| {
                    !RegisterValueLocalTyping::sliced(parent, *id, candidate_type.as_ref())
                }) {
                    strays.insert(*id);
                }
                return;
            }
            for child in SemanticExpressionWalk::children(expression) {
                visit(&child, Some(expression), candidates, strays);
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    // 拷进同型的候选，或已定成 T 的局部。
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                            && matches!(&value.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let copied_id = match &value.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        if candidates.contains_key(&copied_id) {
                            let copied_type = candidates[&copied_id].clone();
                            let target_id = match &target.kind {
                                SemanticExpressionKind::Local { id, .. } => Some(*id),
                                _ => None,
                            };
                            let bad = match target_id {
                                Some(target_id) => match candidates.get(&target_id) {
                                    Some(into) => {
                                        copied_type.is_some()
                                            && into.is_some()
                                            && !TypeConstraintShape::same(
                                                Some(copied_type.as_ref().unwrap()),
                                                into.as_ref(),
                                            )
                                    }
                                    None => !Self::declared(&target.ty, copied_type.as_ref()),
                                },
                                None => !Self::declared(&target.ty, copied_type.as_ref()),
                            };
                            if bad {
                                strays.insert(copied_id);
                            }
                            continue;
                        }
                        // 一般赋值：目标位置不是使用。
                        visit(value, None, candidates, &mut strays);
                    }
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        visit(value, None, candidates, &mut strays);
                    }
                    // 整颗存进声明为 T 的地方（字段、元素）。
                    SemanticStatementKind::Assign { target, value } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id)) =>
                    {
                        let stored_id = match &value.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        if !Self::declared(&target.ty, candidates[&stored_id].as_ref()) {
                            strays.insert(stored_id);
                        }
                        visit(target, None, candidates, &mut strays);
                    }
                    // 返回成 T。
                    SemanticStatementKind::Return { value: Some(value) } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id)) =>
                    {
                        let returned_id = match &value.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        if !Self::declared(&method.return_type, candidates[&returned_id].as_ref()) {
                            strays.insert(returned_id);
                        }
                    }
                    _ => {
                        for root in SemanticExpressionWalk::roots(statement) {
                            visit(&root, None, candidates, &mut strays);
                        }
                    }
                }
            }
        }
        strays
    }

    /// 候选在 `parent` 里的这次出现是切片，或整颗交给声明为 T 的形参、当 T 的方法的接收者。
    fn sliced(
        parent: &Arc<SemanticExpression>,
        id: i32,
        candidate_type: Option<&TypeConstraint>,
    ) -> bool {
        match &parent.kind {
            SemanticExpressionKind::Binary { operator, left, right }
                if matches!(operator.as_ref(), ">>u" | ">>") =>
            {
                matches!(&left.kind, SemanticExpressionKind::Local { id: shifted, .. } if *shifted == id)
                    && SemanticConstants::try_int64(right)
                        .is_some_and(|bits| bits > 0 && bits < 64 && bits % 8 == 0)
            }
            SemanticExpressionKind::Unary { operator, .. } => {
                matches!(operator.as_ref(), "truncate" | "zero_extend")
            }
            SemanticExpressionKind::Binary { operator, left, right } if operator.as_ref() == "&" => {
                Self::is_constant(left) != Self::is_constant(right)
            }
            // 只有 Nullable 能跟常数比（全零是 null，Nullable<bool> 的 value 是第二个字节）。
            SemanticExpressionKind::Binary { operator, left, right }
                if matches!(
                    operator.as_ref(),
                    "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
                ) =>
            {
                candidate_type.is_some_and(|ty| {
                    matches!(ty, TypeConstraint::ManagedValue { ty: key, .. } if Self::is_nullable(key))
                }) && Self::is_constant(left) != Self::is_constant(right)
            }
            SemanticExpressionKind::Call { receiver, method, arguments, parameter_types, .. } => {
                let Some(candidate) = candidate_type else {
                    return false;
                };
                let TypeConstraint::ManagedValue { ty: candidate_key, .. } = candidate else {
                    return false;
                };
                if let Some(SemanticExpressionKind::Local { id: receiver_id, .. }) =
                    receiver.as_ref().map(|r| &r.kind)
                    && *receiver_id == id
                {
                    return method
                        .as_ref()
                        .is_some_and(|m| TypeKey::same_definition(&m.declaring_type, candidate_key));
                }
                Self::passed_as_declared(arguments, parameter_types, id, candidate)
            }
            _ => false,
        }
    }

    fn passed_as_declared(
        arguments: &[SemanticExpression],
        parameter_types: &[TypeConstraint],
        id: i32,
        candidate: &TypeConstraint,
    ) -> bool {
        let mut found = false;
        for (index, argument) in arguments.iter().enumerate() {
            if matches!(&argument.kind, SemanticExpressionKind::Local { id: passed, .. } if *passed == id)
            {
                found = true;
                if index >= parameter_types.len()
                    || !Self::declared(&parameter_types[index], Some(candidate))
                {
                    return false;
                }
            }
        }
        found
    }

    fn declared(declared: &TypeConstraint, candidate: Option<&TypeConstraint>) -> bool {
        candidate.is_some_and(|candidate| {
            matches!(declared, TypeConstraint::ManagedValue { .. })
                && TypeConstraintShape::same(Some(declared), Some(candidate))
        })
    }

    fn held(
        expression: &Arc<SemanticExpression>,
        types: &HashMap<i32, TypeConstraint>,
    ) -> Option<TypeConstraint> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(ty) = types.get(id)
            && matches!(ty, TypeConstraint::ManagedValue { ty: key, .. } if Self::is_nullable(key))
        {
            Some(ty.clone())
        } else {
            None
        }
    }

    /// NOTE(port): `Emit.CSharpTypeRenderer.IsNullable` 的本地镜像（定义名 Nullable`1 / Nullable，System 命名空间）。
    fn is_nullable(type_key: &TypeKey) -> bool {
        matches!(type_key.name.as_ref(), "Nullable`1" | "Nullable")
            || (type_key.namespace.as_ref() == "System"
                && matches!(type_key.name.as_ref(), "Nullable`1" | "Nullable"))
    }

    fn zero(constant: &SemanticExpression, ty: &TypeConstraint) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(0),
                written_to_register: false,
            },
            ty: ty.clone(),
            evidence: constant.evidence.clone(),
        }
    }

    fn default_value(
        ty: &TypeConstraint,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("Default"),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
            ty: ty.clone(),
            evidence: evidence.clone(),
        })
    }

    fn is_constant(expression: &Arc<SemanticExpression>) -> bool {
        SemanticConstants::try_int64(expression).is_some()
    }

    fn is_zero(expression: &Arc<SemanticExpression>) -> bool {
        SemanticConstants::try_int64(expression).is_some_and(|value| value == 0)
    }
}
