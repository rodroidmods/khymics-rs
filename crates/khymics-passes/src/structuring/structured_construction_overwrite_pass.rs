//! Port of `Khymics.Decompiler/Structuring/StructuredConstructionOverwritePass.cs`
//! (263 lines): 整颗赋值后面紧跟着又改写它的一个字段，合并回去。
//!
//! - `T = new Vector3(a, b, c); T.z = d;` → `T = new Vector3(a, b, d);`
//! - `T = E; T.f = E.f;` → `T = E;`：把刚抄进去的值再抄一遍。
//! - Unity 向量隐式拓宽后尾部分量清零（`target.z = 0f`）直接吸收。
//!
//! NOTE(port): C# `context.FieldLookup as ITrivialConstructorLookup` 在 Rust 无 downcast，
//! 落为 `with_lookups` 槽位（默认 `None`，同文件 10 口径）。C# `ReferenceEquals` 判变
//! 以结构等价判（终局树相同）。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::ITrivialConstructorLookup;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredConstructionOverwritePass : IStructuredResugaringPass`。
pub struct StructuredConstructionOverwritePass {
    /// 见文件头 NOTE(port)：平凡构造器查找面槽位（默认 `None`）。
    constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
}

impl Default for StructuredConstructionOverwritePass {
    fn default() -> Self {
        Self { constructors: None }
    }
}

struct Runner<'a> {
    constructors: Option<&'a dyn ITrivialConstructorLookup>,
}

impl StructuredConstructionOverwritePass {
    pub fn new() -> Self {
        Self::default()
    }

    /// NOTE(port): 槽位接线面（C# 无对应构造——C# 经 `context.FieldLookup` 向下转型）。
    pub fn with_lookups(
        constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    ) -> Self {
        Self { constructors }
    }

    fn rewrite_core(
        &self,
        body: StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let constructors_face = self
            .constructors
            .clone()
            .or_else(|| context.trivial_constructors.clone());
        let constructors: Option<&dyn ITrivialConstructorLookup> = constructors_face
            .as_ref()
            .map(|lookup| lookup.as_ref() as &dyn ITrivialConstructorLookup);
        Runner { constructors }.block(&body)
    }
}

impl<'a> Runner<'a> {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence: block_evidence,
        } = block
        else {
            return self.statement(block);
        };
        let original: Vec<StructuredStatement> = statements.iter().cloned().collect();
        let mut mapped: Vec<StructuredStatement> =
            original.iter().map(|item| self.statement(item)).collect();
        let mut changed = mapped
            .iter()
            .zip(original.iter())
            .any(|(now, then)| now != then);

        let mut index = 0usize;
        while index < mapped.len() {
            let StructuredStatement::Semantic { statement, .. } = &mapped[index] else {
                index += 1;
                continue;
            };
            if !matches!(statement.kind, SemanticStatementKind::Assign { .. }) {
                index += 1;
                continue;
            }
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                unreachable!()
            };
            if !matches!(target.ty, TypeConstraint::ManagedValue { .. })
                || !Self::is_pure_target(target)
            {
                index += 1;
                continue;
            }
            let mut whole: SemanticStatement = statement.clone();
            loop {
                let Some(next) = Self::next_visible(&mapped, index) else {
                    break;
                };
                let StructuredStatement::Semantic {
                    statement: next_sem,
                    ..
                } = &mapped[next]
                else {
                    break;
                };
                let SemanticStatementKind::Assign {
                    target: field_target,
                    value,
                } = &next_sem.kind
                else {
                    break;
                };
                let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } = &field_target.kind
                else {
                    break;
                };
                let SemanticStatementKind::Assign {
                    target: whole_target,
                    ..
                } = &whole.kind
                else {
                    break;
                };
                if !Self::same_location(receiver, whole_target) {
                    break;
                }
                let Some(merged) = self.merge(&whole, &field_target, value) else {
                    break;
                };
                if merged != whole {
                    whole = merged;
                    if let StructuredStatement::Semantic {
                        statement: slot, ..
                    } = &mut mapped[index]
                    {
                        *slot = whole.clone();
                    }
                }
                mapped.remove(next);
                changed = true;
            }
            index += 1;
        }

        if changed {
            StructuredStatement::Block {
                statements: Arc::from(mapped),
                evidence: block_evidence.clone(),
            }
        } else {
            block.clone()
        }
    }

    fn statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.block(then)),
                otherwise: otherwise.as_ref().map(|item| Box::new(self.block(item))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                condition,
                body,
                evidence,
            } => StructuredStatement::DoWhile {
                condition: condition.clone(),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
                typed_item: typed_item.clone(),
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(self.block(body)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect(),
                default: Box::new(self.block(default)),
                evidence: evidence.clone(),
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
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    /// 并好的整颗赋值；只是重复写同一个值时原样返回 `whole`；合不了为 `None`。
    fn merge(
        &self,
        whole: &SemanticStatement,
        field: &SemanticExpression,
        value: &SemanticExpression,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Assign {
            target: whole_target,
            value: whole_value,
        } = &whole.kind
        else {
            return None;
        };
        let field_name = match &field.kind {
            SemanticExpressionKind::Field { key, .. } => key.name.clone(),
            _ => return None,
        };

        // `T = E; T.f = E.f`：再抄一遍。
        if let SemanticExpressionKind::Field {
            key: copied_key,
            receiver: Some(source),
            is_static: false,
        } = &value.kind
            && copied_key.name == field_name
            && Self::same_location(source, whole_value)
            && Self::is_pure(whole_value)
        {
            return Some(whole.clone());
        }

        // Unity 向量隐式拓宽转换在尾部分量自动清零，紧随的零写直接吸收。
        if Self::is_zero_value(value)
            && let TypeConstraint::ManagedValue { ty: target_vec, .. } = &whole_target.ty
            && target_vec.namespace.as_ref() == "UnityEngine"
            && let TypeConstraint::ManagedValue { ty: source_vec, .. } = &whole_value.ty
            && source_vec.namespace.as_ref() == "UnityEngine"
            && ((source_vec.name.as_ref() == "Vector2"
                && target_vec.name.as_ref() == "Vector3"
                && field_name.as_ref() == "z")
                || (source_vec.name.as_ref() == "Vector2"
                    && target_vec.name.as_ref() == "Vector4"
                    && matches!(field_name.as_ref(), "z" | "w"))
                || (source_vec.name.as_ref() == "Vector3"
                    && target_vec.name.as_ref() == "Vector4"
                    && field_name.as_ref() == "w"))
        {
            return Some(whole.clone());
        }

        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items: _,
        } = &whole_value.kind
        else {
            return None;
        };
        if !Self::is_pure(value) || Self::reads_storage_of(value, whole_target) {
            return None;
        }

        // 对象初始化器从零开始按顺序写成员：同名换掉值，没有就接在最后。
        if !members.is_empty() {
            if !arguments.iter().all(Self::is_pure) {
                return None;
            }
            let mut rewritten_members: Vec<_> = members.iter().cloned().collect();
            let mut rewritten_arguments: Vec<SemanticExpression> =
                arguments.iter().cloned().collect();
            let mut rewritten_parameter_types: Vec<TypeConstraint> =
                parameter_types.iter().cloned().collect();
            match rewritten_members
                .iter()
                .position(|member| member.name == field_name)
            {
                Some(position) => {
                    rewritten_arguments[position] = value.clone();
                }
                None => {
                    let SemanticExpressionKind::Field { key, .. } = &field.kind else {
                        return None;
                    };
                    rewritten_arguments.push(value.clone());
                    if !rewritten_parameter_types.is_empty() {
                        rewritten_parameter_types.push(field.ty.clone());
                    }
                    rewritten_members.push(key.clone());
                }
            }
            let mut merged = whole.clone();
            if let SemanticStatementKind::Assign { value: slot, .. } = &mut merged.kind {
                let mut created = (**slot).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args,
                    parameter_types: params,
                    members: mems,
                    ..
                } = &mut created.kind
                {
                    *args = Arc::from(rewritten_arguments);
                    *params = Arc::from(rewritten_parameter_types);
                    *mems = Arc::from(rewritten_members);
                }
                *slot = Arc::new(created);
            }
            return Some(merged);
        }

        let assigned = self.constructors.and_then(|lookup| {
            lookup.trivial_constructor_fields(object_type, arguments.len() as i32)
        })?;
        if assigned.len() != arguments.len() {
            return None;
        }
        if !assigned.iter().any(|written| written.name == field_name) {
            return Self::is_zero_value(value).then(|| whole.clone());
        }
        let slots: Vec<usize> = assigned
            .iter()
            .enumerate()
            .filter(|(_, written)| written.name == field_name)
            .map(|(position, _)| position)
            .collect();
        if slots.len() != 1 {
            return None;
        }
        let slot = slots[0];
        if !arguments[slot..].iter().all(Self::is_pure) {
            return None;
        }
        let mut rewritten_arguments: Vec<SemanticExpression> = arguments.iter().cloned().collect();
        rewritten_arguments[slot] = value.clone();
        let mut merged = whole.clone();
        if let SemanticStatementKind::Assign {
            value: slot_value, ..
        } = &mut merged.kind
        {
            let mut created = (**slot_value).clone();
            if let SemanticExpressionKind::NewObject {
                arguments: args, ..
            } = &mut created.kind
            {
                *args = Arc::from(rewritten_arguments);
            }
            *slot_value = Arc::new(created);
        }
        Some(merged)
    }

    fn is_zero_value(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::Null | ConstValue::Bool(false),
                ..
            } => true,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(single),
                ..
            } => *single == 0.0 && !single.is_sign_negative(),
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(wide),
                ..
            } => *wide == 0.0 && !wide.is_sign_negative(),
            SemanticExpressionKind::Constant { value: inner, .. }
                if !matches!(
                    inner,
                    ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Str(_)
                ) =>
            {
                SemanticConstants::try_int64(value) == Some(0)
            }
            _ => false,
        }
    }

    /// 同一处存储：同一个局部 / 形参、同一个字段、同一种元素的数组元素。
    fn same_location(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: first, .. },
                SemanticExpressionKind::Local { id: second, .. },
            ) => first == second,
            (
                SemanticExpressionKind::Parameter { index: first, .. },
                SemanticExpressionKind::Parameter { index: second, .. },
            ) => first == second,
            (
                SemanticExpressionKind::Field {
                    key: first_key,
                    receiver: first_receiver,
                    is_static: first_static,
                },
                SemanticExpressionKind::Field {
                    key: second_key,
                    receiver: second_receiver,
                    is_static: second_static,
                },
            ) => {
                first_static == second_static
                    && first_key.name == second_key.name
                    && TypeKey::same_definition(
                        &first_key.declaring_type,
                        &second_key.declaring_type,
                    )
                    && (first_key.token.is_none()
                        || second_key.token.is_none()
                        || first_key.token == second_key.token)
                    && match (first_receiver, second_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_location(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: first_array,
                    index: first_index,
                    second: None,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: second_array,
                    index: second_index,
                    second: None,
                    ..
                },
            ) => {
                Self::same_location(first_array, second_array)
                    && StructuralEquality::equal_expression(first_index, second_index)
            }
            _ => StructuralEquality::equal_expression(left, right),
        }
    }

    fn next_visible(statements: &[StructuredStatement], index: usize) -> Option<usize> {
        (index + 1..statements.len())
            .find(|at| !StructuredContinuation::is_invisible(&statements[*at]))
    }

    /// 求值没有副作用、两次求值落到同一处的写入目标。
    fn is_pure_target(target: &SemanticExpression) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
                    || Self::is_pure_target(receiver)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                ..
            } => {
                Self::is_pure_target(array)
                    && matches!(
                        index.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Constant { .. }
                    )
            }
            _ => false,
        }
    }

    /// 新值读到 T 可能所在的存储。
    fn reads_storage_of(value: &SemanticExpression, target: &SemanticExpression) -> bool {
        let mut root_owned: SemanticExpression = target.clone();
        loop {
            match &root_owned.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(owner),
                    ..
                } if matches!(owner.ty, TypeConstraint::ManagedValue { .. }) => {
                    root_owned = (**owner).clone();
                }
                _ => break,
            }
        }
        CoreWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .any(|node| match (&node.kind, &root_owned.kind) {
                (
                    SemanticExpressionKind::Local { id: read, .. },
                    SemanticExpressionKind::Local { id: written, .. },
                ) => read == written,
                (
                    SemanticExpressionKind::Field { key: read_key, .. },
                    SemanticExpressionKind::Field {
                        key: written_key, ..
                    },
                ) => {
                    read_key.name == written_key.name
                        && TypeKey::same_definition(
                            &read_key.declaring_type,
                            &written_key.declaring_type,
                        )
                }
                (
                    SemanticExpressionKind::ArrayElement { .. },
                    SemanticExpressionKind::ArrayElement { .. },
                ) => TypeConstraintShape::same(Some(&node.ty), Some(&root_owned.ty)),
                _ => false,
            })
    }

    /// 没有副作用、可以挪动求值时刻的值。
    fn is_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_pure(receiver),
            },
            SemanticExpressionKind::Call { receiver, .. } => {
                InlinedAccessorPurity::is_pure_load(expression)
                    && receiver
                        .as_ref()
                        .is_some_and(|receiver| Self::is_pure(receiver))
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(operator.as_ref(), "as" | "cast") && Self::is_pure(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                    && Self::is_pure(left)
                    && Self::is_pure(right)
            }
            _ => false,
        }
    }
}

impl IStructuredResugaringPass for StructuredConstructionOverwritePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(self.rewrite_core(*body, context))
    }
}
