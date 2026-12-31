//! Port of `Khymics.Decompiler/Structuring/StructuredOverwrittenStorePass.cs` (275 lines):
//! 紧接着就被整颗盖掉的字段写：`keys[0].m_OutWeight = keyframe.m_OutWeight; keys[0] = keyframe;`、`slotPos.z = pos.z; slotPos = pos;`。
//! clang 用两次重叠的写拷贝值类型（28 字节的 Keyframe 是两次 16 字节，Vector3 是 8 + 4 字节），语义层把其中一次认成整颗拷贝、
//! 另一次落成单个字段写并排在前面——这一句读不到：下一句把包含它的值类型存储整颗重写了。留着不光多一句，
//! 写的是私有字段时（Keyframe.m_OutWeight）还编不过（CS0122；trench、colordots 的 LeanTween / Tween 曲线表一处几十句）。
//!
//! 判据全按 C# 语义：后一句的目标是前一句的目标本身或它的某个外层，中间每一层都是值类型（引用类型的话前一句改的是旧对象，不能删），
//! 目标的地址里没有调用；后一句的值不读这条访问链上的任何字段（C# 的字段互不重叠）、不读目标所在的局部，
//! 也没有调用（Unity 数学类型的纯函数与构造除外）；前一句的值不会抛；后一句的值不会抛，或者目标的地址本身不会抛——
//! 异常只可能出在两句共用的那个地址上，删掉前一句看不出差别。
//!
//! NOTE(port): C# `RewriteBlock` 结尾以 `ReferenceEquals` 逐句判「无变化」并原样返回原块；
//! Rust 值语义下以结构相等判（树值相等即原子树等价），`MapChildren` 的恒新建面与此一致。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::FieldKey;

use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;
use crate::semantics::semantic_substitution::SemanticSubstitution;
use crate::semantics::semantic_value_stability::SemanticValueStability;

use super::structured_ast::StructuredStatement;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredOverwrittenStorePass : IStructuredResugaringPass`。
pub struct StructuredOverwrittenStorePass;

impl Default for StructuredOverwrittenStorePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredOverwrittenStorePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredOverwrittenStorePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body, context.field_lookup.as_deref()))
    }
}

impl StructuredOverwrittenStorePass {
    fn rewrite_block(
        block: &StructuredStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: block_statements,
            ..
        } = block
        else {
            return block.clone();
        };
        let lookup_ref = lookup;
        let statements: Vec<StructuredStatement> = block_statements
            .iter()
            .map(|statement| {
                StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                    Self::rewrite_block(child, lookup_ref)
                })
            })
            .collect();
        // 从后往前：删掉一句之后再前一句就紧挨着整颗写了（`keys[2].a = …; keys[2].b = …; keys[2] = k;`），
        // 且允许跨过同一值类型根上纯且不相交的兄弟字段写（如 `b.extents = default; b.center = c; b.extents = e;`）。
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for index in (0..statements.len()).rev() {
            let mut dropped = false;
            for later in (0..output.len()).rev() {
                if Self::overwritten(&statements[index], &output[later]) {
                    dropped = true;
                    break;
                }

                if !Self::can_scan_past(&statements[index], &output[later], lookup) {
                    break;
                }
            }

            if dropped {
                continue;
            }

            output.push(statements[index].clone());
        }

        output.reverse();
        // C# 以 ReferenceEquals 逐句比原块；Rust 按值相等判（见文件头 NOTE）。
        if output.len() == block_statements.len()
            && output
                .iter()
                .zip(block_statements.iter())
                .all(|(mine, original)| mine == original)
        {
            block.clone()
        } else {
            StructuredStatementFactory::block(output)
        }
    }

    fn try_store(
        statement: &StructuredStatement,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        if let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        {
            return Some((Self::unwrap_backing(target), (**value).clone()));
        }
        if let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Expression { value },
                    ..
                },
            ..
        } = statement
        {
            let SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Setter,
                inlined_field: Some(setter_field),
                receiver: Some(setter_receiver),
                arguments,
                ..
            } = &value.kind
            else {
                return None;
            };
            if arguments.len() != 1 {
                return None;
            }
            let setter_value = &arguments[0];
            let target = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: setter_field.clone(),
                    receiver: Some(Arc::new(Self::unwrap_backing(setter_receiver))),
                    is_static: false,
                },
                ty: setter_value.ty.clone(),
                evidence: value.evidence.clone(),
            };
            return Some((target, setter_value.clone()));
        }
        None
    }

    fn unwrap_backing(expression: &SemanticExpression) -> SemanticExpression {
        if let SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            inlined_field: Some(field),
            receiver: Some(receiver),
            ..
        } = &expression.kind
        {
            SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.clone(),
                    receiver: Some(Arc::new(Self::unwrap_backing(receiver))),
                    is_static: false,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }
        } else {
            expression.clone()
        }
    }

    fn overwritten(first: &StructuredStatement, second: &StructuredStatement) -> bool {
        let Some((written, stored)) = Self::try_store(first) else {
            return false;
        };
        let Some((whole, value)) = Self::try_store(second) else {
            return false;
        };
        let Some(path) = Self::path(&written, &whole, &value) else {
            return false;
        };
        SemanticSubstitution::cannot_throw(&stored)
            && (SemanticSubstitution::cannot_throw(&value)
                || SemanticSubstitution::cannot_throw(&whole))
            && Self::independent(&value, &path, &whole)
    }

    /// 夹在前后两次同位写之间的语句不会观测前一次写、不会改写目标地址、也不会抛异常时，可安全跨过它继续向前找覆写。
    /// 仅放行：向同一值类型接收者的不相交兄弟字段写入（且非显式布局同偏移联合字段），或向目标地址无关的局部写入。
    fn can_scan_past(
        first: &StructuredStatement,
        between: &StructuredStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let Some((written, stored)) = Self::try_store(first) else {
            return false;
        };
        if !SemanticSubstitution::cannot_throw(&stored) {
            return false;
        }
        let Some((mid_target, mid_value)) = Self::try_store(between) else {
            return false;
        };
        if !SemanticSubstitution::cannot_throw(&mid_value)
            || !SemanticSubstitution::cannot_throw(&mid_target)
        {
            return false;
        }

        // 中间语句的值绝不能读到前一次写的位置，也不能触发有副作用的调用。
        let mut written_fields: Vec<FieldKey> = Vec::new();
        let mut cursor: &SemanticExpression = &written;
        loop {
            let SemanticExpressionKind::Field { key, receiver, .. } = &cursor.kind else {
                break;
            };
            written_fields.push(key.clone());
            match receiver {
                Some(inner) => cursor = inner,
                None => break,
            }
        }

        if !Self::independent(&mid_value, &written_fields, &written) {
            return false;
        }

        if let SemanticExpressionKind::Local { id: mid_id, .. } = &mid_target.kind {
            return !SemanticExpressionWalk::all(Some(&Arc::new(written.clone())))
                .iter()
                .any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == *mid_id)
                });
        }

        if let SemanticExpressionKind::Parameter {
            index: mid_index, ..
        } = &mid_target.kind
        {
            return !SemanticExpressionWalk::all(Some(&Arc::new(written.clone())))
                .iter()
                .any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Parameter { index, .. } if *index == *mid_index)
                });
        }

        if let SemanticExpressionKind::Field {
            key: w_key,
            is_static: false,
            receiver: Some(w_receiver),
        } = &written.kind
            && let SemanticExpressionKind::Field {
                key: m_key,
                is_static: false,
                receiver: Some(m_receiver),
            } = &mid_target.kind
            && Self::same_location(w_receiver, m_receiver)
            && w_key.name != m_key.name
        {
            // 显式布局联合体（任意字节区间重叠的不同字段，如 offset 0 的 int 与 offset 2 的 short）不得视作不相交。
            if let Some(lookup) = lookup
                && let TypeConstraint::ManagedValue { ty: owner_type, .. } = &w_receiver.ty
                && SemanticValueStability::fields_overlap_explicitly(
                    w_key, m_key, lookup, owner_type,
                )
            {
                return false;
            }

            return true;
        }

        false
    }

    /// 前一句的目标顺着值类型字段往外走到后一句的目标，这一段上的字段键（目标相同就是空的一段）。
    /// 后一句的目标不是它本身或外层、或中间某一层不是值类型时为 None。被整颗写的那一层（后一句的目标本身）
    /// 定型不全时（数组元素 `keys[0]` 常停在 Unknown）看写进去的值：值是值类型，那处存储就是值类型。
    fn path(
        written: &SemanticExpression,
        whole: &SemanticExpression,
        value: &SemanticExpression,
    ) -> Option<Vec<FieldKey>> {
        let mut path: Vec<FieldKey> = Vec::new();
        let mut current: &SemanticExpression = written;
        loop {
            if Self::same_location(current, whole) {
                return Some(path);
            }

            let SemanticExpressionKind::Field {
                key,
                is_static: false,
                receiver: Some(receiver),
            } = &current.kind
            else {
                return None;
            };
            if !(matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                || (matches!(value.ty, TypeConstraint::ManagedValue { .. })
                    && Self::same_location(receiver, whole)))
            {
                return None;
            }

            path.push(key.clone());
            current = receiver;
        }
    }

    /// 两个地址是不是同一处存储：局部 / 形参按编号，字段按名字与接收者，数组元素按数组与各维下标，下标运算按运算符与两侧；整数常量按数值比
    /// （同一个下标 0 一处是 Int32、一处是 Int64——两次存储各自的立即数）。地址里有调用（两句各调一次）就不认。
    fn same_location(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let unwrapped_left = Self::unwrap_backing(left);
        let unwrapped_right = Self::unwrap_backing(right);
        match (&unwrapped_left.kind, &unwrapped_right.kind) {
            (
                SemanticExpressionKind::Local { id: first_id, .. },
                SemanticExpressionKind::Local { id: second_id, .. },
            ) => first_id == second_id,
            (
                SemanticExpressionKind::Parameter {
                    index: first_index, ..
                },
                SemanticExpressionKind::Parameter {
                    index: second_index,
                    ..
                },
            ) => first_index == second_index,
            (
                SemanticExpressionKind::Constant {
                    value: first_value, ..
                },
                SemanticExpressionKind::Constant {
                    value: second_value,
                    ..
                },
            ) => match (
                SemanticConstants::try_int64_value(first_value),
                SemanticConstants::try_int64_value(second_value),
            ) {
                (Some(a), Some(b)) => a == b,
                _ => first_value == second_value,
            },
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
                first_key.name == second_key.name
                    && first_static == second_static
                    && match (first_receiver, second_receiver) {
                        (None, None) => true,
                        (Some(first_inner), Some(second_inner)) => {
                            Self::same_location(first_inner, second_inner)
                        }
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: first_array,
                    index: first_index,
                    second: first_second,
                    extra_indices: first_extra,
                },
                SemanticExpressionKind::ArrayElement {
                    array: second_array,
                    index: second_index,
                    second: second_second,
                    extra_indices: second_extra,
                },
            ) => {
                Self::same_location(first_array, second_array)
                    && Self::same_location(first_index, second_index)
                    && match (first_second, second_second) {
                        (None, None) => true,
                        (Some(first_column), Some(second_column)) => {
                            Self::same_location(first_column, second_column)
                        }
                        _ => false,
                    }
                    && if first_extra.is_empty() {
                        second_extra.is_empty()
                    } else {
                        !second_extra.is_empty()
                            && first_extra.len() == second_extra.len()
                            && first_extra
                                .iter()
                                .zip(second_extra.iter())
                                .all(|(a, b)| Self::same_location(a, b))
                    }
            }
            (
                SemanticExpressionKind::Binary {
                    operator: first_operator,
                    left: first_left,
                    right: first_right,
                },
                SemanticExpressionKind::Binary {
                    operator: second_operator,
                    left: second_left,
                    right: second_right,
                },
            ) => {
                first_operator == second_operator
                    && Self::same_location(first_left, second_left)
                    && Self::same_location(first_right, second_right)
            }
            (
                SemanticExpressionKind::Unary {
                    operator: first_operator,
                    operand: first_operand,
                },
                SemanticExpressionKind::Unary {
                    operator: second_operator,
                    operand: second_operand,
                },
            ) => {
                first_operator == second_operator
                    && Self::same_location(first_operand, second_operand)
            }
            _ => false,
        }
    }

    /// 后一句的值读不到前一句写的那处：不读访问链上的字段（按字段名比，宁可多拒）、不读目标所在的局部，没有会读内存的调用。
    /// 数组元素的读不用管：它碰不到局部与字段；目标本身是数组元素时地址会抛，后一句的值就得不会抛，读数组元素已经过不了这一关。
    fn independent(
        value: &SemanticExpression,
        path: &[FieldKey],
        whole: &SemanticExpression,
    ) -> bool {
        let root = Self::root(whole);
        let mut written: HashSet<Arc<str>> = path.iter().map(|key| key.name.clone()).collect();
        if let SemanticExpressionKind::Field { key, .. } = &whole.kind {
            written.insert(key.name.clone());
        }

        SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Field { key, .. } => !written.contains(&key.name),
                SemanticExpressionKind::Local { id, .. } => {
                    !(matches!(&root.kind, SemanticExpressionKind::Local { id: root_id, .. } if *root_id == *id)
                        && (matches!(whole.kind, SemanticExpressionKind::Local { .. })
                            || !matches!(root.ty, TypeConstraint::ManagedReference { .. })))
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    !(matches!(&root.kind, SemanticExpressionKind::Parameter { index: root_index, .. } if *root_index == *index)
                        && (matches!(whole.kind, SemanticExpressionKind::Parameter { .. })
                            || !matches!(root.ty, TypeConstraint::ManagedReference { .. })))
                }
                SemanticExpressionKind::Call { .. } => KnownPureCalls::is_pure(node),
                SemanticExpressionKind::NewObject { .. } => {
                    KnownPureCalls::is_pure_new_object(node)
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    SemanticSubstitution::is_select(name)
                }
                SemanticExpressionKind::Dereference { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::StackAlloc { .. } => false,
                _ => true,
            })
    }

    /// 字段链底下的那颗（数组元素就是元素本身：读数组引用看不到元素里的写）。
    fn root(target: &SemanticExpression) -> SemanticExpression {
        match &target.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::root(receiver),
            _ => target.clone(),
        }
    }
}
