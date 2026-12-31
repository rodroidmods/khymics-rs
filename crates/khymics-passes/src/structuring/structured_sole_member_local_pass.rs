//! Port of `Khymics.Decompiler/Structuring/StructuredSoleMemberLocalPass.cs` (113 lines):
//! 值类型局部每次出现都是读写同一个字段（或者清零）：这颗值其实只是那个字段的值，类型是帧上那格、或者寄存器被按整颗结构体定的型。
//! <list type="bullet">
//! <item>一格栈先后装过枚举和 int（装箱前的临时量），拆网之后这一张写的是 <c>t.value__ = arr.Length</c>。C# 写不了枚举的 <c>value__</c>。</item>
//! <item>q0 按整颗 Rect 定了型，<c>fdiv s0, s0, s1</c> 只算第一条 lane：<c>Rect r = default; r.x = safeArea.x / w; new Vector2(r.xMin, …)</c>。</item>
//! </list>
//! 局部定成字段的类型，<c>t.f</c> 写成局部本身，清零写成字段类型的零。存储只有这一个字段被碰过，别的字段写没写都没人读，换掉看不出差别。
//! 整颗读（当实参、赋给别处、取地址）一处就不动。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreMap, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::FieldKey;

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredSoleMemberLocalPass : IStructuredResugaringPass`。
pub struct StructuredSoleMemberLocalPass;

impl IStructuredResugaringPass for StructuredSoleMemberLocalPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_body(&body))
    }
}

struct MemberInfo {
    field: FieldKey,
    ty: TypeConstraint,
    count: i32,
}

impl StructuredSoleMemberLocalPass {
    /// C# `Rewrite` 本体。
    fn rewrite_body(body: &StructuredStatement) -> StructuredStatement {
        let mut members: HashMap<i32, MemberInfo> = HashMap::new();
        let mut mixed: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(body) {
            if let Some((local, field, ty)) = Self::member(&node) {
                let id = local_id_of(&local);
                if let Some(known) = members.get_mut(&id) {
                    if known.field.name != field.name {
                        mixed.insert(id);
                    }
                    known.count += 1;
                } else {
                    members.insert(
                        id,
                        MemberInfo {
                            field,
                            ty,
                            count: 1,
                        },
                    );
                }
            }
        }

        for id in &mixed {
            members.remove(id);
        }

        if members.is_empty() {
            return body.clone();
        }

        let written: RefCell<HashSet<i32>> = RefCell::new(HashSet::new());
        let zeroed: RefCell<HashMap<i32, i32>> = RefCell::new(HashMap::new());
        let scan = |statement: &SemanticStatement| -> SemanticStatement {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let Some((local, _, _)) = Self::member(target)
                    && members.contains_key(&local_id_of(&local))
                {
                    written.borrow_mut().insert(local_id_of(&local));
                } else if let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && members.contains_key(id)
                    && Self::is_zero(value)
                {
                    *zeroed.borrow_mut().entry(*id).or_insert(0) += 1;
                }
            }
            statement.clone()
        };
        StructuredExpressionMap::map_block(body, &|node| node, Some(&scan));

        let written = written.into_inner();
        let zeroed = zeroed.into_inner();
        let counts = StructuredExpressionWalk::count_locals(body);
        let scalars: HashSet<i32> = members
            .keys()
            .copied()
            .filter(|id| {
                written.contains(id)
                    && counts.get(id).copied().unwrap_or(0)
                        == members[id].count + zeroed.get(id).copied().unwrap_or(0)
            })
            .collect();
        if scalars.is_empty() {
            return body.clone();
        }

        let node_map = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let Some((local, _, ty)) = Self::member(&node)
                && scalars.contains(&local_id_of(&local))
            {
                let mut rewritten = (*local).clone();
                rewritten.ty = ty;
                return Arc::new(rewritten);
            }
            node
        };
        let semantic = |statement: &SemanticStatement| -> SemanticStatement {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && scalars.contains(id)
                && Self::is_zero(value)
            {
                let ty = members[id].ty.clone();
                let mut rewritten_target = (**target).clone();
                rewritten_target.ty = ty.clone();
                let rewritten_value: SemanticExpression = if matches!(
                    ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                ) {
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I32(0),
                            written_to_register: false,
                        },
                        ty: ty.clone(),
                        evidence: value.evidence.clone(),
                    }
                } else {
                    Self::default_intrinsic(ty.clone(), value.evidence.clone())
                };
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(rewritten_target),
                        value: Arc::new(rewritten_value),
                    },
                    evidence: statement.evidence.clone(),
                };
            }
            CoreMap::map_statement(statement, &node_map)
        };
        StructuredExpressionMap::map_block(body, &node_map, Some(&semantic))
    }

    /// C# `Member`：返回 (局部表达式, 字段键, 字段类型)。
    fn member(
        node: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, FieldKey, TypeConstraint)> {
        match &node.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
                && matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
            {
                Some((receiver.clone(), key.clone(), node.ty.clone()))
            }
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                inlined_field: Some(key),
                receiver: Some(receiver),
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
                && matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
            {
                Some((receiver.clone(), key.clone(), node.ty.clone()))
            }
            _ => None,
        }
    }

    /// C# `IsZero`。
    fn is_zero(value: &SemanticExpression) -> bool {
        matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "Default" && arguments.is_empty()
        ) || SemanticConstants::try_int64(value) == Some(0)
    }

    /// C# `new SemanticExpression.RuntimeIntrinsic("Default", [], type, evidence)`。
    fn default_intrinsic(ty: TypeConstraint, evidence: EvidenceSet) -> SemanticExpression {
        SemanticExpression {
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
            ty,
            evidence,
        }
    }
}

fn local_id_of(expression: &Arc<SemanticExpression>) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => unreachable!("Member 只返回局部接收者"),
    }
}
