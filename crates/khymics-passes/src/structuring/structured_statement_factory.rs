//! Port of `Khymics.Decompiler/Structuring/StructuredStatementFactory.cs`
//! (348 lines): 块载荷提取、终结符判定、条件取反、switch 传输与失败语句工厂。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::runtime_helper_call_folding_class_checks::invert_equality;

use super::control_flow_graph::ControlFlowNode;
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structuring_options::{SwitchCaseStructure, SwitchStructure};

/// C# `StructuredStatementFactory`（internal static）。
pub struct StructuredStatementFactory;

impl StructuredStatementFactory {
    /// C# `Payload(node)`：终结符之前（含终结符语句本身若是 Return/Throw）
    /// 的语句，滤掉 Branch/ConditionalBranch/IndirectBranch，包成 Semantic。
    pub fn payload(node: &ControlFlowNode) -> Arc<[StructuredStatement]> {
        let terminator_index = node
            .block
            .statements
            .iter()
            .position(|statement| Self::is_terminator(statement));
        let reachable: &[SemanticStatement] = match terminator_index {
            Some(index) => &node.block.statements[..=index],
            None => &node.block.statements,
        };
        Arc::from(
            reachable
                .iter()
                .filter(|statement| {
                    !matches!(
                        statement.kind,
                        SemanticStatementKind::Branch { .. }
                            | SemanticStatementKind::ConditionalBranch { .. }
                            | SemanticStatementKind::IndirectBranch { .. }
                    )
                })
                .map(|statement| StructuredStatement::Semantic {
                    statement: statement.clone(),
                    evidence: statement.evidence.clone(),
                })
                .collect::<Vec<_>>(),
        )
    }

    /// C# `Terminator(block)`：块里第一条终结符语句。
    pub fn terminator(block: &SemanticBlock) -> Option<&SemanticStatement> {
        block
            .statements
            .iter()
            .find(|statement| Self::is_terminator(statement))
    }

    /// C# `IsTerminator`。
    pub fn is_terminator(statement: &SemanticStatement) -> bool {
        matches!(
            statement.kind,
            SemanticStatementKind::Branch { .. }
                | SemanticStatementKind::ConditionalBranch { .. }
                | SemanticStatementKind::IndirectBranch { .. }
                | SemanticStatementKind::Return { .. }
                | SemanticStatementKind::Throw { .. }
        )
    }

    /// C# `HasLoopExit(statement)`（allowBreak=true 入口）。
    /// 循环体里有没有离开循环的手段（break / goto / return / throw），
    /// 各种嵌套语句里都算（try、foreach、using 也在内）；嵌套循环与
    /// switch 内部的 break 只跳出内层，不算外层出口。
    pub fn has_loop_exit(statement: &StructuredStatement) -> bool {
        Self::has_loop_exit_allow(statement, true)
    }

    fn has_loop_exit_allow(statement: &StructuredStatement, allow_break: bool) -> bool {
        match statement {
            StructuredStatement::Break { .. } => allow_break,
            StructuredStatement::Goto { .. } => true,
            StructuredStatement::Semantic { statement, .. } => matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::has_loop_exit_allow(item, allow_break)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::has_loop_exit_allow(then, allow_break)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::has_loop_exit_allow(otherwise, allow_break))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. } => Self::has_loop_exit_allow(body, false),
            StructuredStatement::Using { body, .. } => Self::has_loop_exit_allow(body, allow_break),
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return false;
                    };
                    Self::has_loop_exit_allow(body, false)
                }) || Self::has_loop_exit_allow(default, false)
            }
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .any(|child| Self::has_loop_exit_allow(child, allow_break)),
            _ => false,
        }
    }

    /// C# `IsRenamingCopy`：局部/形参原样搬进局部（φ 消解、寄存器搬运）。
    pub fn is_renaming_copy(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        matches!(target.kind, SemanticExpressionKind::Local { .. })
            && matches!(
                value.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
    }

    /// C# `IsVoid`。
    pub fn is_void(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void"
        )
    }

    /// C# `Block(statements)`：证据取全部语句证据的并集（一次收齐，见 union）。
    pub fn block(statements: impl IntoIterator<Item = StructuredStatement>) -> StructuredStatement {
        let items: Vec<StructuredStatement> = statements.into_iter().collect();
        let evidence = Self::union_evidence(items.iter().map(|item| item.evidence()));
        StructuredStatement::Block {
            statements: Arc::from(items),
            evidence,
        }
    }

    /// C# `HasEffect`：不只是往局部里写——调用、分配、写字段、写元素都算效果；
    /// 纯读收尾（load/arm64/metadata 前缀 intrinsic）不算。
    pub fn has_effect(statement: &SemanticStatement) -> bool {
        let local_only_assign = matches!(
            &statement.kind,
            SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
        );
        if local_only_assign {
            return SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|node| match &node.kind {
                    SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::NewArray { .. }
                    | SemanticExpressionKind::Await { .. } => true,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                        !name.starts_with("load.")
                            && !name.starts_with("arm64.")
                            && !name.starts_with("metadata.")
                    }
                    _ => false,
                });
        }
        !local_only_assign
    }

    /// C# `Negate(expression)`（distribute=true）。
    pub fn negate(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        Self::negate_distribute(expression, true)
    }

    /// C# `Negate(expression, distribute)`：关系运算直接换相反运算符
    /// （浮点/Nullable/未知不可翻转）；`!` 直接剥；等式运算符重载可用
    /// `CSharpOperators.InvertEquality`；其余包一层 `!`，且 distribute 时
    /// 先试 De Morgan（取反个数不增才换）。
    pub fn negate_distribute(
        expression: &Arc<SemanticExpression>,
        distribute: bool,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "!"
        {
            return operand.clone();
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && let Some(inverted) = inverse_comparison(operator)
            && !matches!(left.ty, TypeConstraint::Float { .. })
            && !matches!(right.ty, TypeConstraint::Float { .. })
            && (matches!(operator.as_ref(), "==" | "!=")
                || Self::can_invert_order_comparison(&left.ty, &right.ty))
        {
            let mut inverted_expr = (**expression).clone();
            if let SemanticExpressionKind::Binary { operator, .. } = &mut inverted_expr.kind {
                *operator = Arc::from(inverted);
            }
            return Arc::new(inverted_expr);
        }

        if let SemanticExpressionKind::Call { method, .. } = &expression.kind
            && Self::has_complementary_equality_operators(
                method.as_ref().map(|key| &key.declaring_type),
            )
            && let Some(equality) = invert_equality(expression)
        {
            return equality;
        }

        let wrapped = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("!"),
                operand: expression.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        });

        if distribute
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
            && matches!(operator.as_ref(), "&&" | "||")
        {
            let distributed = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(if operator.as_ref() == "&&" {
                        "||"
                    } else {
                        "&&"
                    }),
                    left: Self::negate(left),
                    right: Self::negate(right),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
            return if Self::negations(&distributed) <= Self::negations(&wrapped) {
                distributed
            } else {
                wrapped
            };
        }

        wrapped
    }

    /// C# `DistributeNegations`：残留的 `!(a || b)` / `!(a && b)` 按 De Morgan
    /// 摊开（取反个数不增时才摊）。
    pub fn distribute_negations(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        SemanticExpressionRewrite::expression(
            expression.clone(),
            &|node: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
                    && operator.as_ref() == "!"
                    && matches!(
                        operand.kind,
                        SemanticExpressionKind::Binary {
                            operator: ref op,
                            ..
                        } if matches!(op.as_ref(), "&&" | "||")
                    )
                {
                    let distributed = Self::negate(operand);
                    if !matches!(
                        distributed.kind,
                        SemanticExpressionKind::Unary { operator: ref op, .. } if op.as_ref() == "!"
                    ) {
                        return distributed;
                    }
                }
                node
            },
            false,
        )
    }

    fn can_invert_order_comparison(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        if Self::is_forbidden_order_type(left) || Self::is_forbidden_order_type(right) {
            return false;
        }
        // 至少一侧已证明是整数/指针/非浮点非可空枚举值类型；双侧皆 Unknown 不翻转。
        (Self::is_ordered_scalar(left) && Self::is_ordered_scalar(right))
            || (matches!(
                left,
                TypeConstraint::Integer { .. } | TypeConstraint::NativePointer { .. }
            ) && matches!(right, TypeConstraint::Unknown { .. }))
            || (matches!(
                right,
                TypeConstraint::Integer { .. } | TypeConstraint::NativePointer { .. }
            ) && matches!(left, TypeConstraint::Unknown { .. }))
    }

    fn is_forbidden_order_type(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Float { .. } | TypeConstraint::Conflict { .. }
        ) || Self::is_nullable_value(ty)
            || matches!(
                ty,
                TypeConstraint::ManagedValue { ty, .. }
                    if ty.namespace.as_ref() == "System"
                        && matches!(ty.name.as_ref(), "Single" | "Double" | "Half" | "NFloat")
            )
    }

    fn is_ordered_scalar(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::Enum { .. }
        ) || matches!(
            ty,
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System"
                    && matches!(
                        ty.name.as_ref(),
                        "Boolean"
                            | "Byte"
                            | "SByte"
                            | "Int16"
                            | "UInt16"
                            | "Int32"
                            | "UInt32"
                            | "Int64"
                            | "UInt64"
                            | "Char"
                            | "IntPtr"
                            | "UIntPtr"
                            | "Decimal"
                            | "DateTime"
                            | "TimeSpan"
                            | "DateTimeOffset"
                    )
        )
    }

    fn has_complementary_equality_operators(owner: Option<&TypeKey>) -> bool {
        let Some(owner) = owner else {
            return true;
        };
        (owner.namespace.as_ref() == "System"
            && matches!(
                owner.name.as_ref(),
                "String"
                    | "Type"
                    | "Guid"
                    | "Decimal"
                    | "DateTime"
                    | "TimeSpan"
                    | "DateTimeOffset"
                    | "IntPtr"
                    | "UIntPtr"
            ))
            || (owner.namespace.as_ref() == "UnityEngine"
                && matches!(
                    owner.name.as_ref(),
                    "Object"
                        | "Vector2"
                        | "Vector3"
                        | "Vector4"
                        | "Quaternion"
                        | "Color"
                        | "Color32"
                        | "Vector2Int"
                        | "Vector3Int"
                        | "Rect"
                        | "RectInt"
                        | "Bounds"
                        | "BoundsInt"
                ))
    }

    fn is_nullable_value(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System"
                    && matches!(ty.name.as_ref(), "Nullable`1" | "Nullable")
        )
    }

    fn negations(expression: &Arc<SemanticExpression>) -> usize {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .filter(|node| {
                matches!(
                    &node.kind,
                    SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!"
                )
            })
            .count()
    }

    /// C# `SwitchTransfer`：jump table → Switch 语句（同目标 case 合并）。
    pub fn switch_transfer<F>(
        jump_table: &SwitchStructure,
        transfer: F,
        materialized_selector: Option<&Arc<SemanticExpression>>,
    ) -> StructuredStatement
    where
        F: Fn(i32, &EvidenceSet) -> StructuredStatement,
    {
        let mut attached_default = false;
        let mut cases: Vec<StructuredStatement> = Vec::new();
        for (target, items) in Self::group_cases_by_target(&jump_table.cases) {
            let mut evidence = jump_table.evidence.clone();
            let mut matches: Vec<SemanticExpression> = Vec::new();
            for item in &items {
                evidence = evidence.union(&item.evidence).union(&item.matched.evidence);
                matches.push((*item.matched).clone());
            }
            let includes_default = jump_table.default_block == target;
            attached_default |= includes_default;
            cases.push(StructuredStatement::SwitchCase {
                matches: Arc::from(matches),
                body: Box::new(Self::block([transfer(target, &items[0].evidence)])),
                evidence,
                includes_default,
            });
        }

        StructuredStatement::Switch {
            selector: materialized_selector
                .cloned()
                .unwrap_or_else(|| jump_table.selector.clone()),
            cases: Arc::from(cases),
            default: Box::new(if attached_default {
                Self::block([])
            } else {
                Self::block([transfer(jump_table.default_block, &jump_table.evidence)])
            }),
            evidence: jump_table.evidence.clone(),
        }
    }

    /// C# `GroupCasesByTarget`：同一目标块的 case 合成一组，保持首次出现顺序。
    pub fn group_cases_by_target(
        cases: &[SwitchCaseStructure],
    ) -> Vec<(i32, Vec<SwitchCaseStructure>)> {
        let mut order: Vec<i32> = Vec::new();
        let mut groups: indexmap::IndexMap<i32, Vec<SwitchCaseStructure>> =
            indexmap::IndexMap::new();
        for item in cases {
            if !groups.contains_key(&item.target_block) {
                order.push(item.target_block);
                groups.insert(item.target_block, Vec::new());
            }
            groups
                .get_mut(&item.target_block)
                .expect("checked above")
                .push(item.clone());
        }
        order
            .into_iter()
            .map(|target| {
                let items = groups.get(&target).expect("checked above").clone();
                (target, items)
            })
            .collect()
    }

    /// C# `Failure(reason, evidence)`：`throw new InvalidOperationException(reason);`
    /// 包成 Semantic 语句（结构化失败时的显式失败面）。
    pub fn failure(reason: &str, evidence: &EvidenceSet) -> StructuredStatement {
        let exception_type = TypeKey::new(
            "System.Private.CoreLib",
            "System",
            "InvalidOperationException",
        );
        let ty = TypeConstraint::ManagedReference {
            ty: Some(exception_type.clone()),
            evidence: evidence.clone(),
        };
        let message_type = TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("System.Private.CoreLib", "System", "String")),
            evidence: evidence.clone(),
        };
        let value = SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: exception_type,
                arguments: Arc::from(vec![SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::Str(Arc::from(reason)),
                        written_to_register: false,
                    },
                    ty: message_type,
                    evidence: evidence.clone(),
                }]),
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                collection_items: Arc::from(
                    Vec::<khymics_core::ir::CollectionInitializerItem>::new(),
                ),
            },
            ty,
            evidence: evidence.clone(),
        };
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Arc::new(value),
                    runtime_raised: false,
                    is_rethrow: false,
                },
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }
    }

    /// C# `NodeEvidence(node)`：块语句证据并上 switch 证据。
    pub fn node_evidence(node: &ControlFlowNode) -> EvidenceSet {
        Self::union_evidence(
            node.block
                .statements
                .iter()
                .map(|statement| &statement.evidence)
                .chain(
                    node.switch
                        .as_ref()
                        .map(|switch| &switch.evidence)
                        .into_iter(),
                ),
        )
    }

    /// C# `Union(sets)`：一次收齐再建集合（单集快路径；多集拼接后由
    /// `EvidenceSet::new` 去重排序），避免逐个 Union 的二次方。
    pub(crate) fn union_evidence<'a>(sets: impl Iterator<Item = &'a EvidenceSet>) -> EvidenceSet {
        let mut single: Option<&EvidenceSet> = None;
        let mut items: Option<Vec<khymics_core::evidence::EvidenceRef>> = None;
        for set in sets {
            if set.items().is_empty() {
                continue;
            }
            if items.is_none() {
                if single.is_none() {
                    single = Some(set);
                    continue;
                }
                items = Some(single.expect("checked").items().to_vec());
            }
            items
                .as_mut()
                .expect("checked")
                .extend_from_slice(set.items());
        }
        match items {
            Some(items) => EvidenceSet::new(items),
            None => single.cloned().unwrap_or_else(EvidenceSet::empty),
        }
    }
}

fn inverse_comparison(operator: &str) -> Option<&'static str> {
    match operator {
        "==" => Some("!="),
        "!=" => Some("=="),
        "<" => Some(">="),
        ">=" => Some("<"),
        ">" => Some("<="),
        "<=" => Some(">"),
        _ => None,
    }
}
