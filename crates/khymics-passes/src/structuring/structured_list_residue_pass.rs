//! Port of `Khymics.Decompiler/Structuring/StructuredListResiduePass.cs` (143 lines):
//! <see cref="StructuredInlineListAddPass"/> 对不上的内联 <c>List&lt;T&gt;</c> 留下的几句私有字段：这些字段从 List 外面写不到（CS1061），写它们的只能是内联进来的 BCL 方法。
//! <list type="bullet">
//! <item><c>AddWithResize</c> 是私有的、只由 Add 调用：调它的那条分支和写 <c>_size</c>、写元素的另一条分支就是一次 Add，不管中间的 n 经过几道局部
//! （<c>this.size = size + 1; n = this.size; … R._size = size + 2</c>）。慢路径上放在调用前的几句纯赋值（给实参备值）留着。</item>
//! <item><c>R._size = 0</c> 是 Clear。</item>
//! <item>写 <c>_version</c> 只影响枚举器的失效检查，自身没有别的效果：它前后的 Add / Remove / Clear 已经折回成调用，这一次写是抄到分支里或者合并进来的
//! （<c>_version += 2</c> 是 Clear 和紧跟着内联 Add 的 ++ 被合成了一句），调用本身会加。</item>
//! </list>
//! 判据是 BCL List 的实现，不绑游戏或方法名。
//!
//! NOTE(port): C# `CollectionAddFolding.AddCall(list, receiver, item, evidence)` 在 Rust 的
//! 签名多一个 `lookup` 形参（元素类型绑定用），此处传 `context.field_lookup`。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::semantics::collection_add_folding::CollectionAddFolding;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredListResiduePass : IStructuredResugaringPass`。
pub struct StructuredListResiduePass;

impl IStructuredResugaringPass for StructuredListResiduePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let touched = StructuredExpressionWalk::all(&body).iter().any(|node| {
            (matches!(&node.kind, SemanticExpressionKind::Field { key, .. }
                if (key.name.as_ref() == "_version" || key.name.as_ref() == "_size")
                    && CollectionAddFolding::is_list(&key.declaring_type)))
                || matches!(&node.kind, SemanticExpressionKind::Call { display_name, .. } if display_name.as_ref() == "AddWithResize")
        });
        if touched {
            Box::new(Self::block(&body, context.field_lookup.as_deref()))
        } else {
            body
        }
    }
}

impl StructuredListResiduePass {
    /// C# `Block`。
    fn block(
        block: &StructuredStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            let rewritten =
                StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                    Self::block(child, lookup)
                });

            if let StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } = &rewritten
                && let Some(add) = Self::inlined_add(then, otherwise, lookup)
                    .or_else(|| Self::inlined_add(otherwise, then, lookup))
            {
                output.extend(add);
                changed = true;
                continue;
            }

            if let StructuredStatement::Semantic {
                statement,
                evidence: plain_evidence,
            } = &rewritten
                && let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    ..
                } = &target.kind
                && CollectionAddFolding::is_list(&key.declaring_type)
            {
                if key.name.as_ref() == "_version" {
                    changed = true;
                    continue;
                }
                if key.name.as_ref() == "_size" && SemanticConstants::try_int64(value) == Some(0) {
                    output.push(StructuredStatement::Semantic {
                        statement: khymics_core::ir::SemanticStatement {
                            kind: SemanticStatementKind::Expression {
                                value: Self::clear(&key.declaring_type, receiver, plain_evidence),
                            },
                            evidence: plain_evidence.clone(),
                        },
                        evidence: plain_evidence.clone(),
                    });
                    changed = true;
                    continue;
                }
            }

            changed |= rewritten != *statement;
            output.push(rewritten);
        }

        if changed {
            StructuredStatement::Block {
                statements: Arc::from(output),
                evidence: evidence.clone(),
            }
        } else {
            block.clone()
        }
    }

    /// C# `Clear`。
    fn clear(
        list: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(list.clone(), "Clear")),
                display_name: Arc::from("Clear"),
                receiver: Some(receiver.clone()),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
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
            ty: TypeConstraint::ManagedValue {
                ty: TypeKey::new("", "System", "Void"),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }

    /// <summary>慢路径以 <c>R.AddWithResize(x)</c> 收尾，快路径写了 R 的 <c>_size</c> 和一个元素：换成慢路径的备值加 <c>R.Add(x)</c>。</summary>
    fn inlined_add(
        slow: &StructuredStatement,
        fast: &StructuredStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Vec<StructuredStatement>> {
        let StructuredStatement::Block {
            statements: slow_statements,
            ..
        } = slow
        else {
            return None;
        };
        let (last, prefix) = slow_statements.split_last()?;
        let StructuredStatement::Semantic {
            statement: last_statement,
            evidence: last_evidence,
        } = last
        else {
            return None;
        };
        let SemanticStatementKind::Expression { value: resize } = &last_statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &resize.kind
        else {
            return None;
        };
        if display_name.as_ref() != "AddWithResize" || arguments.len() != 1 {
            return None;
        }
        let TypeConstraint::ManagedReference { ty: Some(list), .. } = &receiver.ty else {
            return None;
        };
        if !CollectionAddFolding::is_list(list)
            || !prefix.iter().all(Self::is_local_work)
            || !Self::is_fast_path(fast)
        {
            return None;
        }

        let mut output: Vec<StructuredStatement> = prefix.to_vec();
        output.push(StructuredStatement::Semantic {
            statement: khymics_core::ir::SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: CollectionAddFolding::add_call(
                        list,
                        receiver,
                        &arguments[0],
                        &resize.evidence,
                        lookup,
                    ),
                },
                evidence: last_evidence.clone(),
            },
            evidence: last_evidence.clone(),
        });
        Some(output)
    }

    /// <summary>一句写 <c>_size</c>，其余是写数组元素（整颗或逐字段）和只写局部的纯计算。</summary>
    fn is_fast_path(fast: &StructuredStatement) -> bool {
        let StructuredStatement::Block { statements, .. } = fast else {
            return false;
        };
        let mut size = false;
        let mut element = false;
        for statement in statements.iter() {
            if let StructuredStatement::Semantic { statement, .. } = statement
                && let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Field { key, .. } = &target.kind
                && key.name.as_ref() == "_size"
                && CollectionAddFolding::is_list(&key.declaring_type)
            {
                size = true;
                continue;
            }

            if let Some(written) = Self::written_path(statement)
                && Self::is_element(written)
            {
                element = true;
                continue;
            }

            if !Self::is_local_work(statement) {
                return false;
            }
        }
        size && element
    }

    /// <summary>这一句写的那条路径：赋值的目标，或折回成内联 setter 的字段写的接收者（二进制里就是一次字段写）。</summary>
    fn written_path(statement: &StructuredStatement) -> Option<&SemanticExpression> {
        let StructuredStatement::Semantic { statement, .. } = statement else {
            return None;
        };
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => Some(target.as_ref()),
            SemanticStatementKind::Expression { value }
                if matches!(
                    &value.kind,
                    SemanticExpressionKind::Call {
                        inlined_accessor: InlinedAccessorKind::Setter,
                        receiver: Some(_),
                        ..
                    }
                ) =>
            {
                let SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } = &value.kind
                else {
                    unreachable!("checked above")
                };
                Some(receiver.as_ref())
            }
            _ => None,
        }
    }

    /// C# `IsElement`。
    fn is_element(target: &SemanticExpression) -> bool {
        match &target.kind {
            SemanticExpressionKind::ArrayElement { .. } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => Self::is_element(receiver),
            _ => false,
        }
    }

    /// <summary>只写局部（或局部上的值字段）、不调用的一句。</summary>
    fn is_local_work(statement: &StructuredStatement) -> bool {
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        else {
            return false;
        };
        let Some(target) = Self::written_path(statement) else {
            return false;
        };
        Self::is_local_path(target)
            && !SemanticExpressionWalk::all_statement(semantic)
                .iter()
                .any(|node| {
                    (matches!(&node.kind, SemanticExpressionKind::Call { inlined_accessor, .. } if *inlined_accessor != InlinedAccessorKind::Getter && *inlined_accessor != InlinedAccessorKind::Setter))
                        || matches!(node.kind, SemanticExpressionKind::NewArray { .. } | SemanticExpressionKind::Await { .. })
                })
    }

    /// C# `IsLocalPath`。
    fn is_local_path(target: &SemanticExpression) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => {
                matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    && Self::is_local_path(receiver)
            }
            _ => false,
        }
    }
}
