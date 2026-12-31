//! Port of `Khymics.Decompiler/Structuring/StructuredCollectionInitializerPass.cs` (109 lines):
//! 把 <c>x = new T(…); x.Add(a); x.Add(b, c); …</c> 收成集合初始化器 <c>x = new T(…) { a, { b, c }, … }</c>。
//!
//! C# 的集合初始化器就是构造之后逐项调 Add（Roslyn 先放进临时量，全部加完才赋给目标），il2cpp 照这个顺序生成调用，与 Unity 版本无关
//! （NicknameGenerator.InitializeNameParts 的三个 <c>new List<string> { … }</c> 摊开是一千八百多句 Add）。判据：紧跟在构造之后、
//! 中间不夹别的语句；每句都是对这个刚建的对象调 Add、结果丢弃；实参不读这个对象（初始化器里还看不到它，读到的是赋值之前的旧值），
//! 也不含 lambda；至少两项（只一项时源码写成单独一句 Add 的不少，保持原样）。类型要能当 <c>System.Collections.IEnumerable</c> 用——
//! C# 只对这种类型认集合初始化器——按 metadata 查，查不到不收。

use std::sync::Arc;

use khymics_core::ir::{
    CollectionInitializerItem, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::structured_ast::StructuredStatement;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

fn enumerable_interface() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System.Collections", "IEnumerable")
}

/// C# `StructuredCollectionInitializerPass : IStructuredResugaringPass`（`EnumerableInterface` 静态字段即上方函数）。
pub struct StructuredCollectionInitializerPass;

impl IStructuredResugaringPass for StructuredCollectionInitializerPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        match context.field_lookup.as_deref() {
            Some(lookup) => Box::new(Self::rewrite_block(&body, lookup)),
            None => body,
        }
    }
}

impl StructuredCollectionInitializerPass {
    /// C# `RewriteBlock`。
    fn rewrite_block(
        block: &StructuredStatement,
        lookup: &dyn IInstanceFieldLookup,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let statements: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| {
                StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                    Self::rewrite_block(child, lookup)
                })
            })
            .collect();
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0;
        while index < statements.len() {
            if let Some((folded, last)) = Self::try_fold(&statements, index, lookup) {
                output.push(folded);
                index = last + 1;
            } else {
                output.push(statements[index].clone());
                index += 1;
            }
        }

        if output.len() == statements.len()
            && output.iter().zip(statements.iter()).all(|(a, b)| a == b)
        {
            block.clone()
        } else {
            StructuredStatementFactory::block(output)
        }
    }

    /// C# `TryFold`：成功返回 (折叠后的构造语句, 最后一条 Add 的下标)。
    fn try_fold(
        statements: &[StructuredStatement],
        start: usize,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<(StructuredStatement, usize)> {
        let (collection_id, created) = match &statements[start] {
            StructuredStatement::Semantic { statement, .. }
                if matches!(
                    &statement.kind,
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                            && matches!(value.ty, TypeConstraint::ManagedReference { .. })
                            && matches!(&value.kind, SemanticExpressionKind::NewObject { members, collection_items, .. } if members.is_empty() && collection_items.is_empty())
                ) =>
            {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    unreachable!("checked above")
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    unreachable!("checked above")
                };
                (*id, value.clone())
            }
            _ => return None,
        };

        // adds: (method, arguments, parameter_types, evidence) —— 对应 C# 的 SemanticExpression.Call 列表。
        let mut adds: Vec<(
            Option<khymics_core::model::MethodKey>,
            Arc<[SemanticExpression]>,
            Arc<[TypeConstraint]>,
            khymics_core::evidence::EvidenceSet,
        )> = Vec::new();
        for cursor in (start + 1)..statements.len() {
            let add = match &statements[cursor] {
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        &statement.kind,
                        SemanticStatementKind::Expression { value }
                            if matches!(&value.kind, SemanticExpressionKind::Call { receiver: Some(receiver), arguments, structure_return: None, dispatch, .. }
                                if !arguments.is_empty()
                                    && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == collection_id)
                                    && *dispatch != khymics_core::ir::CallDispatch::Base
                                    && *dispatch != khymics_core::ir::CallDispatch::LocalFunction
                                    && *dispatch != khymics_core::ir::CallDispatch::Delegate)
                    ) =>
                {
                    let SemanticStatementKind::Expression { value } = &statement.kind else {
                        unreachable!("checked above")
                    };
                    let SemanticExpressionKind::Call {
                        method,
                        display_name,
                        arguments,
                        ..
                    } = &value.kind
                    else {
                        unreachable!("checked above")
                    };
                    let name = method
                        .as_ref()
                        .map(|method| method.name.as_ref())
                        .unwrap_or_else(|| display_name.as_ref());
                    if name != "Add" {
                        break;
                    }
                    if arguments.iter().any(|argument| {
                        khymics_core::ir::SemanticExpressionWalk::all(Some(&Arc::new(
                            argument.clone(),
                        )))
                        .iter()
                        .any(|node| {
                            matches!(node.kind, SemanticExpressionKind::Lambda { .. })
                                || matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == collection_id)
                        })
                    }) {
                        break;
                    }
                    let SemanticExpressionKind::Call {
                        method,
                        parameter_types,
                        ..
                    } = &value.kind
                    else {
                        unreachable!("checked above")
                    };
                    (
                        method.clone(),
                        arguments.clone(),
                        parameter_types.clone(),
                        value.evidence.clone(),
                    )
                }
                _ => break,
            };
            adds.push(add);
        }

        let SemanticExpressionKind::NewObject {
            object_type,
            arguments: created_arguments,
            parameter_types: created_parameter_types,
            ..
        } = &created.kind
        else {
            unreachable!("checked above")
        };
        if adds.len() < 2
            || lookup.is_assignable_to(object_type, &enumerable_interface(), None) != Some(true)
        {
            return None;
        }

        // 形参类型按实参一一对齐：构造的那几个在前，各项 Add 的依次接上；不知道的记 Unknown。
        let mut types: Vec<TypeConstraint> = Self::aligned(
            created_parameter_types,
            created_arguments.len(),
            &created.evidence,
        );
        for (_, arguments, parameter_types, evidence) in &adds {
            types.extend(Self::aligned(parameter_types, arguments.len(), evidence));
        }
        let mut all_arguments: Vec<SemanticExpression> = created_arguments.to_vec();
        let mut items: Vec<CollectionInitializerItem> = Vec::new();
        for (method, arguments, _, _) in &adds {
            all_arguments.extend(arguments.iter().cloned());
            items.push(CollectionInitializerItem::new(
                method.clone(),
                arguments.len() as i32,
            ));
        }

        let mut initialized = (*created).clone();
        if let SemanticExpressionKind::NewObject {
            arguments,
            parameter_types,
            collection_items,
            ..
        } = &mut initialized.kind
        {
            *arguments = Arc::from(all_arguments);
            *parameter_types = Arc::from(types);
            *collection_items = Arc::from(items);
        }

        let folded = match &statements[start] {
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: match &statement.kind {
                            SemanticStatementKind::Assign { target, .. } => target.clone(),
                            _ => unreachable!("checked above"),
                        },
                        value: Arc::new(initialized),
                    },
                    evidence: statement.evidence.clone(),
                },
                evidence: evidence.clone(),
            },
            _ => unreachable!("checked above"),
        };
        Some((folded, start + adds.len()))
    }

    /// C# `Aligned`。
    fn aligned(
        types: &[TypeConstraint],
        count: usize,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> Vec<TypeConstraint> {
        (0..count)
            .map(|index| {
                types
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| TypeConstraint::Unknown {
                        evidence: evidence.clone(),
                    })
            })
            .collect()
    }
}
