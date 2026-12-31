//! Port of `Khymics.Decompiler/Semantics/PackedConstructorArgumentView.cs`.
//!
//! 调用按 AAPCS64 把 HFA 的各字段绑到 s0、s1、s2：`new Vector3(v0, v1, v2)`。v0 要是一颗按 lane 拼出来的向量，
//! 被调方读 s0 读到的是它的第 0 条 lane，不是整颗。这里把标量形参上的整颗向量换成那条 lane。
//! 只看「类型的实例字段全是浮点、实参个数正好等于字段数」的构造。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticMethod, SemanticStatement, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct PackedConstructorArgumentView;

impl PackedConstructorArgumentView {
    pub fn apply(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(fields) = fields else {
            return method;
        };
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let definitions_ref = &definitions;
                let context = method.method.declaring_type.clone();
                let next = SemanticExpressionMap::map_statement(statement, &|expression: Arc<
                    SemanticExpression,
                >| {
                    if let SemanticExpressionKind::NewObject { .. } = &expression.kind {
                        Self::view(&expression, definitions_ref, fields, &context)
                    } else {
                        expression
                    }
                });
                changed |= next != *statement;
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

    fn view(
        created: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        fields: &dyn IInstanceFieldLookup,
        context: &khymics_core::model::TypeKey,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &created.kind
        else {
            return created.clone();
        };
        if !members.is_empty()
            || !matches!(created.ty, TypeConstraint::ManagedValue { .. })
            || fields
                .value_type_instance_fields(object_type, Some(context))
                .is_none_or(|layout| layout.len() != arguments.len())
        {
            return created.clone();
        }
        let layout = fields
            .value_type_instance_fields(object_type, Some(context))
            .expect("checked above");
        if !layout
            .iter()
            .all(|field| matches!(field.ty, TypeConstraint::Float { width: 32, .. }))
        {
            return created.clone();
        }

        let mut changed = false;
        let mut new_arguments: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for argument in arguments.iter() {
            match Self::lane_zero(argument, definitions) {
                Some(lane) => {
                    new_arguments.push(lane);
                    changed = true;
                }
                None => new_arguments.push(argument.clone()),
            }
        }
        if !changed {
            return created.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: Arc::from(new_arguments),
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            ty: created.ty.clone(),
            evidence: created.evidence.clone(),
        })
    }

    fn lane_zero(
        argument: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let packed = match &argument.kind {
            SemanticExpressionKind::Local { id, .. }
                if definitions.contains_key(id) && Self::is_wider_than_lane(argument) =>
            {
                (**definitions.get(id).unwrap()).clone()
            }
            _ => argument.clone(),
        };
        if !matches!(&packed.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == "insert.compound_part")
        {
            return None;
        }
        // 从外往里找第一条写 lane 0 的插入；更外层的插入写的是别的 lane。
        let mut current = packed;
        loop {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            else {
                return None;
            };
            if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
                return None;
            }
            if SemanticConstants::try_int64(&arguments[1]).is_some_and(|at| at == 0) {
                return Some(arguments[2].clone());
            }
            current = arguments[0].clone();
        }
    }

    fn is_wider_than_lane(local: &SemanticExpression) -> bool {
        matches!(&local.ty, TypeConstraint::Float { width, .. } if *width > 32)
    }
}
