//! Port of `Khymics.Decompiler/Semantics/SingleLaneHfaFolding.cs`.
//!
//! 只有一个 float / double 字段的值类型是 AAPCS64 的一元 HFA：整颗值就在 s0 / d0 里，返回、按值传参都只是那一个浮点数，
//! 多元 HFA 那套「按 lane 收成构造」管不到它（`HfaValuePacking` 只认两个分量以上）。
//! 浮点值出现在要这种值类型的位置（返回值、带形参类型的调用 / 构造实参、赋值目标）时，写成按那个字段的构造 `new T { f = v }`。
//! 只认字段表里恰好一个字段、它是同宽的浮点、整颗体积就是它的宽度；对不上就不动。
//! 反方向：这种值类型的值当浮点用在算术 / 比较里，读的就是它唯一的字段。

use std::cell::Cell;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::indirect_result_abi::IndirectResultAbi;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, ValueTypeField};

/// C# `record SingleLaneHfaFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct SingleLaneHfaFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct SingleLaneHfaFolding;

impl SingleLaneHfaFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SingleLaneHfaFoldingResult {
        let Some(lookup) = lookup else {
            return SingleLaneHfaFoldingResult { method, folded: 0 };
        };
        let context = method.method.declaring_type.clone();
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let mut next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::wrap_arguments(&expression, lookup, &context, &folded)
                });
                // 返回值 / 赋值目标位置的浮点值包成一元 HFA 构造。C# 用 SemanticExpressionRewrite.Statement 后再看 Return/Assign。
                let wrapped_statement = match &next.kind {
                    SemanticStatementKind::Return { value: Some(value) } => {
                        Self::wrap(&method.return_type, value, lookup, &context).map(|wrapped| {
                            folded.set(folded.get() + 1);
                            SemanticStatement {
                                kind: SemanticStatementKind::Return {
                                    value: Some(wrapped),
                                },
                                evidence: next.evidence.clone(),
                            }
                        })
                    }
                    SemanticStatementKind::Assign { target, value } => {
                        Self::wrap(&target.ty, value, lookup, &context).map(|wrapped| {
                            folded.set(folded.get() + 1);
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: wrapped,
                                },
                                evidence: next.evidence.clone(),
                            }
                        })
                    }
                    _ => None,
                };
                if let Some(wrapped) = wrapped_statement {
                    next = wrapped;
                }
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

        if folded.get() == 0 {
            SingleLaneHfaFoldingResult { method, folded: 0 }
        } else {
            SingleLaneHfaFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    fn wrap_arguments(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        // 反方向：这种值类型的值当浮点用在算术 / 比较里，读的就是它唯一的字段。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && (matches!(&expression.ty, TypeConstraint::Float { .. })
                || matches!(&left.ty, TypeConstraint::Float { .. })
                || matches!(&right.ty, TypeConstraint::Float { .. }))
        {
            let projected_left = Self::project(left, lookup, context);
            let projected_right = Self::project(right, lookup, context);
            if projected_left.is_some() || projected_right.is_some() {
                folded.set(folded.get() + 1);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: projected_left.unwrap_or_else(|| left.clone()),
                        right: projected_right.unwrap_or_else(|| right.clone()),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }

        let (arguments, parameter_types): (Arc<[SemanticExpression]>, Arc<[TypeConstraint]>) =
            match &expression.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => (arguments.clone(), parameter_types.clone()),
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => (arguments.clone(), parameter_types.clone()),
                _ => return expression.clone(),
            };
        if parameter_types.is_empty() || arguments.len() != parameter_types.len() {
            return expression.clone();
        }

        let mut builder: Option<Vec<SemanticExpression>> = None;
        for position in 0..arguments.len() {
            if let Some(wrapped) = Self::wrap(
                &parameter_types[position],
                &Arc::new(arguments[position].clone()),
                lookup,
                context,
            ) {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[position] = (*wrapped).clone();
                folded.set(folded.get() + 1);
            }
        }
        let Some(builder) = builder else {
            return expression.clone();
        };
        let mut kind = expression.kind.clone();
        match &mut kind {
            SemanticExpressionKind::Call { arguments, .. }
            | SemanticExpressionKind::NewObject { arguments, .. } => {
                *arguments = Arc::from(builder);
            }
            _ => {}
        }
        Arc::new(SemanticExpression {
            kind,
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn project(
        value: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue { ty, .. } = &value.ty else {
            return None;
        };
        let field = Self::single_lane(ty, lookup, context)?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(value.clone()),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: value.evidence.clone(),
        }))
    }

    /// 字段表里恰好一个字段、它是浮点、整颗体积就是它的宽度：那就是一元 HFA，返回那个字段。
    /// float / double 本身（System.Single / System.Double 的字段表里也只有一个 m_value）不算：它们就是那个浮点数。
    fn single_lane(
        type_key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<ValueTypeField> {
        if IndirectResultAbi::is_primitive(&TypeConstraint::ManagedValue {
            ty: type_key.clone(),
            evidence: EvidenceSet::empty(),
        }) {
            return None;
        }
        if lookup.is_value_type(type_key, Some(context)) != Some(true) {
            return None;
        }
        let fields = lookup.value_type_instance_fields(type_key, Some(context))?;
        let [field] = &fields[..] else {
            return None;
        };
        let TypeConstraint::Float { width, .. } = &field.ty else {
            return None;
        };
        if lookup.unboxed_instance_size(type_key, Some(context)) != Some(width / 8) {
            return None;
        }
        Some(field.clone())
    }

    fn wrap(
        expected: &TypeConstraint,
        value: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut value = value.clone();
        // 返回位上的 abi.return_cast 只是「转成返回类型」的标记（类型已是返回类型），里面才是那个浮点数。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && name.as_ref() == "abi.return_cast"
            && arguments.len() == 1
        {
            value = Arc::new(arguments[0].clone());
        }
        // 调用按被调方法声明的返回类型看（发射端也按它判要不要转换）：降层常把返回位上的调用直接定成方法的返回类型。
        // NOTE(port): C# `lookup as IMethodReturnTypeLookup` 的下行转型在 Rust 里是
        // `IInstanceFieldLookup::method_return_type` 的默认方法（同源适配器）。
        if let SemanticExpressionKind::Call {
            method: Some(callee),
            ..
        } = &value.kind
            && let Some(declared) = lookup.method_return_type(callee)
            && matches!(&declared, TypeConstraint::Float { .. })
            && !khymics_core::ir::TypeConstraintShape::same(Some(&declared), Some(&value.ty))
        {
            value = Arc::new(SemanticExpression {
                kind: value.kind.clone(),
                ty: declared,
                evidence: value.evidence.clone(),
            });
        }

        let TypeConstraint::ManagedValue { ty: type_key, .. } = expected else {
            return None;
        };
        let TypeConstraint::Float { width, .. } = &value.ty else {
            return None;
        };
        let field = Self::single_lane(type_key, lookup, context)?;
        let TypeConstraint::Float {
            width: field_width, ..
        } = &field.ty
        else {
            return None;
        };
        if field_width != width {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: type_key.clone(),
                arguments: Arc::from([(*value).clone()]),
                parameter_types: Arc::from([field.ty.clone()]),
                members: Arc::from([field.key.clone()]),
                collection_items: Arc::from(Vec::new()),
            },
            ty: expected.clone(),
            evidence: value.evidence.clone(),
        }))
    }
}
