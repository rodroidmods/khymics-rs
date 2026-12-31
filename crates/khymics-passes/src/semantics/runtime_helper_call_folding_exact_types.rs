//! Port of `Khymics.Decompiler/Semantics/RuntimeHelperCallFolding.ExactTypes.cs`
//! (partial sibling of `runtime_helper_call_folding.rs`).
//!
//! 已移植（全文，152 行）：`FoldExactTypeTests` / `ExactTypeTest` /
//! `PeelExactTypeOperand` / `KlassOwner` / `IsTypeUsage` / `GetTypeCall`。
//! 对象头比类型：`o->klass == T` 就是 `o.GetType() == typeof(T)`。
//! 要排在类检查与密封强转的抛出识别都跑完之后（C# 注释）。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticMethod, SemanticStatement, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::runtime_helper_call_folding::RuntimeHelperCallFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

impl RuntimeHelperCallFolding {
    /// 对象头比类型：`o->klass == T`（ExactTypes.cs 20–50）。
    pub fn fold_exact_type_tests(
        method: SemanticMethod,
        layout: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::exact_type_test(&expression, &definitions, layout).unwrap_or(expression)
                });
                if next != *statement {
                    // 语句被重写过：按位置替换（与 C# 的 builder[index] 同形）。
                    let statements = statements.get_or_insert_with(|| block.statements.to_vec());
                    statements[index] = next;
                }
            }
            if let Some(statements) = statements {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    pub fn exact_type_object() -> TypeKey {
        TypeKey::new("mscorlib.dll", "System", "Object")
    }

    pub fn exact_type_system_type() -> TypeKey {
        TypeKey::new("mscorlib.dll", "System", "Type")
    }

    /// C# `ExactTypeTest`（52–76）。
    fn exact_type_test(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        layout: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let left_side_peel = Self::peel_exact_type_operand(left);
        let right_side_peel = Self::peel_exact_type_operand(right);
        let left_owner = Self::klass_owner(&left_side_peel, definitions, layout);
        let right_owner = Self::klass_owner(&right_side_peel, definitions, layout);
        if left_owner.is_none() && right_owner.is_none() {
            return None;
        }
        let left_result: Option<Arc<SemanticExpression>> = match &left_owner {
            Some(owner) => Some(Self::get_type_call(owner, &expression.evidence)),
            None => {
                if Self::is_type_usage(&left_side_peel, definitions) {
                    Some(left_side_peel.clone())
                } else {
                    None
                }
            }
        };
        let right_result: Option<Arc<SemanticExpression>> = match &right_owner {
            Some(owner) => Some(Self::get_type_call(owner, &expression.evidence)),
            None => {
                if Self::is_type_usage(&right_side_peel, definitions) {
                    Some(right_side_peel.clone())
                } else {
                    None
                }
            }
        };
        let (left_result, right_result) = (left_result?, right_result?);
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: left_result,
                right: right_result,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    /// 比较两边常被包上 `(object)` / 宽度转换：指针比较与它们无关（78–87）。
    fn peel_exact_type_operand(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(
                    operator.as_ref(),
                    "cast" | "zero_extend" | "sign_extend" | "truncate"
                )
            {
                current = operand.clone();
                continue;
            }
            return current;
        }
    }

    /// 读的是哪个托管对象的对象头（无位移的指针宽读，对象是引用类型的实例）（89–136）。
    fn klass_owner(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        layout: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let read = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &read.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
            || !matches!(*access_width, 0 | 8)
        {
            return None;
        }
        let owner: Arc<SemanticExpression> = if arguments.len() == 1 {
            Arc::new(arguments[0].clone())
        } else if arguments.len() == 2 && SemanticConstants::try_int64(&arguments[1]) == Some(0) {
            Arc::new(arguments[0].clone())
        } else {
            return None;
        };
        let owner_definition = SemanticDefinitions::deref(&owner, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: owner_name, ..
        } = &owner_definition.kind
            && (owner_name.starts_with("metadata.type:") || owner_name.starts_with("typeof:"))
        {
            return None;
        }
        let owner_type: &TypeConstraint =
            if matches!(owner.ty, TypeConstraint::ManagedReference { .. }) {
                &owner.ty
            } else {
                &owner_definition.ty
            };
        match owner_type {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !key.name.is_empty()
                    && layout.and_then(|l| l.is_value_type(key, None)) != Some(true) =>
            {
                Some(owner)
            }
            _ => None,
        }
    }

    fn is_type_usage(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        if matches!(
            &expression.ty,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Type"
        ) {
            return true;
        }
        let derefed = SemanticDefinitions::deref(expression, definitions);
        matches!(&derefed.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.type:") || name.starts_with("typeof:"))
    }

    /// C# `GetTypeCall`（143–151）。
    fn get_type_call(
        owner: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let object_key = TypeKey::new("mscorlib.dll", "System", "Object");
        let system_type = TypeKey::new("mscorlib.dll", "System", "Type");
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(object_key, "GetType")),
                display_name: Arc::from("GetType"),
                receiver: Some(owner.clone()),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                structure_return: None,
                inlined_accessor: Default::default(),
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
            ty: TypeConstraint::ManagedReference {
                ty: Some(system_type),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }
}
