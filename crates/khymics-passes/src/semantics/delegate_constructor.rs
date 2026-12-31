//! Port of `Khymics.Decompiler/Semantics/DelegateConstructor.cs`.
//!
//! 运行时委托构造器中显式传入的 `MethodInfo*`，与调用约定里的隐藏 method
//! 实参无关；同时在画像确认槽位重合时恢复 `method_code`/`m_target` 的真实
//! 读写类型，并把 `load.unknown` 句柄访问改写成 `Marshal.Read*`。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::delegate_types::IRuntimeDelegateLookup;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_layout_helper::SemanticLayoutHelper;
use super::semantic_resolvers::{DelegateInvokeFacts, IInstanceFieldLookup};

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

pub struct DelegateConstructor<'a> {
    handle_index: i32,
    runtime: &'a (dyn IRuntimeDelegateLookup + Send + Sync),
    fields: &'a dyn IInstanceFieldLookup,
    core_lib: String,
    layout: Option<DelegateInvokeFacts>,
    definitions: &'a Definitions,
}

impl<'a> DelegateConstructor<'a> {
    pub fn try_bind(
        method: &SemanticMethod,
        runtime: &'a (dyn IRuntimeDelegateLookup + Send + Sync),
        fields: &'a dyn IInstanceFieldLookup,
        definitions: &'a Definitions,
        layout: Option<DelegateInvokeFacts>,
    ) -> Option<Self> {
        if method.is_static
            || method.method.name.as_ref() != ".ctor"
            || method.parameters.len() != 2
            || !runtime.is_runtime_delegate_method(&method.method)
        {
            return None;
        }

        let pointer = &method.parameters[1];
        if !matches!(
            pointer.ty,
            TypeConstraint::Integer { width: 64, .. }
        ) {
            return None;
        }
        let SemanticExpressionKind::Parameter {
            index: pointer_index,
            ..
        } = &pointer.kind
        else {
            return None;
        };

        for block in method
            .blocks
            .iter()
            .filter(|block| block.id == method.entry_block_id)
        {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &target.kind
                else {
                    continue;
                };
                if key.name.as_ref() != "method" {
                    continue;
                }
                let SemanticExpressionKind::Parameter { index: -1, .. } = &receiver.kind else {
                    continue;
                };
                let derefed = SemanticDefinitions::deref(value, definitions);
                let SemanticExpressionKind::Parameter { index, .. } = &derefed.kind else {
                    continue;
                };
                if index == pointer_index {
                    return Some(Self {
                        handle_index: *pointer_index,
                        runtime,
                        fields,
                        core_lib: SemanticLayoutHelper::core_lib_assembly(method, Some(fields)),
                        layout,
                        definitions,
                    });
                }
            }
        }

        None
    }

    pub fn rewrite(&self, expression: &SemanticExpression) -> Option<SemanticExpression> {
        // classlib 的 method_code 是个 IntPtr，但新版 Il2CppDelegate 在相同位置保存的是
        // Il2CppObject* invoke_impl_this。仅在画像确认两个槽位重合时恢复其真实读写类型。
        if let Some(layout) = &self.layout
            && let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } = &expression.kind
            && matches!(receiver.kind, SemanticExpressionKind::Parameter { index: -1, .. })
            && matches!(key.name.as_ref(), "method_code" | "m_target")
            && let Some(field_offset) = self.fields.instance_field_offset(key)
        {
            let field_name = match (key.name.as_ref(), &expression.ty) {
                ("method_code", TypeConstraint::Integer { width: 64, .. })
                    if layout.invoke_impl_this == Some(field_offset) =>
                {
                    Some("invoke_impl_this")
                }
                ("m_target", TypeConstraint::ManagedReference { .. })
                    if layout.target == Some(field_offset) =>
                {
                    Some("target")
                }
                _ => None,
            };
            return field_name.map(|field_name| {
                let evidence = expression.evidence.clone();
                SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: FieldKey::new(key.declaring_type.clone(), field_name),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    ty: TypeConstraint::ManagedReference {
                        ty: Some(TypeKey::new(self.core_lib.clone(), "System", "Object")),
                        evidence: evidence.clone(),
                    },
                    evidence,
                }
            });
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown"
            || !matches!(arguments.len(), 1 | 2)
            || *access_width <= 0
        {
            return None;
        }
        let source = SemanticDefinitions::deref(
            &Arc::new(arguments[0].clone()),
            self.definitions,
        );
        let SemanticExpressionKind::Parameter { index, .. } = &source.kind else {
            return None;
        };
        if *index != self.handle_index {
            return None;
        }

        let offset = if arguments.len() == 2 {
            match SemanticConstants::try_int64(&arguments[1]) {
                Some(offset) => offset,
                None => return None,
            }
        } else {
            0
        };
        if !(0..=i64::from(i32::MAX)).contains(&offset) {
            return None;
        }

        let member = self
            .runtime
            .method_info_member(offset, *access_width)?;
        let read_name = match (member.as_ref(), *access_width) {
            ("virtualMethodPointer" | "methodPointer", 8) => "ReadInt64",
            ("flags", 2) => "ReadInt16",
            ("parameters_count", 1) => "ReadByte",
            _ => return None,
        };

        let evidence = expression.evidence.clone();
        let native = TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let int32 = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let result = TypeConstraint::Integer {
            width: *access_width * 8,
            signedness: if *access_width == 1 {
                Signedness::Unsigned
            } else {
                Signedness::Signed
            },
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let owner = TypeKey::new(
            self.core_lib.clone(),
            "System.Runtime.InteropServices",
            "Marshal",
        );
        let cast = SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: Arc::new((*source).clone()),
            },
            ty: native.clone(),
            evidence: evidence.clone(),
        };
        let offset_constant = SemanticExpression::constant(
            ConstValue::I32(offset as i32),
            int32.clone(),
            evidence.clone(),
        );
        let read = SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner, read_name)),
                display_name: Arc::from(read_name),
                receiver: None,
                arguments: Arc::from(vec![cast, offset_constant]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![native, int32]),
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
            ty: result.clone(),
            evidence: evidence.clone(),
        };
        if *access_width == 2 {
            let unsigned = match &result {
                TypeConstraint::Integer {
                    width,
                    evidence,
                    is_character,
                    is_zero_literal,
                    ..
                } => TypeConstraint::Integer {
                    width: *width,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: *is_character,
                    is_zero_literal: *is_zero_literal,
                },
                _ => result,
            };
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: Arc::new(read),
                },
                ty: unsigned,
                evidence,
            })
        } else {
            Some(read)
        }
    }
}
