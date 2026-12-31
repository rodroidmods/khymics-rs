//! Port of `Khymics.Decompiler/Semantics/ByRefParameterAccessFolding.cs` (328 lines).
//!
//! 方法自己的 `ref` / `out` 形参在寄存器里是一枚指针：整宽、零偏移的读写就是对它本身的读写。

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ByRefDirection, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::shared_generic_use_folding::SharedGenericUseFolding;

/// C# `record ByRefParameterAccessFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct ByRefParameterAccessFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct ByRefParameterAccessFolding;

impl ByRefParameterAccessFolding {
    /// C# `internal const string Rule = "param.byref"`.
    pub const RULE: &str = "param.byref";

    /// C# `Tag`: 给证据加上 `param.byref` 规则（Note 为方向名）。
    pub fn tag(evidence: &EvidenceSet, direction: ByRefDirection) -> EvidenceSet {
        evidence.add(EvidenceRef::new(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            Self::RULE,
            direction.as_str(),
        ))
    }

    /// C# `IsByRef(SemanticExpression.Parameter)`: type 是 ManagedByRef，或证据里有 `param.byref` 规则。
    /// (Rust adaptation: 参数是整颗表达式；C# 的 Parameter 记录的类型/证据即表达式的 `ty`/`evidence`。)
    pub fn is_by_ref(expression: &SemanticExpression) -> bool {
        matches!(expression.ty, TypeConstraint::ManagedByRef { .. })
            || expression
                .evidence
                .items()
                .iter()
                .any(|item| item.rule_id.as_ref() == Self::RULE)
    }

    /// C# `IsByRefExpression`: 类型是 ManagedByRef，或这颗表达式是 byref 形参。
    pub fn is_by_ref_expression(expression: &SemanticExpression) -> bool {
        matches!(expression.ty, TypeConstraint::ManagedByRef { .. })
            || (matches!(expression.kind, SemanticExpressionKind::Parameter { .. })
                && Self::is_by_ref(expression))
    }

    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> ByRefParameterAccessFoldingResult {
        let context = method.method.declaring_type.clone();
        let mut widths: HashMap<i32, i32> = HashMap::new();
        for parameter in method.parameters.iter() {
            let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind else {
                continue;
            };
            if Self::is_by_ref(parameter)
                && let Some(width) = Self::referenced_width(&parameter.ty, lookup, &context)
            {
                widths.insert(*index, width);
            }
        }

        let has_typed_by_ref = !widths.is_empty() || Self::has_typed_by_ref_expression(&method);
        if !has_typed_by_ref {
            return ByRefParameterAccessFoldingResult { method, folded: 0 };
        }

        // 形参指针先抄进 callee-saved 寄存器再用：每次定义都是 L = p 的局部就是 p 的别名。
        let aliases: HashMap<i32, SemanticExpression> = if widths.is_empty() {
            HashMap::new()
        } else {
            Self::aliases(&method, &widths)
        };

        let mut folded = 0;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let mut next = statement.clone();
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                    && name.as_ref() == "store.unknown"
                    && arguments.len() >= 2
                    && Self::zero_offset(&arguments[2..])
                {
                    let (value, address) = (&arguments[0], &arguments[1]);
                    if let Some(target) = Self::resolve(address, &aliases)
                        && let SemanticExpressionKind::Parameter { index, .. } = &target.kind
                        && let Some(width) = widths.get(index)
                        && (*access_width == 0 || *access_width == *width)
                    {
                        next = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(target),
                                value: Arc::new(value.clone()),
                            },
                            evidence: statement.evidence.clone(),
                        };
                        folded += 1;
                    } else if matches!(address.kind, SemanticExpressionKind::Parameter { .. })
                        && Self::is_by_ref(address)
                        && let TypeConstraint::ManagedByRef {
                            ty: Some(whole_type),
                            ..
                        } = &address.ty
                        && let TypeConstraint::ManagedValue { ty: val_type, .. } = &value.ty
                        && TypeKey::same_definition(whole_type, val_type)
                    {
                        next = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(address.clone()),
                                value: Arc::new(value.clone()),
                            },
                            evidence: statement.evidence.clone(),
                        };
                        folded += 1;
                    } else if let Some(deref_target) = Self::try_dereference_typed_by_ref(
                        address,
                        *access_width,
                        lookup,
                        &context,
                        &statement.evidence,
                    ) {
                        next = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(deref_target),
                                value: Arc::new(value.clone()),
                            },
                            evidence: statement.evidence.clone(),
                        };
                        folded += 1;
                    }
                }

                let count = Cell::new(0);
                next = SemanticExpressionRewrite::statement(
                    &next,
                    &|expression: Arc<SemanticExpression>| {
                        Self::load(expression, &widths, &aliases, lookup, &context, &count)
                    },
                    false,
                );
                folded += count.get();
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

        if folded == 0 {
            ByRefParameterAccessFoldingResult { method, folded: 0 }
        } else {
            ByRefParameterAccessFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn has_typed_by_ref_expression(method: &SemanticMethod) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|expr| matches!(&expr.ty, TypeConstraint::ManagedByRef { ty: Some(_), .. }))
    }

    /// 对带 `ManagedByRef(T)` 类型的表达式作整宽零偏移解引用；结构体保留给字段折叠。
    fn try_dereference_typed_by_ref(
        address: &SemanticExpression,
        access_width: i32,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let TypeConstraint::ManagedByRef {
            ty: Some(referent), ..
        } = &address.ty
        else {
            return None;
        };
        if !matches!(
            address.kind,
            SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Parameter { .. }
        ) {
            return None;
        }
        let width = Self::key_width(referent, lookup, context)?;
        if access_width != 0 && access_width != width {
            return None;
        }
        let deref_type = Self::dereferenced_type(referent, lookup, context, evidence);
        let mut result = address.clone();
        result.ty = deref_type;
        Some(result)
    }

    pub fn try_primitive_view(key: &TypeKey, evidence: &EvidenceSet) -> Option<TypeConstraint> {
        if key.namespace.as_ref() != "System" {
            return None;
        }
        let int_ty =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            };
        match key.name.as_ref() {
            "Boolean" => Some(int_ty(1, Signedness::Unsigned, false)),
            "Byte" => Some(int_ty(8, Signedness::Unsigned, false)),
            "SByte" => Some(int_ty(8, Signedness::Signed, false)),
            "Int16" => Some(int_ty(16, Signedness::Signed, false)),
            "UInt16" => Some(int_ty(16, Signedness::Unsigned, false)),
            "Char" => Some(int_ty(16, Signedness::Unsigned, true)),
            "Int32" => Some(int_ty(32, Signedness::Signed, false)),
            "UInt32" => Some(int_ty(32, Signedness::Unsigned, false)),
            "Int64" => Some(int_ty(64, Signedness::Signed, false)),
            "UInt64" => Some(int_ty(64, Signedness::Unsigned, false)),
            "IntPtr" => Some(int_ty(64, Signedness::Signed, false)),
            "UIntPtr" => Some(int_ty(64, Signedness::Unsigned, false)),
            "Single" => Some(TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            }),
            "Double" => Some(TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            }),
            _ => None,
        }
    }

    fn dereferenced_type(
        key: &TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        if let Some(primitive) = Self::try_primitive_view(key, evidence) {
            return primitive;
        }
        if lookup.is_some_and(|l| l.is_value_type(key, Some(context)) == Some(true)) {
            TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            }
        } else {
            key.clone().into_ref(evidence)
        }
    }

    /// 形参本身，或只被 `L = p` 定义过的局部（换成那个形参）。
    fn resolve(
        address: &SemanticExpression,
        aliases: &HashMap<i32, SemanticExpression>,
    ) -> Option<SemanticExpression> {
        match &address.kind {
            SemanticExpressionKind::Parameter { .. } if Self::is_by_ref(address) => {
                Some(address.clone())
            }
            SemanticExpressionKind::Local { id, .. } => aliases.get(id).cloned(),
            _ => None,
        }
    }

    fn aliases(
        method: &SemanticMethod,
        widths: &HashMap<i32, i32>,
    ) -> HashMap<i32, SemanticExpression> {
        let mut candidates: HashMap<i32, Option<SemanticExpression>> = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            let source = match &value.kind {
                SemanticExpressionKind::Parameter { index, .. }
                    if Self::is_by_ref(value) && widths.contains_key(index) =>
                {
                    Some((**value).clone())
                }
                _ => None,
            };
            match candidates.get(id) {
                None => {
                    candidates.insert(*id, source);
                }
                Some(Some(known)) => {
                    let conflict = match (&source, known) {
                        (
                            Some(SemanticExpression {
                                kind: SemanticExpressionKind::Parameter { index: s, .. },
                                ..
                            }),
                            SemanticExpression {
                                kind: SemanticExpressionKind::Parameter { index: k, .. },
                                ..
                            },
                        ) => s != k,
                        _ => true,
                    };
                    if conflict {
                        candidates.insert(*id, None);
                    }
                }
                Some(None) => {
                    candidates.insert(*id, None);
                }
            }
        }
        candidates
            .into_iter()
            .filter_map(|(id, value)| value.map(|v| (id, v)))
            .collect()
    }

    fn load(
        expression: Arc<SemanticExpression>,
        widths: &HashMap<i32, i32>,
        aliases: &HashMap<i32, SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if name.as_ref() != "load.unknown"
            || arguments.is_empty()
            || !Self::zero_offset(&arguments[1..])
        {
            return expression;
        }
        let address = &arguments[0];
        if let Some(source) = Self::resolve(address, aliases)
            && let SemanticExpressionKind::Parameter { index, .. } = &source.kind
            && let Some(width) = widths.get(index)
            && (*access_width == 0 || *access_width == *width)
        {
            folded.set(folded.get() + 1);
            return Arc::new(source);
        }
        if let Some(deref) = Self::try_dereference_typed_by_ref(
            address,
            *access_width,
            lookup,
            context,
            &expression.evidence,
        ) {
            folded.set(folded.get() + 1);
            return Arc::new(deref);
        }
        expression
    }

    fn zero_offset(rest: &[SemanticExpression]) -> bool {
        rest.is_empty() || (rest.len() == 1 && SemanticConstants::try_int64(&rest[0]) == Some(0))
    }

    /// 被引用的变量占几个字节。
    fn referenced_width(
        ty: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::ManagedReference { .. } => Some(8),
            TypeConstraint::Integer { width, .. } => Some((*width / 8).max(1)),
            TypeConstraint::Float { width, .. } => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => {
                Self::referenced_width(underlying, lookup, context)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => Self::key_width(key, lookup, context),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                Self::key_width(key, lookup, context)
            }
            _ => None,
        }
    }

    fn key_width(
        key: &TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<i32> {
        if ManagedArrayType::is_array_key(key) {
            return Some(8);
        }
        if let Some(bytes) = Self::primitive(key) {
            return Some(bytes);
        }
        if lookup.is_some_and(|l| l.is_value_type(key, Some(context)) == Some(false)) {
            return Some(8);
        }
        // 枚举：按底层整型宽度匹配。
        if let Some(layout) = lookup.and_then(|l| l.value_type_instance_fields(key, Some(context)))
            && layout.len() == 1
            && layout[0].key.name.as_ref() == "value__"
            && let TypeConstraint::Integer {
                width: enum_bits, ..
            } = layout[0].ty
        {
            return Some((enum_bits / 8).max(1));
        }
        // 引用共享的开放泛型形参按 8 字节引用槽传递。
        if SharedGenericUseFolding::is_type_parameter(key)
            && lookup.is_none_or(|l| l.is_value_type(key, Some(context)).is_none())
        {
            return Some(8);
        }
        None
    }

    fn primitive(key: &TypeKey) -> Option<i32> {
        if key.namespace.as_ref() != "System" {
            return None;
        }
        match key.name.as_ref() {
            "Boolean" | "Byte" | "SByte" => Some(1),
            "Int16" | "UInt16" | "Char" => Some(2),
            "Int32" | "UInt32" | "Single" => Some(4),
            "Int64" | "UInt64" | "Double" | "IntPtr" | "UIntPtr" | "String" | "Object" => Some(8),
            _ => None,
        }
    }
}

trait IntoRef {
    fn into_ref(self, evidence: &EvidenceSet) -> TypeConstraint;
}

impl IntoRef for TypeKey {
    fn into_ref(self, evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::ManagedReference {
            ty: Some(self),
            evidence: evidence.clone(),
        }
    }
}
