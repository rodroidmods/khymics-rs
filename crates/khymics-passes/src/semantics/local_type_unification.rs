//! Port of `Khymics.Decompiler/Semantics/AccessPaths/LocalTypeUnification.cs`.
//!
//! 引擎二（类型）的第一步：同一个局部的类型按 id 统一。只消除矛盾，不发明类型；
//! 有两种不同的硬类型就不动。
//!
//! NOTE(port): `SemanticDefinitions.ByRefArguments`（Wave 0 foundation）与
//! `DefinitionCoverage.Uncovered`（F5 `Types/DefinitionCoverage.cs`）尚未落地，
//! 按 C# 签名引用，lead 接入后即自动生效；见文件内两处调用。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::{AccessPathFacts, same_type};
use super::access_path_folding::{AccessPathFolding, AccessPathFoldingResult};

pub struct LocalTypeUnification;

impl LocalTypeUnification {
    pub fn apply(method: SemanticMethod) -> AccessPathFoldingResult {
        let mut strong: IndexMap<i32, TypeConstraint> = IndexMap::new();
        let mut conflicted: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    match &expr.kind {
                        SemanticExpressionKind::AddressOf { target } => {
                            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                conflicted.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Unary { operator, operand }
                            if operator.to_ascii_lowercase().contains("addr")
                                || matches!(operator.as_ref(), "&" | "ref" | "out") =>
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                                conflicted.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Local { id, .. } if Self::is_strong(&expr.ty) => {
                            if let Some(seen) = strong.get(id)
                                && !Self::same_strong(seen, &expr.ty)
                            {
                                conflicted.insert(*id);
                            }
                            strong.entry(*id).or_insert_with(|| expr.ty.clone());
                        }
                        _ => {}
                    }
                }
            }
        }
        // out/ref 实参写入不在 Assign 左侧出现，不能跨活区间强行统一。
        // NOTE(port): `SemanticDefinitions::by_ref_arguments`（foundation）。
        conflicted.extend(
            super::semantic_definitions::SemanticDefinitions::by_ref_arguments(&method, None),
        );

        for statement in Self::all_statements(&method) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let Some(ty) = strong.get(id)
                && !Self::is_compatible_assigned_value(ty, &target.ty, value)
            {
                conflicted.insert(*id);
            }
        }

        // 非严格 SSA：有使用没被定义覆盖的局部，同号在别处可能是另一个值，不统一。
        // NOTE(port): `DefinitionCoverage::uncovered`（F5）。
        conflicted.extend(super::definition_coverage::DefinitionCoverage::uncovered(
            &method,
        ));
        for id in &conflicted {
            strong.shift_remove(id);
        }
        if strong.is_empty() {
            return AccessPathFoldingResult { method, folded: 0 };
        }

        let folded = Cell::new(0i32);
        let blocks: Vec<khymics_core::ir::SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| khymics_core::ir::SemanticBlock {
                id: block.id,
                statements: block
                    .statements
                    .iter()
                    .map(|statement| {
                        SemanticExpressionMap::map_statement(statement, &|expression| {
                            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                                && let Some(unified) = strong.get(id)
                                && Self::is_weak_for(unified, &expression.ty)
                            {
                                folded.set(folded.get() + 1);
                                return Arc::new(SemanticExpression {
                                    kind: expression.kind.clone(),
                                    ty: unified.clone(),
                                    evidence: expression.evidence.clone(),
                                });
                            }
                            expression
                        })
                    })
                    .collect(),
                exception_successors: block.exception_successors.clone(),
            })
            .collect();
        let folded = folded.get();
        if folded == 0 {
            AccessPathFoldingResult { method, folded: 0 }
        } else {
            AccessPathFoldingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded,
            }
        }
    }

    fn all_statements(method: &SemanticMethod) -> Vec<SemanticStatement> {
        let mut out = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                out.push(statement.clone());
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Lambda { body, graph, .. } = &expr.kind {
                        out.extend(body.iter().cloned());
                        if let Some(graph) = graph {
                            for b in &graph.blocks {
                                out.extend(b.statements.iter().cloned());
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// 校验对硬类型局部 `strong` 的单次赋值右值是否相容。
    fn is_compatible_assigned_value(
        strong: &TypeConstraint,
        target_type: &TypeConstraint,
        value: &SemanticExpression,
    ) -> bool {
        if Self::same_strong(strong, &value.ty) {
            return true;
        }
        if !Self::is_weak_for(strong, &value.ty) {
            return false;
        }
        if matches!(strong, TypeConstraint::ManagedValue { .. }) {
            return matches!(value.ty, TypeConstraint::Unknown { .. })
                || (matches!(
                    value.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::RuntimeIntrinsic { .. }
                ) || matches!(
                    &value.kind,
                    SemanticExpressionKind::Call { method: None, .. }
                ) && matches!(value.ty, TypeConstraint::Integer { width: 64, .. }));
        }
        // ManagedReference: null / 0 常量恒相容
        if let SemanticExpressionKind::Constant { value: raw, .. } = &value.kind
            && (matches!(raw, khymics_core::ir::ConstValue::Null)
                || AccessPathFacts::try_integer(value) == Some(0))
        {
            return true;
        }
        // 明确的非引用运算 / 常量 / 地址
        let is_non_ref_op = matches!(
            value.kind,
            SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::AddressOf { .. }
                | SemanticExpressionKind::StackAlloc { .. }
        ) || matches!(
            &value.kind,
            SemanticExpressionKind::Unary { operator, .. }
                if !matches!(operator.as_ref(), "cast" | "copy" | "as")
        );
        if is_non_ref_op {
            return false;
        }
        if matches!(value.ty, TypeConstraint::Unknown { .. })
            || matches!(&value.ty, TypeConstraint::ManagedReference { ty: None, .. })
        {
            return true;
        }
        if let TypeConstraint::ManagedReference {
            ty: Some(rhs_key), ..
        } = &value.ty
        {
            if rhs_key.full_name() == "System.Array" {
                return ManagedArrayType::is_array(strong)
                    && (Self::same_strong(strong, target_type)
                        || matches!(
                            value.kind,
                            SemanticExpressionKind::Call { .. }
                                | SemanticExpressionKind::Local { .. }
                        ));
            }
            if rhs_key.full_name() == "System.Object" {
                return Self::same_strong(strong, target_type)
                    || matches!(value.kind, SemanticExpressionKind::Local { .. });
            }
        }
        // Integer(64) / NativePointer(null): 仅当右值是未解析临时/局部拷贝时才相容。
        matches!(
            value.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) || matches!(
            &value.kind,
            SemanticExpressionKind::Call { method: None, .. }
        ) || Self::same_strong(strong, target_type)
    }

    fn is_strong(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => !Self::is_generic_root(key),
            TypeConstraint::ManagedValue { ty, .. } => !Self::is_primitive_value(ty),
            _ => false,
        }
    }

    /// 对 `strong` 这种硬类型来说，`ty` 这次出现是不是只是没定下来。
    fn is_weak_for(strong: &TypeConstraint, ty: &TypeConstraint) -> bool {
        if matches!(strong, TypeConstraint::ManagedValue { .. }) {
            matches!(
                ty,
                TypeConstraint::Unknown { .. } | TypeConstraint::Integer { width: 64, .. }
            )
        } else {
            Self::is_weak(ty)
        }
    }

    fn is_primitive_value(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Boolean"
                    | "Char"
                    | "SByte"
                    | "Byte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "Single"
                    | "Double"
                    | "IntPtr"
                    | "UIntPtr"
                    | "Void"
            )
    }

    fn is_weak(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Unknown { .. } => true,
            TypeConstraint::NativePointer { pointee: None, .. } => true,
            TypeConstraint::Integer { width: 64, .. } => true,
            TypeConstraint::ManagedReference { ty: None, .. } => true,
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Self::is_generic_root(key),
            _ => false,
        }
    }

    fn is_generic_root(key: &TypeKey) -> bool {
        matches!(key.full_name().as_str(), "System.Object" | "System.Array")
    }

    fn same_strong(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::ManagedReference { ty: a, .. },
                TypeConstraint::ManagedReference { ty: b, .. },
            ) => same_type(a.as_ref(), b.as_ref()),
            (
                TypeConstraint::ManagedValue { ty: x, .. },
                TypeConstraint::ManagedValue { ty: y, .. },
            ) => same_type(Some(x), Some(y)),
            _ => false,
        }
    }
}
