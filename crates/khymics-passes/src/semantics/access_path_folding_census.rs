//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.Census.cs`.
//!
//! 表达式文本走 `SemanticDump::expression`（`semantic_dump.rs` 已落地全形）；
//! `OriginTrace::describe` 按现有 Rust 签名。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::linear_address::AddressEvaluator;
use super::semantic_resolvers::IInstanceFieldLookup;
use crate::analysis::origins::OriginTrace;

impl AccessPathFolding {
    /// 残留普查：每个没收掉的 `load/store.unknown` 打一行 `[access] 方法 \t 种类 \t 原因码 \t 地址`。
    pub(crate) fn census(method: &SemanticMethod, resolver: &mut AccessPathResolver) {
        let facts = Arc::new(AccessPathFacts::new(method, None));
        let mut evaluator = AddressEvaluator::new(facts.clone());
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                evaluator.use_site = Some((block.id, index as i32));
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && name.as_ref() == "store.unknown"
                {
                    let (value_opt, address) =
                        match Self::store_address_full(statement, &mut evaluator) {
                            Some((v, a)) => (Some(v), Some(a)),
                            None => (None, None),
                        };
                    let failure = if address.is_none() {
                        Some("arity".to_string())
                    } else {
                        None
                    };
                    let value_ty = value_opt
                        .as_ref()
                        .map(|v| v.ty.clone())
                        .unwrap_or_else(|| TypeConstraint::unknown(statement.evidence.clone()));
                    let reason = failure
                        .or_else(|| {
                            address.as_ref().and_then(|a| {
                                Self::census_reason(a, &value_ty, &statement.evidence, resolver)
                            })
                        })
                        .unwrap_or_else(|| "resolved-late".to_string());
                    let addr_expr = if arguments.len() > 1 {
                        Some(Arc::new(arguments[1].clone()))
                    } else {
                        None
                    };
                    let mut store_reason =
                        Self::phi_reason(addr_expr.as_deref(), &facts).unwrap_or(reason);
                    if store_reason.starts_with("base-missing") {
                        store_reason.push('|');
                        store_reason.push_str(&Self::origin_of(addr_expr.as_deref(), &facts));
                    }
                    Self::report(
                        method,
                        "store",
                        &store_reason,
                        arguments,
                        Some(&statement.evidence),
                        Some(&resolver.lookup),
                    );
                }
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && name.as_ref() == "store.compound"
                {
                    let reason = if Self::span_store(statement, &mut evaluator, resolver).is_none()
                    {
                        "span".to_string()
                    } else {
                        "resolved-late".to_string()
                    };
                    Self::report(
                        method,
                        "store.compound",
                        &reason,
                        arguments,
                        Some(&statement.evidence),
                        Some(&resolver.lookup),
                    );
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &expression.kind
                        && matches!(
                            name.as_ref(),
                            "load.compound_part"
                                | "load.register_lane"
                                | "load.compound"
                                | "store.compound"
                        )
                        && !arguments.is_empty()
                    {
                        let operand = Arc::new(arguments[0].clone());
                        let kind = match &operand.kind {
                            SemanticExpressionKind::Field { .. }
                                if matches!(
                                    operand.ty,
                                    TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
                                ) =>
                            {
                                "adjacent-scalar-field".to_string()
                            }
                            SemanticExpressionKind::RuntimeIntrinsic { name: n, .. }
                                if n.starts_with("arm64.") =>
                            {
                                format!("simd:{n}")
                            }
                            _ if matches!(operand.ty, TypeConstraint::ManagedValue { .. }) => {
                                "typed-value".to_string()
                            }
                            _ => Self::origin_of(Some(&operand), &facts),
                        };
                        let used = match &expression.ty {
                            TypeConstraint::Float { width, .. } => width / 8,
                            TypeConstraint::Integer { width, .. } => width / 8,
                            _ => 0,
                        };
                        Self::report(
                            method,
                            name,
                            &format!("lane|{kind}|w{access_width}|t{used}"),
                            arguments,
                            Some(&expression.evidence),
                            Some(&resolver.lookup),
                        );
                    }
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                    else {
                        continue;
                    };
                    if name.as_ref() != "load.unknown" {
                        continue;
                    }
                    let (address, failure) = Self::load_address(&expression, &mut evaluator);
                    let reason = failure
                        .or_else(|| {
                            address.as_ref().and_then(|a| {
                                Self::census_reason(
                                    a,
                                    &expression.ty,
                                    &expression.evidence,
                                    resolver,
                                )
                            })
                        })
                        .unwrap_or_else(|| "resolved-late".to_string());
                    let first = arguments.first().map(|a| Arc::new(a.clone()));
                    let mut load_reason =
                        Self::phi_reason(first.as_deref(), &facts).unwrap_or(reason);
                    if load_reason.starts_with("base-missing") {
                        load_reason.push('|');
                        load_reason.push_str(&Self::origin_of(first.as_deref(), &facts));
                    }
                    Self::report(
                        method,
                        "load",
                        &load_reason,
                        arguments,
                        Some(&expression.evidence),
                        Some(&resolver.lookup),
                    );
                }
            }
        }
        let _ = TypeKey::default();
    }

    fn census_reason(
        address: &super::linear_address::LinearAddress,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
    ) -> Option<String> {
        // C# `resolver.Resolve(address, access, evidence, out failure)` 的 failure。
        resolver.resolve_with_failure(address, access, evidence).1
    }

    /// 地址是写多次的局部：多半是尾合并，单独计数。
    fn phi_reason(address: Option<&SemanticExpression>, facts: &AccessPathFacts) -> Option<String> {
        match address {
            Some(e) if matches!(&e.kind, SemanticExpressionKind::Local { id, .. } if facts.assign_count(*id) >= 2) => {
                Some("phi-address".to_string())
            }
            _ => None,
        }
    }

    /// 无类型基址局部的来源：它的（唯一）定义是什么种类的表达式。
    fn origin_of(address: Option<&SemanticExpression>, facts: &AccessPathFacts) -> String {
        let mut current: Option<Arc<SemanticExpression>> = address.map(|e| Arc::new(e.clone()));
        for _ in 0..12 {
            let Some(cur) = current else {
                break;
            };
            match &cur.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if facts.assign_count(*id) == 0 {
                        return "local:undefined".to_string();
                    }
                    if facts.assign_count(*id) > 1 {
                        return "local:multi".to_string();
                    }
                    current = facts.single_definition(*id);
                    continue;
                }
                SemanticExpressionKind::Binary { left, .. } => {
                    current = Some(left.clone());
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if (name.as_ref() == "ptr.add" || name.as_ref() == "arm64.add")
                    && arguments.len() == 2 =>
                {
                    current = Some(Arc::new(
                        if matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. }) {
                            arguments[1].clone()
                        } else {
                            arguments[0].clone()
                        },
                    ));
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
                    && !arguments.is_empty() =>
                {
                    current = Some(Arc::new(arguments[0].clone()));
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    return format!("intrinsic:{}", name.split(':').next().unwrap_or(""));
                }
                SemanticExpressionKind::Unknown { reason, .. } => {
                    return if reason.contains("sp") {
                        "unknown:lost-sp".to_string()
                    } else {
                        "unknown:other".to_string()
                    };
                }
                SemanticExpressionKind::Field { .. } => {
                    return if matches!(
                        cur.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Unknown { .. }
                            | TypeConstraint::NativePointer { .. }
                    ) {
                        "field:untyped-pointer".to_string()
                    } else {
                        "field:typed".to_string()
                    };
                }
                SemanticExpressionKind::Parameter { .. } => {
                    return if matches!(
                        cur.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Unknown { .. }
                            | TypeConstraint::NativePointer { .. }
                    ) {
                        "param:untyped".to_string()
                    } else {
                        "param:typed".to_string()
                    };
                }
                SemanticExpressionKind::Call { method, .. } => {
                    return if method.is_none() {
                        "call:unresolved".to_string()
                    } else {
                        "call:resolved".to_string()
                    };
                }
                _ => return cur.kind.variant_name_census(),
            }
        }
        "deep".to_string()
    }

    fn report(
        method: &SemanticMethod,
        kind: &str,
        reason: &str,
        arguments: &[SemanticExpression],
        evidence: Option<&EvidenceSet>,
        lookup: Option<&Arc<dyn IInstanceFieldLookup>>,
    ) {
        let origin = evidence.and_then(|ev| {
            OriginTrace::describe(
                &method.method,
                ev,
                kind.starts_with("store"),
                lookup.map(|a| Arc::clone(a)),
            )
        });
        let args: Vec<String> = arguments
            .iter()
            .map(super::semantic_dump::SemanticDump::expression)
            .collect();
        let mut line = format!(
            "[access] {}\t{}\t{}\t{}",
            method.method,
            kind,
            reason,
            args.join(", ")
        );
        if OriginTrace::enabled() {
            line.push('\t');
            line.push_str(origin.as_deref().unwrap_or("no-site\t\t"));
        }
        eprintln!("{line}");
    }
}

trait VariantNameCensus {
    fn variant_name_census(&self) -> String;
}

impl VariantNameCensus for SemanticExpressionKind {
    fn variant_name_census(&self) -> String {
        match self {
            SemanticExpressionKind::Constant { .. } => "Constant",
            SemanticExpressionKind::Parameter { .. } => "Parameter",
            SemanticExpressionKind::Local { .. } => "Local",
            SemanticExpressionKind::Binary { .. } => "Binary",
            SemanticExpressionKind::Unary { .. } => "Unary",
            SemanticExpressionKind::Call { .. } => "Call",
            SemanticExpressionKind::Field { .. } => "Field",
            SemanticExpressionKind::ArrayElement { .. } => "ArrayElement",
            SemanticExpressionKind::StackAlloc { .. } => "StackAlloc",
            SemanticExpressionKind::Dereference { .. } => "Dereference",
            SemanticExpressionKind::AddressOf { .. } => "AddressOf",
            SemanticExpressionKind::NewObject { .. } => "NewObject",
            SemanticExpressionKind::NewArray { .. } => "NewArray",
            SemanticExpressionKind::Lambda { .. } => "Lambda",
            SemanticExpressionKind::Await { .. } => "Await",
            SemanticExpressionKind::RuntimeIntrinsic { .. } => "RuntimeIntrinsic",
            SemanticExpressionKind::Unknown { .. } => "Unknown",
        }
        .to_string()
    }
}
