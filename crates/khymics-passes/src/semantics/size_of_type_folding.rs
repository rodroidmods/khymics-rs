//! Port of `Khymics.Decompiler/Semantics/SizeOfTypeFolding.cs`.

use std::cell::Cell;
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticMethod, Signedness, TypeConstraint,
};

use super::allocation_ctor_folding::try_parse_type_usage_name;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IStaticFieldLookup;

/// C# `SizeOfTypeFoldingResult`（`SemanticMethod Method, int Folded`）。
pub struct SizeOfTypeFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把还挂着的 `il2cpp_codegen_sizeof` 收成 `sizeof(T)`。
/// 2022+ 是 `klass->stack_slot_size`；2021 是 `instance_size - sizeof(Il2CppObject)`。
pub struct SizeOfTypeFolding;

impl SizeOfTypeFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> SizeOfTypeFoldingResult {
        let Some(lookup) = lookup else {
            return SizeOfTypeFoldingResult { method, folded: 0 };
        };
        let stack_ok = lookup
            .class_stack_slot_size_displacement()
            .is_some_and(|v| v > 0);
        let instance_ok = lookup
            .class_instance_size_displacement()
            .is_some_and(|v| v > 0);
        if !stack_ok && !instance_ok {
            return SizeOfTypeFoldingResult { method, folded: 0 };
        }
        // klass 常先放进局部（`x8 = metadata.type::T(); load(x8, stack_slot_size)`）：顺着只赋值一次的局部看。
        let definitions = SemanticDefinitions::collect(&method);
        let folded_count = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let before = folded_count.get();
            let statements: Vec<_> = block
                .statements
                .iter()
                .map(|statement| {
                    SemanticExpressionMap::map_statement(statement, &|expression: Arc<
                        SemanticExpression,
                    >| {
                        fold(expression, lookup, &definitions, &folded_count)
                    })
                })
                .collect();
            if folded_count.get() != before {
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
        let folded = folded_count.get();
        if folded == 0 {
            SizeOfTypeFoldingResult { method, folded }
        } else {
            SizeOfTypeFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }
}

fn fold(
    expression: Arc<SemanticExpression>,
    lookup: &dyn IStaticFieldLookup,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    folded: &Cell<i32>,
) -> Arc<SemanticExpression> {
    let Some(ty) = try_sizeof_type(&expression, lookup, definitions) else {
        return expression;
    };
    folded.set(folded.get() + 1);
    let evidence = expression.evidence.clone();
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("sizeof"),
            arguments: Arc::from(vec![(*ty).clone()]),
            access: None,
            is_slot_address: false,
            access_width: 0,
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::new()),
            argument_registers: Arc::from(Vec::new()),
            usage_method: None,
            usage_field: None,
        },
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        evidence,
    ))
}

fn try_sizeof_type(
    expression: &SemanticExpression,
    lookup: &dyn IStaticFieldLookup,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<Arc<SemanticExpression>> {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && operator.as_ref() == "-"
        && let Some(header) = lookup.object_header_size()
        && header > 0
        && SemanticConstants::try_int64(right) == Some(header)
        && let Some(ty) =
            is_class_word(left, lookup.class_instance_size_displacement(), definitions)
    {
        return Some(ty);
    }
    is_class_word(
        expression,
        lookup.class_stack_slot_size_displacement(),
        definitions,
    )
}

fn is_class_word(
    expression: &SemanticExpression,
    offset: Option<i64>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<Arc<SemanticExpression>> {
    let displacement = offset?;
    if displacement <= 0 {
        return None;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if !(name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
        || arguments.len() < 2
        || SemanticConstants::try_int64(&arguments[1]) != Some(displacement)
    {
        return None;
    }
    is_type_info(&arguments[0], definitions)
}

fn is_type_info(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<Arc<SemanticExpression>> {
    let mut current = Arc::new(expression.clone());
    for _ in 0..6 {
        current = SemanticDefinitions::deref(&current, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
            && (name.as_ref().starts_with("typeof:")
                || name.as_ref().starts_with("metadata.type:")
                || try_parse_type_usage_name(name).is_some())
        {
            return Some(current);
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !(name.as_ref() == "load.unknown"
            || name.as_ref() == "load.compound"
            || name.as_ref() == "load.compound_part")
            || arguments.is_empty()
        {
            return None;
        }
        current = Arc::new(arguments[0].clone());
    }
    None
}
