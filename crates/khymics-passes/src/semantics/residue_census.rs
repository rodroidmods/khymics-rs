//! Port of `Khymics.Decompiler/Semantics/ResidueCensus.cs`.
//! NOTE(port): dump text uses `Debug` formatting — full `SemanticDump`
//! statement/expression printer is not yet ported (only `type_name`);
//! line shape (tab fields, clip, definition chain) is faithful.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::evidence::EvidenceSourceKind;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatementKind,
};

use super::semantic_definitions::SemanticDefinitions;

pub struct ResidueCensus;

impl ResidueCensus {
    pub fn enabled() -> bool {
        crate::cached_env!("IL2CPP_TRACE_RESIDUE") == Some("1")
    }

    pub fn report(method: SemanticMethod) -> SemanticMethod {
        if !enabled() {
            return method;
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut output = String::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    access_width,
                    arguments,
                    ..
                } = &statement.kind
                {
                    let args: Vec<Arc<SemanticExpression>> =
                        arguments.iter().map(|a| Arc::new(a.clone())).collect();
                    line(
                        &mut output,
                        &method,
                        name,
                        *access_width,
                        &statement.evidence,
                        &format!("{:?}", statement),
                        args.iter(),
                        &definitions,
                    );
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        access_width,
                        arguments,
                        ..
                    } = &expression.kind
                    {
                        let args: Vec<Arc<SemanticExpression>> =
                            arguments.iter().map(|a| Arc::new(a.clone())).collect();
                        line(
                            &mut output,
                            &method,
                            name,
                            *access_width,
                            &expression.evidence,
                            &format!("{:?}", expression),
                            args.iter(),
                            &definitions,
                        );
                    }
                }
            }
        }
        if !output.is_empty() {
            eprint!("{output}");
        }
        method
    }
}

fn enabled() -> bool {
    ResidueCensus::enabled()
}

fn line(
    output: &mut String,
    method: &SemanticMethod,
    name: &str,
    width: i32,
    evidence: &khymics_core::evidence::EvidenceSet,
    text: &str,
    arguments: std::slice::Iter<'_, Arc<SemanticExpression>>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) {
    let address = evidence
        .items()
        .iter()
        .filter(|item| item.source_kind == EvidenceSourceKind::Instruction)
        .filter_map(|item| item.address_start)
        .min()
        .unwrap_or(0);
    output.push_str("[residue]\t");
    output.push_str(&method.method.declaring_type.full_name());
    output.push_str("::");
    output.push_str(&method.method.name);
    output.push('\t');
    output.push_str(name);
    output.push('\t');
    output.push_str(&width.to_string());
    output.push_str(&format!("\t0x{address:X}\t{}", clip(text, 400)));
    let mut seen: HashSet<i32> = HashSet::new();
    for argument in arguments {
        definitions_of(output, argument, definitions, &mut seen, 0);
    }
    output.push('\n');
}

fn definitions_of(
    output: &mut String,
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    seen: &mut HashSet<i32>,
    depth: usize,
) {
    for local in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            continue;
        };
        if depth > 3 || !seen.insert(*id) {
            continue;
        }
        let Some(defined) = definitions.get(id) else {
            continue;
        };
        output.push_str(&format!("\t#{id}={}", clip(&format!("{:?}", defined), 240)));
        definitions_of(output, defined, definitions, seen, depth + 1);
    }
}

fn clip(text: &str, limit: usize) -> String {
    let clipped = if text.len() <= limit {
        text.to_string()
    } else {
        format!("{}…", &text[..limit])
    };
    clipped.replace('\t', " ").replace('\n', " ")
}
