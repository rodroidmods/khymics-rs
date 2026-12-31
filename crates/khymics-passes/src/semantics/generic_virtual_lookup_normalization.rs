//! Port of `Khymics.Decompiler/Semantics/GenericVirtualLookupNormalization.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

const METADATA_METHOD_PREFIX: &str = "metadata.method:";

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

/// 归一化泛型虚调用的 lookup 调用形状（多余的隐藏实参从 lookup 上削掉）。
pub struct GenericVirtualLookupNormalization;

impl GenericVirtualLookupNormalization {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let definitions = Self::single_definitions(&method);
        let mut every_definition: IndexMap<i32, Vec<ExprRef>> = IndexMap::new();
        for assign in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .filter_map(|statement| match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    Some((target.clone(), value.clone()))
                }
                _ => None,
            })
        {
            let SemanticExpressionKind::Local { id, .. } = &assign.0.kind else {
                unreachable!()
            };
            every_definition.entry(*id).or_default().push(assign.1);
        }

        let mut lookups: IndexSet<i32> = IndexSet::new();
        for call in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter(|node| matches!(node.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }))
        {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &call.kind
            else {
                continue;
            };
            // 这次 blr 经 `mi = 查找(项, M)` 走泛型虚派发时，把隐藏实参的局部记下来。
            if name.as_ref() == "call.indirect"
                && arguments.len() >= 2
                && let Some(hidden) = Self::is_loaded_from_hidden(&call, &definitions)
                && let Some(producers) = every_definition.get(&hidden)
                && !producers.is_empty()
                && producers.iter().all(|definition| {
                    matches!(&definition.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if name.as_ref() == "call.unknown" && arguments.len() >= 2 && Self::is_method_usage(&arguments[1], &definitions))
                })
                && producers.iter().any(|definition| {
                    matches!(&definition.kind, SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if arguments.len() > 2)
                })
            {
                lookups.insert(hidden);
            }
        }

        if lookups.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && lookups.contains(id)
                        && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                            if name.as_ref() == "call.unknown" && arguments.len() > 2)
                    {
                        let SemanticExpressionKind::RuntimeIntrinsic { operation: _, name, arguments, access, is_slot_address, access_width, structure_return, calls_resolved_method, float_registers, argument_registers, usage_method, usage_field } = &value.kind else {
                            unreachable!()
                        };
                        return SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                        name: name.clone(),
                                        arguments: Arc::from(arguments[..2].to_vec()),
                                        access: access.clone(),
                                        is_slot_address: *is_slot_address,
                                        access_width: *access_width,
                                        structure_return: structure_return.clone(),
                                        calls_resolved_method: *calls_resolved_method,
                                        float_registers: float_registers.clone(),
                                        argument_registers: argument_registers.clone(),
                                        usage_method: usage_method.clone(),
                                        usage_field: usage_field.clone(),
                                    },
                                    ty: value.ty.clone(),
                                    evidence: value.evidence.clone(),
                                }),
                            },
                            evidence: statement.evidence.clone(),
                        };
                    }
                    statement.clone()
                })
                .collect();
            if !SemanticStatement::slice_ptr_eq(&statements, &block.statements) {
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

    /// 这次 blr 经 `mi = 查找(项, M)` 走泛型虚派发时给出 M（usage 本身）。
    pub fn looked_up_method(call: &ExprRef, definitions: &Definitions) -> Option<ExprRef> {
        let hidden = Self::is_loaded_from_hidden(call, definitions)?;
        let definition = definitions.get(&hidden)?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &definition.kind
        else {
            return None;
        };
        if name.as_ref() != "call.unknown" || arguments.len() < 2 {
            return None;
        }
        let (entry, generic) = (&arguments[0], &arguments[1]);
        if Self::is_method_usage(entry, definitions) {
            return None;
        }
        let through = Self::through(generic, definitions);
        match &through.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with(METADATA_METHOD_PREFIX) =>
            {
                Some(through)
            }
            _ => None,
        }
    }

    /// blr 目标（最后一个实参）是从隐藏实参读出来的时，给出隐藏实参的局部。
    pub fn is_loaded_from_hidden(call: &ExprRef, definitions: &Definitions) -> Option<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }
        let last = Self::through(
            &Arc::new(arguments[arguments.len() - 1].clone()),
            definitions,
        );
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: load_name,
            arguments: load_arguments,
            ..
        } = &last.kind
        else {
            return None;
        };
        if !load_name.starts_with("load.") || load_arguments.is_empty() {
            return None;
        }
        let root = Self::root(&load_arguments[0], definitions)?;
        // 隐藏实参不一定位于 ^2，扫描 [1..^1) 查找与目标基址同根的局部。
        let mut index = arguments.len() - 2;
        loop {
            if matches!(&arguments[index].kind, SemanticExpressionKind::Local { .. })
                && Self::root(&arguments[index], definitions) == Some(root)
            {
                return Some(root);
            }
            if index <= 1 {
                return None;
            }
            index -= 1;
        }
    }

    fn is_method_usage(expression: &SemanticExpression, definitions: &Definitions) -> bool {
        matches!(&Self::through(&Arc::new(expression.clone()), definitions).kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with(METADATA_METHOD_PREFIX))
    }

    fn root(expression: &SemanticExpression, definitions: &Definitions) -> Option<i32> {
        let mut root: Option<i32> = None;
        let mut current = Arc::new(expression.clone());
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            root = Some(*id);
            let Some(definition) = definitions.get(id) else {
                break;
            };
            current = definition.clone();
        }
        root
    }

    fn through(expression: &SemanticExpression, definitions: &Definitions) -> ExprRef {
        let mut current = Arc::new(expression.clone());
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let Some(definition) = definitions.get(id) else {
                break;
            };
            current = definition.clone();
        }
        current
    }

    fn single_definitions(method: &SemanticMethod) -> Definitions {
        let mut all: IndexMap<i32, Vec<ExprRef>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                all.entry(*id).or_default().push(value.clone());
            }
        }
        let mut definitions: Definitions = IndexMap::new();
        for (id, list) in &all {
            if list.len() == 1 {
                definitions.insert(*id, list[0].clone());
            }
        }
        for _round in 0..3 {
            let mut added = false;
            for (id, list) in &all {
                if list.len() < 2 || definitions.contains_key(id) {
                    continue;
                }
                let first = Self::through(&list[0], &definitions);
                let mut agree = true;
                for other in list.iter().skip(1) {
                    let other = Self::through(other, &definitions);
                    let both_metadata = matches!(&first.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n1, .. }
                        if matches!(&other.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n2, .. } if n1 == n2 && n1.starts_with(METADATA_METHOD_PREFIX)));
                    if !SemanticDefinitions::structurally_equal(&first, &other) && !both_metadata {
                        agree = false;
                        break;
                    }
                }
                if agree {
                    definitions.insert(*id, first);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        definitions
    }
}
