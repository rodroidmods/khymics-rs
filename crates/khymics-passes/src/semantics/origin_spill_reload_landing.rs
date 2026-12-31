//! Port of `Khymics.Decompiler/Semantics/OriginSpillReloadLanding.cs`.
//!
//! 溢出到帧上再读回的值就是存进去的那颗（docs/ORIGIN_ENGINE.md §8.2 的「存储值是别的 SSA 值的读」）。
//! 只换读，不动写：没人读的写由原来的死写清理去掉。

use std::cell::Cell;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticMethod,
    SemanticStatementKind, TypeConstraint,
};

use super::origin_frame_nodes::OriginFrameNodes;
use super::origin_semantic_frame::OriginSemanticFrame;
use crate::analysis::origins::linear_form::OriginRootKind;
use crate::analysis::origins::origin_analysis::{AddressKind, OriginFacts};
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::origins::origin_types::{OriginTypes, RuntimeKind};
use crate::analysis::specialization::runtime_specializer::{
    OperationMatchKey, operation_match_key,
};

pub struct OriginSpillReloadLanding;

impl OriginSpillReloadLanding {
    pub fn apply(method: SemanticMethod) -> (SemanticMethod, i32) {
        let Some(facts) = OriginScope::current() else {
            return (method, 0);
        };
        let Some(types) = OriginScope::current_types() else {
            return (method, 0);
        };
        let has_read = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| {
                khymics_core::ir::SemanticExpressionWalk::any_statement(
                    statement,
                    &mut |expr| Self::is_read(expr),
                )
            });
        if !has_read {
            return (method, 0);
        }

        let frame = OriginSemanticFrame::for_frame(&facts, &types, &method);
        if !frame.is_usable {
            return (method, 0);
        }

        let nodes = OriginFrameNodes::new(
            facts.clone_for_frame(),
            &method,
            Some(frame.shallow_clone()),
        );
        // 存储指令 → 写它的那一句（同一条指令对上两句的不认）。
        let mut written: IndexMap<OperationMatchKey, Option<khymics_core::ir::SemanticStatement>> =
            IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && let Some(operation) = OriginFrameNodes::store_operation(&facts, statement)
            {
                let key = operation_match_key(&operation);
                if written.contains_key(&key) {
                    written.insert(key, None);
                } else {
                    written.insert(key, Some(statement.clone()));
                }
            }
        }

        let landed = Cell::new(0);
        let trace = crate::cached_env!("IL2CPP_TRACE_ORIGINS") == Some("1");
        let method_name = method.method.name.clone();
        let mut blocks: Vec<khymics_core::ir::SemanticBlock> =
            Vec::with_capacity(method.blocks.len());
        for block in method.blocks.iter() {
            let block_has_read = block.statements.iter().any(|statement| {
                khymics_core::ir::SemanticExpressionWalk::any_statement(
                    statement,
                    &mut |expr| Self::is_read(expr),
                )
            });
            if !block_has_read {
                blocks.push(block.clone());
                continue;
            }
            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let statement_has_read = khymics_core::ir::SemanticExpressionWalk::any_statement(
                    statement,
                    &mut |expr| Self::is_read(expr),
                );
                if !statement_has_read {
                    statements.push(statement.clone());
                    continue;
                }
                let before = landed.get();
                let facts_ref = &facts;
                let types_ref = &types;
                let nodes_ref = &nodes;
                let frame_ref = &frame;
                let written_ref = &written;
                let landed_ref = &landed;
                let method_name_ref = &method_name;
                statements.push(SemanticExpressionMap::map_statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::land(
                            expression,
                            facts_ref,
                            types_ref,
                            nodes_ref,
                            frame_ref,
                            written_ref,
                            landed_ref,
                            trace,
                            method_name_ref,
                        )
                    },
                ));
                if landed.get() != before {
                    changed = true;
                }
            }
            if changed {
                let mut next = block.clone();
                next.statements = Arc::from(statements);
                blocks.push(next);
            } else {
                blocks.push(block.clone());
            }
        }

        let landed_count = landed.get();
        if landed_count == 0 {
            return (method, 0);
        }
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.blocks = blocks;
        result.copy_metadata_from(&method, true);
        (result, landed_count)
    }

    #[allow(clippy::too_many_arguments)]
    fn land(
        expression: Arc<SemanticExpression>,
        facts: &OriginFacts,
        types: &OriginTypes,
        nodes: &OriginFrameNodes,
        frame: &crate::analysis::origins::frame_contents::FrameContents<'static>,
        written: &IndexMap<OperationMatchKey, Option<khymics_core::ir::SemanticStatement>>,
        landed: &Cell<i32>,
        trace: bool,
        method_name: &Arc<str>,
    ) -> Arc<SemanticExpression> {
        if !Self::is_read(&expression) {
            return expression;
        }
        let Some((position, start, end)) = nodes.read(&expression) else {
            return expression;
        };
        let Some(only) = frame.single_store_at(&position, start, end) else {
            return expression;
        };
        let (Some(source), Some(stored)) = (&only.operation, only.value) else {
            return expression;
        };
        let Some(described) = facts.method().values.get(&stored) else {
            return expression;
        };
        if described.width != 8 * (end - start) as i32
            || !Self::is_scalar_word(facts, types, stored)
        {
            return expression;
        }
        let Some(Some(statement)) = written.get(&operation_match_key(source)) else {
            return expression;
        };
        let SemanticStatementKind::StoreIntrinsic {
            arguments,
            value_count,
            ..
        } = &statement.kind
        else {
            return expression;
        };
        let Some(values_start) = statement.known_address_start() else {
            return expression;
        };
        let _ = values_start;
        let Some(site) = facts.site_of_operation(source) else {
            return expression;
        };
        let Some(lane) = site.values.iter().position(|value| *value == stored) else {
            return expression;
        };
        if lane >= *value_count as usize || lane >= arguments.len() {
            return expression;
        }
        let carrier = &arguments[lane];
        let SemanticExpressionKind::Local { id: carrier_id, .. } = &carrier.kind else {
            return expression;
        };
        let Some((_, carried)) = OriginScope::try_value(carrier) else {
            return expression;
        };
        if carried != stored || nodes.assignments.get(carrier_id).copied().unwrap_or(0) != 1 {
            return expression;
        }
        let Some(read_site) = facts.site_of_operation(&position) else {
            return expression;
        };
        if read_site.values.iter().any(|value| {
            facts
                .method()
                .values
                .get(value)
                .is_some_and(|loaded| loaded.width != described.width)
        }) {
            return expression;
        }

        landed.set(landed.get() + 1);
        if trace {
            eprintln!(
                "[origin-reload] {} [SP0{:+}]:{} ⇐ #{}",
                method_name,
                start,
                end - start,
                carrier_id
            );
        }
        Arc::new(carrier.clone())
    }

    fn is_read(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
    }

    /// 存进去的那颗值本身就是一个寄存器字那么大的标量。
    fn is_scalar_word(
        facts: &OriginFacts,
        types: &OriginTypes,
        value: khymics_core::ir::SsaValueId,
    ) -> bool {
        let form = types.through(&facts.form_of(value));
        if form.is_constant()
            || matches!(
                facts.classify(&form).kind,
                AddressKind::Frame | AddressKind::StackRegion
            )
        {
            return true;
        }

        let Some((root, offset)) = form.try_single_root() else {
            return false;
        };
        let type_of = types.type_of(root);
        if type_of.runtime.is_some() {
            return true;
        }

        if let Some(managed) = &type_of.ty {
            // 对象引用 + 位移是指进对象里的地址；别的标量得是整颗（位移 0）。
            return matches!(managed, TypeConstraint::ManagedReference { .. })
                || offset == 0
                    && matches!(
                        managed,
                        TypeConstraint::ManagedByRef { .. }
                            | TypeConstraint::NativePointer { .. }
                            | TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    );
        }

        // 运行时结构里的一格：地址的根是运行时结构。
        offset == 0
            && root.kind == OriginRootKind::Memory
            && facts.load_of(root.value).is_some_and(|site| {
                let classified = facts.classify(&types.through(&site.address));
                classified.kind == AddressKind::Rooted
                    && matches!(
                        types.type_of(classified.base).runtime,
                        Some(kind)
                            if !matches!(kind, RuntimeKind::StaticStorage | RuntimeKind::ValuePointer)
                    )
            })
    }
}
