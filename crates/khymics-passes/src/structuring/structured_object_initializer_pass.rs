//! 引用类型的对象初始化器：`x = new T(); x.f = a; x.P = b;` 收回 `x = new T { f = a, P = b }`。
//!
//! 判据 `Emit.CSharpTypeRenderer.IsDirectTypeName(created.ObjectType)` 按
//! `CSharpTypeRenderer` 的同名逻辑镜像（`khymics-passes` 不依赖 `khymics-emit`）。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::StructuredRewrite;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `CSharpTypeRenderer.IsDirectTypeName`（同源镜像）。
fn is_direct_type_name(ty: &TypeKey) -> bool {
    let name = &ty.name;
    let open = name.find('[');
    is_simple_managed_name(match open {
        Some(position) => &name[..position],
        None => name,
    })
}

/// C# `CSharpTypeRenderer.IsSimpleManagedName`。
fn is_simple_managed_name(name: &str) -> bool {
    if name.is_empty() || name.contains(['[', ']', '*', '&']) {
        return false;
    }
    for segment in name.split(['.', '+']).filter(|segment| !segment.is_empty()) {
        let Some(tick) = segment.find('`') else {
            continue;
        };
        let arity = &segment[tick + 1..];
        if tick == 0 || arity.is_empty() || !arity.chars().all(|c| c.is_ascii_digit()) {
            return false;
        }
    }
    true
}

/// C# `Write` 记录：`(FieldKey Member, SemanticExpression Value, TypeConstraint Type)`。
struct Write {
    member: FieldKey,
    value: Arc<SemanticExpression>,
    ty: TypeConstraint,
}

/// C# `StructuredObjectInitializerPass : IStructuredResugaringPass`。
pub struct StructuredObjectInitializerPass;

impl Default for StructuredObjectInitializerPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredObjectInitializerPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredObjectInitializerPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut handled: HashSet<i32> = HashSet::new();
        collect_handler_locals(&body, &mut handled, false);
        Box::new(block_pass(&body, &handled))
    }
}

/// C# `Block`。
fn block_pass(block: &StructuredStatement, handled: &HashSet<i32>) -> StructuredStatement {
    let StructuredStatement::Block { statements, .. } = block else {
        return block.clone();
    };
    let mut items: Vec<StructuredStatement> = statements
        .iter()
        .map(|statement| nested(statement, handled))
        .collect();
    let changed_cell =
        std::cell::Cell::new(items.iter().zip(statements.iter()).any(|(a, b)| a != b));
    let mut index = 0usize;
    while index < items.len() {
        let created_parts = if let StructuredStatement::Semantic {
            statement: sem,
            evidence,
        } = &items[index]
            && let SemanticStatementKind::Assign { target, value } = &sem.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                collection_items,
                ..
            } = &value.kind
            && matches!(value.ty, TypeConstraint::ManagedReference { .. })
            && arguments.is_empty()
            && members.is_empty()
            && collection_items.is_empty()
        {
            Some((
                sem.clone(),
                evidence.clone(),
                *id,
                object_type.clone(),
                value.clone(),
            ))
        } else {
            None
        };
        let Some((assign_sem, stmt_evidence, local_id, object_type, created)) = created_parts
        else {
            index += 1;
            continue;
        };
        if handled.contains(&local_id) || !is_direct_type_name(&object_type) {
            index += 1;
            continue;
        }
        let mut run: Vec<Write> = Vec::new();
        let mut next = index + 1;
        while next < items.len() {
            let Some(write) = store(&items[next], local_id, &object_type) else {
                break;
            };
            if let Some(position) = run.iter().position(|item| {
                normalize_member_name(&item.member.name)
                    == normalize_member_name(&write.member.name)
            }) {
                // 同一个成员再写一次：前一次写的是常量（无副作用）时以后一次为准。
                if !matches!(
                    run[position].value.kind,
                    SemanticExpressionKind::Constant { .. }
                ) {
                    break;
                }
                run[position] = write;
                next += 1;
                continue;
            }
            run.push(write);
            next += 1;
        }
        if run.is_empty() {
            index += 1;
            continue;
        }
        let created_arguments: Vec<SemanticExpression> =
            run.iter().map(|write| (*write.value).clone()).collect();
        let created_parameter_types: Vec<TypeConstraint> =
            run.iter().map(|write| write.ty.clone()).collect();
        let created_members: Vec<FieldKey> = run.iter().map(|write| write.member.clone()).collect();
        let mut new_created = (*created).clone();
        if let SemanticExpressionKind::NewObject {
            arguments,
            parameter_types,
            members,
            ..
        } = &mut new_created.kind
        {
            *arguments = Arc::from(created_arguments);
            *parameter_types = Arc::from(created_parameter_types);
            *members = Arc::from(created_members);
        }
        let mut new_sem = assign_sem;
        if let SemanticStatementKind::Assign { value: slot, .. } = &mut new_sem.kind {
            *slot = Arc::new(new_created);
        }
        items[index] = StructuredStatement::Semantic {
            statement: new_sem,
            evidence: stmt_evidence,
        };
        items.drain(index + 1..next);
        changed_cell.set(true);
        index += 1;
    }
    if changed_cell.get() {
        StructuredStatementFactory::block(items)
    } else {
        block.clone()
    }
}

/// C# `Store`。
fn store(statement: &StructuredStatement, id: i32, ty: &TypeKey) -> Option<Write> {
    let StructuredStatement::Semantic { statement: sem, .. } = statement else {
        return None;
    };
    match &sem.kind {
        SemanticStatementKind::Assign { target, value } => {
            if let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
                ..
            } = &target.kind
                && let SemanticExpressionKind::Local {
                    id: receiver_id, ..
                } = &receiver.kind
                && *receiver_id == id
                && TypeKey::same_definition(&key.declaring_type, ty)
                && !reads(value, id)
            {
                return Some(Write {
                    member: key.clone(),
                    value: value.clone(),
                    ty: target.ty.clone(),
                });
            }
            None
        }
        SemanticStatementKind::Expression { value: call } => {
            if let SemanticExpressionKind::Call {
                receiver: Some(receiver),
                method: Some(method),
                arguments,
                parameter_types,
                ..
            } = &call.kind
                && let SemanticExpressionKind::Local {
                    id: receiver_id, ..
                } = &receiver.kind
                && *receiver_id == id
                && TypeKey::same_definition(&method.declaring_type, ty)
                && arguments.len() == 1
                && let Some(property) = property(&method.name)
                && !reads(&arguments[0], id)
            {
                let write_ty = if !parameter_types.is_empty() && parameter_types.len() == 1 {
                    parameter_types[0].clone()
                } else {
                    arguments[0].ty.clone()
                };
                return Some(Write {
                    member: FieldKey::new(method.declaring_type.clone(), property),
                    value: Arc::new(arguments[0].clone()),
                    ty: write_ty,
                });
            }
            None
        }
        _ => None,
    }
}

/// C# `Property`。
fn property(name: &str) -> Option<String> {
    if name.len() > 4 && name.starts_with("set_") && !name.contains('.') {
        Some(name[4..].to_string())
    } else {
        None
    }
}

/// C# `Reads`。
fn reads(value: &SemanticExpression, id: i32) -> bool {
    khymics_core::ir::SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
        .iter()
        .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id: local, .. } if *local == id))
}

/// C# `NormalizeMemberName`。
fn normalize_member_name(name: &str) -> String {
    if name.len() > 17 && name.starts_with('<') && name.ends_with(">k__BackingField") {
        return name[1..name.len() - 16].to_string();
    }
    name.to_string()
}

/// C# `Nested`。
fn nested(statement: &StructuredStatement, handled: &HashSet<i32>) -> StructuredStatement {
    StructuredRewrite::map_blocks(statement, &|inner| block_pass(inner, handled))
}

/// C# `CollectHandlerLocals`。
fn collect_handler_locals(
    statement: &StructuredStatement,
    handled: &mut HashSet<i32>,
    in_handler: bool,
) {
    if let StructuredStatement::Try { body, .. } = statement {
        collect_handler_locals(body, handled, in_handler);
        for clause in statement.try_all_catches().iter() {
            if let Some(filter) = &clause.filter {
                let filter_arc = filter.clone();
                for node in khymics_core::ir::SemanticExpressionWalk::all(Some(&filter_arc)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        handled.insert(*id);
                    }
                }
            }
            collect_handler_locals(&clause.body, handled, true);
        }
        if let Some(finally_block) = statement.try_effective_finally() {
            collect_handler_locals(&finally_block, handled, true);
        }
        return;
    }

    if in_handler {
        for node in StructuredExpressionWalk::all(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                handled.insert(*id);
            }
        }
        return;
    }

    if let StructuredStatement::Block { statements, .. } = statement {
        for child in statements.iter() {
            collect_handler_locals(child, handled, in_handler);
        }
        return;
    }

    for child in StructuredBlocks::children(statement) {
        collect_handler_locals(&child, handled, in_handler);
    }
}
