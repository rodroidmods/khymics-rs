//! Port of `Khymics.Decompiler/Structuring/StructuredDisplayClassLocalPass.cs`
//! (265 lines): 显示类实例只剩字段读写时，它就是那几个被捕获的局部变量，
//! 字段换成局部之后两边共享的还是同一份存储（C# lambda 按引用捕获）。
//! 分配在循环里时局部的声明落在循环体里，每圈一份的语义不变。
//! 判据只看结构：实例的每次出现都是分配目标或字段接收者；还被当值用的不动。
//! `lambda.StructuredBody` 非空时按 C# 一并遍历结构化体里的写。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
};

use crate::semantics::compiler_generated_names::CompilerGeneratedNames;
use crate::semantics::display_class_lambda_folding::DisplayClassLambdaFolding;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

type FieldKey2 = (i32, String);

fn key_of(field: &SemanticExpression) -> String {
    match &field.kind {
        SemanticExpressionKind::Field { key, .. } => CompilerGeneratedNames::normalize(&key.name),
        _ => String::new(),
    }
}

/// C# `StructuredDisplayClassLocalPass : IStructuredResugaringPass`。
pub struct StructuredDisplayClassLocalPass;

impl Default for StructuredDisplayClassLocalPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredDisplayClassLocalPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(
        body: StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let allocations = RefCell::new(HashMap::<i32, usize>::new());
        let definitions = RefCell::new(HashMap::<i32, usize>::new());
        Self::visit(&body, &|statement: &SemanticStatement| {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *definitions.borrow_mut().entry(*id).or_insert(0) += 1;
                if let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind
                    && DisplayClassLambdaFolding::is_display_class_name(Some(&object_type.name))
                {
                    *allocations.borrow_mut().entry(*id).or_insert(0) += 1;
                }
            }
        });
        if allocations.borrow().is_empty() {
            return body;
        }

        // 每次出现都数：外层、lambda 的直线体、块图、结构化体（块图和结构化体各数一遍）。
        let occurrences = RefCell::new(HashMap::<i32, usize>::new());
        let receivers = RefCell::new(HashMap::<i32, usize>::new());
        let fields = RefCell::new(HashMap::<FieldKey2, SemanticExpression>::new());
        let lambda_written = RefCell::new(HashSet::<FieldKey2>::new());
        StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| {
                match &expression.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        *occurrences.borrow_mut().entry(*id).or_insert(0) += 1;
                    }
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        is_static: false,
                        ..
                    } if matches!(receiver.kind, SemanticExpressionKind::Local { .. }) => {
                        let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind
                        else {
                            unreachable!()
                        };
                        *receivers.borrow_mut().entry(*owner_id).or_insert(0) += 1;
                        fields
                            .borrow_mut()
                            .entry((*owner_id, key_of(&expression)))
                            .or_insert_with(|| (*expression).clone());
                    }
                    SemanticExpressionKind::Lambda { .. } => {
                        Self::note_lambda_writes(&expression, &mut lambda_written.borrow_mut());
                    }
                    _ => {}
                }
                expression
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        let occurrences = occurrences.into_inner();
        let receivers = receivers.into_inner();
        let fields = fields.into_inner();
        let lambda_written = RefCell::new(lambda_written.into_inner());

        let allocations = allocations.into_inner();
        let definitions = definitions.into_inner();
        let accepted: HashSet<i32> = allocations
            .keys()
            .copied()
            .filter(|id| {
                definitions.get(id) == allocations.get(id)
                    && occurrences.get(id).copied().unwrap_or(0)
                        == receivers.get(id).copied().unwrap_or(0)
                            + definitions.get(id).copied().unwrap_or(0)
            })
            .collect();
        if accepted.is_empty() {
            return body;
        }

        let host_writes = RefCell::new(HashMap::<FieldKey2, Vec<SemanticExpression>>::new());
        // C# `ReferenceEqualityComparer`：字段写目标按 Arc 身份记（`written`）。
        let written = RefCell::new(Vec::<Arc<SemanticExpression>>::new());
        let written_parameters = RefCell::new(
            context
                .semantic
                .parameters
                .iter()
                .filter_map(|parameter| {
                    if matches!(
                        parameter.ty,
                        khymics_core::ir::TypeConstraint::ManagedByRef { .. }
                    ) && let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind
                    {
                        Some(*index)
                    } else {
                        None
                    }
                })
                .collect::<HashSet<i32>>(),
        );
        Self::visit(&body, &|statement: &SemanticStatement| {
            for handed_out in DisplayClassLambdaFolding::by_ref_arguments(statement) {
                match &handed_out.kind {
                    SemanticExpressionKind::Parameter { index, .. } => {
                        written_parameters.borrow_mut().insert(*index);
                    }
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        is_static: false,
                        ..
                    } if matches!(receiver.kind, SemanticExpressionKind::Local { id, .. } if accepted.contains(&id)) =>
                    {
                        let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind
                        else {
                            unreachable!()
                        };
                        lambda_written
                            .borrow_mut()
                            .insert((*owner_id, key_of(&handed_out)));
                    }
                    _ => {}
                }
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                match &target.kind {
                    SemanticExpressionKind::Parameter { index, .. } => {
                        written_parameters.borrow_mut().insert(*index);
                    }
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } if matches!(receiver.kind, SemanticExpressionKind::Local { id, .. } if accepted.contains(&id)) =>
                    {
                        let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind
                        else {
                            unreachable!()
                        };
                        host_writes
                            .borrow_mut()
                            .entry((*owner_id, key_of(target)))
                            .or_default()
                            .push((**value).clone());
                        written.borrow_mut().push(target.clone());
                    }
                    SemanticExpressionKind::Local { id: owner_id, .. }
                        if accepted.contains(owner_id)
                            && matches!(&value.kind, SemanticExpressionKind::NewObject { members, .. } if !members.is_empty()) =>
                    {
                        if let SemanticExpressionKind::NewObject {
                            members, arguments, ..
                        } = &value.kind
                        {
                            for (member, argument) in members.iter().zip(arguments.iter()) {
                                let map_key =
                                    (*owner_id, CompilerGeneratedNames::normalize(&member.name));
                                host_writes
                                    .borrow_mut()
                                    .entry(map_key)
                                    .or_default()
                                    .push(argument.clone());
                            }
                        }
                    }
                    _ => {}
                }
            }
        });

        let host_writes = host_writes.into_inner();
        let written = written.into_inner();
        let written_parameters = written_parameters.into_inner();
        let lambda_written = lambda_written.into_inner();

        // 第一次出现是读的字段：分配时那份默认值还要留着。
        let mut read_first: HashSet<FieldKey2> = HashSet::new();
        let mut seen: HashSet<FieldKey2> = HashSet::new();
        for expression in StructuredExpressionWalk::all(&body) {
            if let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } = &expression.kind
                && let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind
                && accepted.contains(owner_id)
            {
                let map_key = (*owner_id, key_of(&expression));
                if seen.insert(map_key.clone())
                    && !written.iter().any(|item| Arc::ptr_eq(item, &expression))
                    && !host_writes.contains_key(&map_key)
                {
                    read_first.insert(map_key);
                }
            }
        }

        let mut numbering = StructuredLocalNumbering::new(&body);
        let mut replacements: HashMap<FieldKey2, SemanticExpression> = HashMap::new();
        let mut field_entries: Vec<(FieldKey2, SemanticExpression)> = fields.into_iter().collect();
        field_entries.sort_by_key(|(map_key, _)| map_key.clone());
        for ((owner, name), field) in field_entries {
            if !accepted.contains(&owner) {
                continue;
            }
            // 只写过一次、值是没被改过的形参（`<>4__this = this`）：就是那个形参。
            if !lambda_written.contains(&(owner, name.clone()))
                && let Some([only]) = host_writes.get(&(owner, name.clone())).map(Vec::as_slice)
                && let SemanticExpressionKind::Parameter { index, .. } = &only.kind
                && !written_parameters.contains(index)
            {
                replacements.insert((owner, name), only.clone());
                continue;
            }
            let Some(id) = numbering.allocate(owner) else {
                return body;
            };
            let original_name = match &field.kind {
                SemanticExpressionKind::Field { key, .. } => key.name.clone(),
                _ => Arc::from(name.as_str()),
            };
            let display_name = CompilerGeneratedNames::user_capture_name(Some(&original_name))
                .unwrap_or_else(|| name.clone());
            replacements.insert(
                (owner, name),
                SemanticExpression::new(
                    SemanticExpressionKind::Local {
                        id,
                        preferred_name: Some(Arc::from(display_name)),
                        ssa_identity: 0,
                    },
                    field.ty.clone(),
                    field.evidence.clone(),
                ),
            );
        }

        let rewritten = Self::block(&body, &accepted, &replacements, &read_first);
        StructuredExpressionMap::map_block(
            &rewritten,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } = &expression.kind
                    && let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind
                    && accepted.contains(owner_id)
                    && let Some(replacement) = replacements.get(&(*owner_id, key_of(&expression)))
                {
                    return Arc::new(replacement.clone());
                }
                expression
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        )
    }

    fn note_lambda_writes(lambda: &SemanticExpression, written: &mut HashSet<FieldKey2>) {
        fn note(statement: &SemanticStatement, written: &mut HashSet<FieldKey2>) {
            let mut targets: Vec<Arc<SemanticExpression>> =
                DisplayClassLambdaFolding::by_ref_arguments(statement);
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                targets.push(target.clone());
            }
            for target in targets {
                let mut current: SemanticExpression = (*target).clone();
                loop {
                    let SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        is_static: false,
                        ..
                    } = &current.kind
                    else {
                        break;
                    };
                    if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                        written.insert((*id, key_of(&current)));
                        break;
                    }
                    current = (**receiver).clone();
                }
            }
        }

        for statement in lambda.body_statements() {
            note(statement, written);
        }
        if let SemanticExpressionKind::Lambda {
            structured_body: Some(structured),
            ..
        } = &lambda.kind
        {
            // `visit` 收 `&dyn Fn`；借 `RefCell` 让闭包以共享引用改写 `written`。
            let written_cell = RefCell::new(written);
            Self::visit(structured, &|statement: &SemanticStatement| {
                let mut slot = written_cell.borrow_mut();
                note(statement, &mut **slot);
            });
        }
    }

    fn visit(block: &StructuredStatement, visit: &dyn Fn(&SemanticStatement)) {
        let StructuredStatement::Block { statements, .. } = block else {
            return;
        };
        for statement in statements.iter() {
            match statement {
                StructuredStatement::Semantic { statement: sem, .. } => visit(sem),
                StructuredStatement::For {
                    initializer,
                    iterator,
                    body: loop_body,
                    ..
                } => {
                    visit(initializer);
                    visit(iterator);
                    Self::visit(loop_body, visit);
                }
                _ => {
                    StructuredRewrite::map_children(
                        statement,
                        JumpScope::root(None),
                        &|child, _| {
                            Self::visit(child, visit);
                            child.clone()
                        },
                    );
                }
            }
        }
    }

    /// 分配换成各字段的初值；转发成形参的字段写删掉。
    fn block(
        block: &StructuredStatement,
        accepted: &HashSet<i32>,
        replacements: &HashMap<FieldKey2, SemanticExpression>,
        read_first: &HashSet<FieldKey2>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence: block_evidence,
        } = block
        else {
            return block.clone();
        };
        let mut out: Vec<StructuredStatement> = Vec::new();
        for original in statements.iter() {
            let statement =
                StructuredRewrite::map_children(original, JumpScope::root(None), &|child, _| {
                    Self::block(child, accepted, replacements, read_first)
                });
            let StructuredStatement::Semantic { statement: sem, .. } = &statement else {
                out.push(statement);
                continue;
            };
            let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                out.push(statement);
                continue;
            };
            match &target.kind {
                SemanticExpressionKind::Local { id: owner_id, .. }
                    if accepted.contains(owner_id)
                        && matches!(&value.kind, SemanticExpressionKind::NewObject { .. }) =>
                {
                    if let SemanticExpressionKind::NewObject {
                        members, arguments, ..
                    } = &value.kind
                        && !members.is_empty()
                    {
                        for (member, argument) in members.iter().zip(arguments.iter()) {
                            let map_key =
                                (*owner_id, CompilerGeneratedNames::normalize(&member.name));
                            if let Some(SemanticExpressionKind::Local { .. }) =
                                replacements.get(&map_key).map(|item| &item.kind)
                                && let Some(local) = replacements.get(&map_key)
                            {
                                out.push(StructuredStatement::Semantic {
                                    statement: SemanticStatement {
                                        kind: SemanticStatementKind::Assign {
                                            target: Arc::new(local.clone()),
                                            value: Arc::new(argument.clone()),
                                        },
                                        evidence: sem.evidence.clone(),
                                    },
                                    evidence: sem.evidence.clone(),
                                });
                            }
                        }
                    }
                    let mut read_owned: Vec<FieldKey2> = read_first
                        .iter()
                        .filter(|pair| pair.0 == *owner_id)
                        .cloned()
                        .collect();
                    read_owned.sort();
                    for pair in read_owned {
                        if let Some(SemanticExpressionKind::Local { .. }) =
                            replacements.get(&pair).map(|item| &item.kind)
                            && let Some(local) = replacements.get(&pair)
                        {
                            let default_value = SemanticExpression::new(
                                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                    name: Arc::from("Default"),
                                    arguments: Arc::from(Vec::new()),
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
                                local.ty.clone(),
                                sem.evidence.clone(),
                            );
                            out.push(StructuredStatement::Semantic {
                                statement: SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: Arc::new(local.clone()),
                                        value: Arc::new(default_value),
                                    },
                                    evidence: sem.evidence.clone(),
                                },
                                evidence: sem.evidence.clone(),
                            });
                        }
                    }
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. }
                    if accepted.contains(&id)
                        && matches!(replacements.get(&(*id, key_of(target))).map(|item| &item.kind), Some(SemanticExpressionKind::Parameter { .. }))) =>
                {
                    // 转发成形参的字段写删掉。
                }
                _ => out.push(statement),
            }
        }
        StructuredStatement::Block {
            statements: Arc::from(out),
            evidence: block_evidence.clone(),
        }
    }
}

impl IStructuredResugaringPass for StructuredDisplayClassLocalPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_core(*body, context))
    }
}
