//! Port of `Khymics.Decompiler/Structuring/StructuredLostStackSlotPass.cs` (1414 lines):
//! 把值类型打到丢失栈槽再按 `default(T)` 读回来的往返摊平。
//!
//! il2cpp（2020–6000）把结构体交给隐式转换、拼接或按值传递时，
//! 先 `sub sp, sp, #N` 再按字段 `stp` 进这个槽。sp 丢了之后
//! 结构化里常是 `fp = default(long) - N`、`store.*(v.field, fp, off)`，
//! 汇合后又收成未赋值的 `T` 局部或 `default(T)`。源码用的就是
//! 那颗结构体，没有这次栈拷贝。
//!
//! 只认丢失栈分配（16 字节对齐的 `0/Default - N`）。字段或用户局部
//! 当基址时不动。不绑类型名、脚本或 Unity 版本。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticAbi, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::frame_pointer_address_folding::FramePointerAddressFolding;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_compiler_check::StructuredCompilerCheck;
use super::structured_continuation::StructuredContinuation;
use super::structured_equality::StructuredEquality;
use super::structured_expression_walk::StructuredExpressionWalk as TreeWalk;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredLostStackSlotPass`（`IStructuredResugaringPass`，非 IControlFlowRewrite）。
pub struct StructuredLostStackSlotPass;

/// C# 一次 `Rewrite` 的实例字段（`_written` / `_lookup`）：每个方法的趟新建一个 Run。
struct Run {
    written: HashSet<i32>,
    lookup: Option<Arc<dyn IInstanceFieldLookup>>,
}

impl IStructuredResugaringPass for StructuredLostStackSlotPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut run = Run {
            written: HashSet::new(),
            lookup: context.field_lookup.clone(),
        };
        collect_written(&body, &mut run.written);
        let mut next_local = next_local_id(&body);
        Box::new(run.rewrite_block(&body, &mut next_local))
    }
}

impl Run {
    fn rewrite_block(
        &self,
        block: &StructuredStatement,
        next_local: &mut i32,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mapped: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| self.rewrite_nested(statement, next_local))
            .collect();
        let flat = StructuredBlocks::flatten(&StructuredStatementFactory::block(mapped));
        let StructuredStatement::Block {
            statements: flat_statements,
            ..
        } = &flat
        else {
            return flat;
        };
        let statements: Vec<StructuredStatement> = flat_statements.iter().cloned().collect();

        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0usize;
        while index < statements.len() {
            // 改写只换掉了它认得的那几次读回、删掉了往槽里的写：帧基址在改写结果或后面的语句里还被用（另一条臂上的槽、
            // 按地址交给 invoker 的实参 `sp - 48`），删掉的写可能正是那里要读的，这一处整个不改。
            // g4s OrderedDictionary.set_Item 以前照改：`sp = 0 - 96` 与 `store.compound(value, key, sp, -48)` 都没了，后面八处读成未定义局部。
            let attempt: Option<(i32, Vec<StructuredStatement>, usize)> =
                try_frame(&statements[index]).and_then(|frame| {
                    let frame_id = local_id(&frame)?;
                    self.try_rewrite_from(&statements, index, frame_id, next_local)
                        .map(|(rewritten, consumed)| (frame_id, rewritten, consumed))
                });
            if let Some((frame_id, rewritten, consumed)) = attempt
                && !rewritten
                    .iter()
                    .chain(statements[consumed + 1..].iter())
                    .any(|statement| reads(statement, frame_id))
            {
                output.extend(rewritten);
                index = consumed + 1;
                continue;
            }
            output.push(statements[index].clone());
            index += 1;
        }
        StructuredStatementFactory::block(output)
    }

    fn rewrite_nested(
        &self,
        statement: &StructuredStatement,
        next_local: &mut i32,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.rewrite_block(statement, next_local),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.rewrite_block(then, next_local)),
                otherwise: otherwise
                    .as_ref()
                    .map(|other| Box::new(self.rewrite_block(other, next_local))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.rewrite_block(body, next_local)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.rewrite_block(body, next_local)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(self.rewrite_block(body, next_local)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let rebuilt_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| {
                        if let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } = item
                        {
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.rewrite_block(body, next_local)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        } else {
                            item.clone()
                        }
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(rebuilt_cases),
                    default: Box::new(self.rewrite_block(default, next_local)),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(self.rewrite_block(body, next_local)),
                handler: Box::new(self.rewrite_block(handler, next_local)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    fn try_rewrite_from(
        &self,
        statements: &[StructuredStatement],
        frame_at: usize,
        frame_id: i32,
        next_local: &mut i32,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        if frame_at + 1 >= statements.len() {
            return None;
        }

        let mut cursor = frame_at + 1;
        let mut prologue: Vec<StructuredStatement> = Vec::new();
        while cursor < statements.len() && is_prologue_noise(&statements[cursor]) {
            prologue.push(statements[cursor].clone());
            cursor += 1;
        }

        if cursor < statements.len()
            && matches!(statements[cursor], StructuredStatement::If { .. })
            && let Some((cleaned, value, ty)) =
                self.try_rewrite_if(&statements[cursor], frame_id, next_local)
        {
            let mut rewritten = prologue;
            rewritten.push(cleaned);
            let consumed = self.replace_following(
                statements,
                cursor + 1,
                frame_id,
                &value,
                &type_key_of(&value.ty).unwrap_or(ty),
                &mut rewritten,
            );
            return Some((rewritten, consumed));
        }

        if let Some(result) = self.try_rewrite_linear(statements, frame_at, frame_id) {
            return Some(result);
        }

        try_rewrite_constructed_value(
            statements,
            frame_at,
            frame_id,
            self.lookup.as_deref(),
            next_local,
        )
    }

    fn try_rewrite_if(
        &self,
        guard: &StructuredStatement,
        frame_id: i32,
        next_local: &mut i32,
    ) -> Option<(StructuredStatement, SemanticExpression, TypeKey)> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = guard
        else {
            return None;
        };
        let (then_value, then_body, then_type) = try_recover(then, frame_id)?;
        let then_body = self.replace_block(&then_body, &then_value, frame_id, &then_type);

        // 只有真支把标量打到槽上（float.ToString 这类）时，假支不能挡整段。
        // 假支若也写了同一槽却收不回来，开槽还在用，整段不动。
        if otherwise.is_none() || StructuredCompilerCheck::is_empty(otherwise.as_deref()) {
            let cleaned = StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(then_body),
                otherwise: otherwise.clone(),
                evidence: evidence.clone(),
            };
            return Some((cleaned, then_value, then_type));
        }

        let otherwise_stmt = otherwise.as_deref().expect("上面已排除 None");
        let recovered_else = try_recover(otherwise_stmt, frame_id);
        let both: Option<(SemanticExpression, StructuredStatement, TypeKey)> = match recovered_else
        {
            Some((else_value, else_body, else_type))
                if same_spill_type(&then_type, &else_type, &then_value.ty, &else_value.ty) =>
            {
                Some((else_value, else_body, else_type))
            }
            _ => None,
        };
        let Some((else_value, else_body, else_type)) = both else {
            if contains_store_to(otherwise_stmt, frame_id) {
                return None;
            }
            let cleaned = StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(then_body),
                otherwise: otherwise.clone(),
                evidence: evidence.clone(),
            };
            return Some((cleaned, then_value, then_type));
        };

        let else_body = self.replace_block(&else_body, &else_value, frame_id, &else_type);
        if StructuredEquality::same(Some(&then_value), Some(&else_value)) {
            let cleaned = StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(then_body),
                otherwise: Some(Box::new(else_body)),
                evidence: evidence.clone(),
            };
            return Some((cleaned, then_value, then_type));
        }

        let join = SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: *next_local,
                preferred_name: None,
                ssa_identity: 0,
            },
            ty: then_value.ty.clone(),
            evidence: evidence.clone(),
        };
        *next_local += 1;
        let cleaned = StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(append_assign(&then_body, &join, then_value, evidence)),
            otherwise: Some(Box::new(append_assign(
                &else_body, &join, else_value, evidence,
            ))),
            evidence: evidence.clone(),
        };
        Some((cleaned, join, then_type))
    }

    fn try_rewrite_linear(
        &self,
        statements: &[StructuredStatement],
        frame_at: usize,
        frame_id: i32,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let mut prefix: Vec<StructuredStatement> = Vec::new();
        let mut along: HashMap<i32, SemanticExpression> = HashMap::new();
        let mut recovered: Option<SemanticExpression> = None;
        let mut ty = TypeKey::default();
        let mut dropped = false;
        let mut rewritten: Vec<StructuredStatement> = Vec::new();
        for index in frame_at + 1..statements.len() {
            let statement = &statements[index];
            if matches!(
                statement,
                StructuredStatement::If { .. }
                    | StructuredStatement::Switch { .. }
                    | StructuredStatement::While { .. }
                    | StructuredStatement::DoWhile { .. }
                    | StructuredStatement::For { .. }
                    | StructuredStatement::Try { .. }
            ) {
                break;
            }

            remember_assign(statement, &mut along);
            if is_store_to(statement, frame_id) {
                if let Some((root, key)) = try_principal(statement, &along) {
                    if let Some(existing) = &recovered
                        && !StructuredEquality::same(Some(existing), Some(&root))
                    {
                        return None;
                    }
                    recovered = Some(root);
                    ty = key;
                }
                dropped = true;
                continue;
            }

            if let Some(recovered_value) = &recovered
                && dropped
            {
                let use_type = type_key_of(&recovered_value.ty).unwrap_or_else(|| ty.clone());
                if self.contains_slot_use(statement, frame_id, &use_type) {
                    rewritten.extend(prefix.iter().cloned());
                    rewritten.push(self.replace_uses(
                        statement,
                        recovered_value,
                        frame_id,
                        &use_type,
                    ));
                    for rest in index + 1..statements.len() {
                        rewritten.push(statements[rest].clone());
                    }
                    return Some((rewritten, statements.len() - 1));
                }
            }

            prefix.push(statement.clone());
        }

        None
    }

    fn replace_following(
        &self,
        statements: &[StructuredStatement],
        start: usize,
        frame_id: i32,
        value: &SemanticExpression,
        ty: &TypeKey,
        output: &mut Vec<StructuredStatement>,
    ) -> usize {
        let mut replaced = false;
        let mut last = start.saturating_sub(1);
        for index in start..statements.len() {
            let statement = &statements[index];
            last = index;
            if !replaced && self.contains_slot_use(statement, frame_id, ty) {
                output.push(self.replace_uses(statement, value, frame_id, ty));
                replaced = true;
                continue;
            }
            if !replaced && StructuredContinuation::is_invisible(statement) {
                output.push(statement.clone());
                continue;
            }
            output.push(statement.clone());
            if replaced {
                for rest in index + 1..statements.len() {
                    output.push(statements[rest].clone());
                    last = rest;
                }
                break;
            }
        }
        last
    }

    fn contains_slot_use(
        &self,
        statement: &StructuredStatement,
        frame_id: i32,
        ty: &TypeKey,
    ) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|expression| self.is_slot_use(expression, frame_id, ty))
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                self.contains_slot_use(then, frame_id, ty)
                    || otherwise
                        .as_ref()
                        .is_some_and(|other| self.contains_slot_use(other, frame_id, ty))
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| self.contains_slot_use(item, frame_id, ty)),
            _ => false,
        }
    }

    fn is_slot_use(&self, expression: &SemanticExpression, frame_id: i32, ty: &TypeKey) -> bool {
        if is_empty_slot(expression) && slot_type_fits(&expression.ty, ty) {
            return true;
        }

        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && !self.written.contains(id)
            && slot_type_fits(&expression.ty, ty)
            && is_value_type(&expression.ty)
        {
            return true;
        }

        if frame_id < 0 {
            return false;
        }

        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "FromPointer" || name.as_ref() == "from.pointer")
                && !arguments.is_empty() =>
            {
                matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == frame_id)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.") && !arguments.is_empty() => {
                matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == frame_id)
            }
            _ => is_frame_address(expression, frame_id),
        }
    }

    fn replace_uses(
        &self,
        statement: &StructuredStatement,
        value: &SemanticExpression,
        frame_id: i32,
        ty: &TypeKey,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => StructuredStatement::Semantic {
                statement: self.replace_semantic(statement, value, frame_id, ty),
                evidence: evidence.clone(),
            },
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.replace_block(then, value, frame_id, ty)),
                otherwise: otherwise
                    .as_ref()
                    .map(|other| Box::new(self.replace_block(other, value, frame_id, ty))),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => self.replace_block(statement, value, frame_id, ty),
            other => other.clone(),
        }
    }

    fn replace_block(
        &self,
        block: &StructuredStatement,
        value: &SemanticExpression,
        frame_id: i32,
        ty: &TypeKey,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(|item| self.replace_uses(item, value, frame_id, ty)),
        )
    }

    fn replace_semantic(
        &self,
        statement: &SemanticStatement,
        value: &SemanticExpression,
        frame_id: i32,
        ty: &TypeKey,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign {
                target,
                value: assigned,
            } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Arc::new(self.replace_expression(assigned, value, frame_id, ty)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value: expressed } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(self.replace_expression(expressed, value, frame_id, ty)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return {
                value: Some(returned),
            } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Arc::new(
                        self.replace_expression(returned, value, frame_id, ty),
                    )),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value: thrown,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Arc::new(self.replace_expression(thrown, value, frame_id, ty)),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(
                        arguments
                            .iter()
                            .map(|item| self.replace_expression(item, value, frame_id, ty))
                            .collect::<Vec<_>>(),
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn replace_expression(
        &self,
        expression: &SemanticExpression,
        value: &SemanticExpression,
        frame_id: i32,
        ty: &TypeKey,
    ) -> SemanticExpression {
        if self.is_slot_use(expression, frame_id, ty) {
            return value.clone();
        }

        let mut owned = expression.clone();
        match &mut owned.kind {
            // 交给指针形参（metadata 的 ELEMENT_TYPE_PTR）的槽地址就是实参本身（`GetUIntBytes((byte*)&value)`），不是按值传的那颗值：
            // 不换。换成值会把地址写成值（BitConverterLE.GetBytes 的 `GetUIntBytes((byte*)value)`，静默错码）；
            // 留着，槽基址还有人读，这一处整个不改（见 RewriteBlock）。
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(receiver_arc) = receiver {
                    let replaced = self.replace_expression(receiver_arc, value, frame_id, ty);
                    *receiver_arc = Arc::new(replaced);
                }
                let params: Vec<TypeConstraint> = parameter_types.iter().cloned().collect();
                let current: Vec<SemanticExpression> = arguments.iter().cloned().collect();
                let mapped: Vec<SemanticExpression> = current
                    .into_iter()
                    .enumerate()
                    .map(|(index, item)| {
                        let pointer_parameter = !params.is_empty()
                            && index < params.len()
                            && matches!(params[index], TypeConstraint::NativePointer { .. });
                        if pointer_parameter {
                            item
                        } else {
                            self.replace_expression(&item, value, frame_id, ty)
                        }
                    })
                    .collect();
                *arguments = Arc::from(mapped);
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left = self.replace_expression(left, value, frame_id, ty);
                *left = Arc::new(new_left);
                let new_right = self.replace_expression(right, value, frame_id, ty);
                *right = Arc::new(new_right);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let new_operand = self.replace_expression(operand, value, frame_id, ty);
                *operand = Arc::new(new_operand);
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let current: Vec<SemanticExpression> = arguments.iter().cloned().collect();
                let mapped: Vec<SemanticExpression> = current
                    .iter()
                    .map(|item| self.replace_expression(item, value, frame_id, ty))
                    .collect();
                *arguments = Arc::from(mapped);
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let current: Vec<SemanticExpression> = arguments.iter().cloned().collect();
                let mapped: Vec<SemanticExpression> = current
                    .iter()
                    .map(|item| self.replace_expression(item, value, frame_id, ty))
                    .collect();
                *arguments = Arc::from(mapped);
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                if let Some(receiver_arc) = receiver {
                    let replaced = self.replace_expression(receiver_arc, value, frame_id, ty);
                    *receiver_arc = Arc::new(replaced);
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let new_array = self.replace_expression(array, value, frame_id, ty);
                *array = Arc::new(new_array);
                let new_index = self.replace_expression(index, value, frame_id, ty);
                *index = Arc::new(new_index);
                if let Some(second_arc) = second {
                    let replaced = self.replace_expression(second_arc, value, frame_id, ty);
                    *second_arc = Arc::new(replaced);
                }
            }
            _ => {}
        }
        owned
    }
}

/// 栈上拼一颗值类型再整颗读走：`stp xzr, xzr`、`str 1f, [fp, #8]`、
/// `dest = (T)load.compound(fp)`。源码是 `dest = new T { … }` /
/// `defaultSettings`，不是 spill 某一颗已有的值。
/// 2020–6000 的 PostProcessing Reset、默认 Settings 都是这个形状。
fn try_rewrite_constructed_value(
    statements: &[StructuredStatement],
    frame_at: usize,
    frame_id: i32,
    lookup: Option<&dyn IInstanceFieldLookup>,
    next_local: &mut i32,
) -> Option<(Vec<StructuredStatement>, usize)> {
    let mut rewritten: Vec<StructuredStatement> = Vec::new();
    let mut cursor = frame_at + 1;
    while cursor < statements.len() && is_prologue_noise(&statements[cursor]) {
        cursor += 1;
    }

    let mut stores: Vec<StructuredStatement> = Vec::new();
    while cursor < statements.len() {
        if is_prologue_noise(&statements[cursor]) {
            cursor += 1;
            continue;
        }
        if !is_store_to(&statements[cursor], frame_id) {
            break;
        }
        stores.push(statements[cursor].clone());
        cursor += 1;
    }

    if stores.is_empty() || cursor >= statements.len() {
        return None;
    }
    let (target, ty, evidence) =
        try_typed_frame_load_assign(&statements[cursor], frame_id, lookup)?;

    let slot = SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id: *next_local,
            preferred_name: Some(ty.name.clone()),
            ssa_identity: 0,
        },
        ty: TypeConstraint::ManagedValue {
            ty: ty.clone(),
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    };
    *next_local += 1;
    rewritten.push(StructuredStatement::Semantic {
        statement: SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(slot.clone()),
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("Default"),
                        arguments: Arc::from(Vec::<SemanticExpression>::new()),
                        access: None,
                        is_slot_address: false,
                        access_width: 0,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                        argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: slot.ty.clone(),
                    evidence: evidence.clone(),
                }),
            },
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    });
    for store in &stores {
        if is_zero_frame_store(store, frame_id) {
            continue;
        }
        rewritten.push(
            try_field_store(store, frame_id, &slot, &ty, lookup)
                .unwrap_or_else(|| retarget_frame_store(store, frame_id, &slot)),
        );
    }

    rewritten.push(StructuredStatement::Semantic {
        statement: SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target,
                value: Arc::new(slot.clone()),
            },
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    });
    for rest in cursor + 1..statements.len() {
        rewritten.push(statements[rest].clone());
    }

    Some((rewritten, statements.len() - 1))
}

fn try_typed_frame_load_assign(
    statement: &StructuredStatement,
    frame_id: i32,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> Option<(Arc<SemanticExpression>, TypeKey, EvidenceSet)> {
    if let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        evidence,
    } = statement
    {
        let loaded: &SemanticExpression = peel_cast(value);
        if !is_frame_load(loaded, frame_id) {
            return None;
        }
        let typed = type_key_of(&target.ty)
            .or_else(|| type_key_of(&value.ty))
            .or_else(|| type_key_of(&loaded.ty))
            .or_else(|| field_value_type(target, lookup))?;
        if typed.name.is_empty() || is_primitive_type(&typed) {
            return None;
        }
        return Some((target.clone(), typed, evidence.clone()));
    }

    if let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Expression { value },
                ..
            },
        evidence,
    } = statement
        && let SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } = &value.kind
        && display_name.starts_with("set_")
        && !arguments.is_empty()
        && is_frame_load(peel_cast(&arguments[0]), frame_id)
        && let Some((field, typed)) = setter_field(value, lookup)
    {
        let _ = arguments;
        return Some((Arc::new(field), typed, evidence.clone()));
    }

    None
}

fn setter_field(
    call: &SemanticExpression,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> Option<(SemanticExpression, TypeKey)> {
    let lookup = lookup?;
    let SemanticExpressionKind::Call {
        method,
        display_name,
        receiver,
        arguments,
        parameter_types,
        ..
    } = &call.kind
    else {
        return None;
    };
    let receiver = receiver.as_ref()?;
    let property = display_name.strip_prefix("set_")?;
    let owner: TypeKey = match method {
        Some(method_key) => method_key.declaring_type.clone(),
        None => type_key_of(&receiver.ty)?,
    };
    if owner.name.is_empty() {
        return None;
    }

    for name in field_name_candidates(property) {
        if let Some(binding) = lookup.find_instance_field_by_name(&owner, &name, None)
            && let Some(typed) = type_key_of(&binding.ty)
            && !typed.name.is_empty()
            && !is_primitive_type(&typed)
        {
            return Some((
                SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: khymics_core::model::FieldKey::new(owner.clone(), name),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    ty: binding.ty.clone(),
                    evidence: call.evidence.clone(),
                },
                typed,
            ));
        }
    }

    let typed_argument = type_key_of(&arguments[0].ty).or_else(|| {
        if parameter_types.is_empty() {
            None
        } else {
            type_key_of(&parameter_types[0])
        }
    })?;
    if typed_argument.name.is_empty() || is_primitive_type(&typed_argument) {
        return None;
    }
    Some((
        SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: khymics_core::model::FieldKey::new(owner.clone(), property),
                receiver: Some(receiver.clone()),
                is_static: false,
            },
            ty: arguments[0].ty.clone(),
            evidence: call.evidence.clone(),
        },
        typed_argument,
    ))
}

fn field_value_type(
    target: &SemanticExpression,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> Option<TypeKey> {
    let lookup = lookup?;
    let SemanticExpressionKind::Field { key, .. } = &target.kind else {
        return None;
    };
    for name in field_name_candidates(&key.name) {
        if let Some(binding) = lookup.find_instance_field_by_name(&key.declaring_type, &name, None)
            && let Some(typed) = type_key_of(&binding.ty)
            && !typed.name.is_empty()
            && !is_primitive_type(&typed)
        {
            return Some(typed);
        }
    }
    None
}

/// 属性 `settings` 的 backing field 在 C# / Unity 里是
/// `m_Settings`，IR 字段名经常还是属性名。
fn field_name_candidates(name: &str) -> Vec<String> {
    let mut result: Vec<String> = vec![name.to_string(), format!("m_{name}")];
    if !name.is_empty() {
        let mut chars = name.chars();
        if let Some(first) = chars.next() {
            let upper: String = first.to_uppercase().collect();
            result.push(format!("m_{upper}{}", chars.as_str()));
        }
    }
    result
}

fn peel_cast(expression: &SemanticExpression) -> &SemanticExpression {
    let mut current = expression;
    for _depth in 0..4 {
        let SemanticExpressionKind::Unary { operand, .. } = &current.kind else {
            return current;
        };
        current = operand;
    }
    current
}

fn is_frame_load(expression: &SemanticExpression, frame_id: i32) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return false;
    };
    (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
        && !arguments.is_empty()
        && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == frame_id)
}

fn is_zero_frame_store(statement: &StructuredStatement, frame_id: i32) -> bool {
    let StructuredStatement::Semantic { statement, .. } = statement else {
        return false;
    };
    let Some((_name, arguments)) = try_store(statement) else {
        return false;
    };
    if arguments.len() < 2 {
        return false;
    }
    let dest_index = if SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        && arguments.len() >= 3
    {
        arguments.len() - 2
    } else {
        arguments.len() - 1
    };
    if !matches!(&arguments[dest_index].kind, SemanticExpressionKind::Local { id, .. } if *id == frame_id)
    {
        return false;
    }
    arguments[..dest_index]
        .iter()
        .all(|value| SemanticConstants::try_int64(value) == Some(0))
}

fn try_field_store(
    statement: &StructuredStatement,
    frame_id: i32,
    slot: &SemanticExpression,
    owner: &TypeKey,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> Option<StructuredStatement> {
    let lookup = lookup?;
    let StructuredStatement::Semantic {
        statement: semantic,
        evidence: statement_evidence,
    } = statement
    else {
        return None;
    };
    let (_name, arguments) = try_store(semantic)?;
    if arguments.len() < 2 {
        return None;
    }

    let mut offset: i64 = 0;
    let mut dest_index = arguments.len() - 1;
    if let Some(parsed) = SemanticConstants::try_int64(&arguments[arguments.len() - 1])
        && arguments.len() >= 3
    {
        offset = parsed;
        dest_index = arguments.len() - 2;
    }

    if !matches!(&arguments[dest_index].kind, SemanticExpressionKind::Local { id, .. } if *id == frame_id)
    {
        return None;
    }

    let binding = lookup.find_instance_field(owner, offset, None)?;
    Some(StructuredStatement::Semantic {
        statement: SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: binding.key.clone(),
                        receiver: Some(Arc::new(slot.clone())),
                        is_static: false,
                    },
                    ty: binding.ty.clone(),
                    evidence: semantic.evidence.clone(),
                }),
                value: Arc::new(arguments[0].clone()),
            },
            evidence: semantic.evidence.clone(),
        },
        evidence: statement_evidence.clone(),
    })
}

fn retarget_frame_store(
    statement: &StructuredStatement,
    frame_id: i32,
    slot: &SemanticExpression,
) -> StructuredStatement {
    let StructuredStatement::Semantic {
        statement: semantic,
        evidence,
    } = statement
    else {
        return statement.clone();
    };
    match &semantic.kind {
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } => StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(replace_frame(arguments, frame_id, slot)),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: semantic.evidence.clone(),
            },
            evidence: evidence.clone(),
        },
        SemanticStatementKind::Expression { value }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) =>
        {
            let mut owned = (**value).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut owned.kind {
                let current: Vec<SemanticExpression> = arguments.iter().cloned().collect();
                *arguments = Arc::from(replace_frame(&current, frame_id, slot));
            }
            StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(owned),
                    },
                    evidence: semantic.evidence.clone(),
                },
                evidence: evidence.clone(),
            }
        }
        _ => statement.clone(),
    }
}

fn replace_frame(
    arguments: &[SemanticExpression],
    frame_id: i32,
    slot: &SemanticExpression,
) -> Vec<SemanticExpression> {
    arguments
        .iter()
        .map(|argument| {
            if matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if *id == frame_id)
            {
                slot.clone()
            } else {
                argument.clone()
            }
        })
        .collect()
}

fn is_primitive_type(ty: &TypeKey) -> bool {
    ty.namespace.as_ref() == "System"
        && matches!(
            ty.name.as_ref(),
            "Boolean"
                | "Byte"
                | "SByte"
                | "Char"
                | "Int16"
                | "UInt16"
                | "Int32"
                | "UInt32"
                | "Int64"
                | "UInt64"
                | "IntPtr"
                | "UIntPtr"
                | "Single"
                | "Double"
                | "Void"
        )
}

fn try_recover(
    block: &StructuredStatement,
    frame_id: i32,
) -> Option<(SemanticExpression, StructuredStatement, TypeKey)> {
    let StructuredStatement::Block { statements, .. } = block else {
        return None;
    };
    let mut along: HashMap<i32, SemanticExpression> = HashMap::new();
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    let mut recovered: Option<SemanticExpression> = None;
    let mut ty = TypeKey::default();
    let mut dropped = false;
    for statement in statements.iter() {
        if matches!(statement, StructuredStatement::Block { .. })
            && let Some((inner, inner_clean, inner_type)) = try_recover(statement, frame_id)
        {
            if let Some(existing) = &recovered
                && !StructuredEquality::same(Some(existing), Some(&inner))
            {
                return None;
            }
            recovered = Some(inner);
            ty = inner_type;
            dropped = true;
            output.push(inner_clean);
            continue;
        }

        remember_assign(statement, &mut along);
        if is_store_to(statement, frame_id) {
            if let Some((root, key)) = try_principal(statement, &along) {
                if let Some(existing) = &recovered
                    && !StructuredEquality::same(Some(existing), Some(&root))
                {
                    return None;
                }
                recovered = Some(root);
                ty = key;
            }
            dropped = true;
            continue;
        }

        output.push(statement.clone());
    }

    let recovered = recovered?;
    if !dropped {
        return None;
    }
    Some((recovered, StructuredStatementFactory::block(output), ty))
}

fn append_assign(
    block: &StructuredStatement,
    target: &SemanticExpression,
    value: SemanticExpression,
    evidence: &EvidenceSet,
) -> StructuredStatement {
    let mut statements: Vec<StructuredStatement> = match block {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        other => vec![other.clone()],
    };
    statements.push(StructuredStatement::Semantic {
        statement: SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(target.clone()),
                value: Arc::new(value),
            },
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    });
    StructuredStatementFactory::block(statements)
}

fn remember_assign(statement: &StructuredStatement, along: &mut HashMap<i32, SemanticExpression>) {
    if let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
    {
        let root = root(value, along);
        along.insert(*id, root);
    }
}

fn try_principal(
    statement: &StructuredStatement,
    along: &HashMap<i32, SemanticExpression>,
) -> Option<(SemanticExpression, TypeKey)> {
    let stored = try_store_value(statement)?;
    let candidate = root(&stored, along);
    if !is_spillable(&candidate.ty) {
        return None;
    }
    let ty = type_key_of(&candidate.ty).unwrap_or_default();
    Some((candidate, ty))
}

fn root(
    expression: &SemanticExpression,
    along: &HashMap<i32, SemanticExpression>,
) -> SemanticExpression {
    // 到达定义可以成环（循环拷贝），按局部号记走过的点，不要无界递归。
    let mut visiting: HashSet<i32> = HashSet::new();
    let mut current_owned: SemanticExpression = expression.clone();
    loop {
        let current: SemanticExpression = peel(&current_owned).clone();
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && visiting.insert(*id)
            && let Some(bound) = along.get(id)
        {
            // 定义是调用、分配或读内存：搬到读回处等于再求一次值（g4s OrderedDictionary.set_Item 的 TryGetValue 被调了两次），
            // 停在这个局部上——它的赋值还留在原处（Deref 停在分配 / 调用）。
            if !recomputable(peel(bound)) {
                return current;
            }
            current_owned = bound.clone();
            continue;
        }

        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &current.kind
        {
            current_owned = (**receiver).clone();
            continue;
        }

        return current;
    }
}

fn peel(expression: &SemanticExpression) -> &SemanticExpression {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if (name.as_ref() == "load.compound_part" || name.as_ref() == "load.compound")
            && !arguments.is_empty() =>
        {
            peel(&arguments[0])
        }
        SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } if (display_name.as_ref() == "load.compound_part"
            || display_name.as_ref() == "load.compound")
            && !arguments.is_empty() =>
        {
            peel(&arguments[0])
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "truncate"
                    | "zero_extend"
                    | "sign_extend"
                    | "int_convert"
                    | "uint_convert"
                    | "cast"
            ) =>
        {
            peel(operand)
        }
        _ => expression,
    }
}

fn is_prologue_noise(statement: &StructuredStatement) -> bool {
    StructuredContinuation::is_invisible(statement)
        || (matches!(statement, StructuredStatement::Semantic { .. }) && {
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { value, .. },
                        ..
                    },
                ..
            } = statement
            else {
                return false;
            };
            match &value.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    name.as_ref() == "Default" || name.as_ref() == "Uninitialized"
                }
                SemanticExpressionKind::Constant { value, .. } => {
                    matches!(value, ConstValue::Null)
                }
                _ => false,
            }
        })
}

fn reads(statement: &StructuredStatement, id: i32) -> bool {
    TreeWalk::all(statement).iter().any(|expression| {
        matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
    })
}

fn try_frame(statement: &StructuredStatement) -> Option<SemanticExpression> {
    if let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
        && matches!(target.kind, SemanticExpressionKind::Local { .. })
        && FramePointerAddressFolding::is_lost_stack_allocation(value)
    {
        return Some((**target).clone());
    }
    None
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn is_store_to(statement: &StructuredStatement, frame_id: i32) -> bool {
    let StructuredStatement::Semantic { statement, .. } = statement else {
        return false;
    };
    match try_store(statement) {
        Some((_name, arguments)) => arguments.iter().any(|argument| {
            matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if *id == frame_id)
        }),
        None => false,
    }
}

fn contains_store_to(statement: &StructuredStatement, frame_id: i32) -> bool {
    match statement {
        StructuredStatement::Semantic { .. } => is_store_to(statement, frame_id),
        StructuredStatement::Block { statements, .. } => statements
            .iter()
            .any(|item| contains_store_to(item, frame_id)),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            contains_store_to(then, frame_id)
                || otherwise
                    .as_ref()
                    .is_some_and(|other| contains_store_to(other, frame_id))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. } => contains_store_to(body, frame_id),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| {
                if let StructuredStatement::SwitchCase { body, .. } = item {
                    contains_store_to(body, frame_id)
                } else {
                    false
                }
            }) || contains_store_to(default, frame_id)
        }
        StructuredStatement::Try { body, handler, .. } => {
            contains_store_to(body, frame_id) || contains_store_to(handler, frame_id)
        }
        _ => false,
    }
}

fn try_store_value(statement: &StructuredStatement) -> Option<SemanticExpression> {
    let StructuredStatement::Semantic { statement, .. } = statement else {
        return None;
    };
    let (_name, arguments) = try_store(statement)?;
    if arguments.is_empty() {
        return None;
    }
    Some(arguments[0].clone())
}

fn try_store(statement: &SemanticStatement) -> Option<(String, Arc<[SemanticExpression]>)> {
    match &statement.kind {
        SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } => {
            if name.starts_with("store.") {
                Some((name.to_string(), arguments.clone()))
            } else {
                None
            }
        }
        SemanticStatementKind::Expression { value }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) =>
        {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
                && name.starts_with("store.")
            {
                Some((name.to_string(), arguments.clone()))
            } else {
                None
            }
        }
        SemanticStatementKind::Expression { value }
            if matches!(&value.kind, SemanticExpressionKind::Call { .. }) =>
        {
            if let SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } = &value.kind
                && display_name.starts_with("store.")
            {
                Some((display_name.to_string(), arguments.clone()))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// 值类型实例方法的 `this` 是槽地址：`frame` 或 `frame + off`。
/// AAPCS64 / il2cpp 2020–6000 都是指针，不是把标量放进寄存器当接收者。
fn is_frame_address(expression: &SemanticExpression, frame_id: i32) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id == frame_id,
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" || operator.as_ref() == "add" => {
            (is_frame_local(left, frame_id) && is_constant_offset(right))
                || (is_frame_local(right, frame_id) && is_constant_offset(left))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if (name.as_ref() == "ptr.add" || name.as_ref() == "arm64.add")
            && arguments.len() >= 2 =>
        {
            (is_frame_local(&arguments[0], frame_id) && is_constant_offset(&arguments[1]))
                || (is_frame_local(&arguments[1], frame_id) && is_constant_offset(&arguments[0]))
        }
        _ => false,
    }
}

fn is_frame_local(expression: &SemanticExpression, frame_id: i32) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == frame_id)
}

fn is_constant_offset(expression: &SemanticExpression) -> bool {
    SemanticConstants::try_int64(expression).is_some()
}

/// 在别处再写一遍还是同一个值：局部、形参、常数、它们上的字段读。
fn recomputable(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Field {
            is_static: true, ..
        } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => recomputable(peel(receiver)),
        _ => false,
    }
}

/// 按 default(T) / 未绑定的值读回来的槽。`Uninitialized()` 不算：那是结构化给汇合前声明的局部放的占位（「这里还没有值」），
/// 不是一次读——以前把 `x0 = Uninitialized()` 当成读回，换成了存进槽里的调用（重复调用）。
fn is_empty_slot(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            name.as_ref() == "Default" || SemanticAbi::is_placeholder(expression)
        }
        SemanticExpressionKind::Unknown { .. } => true,
        SemanticExpressionKind::NewObject { arguments, .. } => {
            arguments.is_empty() || SemanticAbi::is_placeholder(expression)
        }
        _ => SemanticAbi::is_placeholder(expression),
    }
}

fn slot_type_fits(expression_type: &TypeConstraint, spilled: &TypeKey) -> bool {
    match type_key_of(expression_type) {
        Some(typed) => TypeKey::same_definition(&typed, spilled),
        None => matches!(expression_type, TypeConstraint::Unknown { .. }),
    }
}

fn is_value_type(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::ManagedValue { .. } | TypeConstraint::Enum { .. }
    )
}

/// 打到栈槽再按地址调用实例方法的，除了用户结构体，还包括
/// `float` / `int` 这类 BCL 值类型（`ToString` / `GetHashCode`）。
fn is_spillable(ty: &TypeConstraint) -> bool {
    is_value_type(ty)
        || matches!(
            ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        )
}

fn same_spill_type(
    left_key: &TypeKey,
    right_key: &TypeKey,
    left: &TypeConstraint,
    right: &TypeConstraint,
) -> bool {
    if !left_key.name.is_empty() && !right_key.name.is_empty() {
        return TypeKey::same_definition(left_key, right_key);
    }
    match (left, right) {
        (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) => a == b,
        (TypeConstraint::Integer { width: a, .. }, TypeConstraint::Integer { width: b, .. }) => {
            a == b
        }
        _ => false,
    }
}

fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
        TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

fn collect_written(statement: &StructuredStatement, written: &mut HashSet<i32>) {
    match statement {
        StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } => {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !is_compiler_init(value)
            {
                written.insert(*id);
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                collect_written(child, written);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect_written(then, written);
            if let Some(otherwise) = otherwise {
                collect_written(otherwise, written);
            }
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. } => {
            collect_written(body, written);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = item {
                    collect_written(body, written);
                }
            }
            collect_written(default, written);
        }
        StructuredStatement::Try { body, handler, .. } => {
            collect_written(body, written);
            collect_written(handler, written);
        }
        _ => {}
    }
}

fn is_compiler_init(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            name.as_ref() == "Default"
                || name.as_ref() == "Uninitialized"
                || SemanticAbi::is_placeholder(value)
        }
        SemanticExpressionKind::Constant {
            value: const_value, ..
        } => matches!(const_value, ConstValue::Null) || SemanticAbi::is_placeholder(value),
        _ => SemanticAbi::is_placeholder(value),
    }
}

fn next_local_id(statement: &StructuredStatement) -> i32 {
    StructuredLocalNumbering::next_outer_id(TreeWalk::all(statement).iter().filter_map(
        |expression| match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        },
    ))
}
