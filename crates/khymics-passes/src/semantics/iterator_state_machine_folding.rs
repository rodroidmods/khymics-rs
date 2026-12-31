//! Port of `Khymics.Decompiler/Semantics/IteratorStateMachineFolding.cs`.
//!
//! 把 C# 迭代器状态机折回 `yield return` / `yield break`。
//!
//! 启动方法只是 `new d__N(state); d.__4__this = this; return d;`。真正的语句在
//! `MoveNext` 里，被拆成 state switch 和 `<>2__current`。这些都是编译器
//! 约定，任意 Unity IL2CPP 游戏都一样。对不上就原样保留。
//!
//! 本文件是 `IteratorStateMachineFolding`（partial）的中央类型文件；
//! `IteratorStateMachineFolding.FinallyRegions.cs` 是同名的第二个 `impl` 块
//! （见 iterator_state_machine_folding_finally_regions.rs）。
//!
//! NOTE(port): Trace 输出（IL2CPP_TRACE_ITERATOR）省略。Lambda 的
//! `structured_body` 在 ReplaceThisCapture / RenameLocals /
//! SubstituteLambdaExpression / Rebind / CollectAssignedLocals 各处均按 C#
//! 经 `StructuredExpressionMap`（或结构化体递归）处理，与 C# `StructuredBody`
//! 分支一致。`[AsyncStateMachine]` 等特性绑定走
//! `fields as IStateMachineAttributeLookup` 向下转型，Rust 无等价槽
//! （见文件尾 `AsStateMachineLookupForIterator` 注）。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, StructuredExpressionMap, StructuredStatement,
    TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::async_state_machine_folding::AsyncStateMachineFolding;
use super::async_state_machine_graph::ISwitchStructureProvider;
use super::compiler_generated_names::CompilerGeneratedNames;
use super::display_class_lambda_folding::DisplayClassLambdaFolding;
use super::i_state_machine_attribute_lookup::StateMachineAttributeKind;
use super::loop_counter_sinking::try_int64;
use super::semantic_constants::SemanticConstants;
use super::semantic_def_use::SemanticDefUse;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::{IClosureMethodResolver, IInstanceFieldLookup};
use super::straight_line_merge::{keep_reachable, statement_successors};
use super::throw_free_block_edges::ThrowFreeBlockEdges;

#[derive(Clone, Debug)]
pub struct IteratorStateMachineFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

pub struct IteratorStateMachineFolding;

impl IteratorStateMachineFolding {
    fn has_lowered_await(method: &SemanticMethod) -> bool {
        // 只检查当前方法体顶层的 await，不深入内嵌 async lambda / 局部函数体。
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(Self::has_top_level_await_statement)
    }

    fn has_top_level_await_statement(statement: &SemanticStatement) -> bool {
        let mut found = false;
        SemanticExpressionWalk::for_each_root(statement, &mut |expression| {
            if !found && Self::has_top_level_await_expr(expression) {
                found = true;
            }
        });
        found
    }

    fn has_top_level_await_expr(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Await { .. } => true,
            SemanticExpressionKind::Lambda { .. } => false,
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::has_top_level_await_expr(left) || Self::has_top_level_await_expr(right)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::has_top_level_await_expr(operand)
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                receiver
                    .as_ref()
                    .is_some_and(|item| Self::has_top_level_await_expr(item))
                    || arguments.iter().any(Self::has_top_level_await_expr)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::has_top_level_await_expr(receiver),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::has_top_level_await_expr(array)
                    || Self::has_top_level_await_expr(index)
                    || second
                        .as_ref()
                        .is_some_and(|item| Self::has_top_level_await_expr(item))
                    || extra_indices.iter().any(Self::has_top_level_await_expr)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                arguments.iter().any(Self::has_top_level_await_expr)
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                Self::has_top_level_await_expr(length)
                    || extra_lengths.iter().any(Self::has_top_level_await_expr)
                    || elements.iter().any(Self::has_top_level_await_expr)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                arguments.iter().any(Self::has_top_level_await_expr)
            }
            SemanticExpressionKind::Dereference { pointer } => {
                Self::has_top_level_await_expr(pointer)
            }
            SemanticExpressionKind::AddressOf { target } => Self::has_top_level_await_expr(target),
            SemanticExpressionKind::StackAlloc { count, .. } => {
                Self::has_top_level_await_expr(count)
            }
            _ => false,
        }
    }

    pub fn apply(
        method: SemanticMethod,
        closures: Option<&dyn IClosureMethodResolver>,
        switches: Option<&dyn ISwitchStructureProvider>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> IteratorStateMachineFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::CLOSURE) {
            return IteratorStateMachineFoldingResult {
                method,
                folded: 0,
            };
        }
        let attr = fields.and_then(|fields| fields.state_machine_of_for_iterator(&method.method));
        if let Some((kind, _)) = &attr {
            if matches!(
                kind,
                StateMachineAttributeKind::Async | StateMachineAttributeKind::AsyncIterator
            ) {
                return IteratorStateMachineFoldingResult { method, folded: 0 };
            }
        }

        // A successful async graph fold is already host-shaped; treat that
        // result as terminal.
        if AsyncStateMachineFolding::looks_async(&method)
            || AsyncStateMachineFolding::is_folded(&method.diagnostics.items())
            || Self::has_lowered_await(&method)
        {
            return IteratorStateMachineFoldingResult { method, folded: 0 };
        }

        if Self::is_iterator_move_next(&method) {
            let enclosing_this = Self::enclosing_this(&method);
            let in_place = Self::rewrite_move_next(
                &method,
                &HashMap::new(),
                enclosing_this.as_ref(),
                switches,
                closures,
            );
            return Self::finish(method, in_place);
        }

        let Some(closures) = closures else {
            return IteratorStateMachineFoldingResult { method, folded: 0 };
        };

        let found = Self::try_find_state_machine(&method);
        let found_in_kickoff = found.is_some();
        let (mut allocated, captures) = match found {
            Some((machine, captures)) => (machine, captures),
            None => (TypeKey::new("", "", ""), HashMap::new()),
        };
        if let Some((kind, attr_machine)) = &attr {
            if *kind == StateMachineAttributeKind::Iterator
                && (!found_in_kickoff || !TypeKey::same_definition(&allocated, attr_machine))
            {
                allocated = attr_machine.clone();
            }
        } else if !found_in_kickoff {
            return IteratorStateMachineFoldingResult { method, folded: 0 };
        }

        let Some(move_next) = closures.resolve_closure(
            &Self::move_next_usage(&allocated),
            &method.method.declaring_type,
        ) else {
            return IteratorStateMachineFoldingResult { method, folded: 0 };
        };

        let host_this = Self::enclosing_this(&method);
        let rewritten_move_next = Self::rewrite_move_next(
            &move_next,
            &captures,
            host_this.as_ref(),
            switches,
            Some(closures),
        );
        Self::finish(method, rewritten_move_next)
    }

    /// 直接反编译 `MoveNext` 时没有启动方法可抄，就地折回 yield。
    fn is_iterator_move_next(method: &SemanticMethod) -> bool {
        DisplayClassLambdaFolding::is_state_machine_name(Some(&method.method.declaring_type.name))
            && (method.method.name.as_ref() == "MoveNext"
                || method.method.name.ends_with(".MoveNext"))
    }

    fn finish(
        method: SemanticMethod,
        rewritten_move_next: SemanticMethod,
    ) -> IteratorStateMachineFoldingResult {
        if !rewritten_move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(Self::is_yield)
        {
            return IteratorStateMachineFoldingResult { method, folded: 0 };
        }

        let mut rewritten = method.clone();
        rewritten.entry_block_id = rewritten_move_next.entry_block_id;
        rewritten.blocks = rewritten_move_next.blocks.clone();
        rewritten.landing_pads = rewritten_move_next.landing_pads.clone();
        let rewritten = Self::refine(&rewritten);
        IteratorStateMachineFoldingResult {
            method: rewritten,
            folded: 1,
        }
    }

    /// 折回之后：丢掉协议残渣，并把状态机字段读折回宿主形参。
    pub fn refine(method: &SemanticMethod) -> SemanticMethod {
        // 没折成 yield 的启动方法还顶着 new d__ / 字段抄写，不能剥 store。
        let current = if Self::has_yield(method) {
            Self::strip_residue(method)
        } else {
            method.clone()
        };
        let current = Self::rebind_host_parameters(&current);
        let current = Self::rebind_already_hoisted_locals(&current);
        Self::rebind_enclosing_this(&current)
    }

    /// 状态机体已折回之后晚一拍露出的已抬成局部的字段读，回绑到唯一对应的同名局部。
    fn rebind_already_hoisted_locals(method: &SemanticMethod) -> SemanticMethod {
        if !Self::has_yield(method) {
            return method.clone();
        }

        let mut hoisted: HashMap<String, SemanticExpression> = HashMap::new();
        Self::seed_already_hoisted_locals(method, &HashMap::new(), &mut hoisted);
        if hoisted.is_empty() {
            return method.clone();
        }

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionMap::map_statement(statement, &|expr| {
                    if let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        ..
                    } = &expr.kind
                    {
                        let name = key.name.clone();
                        if Self::is_move_next_receiver(Some(receiver))
                            && hoisted.contains_key(&CompilerGeneratedNames::normalize(&name))
                        {
                            return Arc::new(
                                hoisted[&CompilerGeneratedNames::normalize(&name)].clone(),
                            );
                        }
                    }
                    expr
                });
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

        if rewritten.is_empty() {
            method.clone()
        } else {
            keep_reachable(method, &rewritten)
        }
    }

    /// 启动方法折回宿主之后，残留的 `<>4__this` 就是源码里的 `this`。
    fn rebind_enclosing_this(method: &SemanticMethod) -> SemanticMethod {
        if !Self::has_yield(method)
            || DisplayClassLambdaFolding::is_state_machine_name(Some(
                &method.method.declaring_type.name,
            ))
            || DisplayClassLambdaFolding::is_state_machine_name(Some(
                &method.method.declaring_type.full_name(),
            ))
        {
            return method.clone();
        }
        let Some(self_param) = Self::enclosing_this(method) else {
            return method.clone();
        };
        if Self::is_state_machine_typed(&self_param.ty) {
            return method.clone();
        }

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::replace_this_capture_statement(statement, &self_param);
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

        if rewritten.is_empty() {
            method.clone()
        } else {
            keep_reachable(method, &rewritten)
        }
    }

    fn replace_this_capture_statement(
        statement: &SemanticStatement,
        self_param: &SemanticExpression,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                // 写的字段本身不换（宿主里 `x.__4__this = …` 的目标保留），它的接收者照换。
                let new_target = match &target.kind {
                    SemanticExpressionKind::Field { key, .. } if key.name.contains("4__this") => {
                        target.clone()
                    }
                    _ => Self::replace_this_capture_expr(target, self_param),
                };
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target,
                        value: Self::replace_this_capture_expr(value, self_param),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::replace_this_capture_expr(value, self_param),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value
                        .as_ref()
                        .map(|item| Self::replace_this_capture_expr(item, self_param)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::replace_this_capture_expr(value, self_param),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::replace_this_capture_expr(condition, self_param),
                    true_block: *true_block,
                    false_block: *false_block,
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
                    arguments: Self::replace_this_capture_all(arguments, self_param),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn replace_this_capture_all(
        expressions: &[SemanticExpression],
        self_param: &SemanticExpression,
    ) -> Arc<[SemanticExpression]> {
        Arc::from(
            expressions
                .iter()
                .map(|expression| {
                    (*Self::replace_this_capture_expr(&Arc::new(expression.clone()), self_param))
                        .clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn replace_this_capture_expr(
        expression: &Arc<SemanticExpression>,
        self_param: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        // 只换状态机自己的 `<>4__this`。
        if let SemanticExpressionKind::Field { key, .. } = &expression.kind {
            if key.name.contains("4__this") && Self::is_state_machine_own_capture(expression) {
                return Arc::new(self_param.clone());
            }
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => rebuild_call(
                expression,
                receiver
                    .as_ref()
                    .map(|item| Self::replace_this_capture_expr(item, self_param)),
                Self::replace_this_capture_all(arguments, self_param),
            ),
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut rebuilt.kind {
                    *slot = receiver
                        .as_ref()
                        .map(|item| Self::replace_this_capture_expr(item, self_param));
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut rebuilt.kind
                {
                    *l = Self::replace_this_capture_expr(left, self_param);
                    *r = Self::replace_this_capture_expr(right, self_param);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                    *slot = Self::replace_this_capture_expr(operand, self_param);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Self::replace_this_capture_all(arguments, self_param);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Self::replace_this_capture_all(arguments, self_param);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: a,
                    index: i,
                    second: s,
                    ..
                } = &mut rebuilt.kind
                {
                    *a = Self::replace_this_capture_expr(array, self_param);
                    *i = Self::replace_this_capture_expr(index, self_param);
                    *s = second
                        .as_ref()
                        .map(|item| Self::replace_this_capture_expr(item, self_param));
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Lambda {
                body,
                graph,
                structured_body,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Lambda {
                    body: b,
                    graph: g,
                    structured_body: sb,
                    ..
                } = &mut rebuilt.kind
                {
                    *b = Arc::from(
                        body.iter()
                            .map(|item| Self::replace_this_capture_statement(item, self_param))
                            .collect::<Vec<_>>(),
                    );
                    *g = graph.as_ref().map(|item| {
                        Arc::new(Self::map_graph(item, &mut |stmt| {
                            Self::replace_this_capture_statement(stmt, self_param)
                        }))
                    });
                    *sb = structured_body.as_deref().map(|structured| {
                        Box::new(StructuredExpressionMap::map(
                            structured,
                            &|expr: Arc<SemanticExpression>| {
                                Self::replace_this_capture_expr(&expr, self_param)
                            },
                            Some(&|stmt: &SemanticStatement| {
                                Self::replace_this_capture_statement(stmt, self_param)
                            }),
                        ))
                    });
                }
                Arc::new(rebuilt)
            }
            _ => expression.clone(),
        }
    }

    fn map_graph(
        graph: &SemanticMethod,
        map: &mut dyn FnMut(&SemanticStatement) -> SemanticStatement,
    ) -> SemanticMethod {
        let mut rebuilt = graph.clone();
        rebuilt.blocks = graph
            .blocks
            .iter()
            .map(|block| SemanticBlock {
                id: block.id,
                statements: Arc::from(
                    block
                        .statements
                        .iter()
                        .map(|stmt| map(stmt))
                        .collect::<Vec<_>>(),
                ),
                exception_successors: block.exception_successors.clone(),
            })
            .collect();
        rebuilt
    }

    pub fn strip_residue(method: &SemanticMethod) -> SemanticMethod {
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| !Self::is_leftover_residue(statement))
                .cloned()
                .collect();
            if kept.len() == block.statements.len() {
                continue;
            }
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(kept),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }
        if rewritten.is_empty() {
            method.clone()
        } else {
            keep_reachable(method, &rewritten)
        }
    }

    fn move_next_usage(ty: &TypeKey) -> String {
        let simple = CompilerGeneratedNames::nested_simple_name(&ty.name);
        let full_name = if ty.namespace.is_empty() {
            simple
        } else {
            format!("{}.{}", ty.namespace, simple)
        };
        if ty.assembly.is_empty() {
            format!("metadata.method::{full_name}::MoveNext")
        } else {
            format!("metadata.method:{}:{}::MoveNext", ty.assembly, full_name)
        }
    }

    fn try_find_state_machine(
        method: &SemanticMethod,
    ) -> Option<(TypeKey, HashMap<String, SemanticExpression>)> {
        let mut machine_type: Option<TypeKey> = None;
        let mut local_id: Option<i32> = None;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    if let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind {
                        if DisplayClassLambdaFolding::is_state_machine_name(Some(&object_type.name))
                        {
                            machine_type = Some(object_type.clone());
                            local_id = Some(*id);
                            break;
                        }
                    }
                    if let Some(found) = Self::try_state_machine_type(value, method) {
                        machine_type = Some(found);
                        local_id = Some(*id);
                        break;
                    }
                }
            }
        }

        let machine_type = machine_type?;
        if machine_type.name.is_empty() {
            return None;
        }

        let mut captures: HashMap<String, SemanticExpression> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    key,
                    ..
                } = &target.kind
                {
                    if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                        if local_id == Some(*id) {
                            let field_name: &str = key.name.as_ref();
                            captures.insert(field_name.to_string(), (**value).clone());
                            captures.insert(
                                CompilerGeneratedNames::normalize(field_name),
                                (**value).clone(),
                            );
                            // IEnumerable<T> 迭代器在启动方法里写 `sm.<>3__param = param`，而 MoveNext 读取工作字段 `sm.param`。
                            if let Some(marker) = field_name.find("3__") {
                                if marker + 3 < field_name.len() {
                                    let bare_param = &field_name[marker + 3..];
                                    captures
                                        .entry(bare_param.to_string())
                                        .or_insert_with(|| (**value).clone());
                                    captures
                                        .entry(CompilerGeneratedNames::normalize(bare_param))
                                        .or_insert_with(|| (**value).clone());
                                }
                            }
                        }
                    }
                }
            }
        }
        Some((machine_type, captures))
    }

    fn try_state_machine_type(
        value: &SemanticExpression,
        method: &SemanticMethod,
    ) -> Option<TypeKey> {
        let mut name = Self::type_name_of(value);
        if name.is_none() {
            if let TypeConstraint::ManagedReference { ty: Some(key), .. } = &value.ty {
                name = Some(key.name.to_string());
            }
        }
        let name = name?;
        if name.is_empty() || !DisplayClassLambdaFolding::is_state_machine_name(Some(&name)) {
            return None;
        }
        Some(TypeKey::new(
            method.method.declaring_type.assembly.clone(),
            method.method.declaring_type.namespace.clone(),
            CompilerGeneratedNames::nested_simple_name(&name),
        ))
    }

    fn enclosing_this(method: &SemanticMethod) -> Option<SemanticExpression> {
        for parameter in method.parameters.iter() {
            if matches!(
                &parameter.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) {
                return Some(parameter.clone());
            }
        }
        if method.is_static {
            return None;
        }
        let evidence = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .map(|statement| statement.evidence.clone())
            .next()
            .unwrap_or_default();
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Parameter {
                index: -1,
                name: Arc::from("this"),
            },
            ty: TypeConstraint::ManagedReference {
                ty: Some(method.method.declaring_type.clone()),
                evidence: evidence.clone(),
            },
            evidence,
        })
    }

    fn type_name_of(expression: &SemanticExpression) -> Option<String> {
        // C# TypeNameOf (IteratorStateMachineFolding.cs:567)：intrinsic 的
        // `metadata.type:`/`typeof:` usage 名先解出全名取嵌套简单名，其余与
        // async 文件的同名助手一致（NewObject / call.unknown 递归 / ManagedReference 名）。
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && let Some(full_name) = parse_type_usage_name(name)
        {
            return Some(CompilerGeneratedNames::nested_simple_name(&full_name));
        }
        match &expression.kind {
            SemanticExpressionKind::NewObject { object_type, .. } => {
                Some(object_type.name.to_string())
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "call.unknown" && !arguments.is_empty() => {
                Self::type_name_of(&arguments[0])
            }
            _ => match &expression.ty {
                TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                    Some(key.name.to_string())
                }
                _ => None,
            },
        }
    }

    /// 把 MoveNext 的 CFG 抄进启动方法：`<2__current = x>` 变成 `yield return x`，状态开关拆掉。
    fn rewrite_move_next(
        move_next_in: &SemanticMethod,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        switches: Option<&dyn ISwitchStructureProvider>,
        closures: Option<&dyn IClosureMethodResolver>,
    ) -> SemanticMethod {
        let mut move_next = Self::split_merged_yields(move_next_in);
        // 已经折过的体（宿主拿到的是 MoveNext 自己那一趟折好的结果）上的异常边是还原出来的 try 区域，原样带着走。
        let fresh = !Self::has_yield(&move_next);
        if fresh {
            move_next = Self::forward_current_address(&move_next);
            move_next = Self::coalesce_current_struct_writes(&move_next);
            move_next = Self::drop_fault_edges(&move_next);
            if let Some(closures) = closures {
                move_next = Self::restore_finally_regions(&move_next, closures, switches);
            }
        }

        let state_locals = Self::state_locals(&move_next);
        let yield_states = Self::map_yield_states(&move_next);
        let resumes = Self::map_state_resumes(&move_next, &state_locals, &yield_states, switches);

        // 状态开关里从 1 起连着的恢复状态每个都得有一处认出来的 yield 写它。少一个就不折。
        if Self::missing_yield_state(&resumes, &yield_states).is_some() {
            return move_next;
        }

        let mut hoisted: HashMap<String, SemanticExpression> = HashMap::new();
        if !fresh {
            Self::seed_already_hoisted_locals(&move_next, captures, &mut hoisted);
        }

        let mut next_local = Self::next_local_id(&move_next);
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut unresolved = false;
        let method_this_copies = Self::method_this_copies(&move_next);
        // 跨 yield 的字段在哪个块先被写、哪个块先被读，与块的排列顺序无关：两遍登记。
        for _pass in 0..2 {
            khymics_core::model::activity::check_cancelled();
            let registered = hoisted.len();
            unresolved = false;
            let definitions = SemanticDefinitions::collect(&move_next);
            for block in &move_next.blocks {
                khymics_core::model::activity::check_cancelled();
                let rewritten_block = Self::rewrite_block(
                    block,
                    captures,
                    enclosing_this,
                    &resumes,
                    &yield_states,
                    &mut hoisted,
                    &method_this_copies,
                    &definitions,
                    &mut next_local,
                    &mut unresolved,
                );
                rewritten.insert(block.id, rewritten_block);
            }
            if hoisted.len() == registered {
                break;
            }
        }

        // 起点或某个 yield 的恢复点求不出来时不折。
        let entry: i32;
        if fresh {
            // 无状态开关的极简单块 MoveNext：入口即首块。
            if state_locals.is_empty()
                && resumes.is_empty()
                && move_next.blocks.len() == 1
                && yield_states.len() == 1
            {
                entry = move_next.entry_block_id;
            } else if unresolved || !resumes.contains_key(&0) {
                return move_next;
            } else {
                entry = resumes[&0];
            }
        } else {
            if unresolved {
                return move_next;
            }
            entry = move_next.entry_block_id;
        }

        let mut method = move_next.clone();
        method.entry_block_id = entry;
        method.blocks = move_next
            .blocks
            .iter()
            .map(|block| rewritten[&block.id].clone())
            .collect();

        let reachable = keep_reachable(&method, &rewritten);
        let merged = Self::merge_hoisted_copies(&reachable, &hoisted);
        let named = Self::apply_hoisted_names(&merged, &hoisted);
        let restored = Self::restore_skipped_prologue(&named, &rewritten);
        let folded = Self::zero_hoisted_value_fields(&restored, &hoisted);
        let folded = Self::seed_hoisted_parameters(&folded, &hoisted, captures, &move_next);
        // 状态写删掉之后只剩跳转 / 拷贝的块抛不出异常，不挂异常边。
        if fresh {
            ThrowFreeBlockEdges::apply(folded)
        } else {
            folded
        }
    }

    /// MoveNext 已经就地折过一趟时，把已无写语句的提升字段读回绑到唯一对应的同名局部。
    fn seed_already_hoisted_locals(
        move_next: &SemanticMethod,
        captures: &HashMap<String, SemanticExpression>,
        hoisted: &mut HashMap<String, SemanticExpression>,
    ) {
        let mut written_fields: HashSet<String> = HashSet::new();
        let mut defined_by_name: HashMap<String, HashMap<i32, SemanticExpression>> = HashMap::new();
        for statement in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let Some(written_key) = Self::try_hoist_user_field(&target.clone()) {
                    written_fields.insert(written_key);
                } else if let SemanticExpressionKind::Local {
                    id,
                    preferred_name: Some(preferred),
                    ..
                } = &target.kind
                {
                    let from_move_next_field = matches!(&value.kind, SemanticExpressionKind::Field { receiver: Some(receiver), .. }
                        if Self::is_move_next_receiver(Some(receiver)));
                    if !preferred.is_empty() && !from_move_next_field {
                        defined_by_name
                            .entry(preferred.to_string())
                            .or_default()
                            .entry(*id)
                            .or_insert_with(|| (**target).clone());
                    }
                }
            }
        }

        if defined_by_name.is_empty() {
            return;
        }

        for node in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } = &node.kind
            else {
                continue;
            };
            let name: &str = key.name.as_ref();
            if !Self::is_move_next_receiver(Some(receiver))
                || CompilerGeneratedNames::is_state_machine_field(Some(name))
                || name.contains("2__current")
                || name.contains("1__state")
                || name.contains("4__this")
                || captures.contains_key(name)
            {
                continue;
            }
            let field_key = CompilerGeneratedNames::normalize(name);
            // 只回绑编译器提升的局部字段。
            if !Self::starts_zeroed(&field_key)
                || captures.contains_key(&field_key)
                || written_fields.contains(&field_key)
                || hoisted.contains_key(&field_key)
            {
                continue;
            }
            let Some(user_name) = CompilerGeneratedNames::user_capture_name(Some(name)) else {
                continue;
            };
            let Some(candidates) = defined_by_name.get(&user_name) else {
                continue;
            };
            let matched: Option<SemanticExpression> = if candidates.len() == 1 {
                candidates.values().next().cloned()
            } else {
                let mut typed: Vec<SemanticExpression> = candidates
                    .values()
                    .filter(|candidate| {
                        TypeConstraintShape::same(Some(&candidate.ty), Some(&node.ty))
                    })
                    .cloned()
                    .collect();
                if typed.len() == 1 { typed.pop() } else { None }
            };
            if let Some(matched) = matched {
                hoisted.insert(field_key, matched);
            }
        }
    }

    /// 与形参同名的字段在进入时补 `局部 = 字段`（有路径在写之前读到它的才补）。
    fn seed_hoisted_parameters(
        method: &SemanticMethod,
        hoisted: &HashMap<String, SemanticExpression>,
        captures: &HashMap<String, SemanticExpression>,
        move_next: &SemanticMethod,
    ) -> SemanticMethod {
        let mut parameters: HashMap<i32, (String, SemanticExpression)> = HashMap::new();
        for (key, local) in hoisted {
            if !Self::starts_zeroed(key) && !key.starts_with("__") {
                let local_id = local_id_of(local);
                parameters
                    .entry(local_id)
                    .or_insert_with(|| (key.clone(), local.clone()));
            }
        }
        if parameters.is_empty() {
            return method.clone();
        }

        let assigned: HashSet<i32> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .filter_map(|stmt| match &stmt.kind {
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        let machine = Self::enclosing_this(move_next);
        let mut candidates: indexmap::IndexSet<i32> = parameters
            .keys()
            .copied()
            .filter(|id| assigned.contains(id))
            .collect();
        let read_before =
            SemanticDefUse::read_before_definition(method, &std::mem::take(&mut candidates));
        let mut read_before_sorted: Vec<i32> = read_before.into_iter().collect();
        read_before_sorted.sort_unstable();

        let mut seeds: Vec<SemanticStatement> = Vec::new();
        for id in read_before_sorted {
            let (key, local) = &parameters[&id];
            let source: Option<SemanticExpression> = if let Some(captured) = captures.get(key) {
                Some(captured.clone())
            } else if machine
                .as_ref()
                .is_some_and(|item| Self::is_move_next_receiver(Some(item)))
            {
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: FieldKey::new(move_next.method.declaring_type.clone(), key.clone()),
                        receiver: machine.as_ref().map(|item| Arc::new(item.clone())),
                        is_static: false,
                    },
                    ty: local.ty.clone(),
                    evidence: local.evidence.clone(),
                })
            } else {
                None
            };
            if let Some(source) = source {
                seeds.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(local.clone()),
                        value: Arc::new(source),
                    },
                    evidence: local.evidence.clone(),
                });
            }
        }
        if seeds.is_empty() {
            return method.clone();
        }

        let entry_id = method
            .blocks
            .iter()
            .map(|block| block.id)
            .max()
            .unwrap_or(0)
            + 1;
        let evidence = seeds[0].evidence.clone();
        let mut new_blocks = vec![SemanticBlock {
            id: entry_id,
            statements: Arc::from({
                let mut all = seeds;
                all.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: method.entry_block_id,
                    },
                    evidence,
                });
                all
            }),
            exception_successors: Arc::from(Vec::new()),
        }];
        new_blocks.extend(method.blocks.iter().cloned());
        let mut result = method.clone();
        result.entry_block_id = entry_id;
        result.blocks = new_blocks;
        result
    }

    /// 开关认得的恢复状态里从 1 起连续的那一段中第一个没有 yield 写它的。
    fn missing_yield_state(
        resumes: &HashMap<i32, i32>,
        yield_states: &HashMap<i32, i32>,
    ) -> Option<i32> {
        let invalid = *resumes.get(&-1)?;
        let written: HashSet<i32> = yield_states.values().copied().collect();
        let mut state = 1;
        while resumes.get(&state).is_some_and(|target| *target != invalid) {
            if !written.contains(&state) {
                return Some(state);
            }
            state += 1;
        }
        None
    }

    /// 抬成局部、却从没被整颗赋值的值类型字段从 `default` 开始，在新入口前补上。
    fn zero_hoisted_value_fields(
        method: &SemanticMethod,
        hoisted: &HashMap<String, SemanticExpression>,
    ) -> SemanticMethod {
        let assigned: HashSet<i32> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .filter_map(|stmt| match &stmt.kind {
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        let used: HashSet<i32> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let mut zeroed: Vec<SemanticExpression> = Vec::new();
        let mut seen_ids: HashSet<i32> = HashSet::new();
        for (key, local) in hoisted {
            if !Self::starts_zeroed(key) {
                continue;
            }
            let id = local_id_of(local);
            if matches!(local.ty, TypeConstraint::ManagedValue { .. })
                && used.contains(&id)
                && !assigned.contains(&id)
                && seen_ids.insert(id)
            {
                zeroed.push(local.clone());
            }
        }
        if zeroed.is_empty() {
            return method.clone();
        }

        let entry_id = method
            .blocks
            .iter()
            .map(|block| block.id)
            .max()
            .unwrap_or(0)
            + 1;
        let evidence = zeroed[0].evidence.clone();
        let mut statements: Vec<SemanticStatement> = zeroed
            .iter()
            .map(|local| SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(local.clone()),
                    value: Arc::new(default_intrinsic(&local.ty, &local.evidence)),
                },
                evidence: local.evidence.clone(),
            })
            .collect();
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Branch {
                target_block: method.entry_block_id,
            },
            evidence,
        });
        let mut new_blocks = vec![SemanticBlock {
            id: entry_id,
            statements: Arc::from(statements),
            exception_successors: Arc::from(Vec::new()),
        }];
        new_blocks.extend(method.blocks.iter().cloned());
        let mut result = method.clone();
        result.entry_block_id = entry_id;
        result.blocks = new_blocks;
        result
    }

    /// 编译器自己起名的提升槽启动方法不写，从零开始。
    fn starts_zeroed(key: &str) -> bool {
        is_zeroed_key(key) || CompilerGeneratedNames::is_wrap_field(Some(key))
    }

    /// 新入口是 state==0 的用户块；被跳过的派发块里的纯值定义与局部函数声明补在新入口前面。
    fn restore_skipped_prologue(
        method: &SemanticMethod,
        rewritten: &HashMap<i32, SemanticBlock>,
    ) -> SemanticMethod {
        let undefined = SemanticDefUse::undefined_reads(method);
        let kept: HashSet<i32> = method.blocks.iter().map(|block| block.id).collect();
        // 分发块里的局部函数声明随分发块一起被跳过了：体里还调它，得在新入口重新声明。
        let existing_statements: Vec<SemanticStatement> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .cloned()
            .collect();
        let declarations: Vec<SemanticStatement> = rewritten
            .iter()
            .filter(|(id, _)| !kept.contains(*id))
            .flat_map(|(_, block)| block.statements.iter())
            .filter(|stmt| Self::is_local_function_declaration(stmt))
            .filter(|declaration| !existing_statements.contains(declaration))
            .cloned()
            .collect();
        // 分发块里给值类型帧局部的字段做的初始化：那颗局部在留下来的块里还用，就挪到新入口。
        let mentioned: HashSet<i32> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let initializations: Vec<SemanticStatement> = rewritten
            .iter()
            .filter(|(id, _)| !kept.contains(*id))
            .flat_map(|(_, block)| block.statements.iter())
            .filter(|stmt| {
                Self::is_frame_value_initialization(stmt)
                    && matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Field { receiver, .. }
                            if Self::frame_value_root(receiver.as_deref()).is_some_and(|root| mentioned.contains(&root))))
            })
            .cloned()
            .collect();
        if undefined.is_empty() && declarations.is_empty() && initializations.is_empty() {
            return method.clone();
        }

        let mut definitions: HashMap<i32, Vec<SemanticStatement>> = HashMap::new();
        let mut skipped_order: Vec<SemanticStatement> = Vec::new();
        let mut skipped: Vec<(&i32, &SemanticBlock)> = rewritten
            .iter()
            .filter(|(id, _)| !kept.contains(*id))
            .collect();
        skipped.sort_by_key(|(id, _)| **id);
        for (_, block) in &skipped {
            for statement in block.statements.iter() {
                skipped_order.push(statement.clone());
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        definitions.entry(*id).or_default().push(statement.clone());
                    }
                }
            }
        }

        let kept_definitions: HashSet<i32> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .filter_map(|stmt| match &stmt.kind {
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                },
                _ => None,
            })
            .collect();

        let mut chosen: HashMap<i32, SemanticStatement> = HashMap::new();
        let mut pending: std::collections::VecDeque<i32> = undefined.iter().copied().collect();
        while let Some(id) = pending.pop_front() {
            if chosen.contains_key(&id) {
                continue;
            }
            let Some(list) = definitions.get(&id) else {
                continue;
            };
            if list.len() != 1 {
                continue;
            }
            let assign = &list[0];
            let SemanticStatementKind::Assign { value, .. } = &assign.kind else {
                continue;
            };
            if !Self::is_pure_prologue_value(value) {
                continue;
            }
            chosen.insert(id, assign.clone());
            for node in SemanticExpressionWalk::all(Some(value)) {
                if let SemanticExpressionKind::Local { id: read_id, .. } = &node.kind {
                    pending.push_back(*read_id);
                }
            }
        }

        fn is_complete(
            assign: &SemanticStatement,
            kept_definitions: &HashSet<i32>,
            chosen: &HashMap<i32, SemanticStatement>,
            visiting: &mut HashSet<i32>,
        ) -> bool {
            let SemanticStatementKind::Assign { value, .. } = &assign.kind else {
                return false;
            };
            SemanticExpressionWalk::all(Some(value)).iter().all(|node| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    !kept_definitions.contains(id)
                        && chosen.get(id).is_some_and(|inner| {
                            visiting.contains(id) || {
                                visiting.insert(*id);
                                is_complete(inner, kept_definitions, chosen, visiting)
                            }
                        })
                } else {
                    true
                }
            })
        }

        let restored: Vec<SemanticStatement> = chosen
            .values()
            .filter(|assign| is_complete(assign, &kept_definitions, &chosen, &mut HashSet::new()))
            .cloned()
            .collect();
        if restored.is_empty() && declarations.is_empty() && initializations.is_empty() {
            return method.clone();
        }

        // 依赖在前：按派发块里原来的先后。
        let order_index = |statement: &SemanticStatement| -> usize {
            skipped_order
                .iter()
                .position(|candidate| candidate == statement)
                .unwrap_or(usize::MAX)
        };
        let mut restored_sorted = restored;
        restored_sorted.sort_by_key(|assign| order_index(assign));

        let prologue_id = method
            .blocks
            .iter()
            .map(|block| block.id)
            .max()
            .unwrap_or(0)
            + 1;
        let branch_evidence = if !restored_sorted.is_empty() {
            restored_sorted[0].evidence.clone()
        } else if !declarations.is_empty() {
            declarations[0].evidence.clone()
        } else {
            initializations[0].evidence.clone()
        };
        let mut prologue: Vec<SemanticStatement> = Vec::new();
        prologue.extend(declarations);
        prologue.extend(
            restored_sorted
                .iter()
                .map(|assign| initial_state_assign(assign.clone())),
        );
        prologue.extend(initializations);
        prologue.push(SemanticStatement {
            kind: SemanticStatementKind::Branch {
                target_block: method.entry_block_id,
            },
            evidence: branch_evidence,
        });

        let mut new_blocks = vec![SemanticBlock {
            id: prologue_id,
            statements: Arc::from(prologue),
            exception_successors: Arc::from(Vec::new()),
        }];
        new_blocks.extend(method.blocks.iter().cloned());
        let mut result = method.clone();
        result.entry_block_id = prologue_id;
        result.blocks = new_blocks;
        result
    }

    fn is_local_function_declaration(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Expression { value }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("local.function:")))
    }

    fn is_pure_prologue_value(value: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .all(|node| {
                matches!(node.kind,
                    SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Field { .. })
                    || matches!(&node.kind, SemanticExpressionKind::Unary { operator, .. }
                        if matches!(operator.as_ref(), "cast" | "int_convert" | "truncate" | "zero_extend" | "sign_extend"))
            })
    }

    fn rewrite_block(
        block: &SemanticBlock,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        resumes: &HashMap<i32, i32>,
        yield_states: &HashMap<i32, i32>,
        hoisted: &mut HashMap<String, SemanticExpression>,
        method_this_copies: &HashMap<i32, SemanticExpression>,
        definitions: &Definitions,
        next_local: &mut i32,
        unresolved: &mut bool,
    ) -> SemanticBlock {
        let protocol_locals = Self::protocol_locals(block);
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut assigned_state: Option<i32> = None;
        let mut yielded = false;
        // yield return 在 statements 里的下标，和 yield 时就定下的恢复块。
        let mut yield_at: Option<usize> = None;
        let mut resume_at: Option<i32> = None;
        let mut yield_captured = false;
        let mut this_copies: HashMap<i32, SemanticExpression> = method_this_copies.clone();

        for original in block.statements.iter() {
            let statement = if this_copies.is_empty() {
                original.clone()
            } else {
                Self::through_this_copies(original, &this_copies)
            };
            Self::track_this_copy(original, &mut this_copies);

            if let Some(state) = Self::try_state_write(&statement, Some(definitions)) {
                assigned_state = Some(state);
                continue;
            }

            if Self::is_iterator_protocol_residue(&statement) {
                continue;
            }

            if let Some((yielded_value, current_field_type)) =
                Self::is_compiler_bookkeeping(&statement)
            {
                if let Some(yielded_value) = yielded_value {
                    let mut value = Self::substitute_expr(
                        &yielded_value,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    );
                    if let Some(created) = Self::prefer_yielded_object(&value, &statements, block) {
                        value = created;
                    }
                    if let Some(earlier) = yield_at {
                        // 同一块里 current 又写了一次：换掉前面那份，不是又一个 yield。
                        statements[earlier] = Self::yield_return(
                            &value,
                            &statement.evidence,
                            current_field_type.as_ref(),
                        );
                        yield_captured = false;
                    } else {
                        yield_at = Some(statements.len());
                        statements.push(Self::yield_return(
                            &value,
                            &statement.evidence,
                            current_field_type.as_ref(),
                        ));
                    }
                    yielded = true;
                    if let Some(resume) =
                        Self::try_resume_target(block.id, assigned_state, yield_states, resumes)
                    {
                        resume_at = Some(resume);
                    }
                }
                continue;
            }

            if Self::is_protocol_result_assign(&statement, &protocol_locals) {
                continue;
            }

            if matches!(statement.kind, SemanticStatementKind::Return { .. }) && resume_at.is_some()
            {
                continue;
            }

            if let SemanticStatementKind::Return { .. } = &statement.kind {
                if yielded {
                    if let Some(resume) =
                        Self::try_resume_target(block.id, assigned_state, yield_states, resumes)
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: resume,
                            },
                            evidence: statement.evidence.clone(),
                        });
                    } else {
                        *unresolved = true;
                        // yield.break 必须是 Return。
                        statements.push(Self::yield_break(&statement.evidence));
                    }
                } else {
                    statements.push(Self::yield_break(&statement.evidence));
                }
                continue;
            }

            let next = Self::substitute_statement(
                &statement,
                captures,
                enclosing_this,
                hoisted,
                next_local,
            );
            if let SemanticStatementKind::Assign { target, value } = &next.kind {
                let assigned_id = match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                };
                let copied_id = match &value.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                };
                if assigned_id.is_some() && copied_id == assigned_id {
                    continue;
                }
            }

            let transfer = matches!(
                next.kind,
                SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
                    | SemanticStatementKind::IndirectBranch { .. }
            );
            if let Some(at) = yield_at {
                if !transfer {
                    // 这句若写到 yield 的值读的东西，值先存进临时量。
                    if !yield_captured {
                        let yielded_now = match &statements[at].kind {
                            SemanticStatementKind::Expression { value } => value.clone(),
                            _ => unreachable!(),
                        };
                        if Self::may_affect(&next, &yielded_now) {
                            let (payload, payload_evidence) = match &yielded_now.kind {
                                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                                    (arguments[0].clone(), arguments[0].evidence.clone())
                                }
                                _ => unreachable!(),
                            };
                            let temporary = SemanticExpression {
                                kind: SemanticExpressionKind::Local {
                                    id: *next_local,
                                    preferred_name: None,
                                    ssa_identity: 0,
                                },
                                ty: payload.ty.clone(),
                                evidence: payload_evidence.clone(),
                            };
                            *next_local += 1;
                            let insert_evidence = statements[at + 1.min(statements.len() - at - 1)]
                                .evidence
                                .clone();
                            statements.insert(
                                at,
                                SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: Arc::new(temporary.clone()),
                                        value: Arc::new(payload),
                                    },
                                    evidence: payload_evidence,
                                },
                            );
                            statements[at + 1] =
                                Self::yield_return(&temporary, &insert_evidence, None);
                            yield_captured = true;
                        }
                    }
                    statements.insert(at, next);
                    yield_at = Some(at + 1);
                    continue;
                }
            }

            if transfer && resume_at.is_some() {
                continue;
            }

            statements.push(next);
        }

        if let Some(resumed) = resume_at {
            let evidence = statements.last().expect("non-empty").evidence.clone();
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: resumed,
                },
                evidence,
            });
            return SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            };
        }

        if yielded
            && !matches!(
                statements.last().map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::Branch { .. })
            )
        {
            if let Some(target) =
                Self::try_resume_target(block.id, assigned_state, yield_states, resumes)
            {
                let evidence = statements
                    .last()
                    .map(|stmt| stmt.evidence.clone())
                    .unwrap_or_default();
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: target,
                    },
                    evidence,
                });
            }
        } else if yielded
            && matches!(
                statements.last().map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::Branch { .. })
            )
        {
            // yield 之后接进协议尾巴却没认出恢复点。
            *unresolved = true;
        } else if yielded
            && !matches!(
                statements.last().map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::Return { .. })
            )
        {
            *unresolved = true;
            let evidence = statements
                .last()
                .map(|stmt| stmt.evidence.clone())
                .unwrap_or_default();
            statements.push(Self::yield_break(&evidence));
        }

        SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: block.exception_successors.clone(),
        }
    }

    /// 整个 MoveNext 里只被赋过状态机 this、从没取过地址也没按引用传出去的局部。
    pub(crate) fn method_this_copies(method: &SemanticMethod) -> HashMap<i32, SemanticExpression> {
        let mut definitions: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        let mut escaped: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    definitions.entry(*id).or_default().push((**value).clone());
                }
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind {
                    if matches!(operator.as_ref(), "&" | "ref" | "out") {
                        if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                            escaped.insert(*id);
                        }
                    }
                }
                if let SemanticExpressionKind::Call {
                    parameter_types,
                    arguments,
                    ..
                } = &expression.kind
                {
                    for (argument, ty) in arguments.iter().zip(parameter_types.iter()) {
                        if matches!(ty, TypeConstraint::ManagedByRef { .. }) {
                            if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                                escaped.insert(*id);
                            }
                        }
                    }
                }
            }
        }

        let mut copies: HashMap<i32, SemanticExpression> = HashMap::new();
        loop {
            let mut changed = false;
            for (id, values) in &definitions {
                if copies.contains_key(id) || escaped.contains(id) {
                    continue;
                }
                let mut self_expr: Option<SemanticExpression> = None;
                let mut all_this = true;
                for value in values {
                    let current = if Self::is_move_next_receiver(Some(value)) {
                        Some(value.clone())
                    } else if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
                    {
                        copies.get(source_id).cloned()
                    } else {
                        None
                    };
                    match current {
                        Some(found) => {
                            self_expr.get_or_insert(found);
                        }
                        None => {
                            all_this = false;
                            break;
                        }
                    }
                }
                if all_this {
                    if let Some(found) = self_expr {
                        copies.insert(*id, found);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        copies
    }

    /// 接收者是块内 this 副本的字段访问换回 this 的字段。
    pub(crate) fn through_this_copies(
        statement: &SemanticStatement,
        this_copies: &HashMap<i32, SemanticExpression>,
    ) -> SemanticStatement {
        SemanticExpressionRewrite::statement(
            statement,
            &|node| {
                if let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } = &node.kind
                {
                    if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                        if let Some(self_expr) = this_copies.get(id) {
                            let mut rebuilt = (*node).clone();
                            if let SemanticExpressionKind::Field { receiver: slot, .. } =
                                &mut rebuilt.kind
                            {
                                *slot = Some(Arc::new(self_expr.clone()));
                            }
                            return Arc::new(rebuilt);
                        }
                    }
                }
                node
            },
            true,
        )
    }

    /// `r = this` 登记副本；再写 r 或取 r 的地址就作废。
    pub(crate) fn track_this_copy(
        statement: &SemanticStatement,
        this_copies: &mut HashMap<i32, SemanticExpression>,
    ) {
        if !this_copies.is_empty() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind {
                    if matches!(operator.as_ref(), "&" | "ref" | "out") {
                        if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                            this_copies.remove(id);
                        }
                    }
                }
            }
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if let SemanticExpressionKind::Local { id: copy_id, .. } = &target.kind {
                if Self::is_move_next_receiver(Some(value)) {
                    this_copies.insert(*copy_id, (**value).clone());
                } else if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind {
                    match this_copies.get(source_id).cloned() {
                        Some(self_expr) => {
                            this_copies.insert(*copy_id, self_expr);
                        }
                        None => {
                            this_copies.remove(copy_id);
                        }
                    }
                } else {
                    this_copies.remove(copy_id);
                }
            }
        }
    }

    fn try_resume_target(
        block_id: i32,
        assigned_state: Option<i32>,
        yield_states: &HashMap<i32, i32>,
        resumes: &HashMap<i32, i32>,
    ) -> Option<i32> {
        let state = yield_states.get(&block_id).copied().or(assigned_state)?;
        resumes.get(&state).copied()
    }

    pub(crate) fn state_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut locals: HashSet<i32> = HashSet::new();
        loop {
            let mut changed = false;
            for statement in method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
            {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                if locals.contains(id) {
                    continue;
                }
                if Self::mentions_state(value, &locals) {
                    locals.insert(*id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        locals
    }

    pub(crate) fn map_state_resumes(
        method: &SemanticMethod,
        state_locals: &HashSet<i32>,
        yield_states: &HashMap<i32, i32>,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> HashMap<i32, i32> {
        let definitions = SemanticDefinitions::collect(method);
        let mut states: HashSet<i32> = yield_states.values().copied().collect();
        states.insert(0);
        states.insert(-1);
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let Some(written) = Self::try_state_write(statement, Some(&definitions)) {
                states.insert(written);
            }
            if let SemanticStatementKind::ConditionalBranch { condition, .. } = &statement.kind {
                for node in SemanticExpressionWalk::all(Some(condition)) {
                    if let SemanticExpressionKind::Constant { value, .. } = &node.kind {
                        if let Some(compared) = try_int_value(value) {
                            states.insert(compared as i32);
                        }
                    }
                }
            }
        }

        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let start = Self::dispatcher_start(method, &blocks, state_locals);
        let mut resumes: HashMap<i32, i32> = HashMap::new();
        for state in states {
            if let Some(user) = Self::try_follow_dispatcher(
                method,
                &blocks,
                &definitions,
                start,
                state,
                state_locals,
                switches,
            ) {
                resumes.insert(state, user);
            }
        }
        resumes
    }

    /// IL2CPP 常把 current 写、状态写、return true 拆到相邻块：按语句找常量状态写找不到它们。
    pub(crate) fn map_yield_states(method: &SemanticMethod) -> HashMap<i32, i32> {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let predecessors = Self::statement_predecessors(method);
        let definitions = SemanticDefinitions::collect(method);
        let mut yields: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            if !Self::writes_current(block) {
                continue;
            }
            if let Some(state) =
                Self::try_protocol_resume_state(block, &blocks, &predecessors, &definitions)
            {
                yields.insert(block.id, state);
            }
        }
        yields
    }

    fn writes_current(block: &SemanticBlock) -> bool {
        block.statements.iter().any(|statement| {
            Self::is_compiler_bookkeeping(statement).is_some_and(|(current, _)| current.is_some())
        })
    }

    fn try_protocol_resume_state(
        start: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
        definitions: &Definitions,
    ) -> Option<i32> {
        let chain = Self::protocol_chain(start, blocks);
        if let Some(state) = Self::try_chain_state_value(&chain, blocks, predecessors) {
            if is_resume_state(state) {
                return Some(state);
            }
        }

        let mut return_locals: HashSet<i32> = HashSet::new();
        for block in &chain {
            if let Some(SemanticStatementKind::Return {
                value: Some(returned),
                ..
            }) = block.statements.last().map(|stmt| &stmt.kind)
            {
                return_locals.extend(Self::result_locals(returned));
            }
        }

        let mut found: Option<i32> = None;
        for statement in chain.iter().flat_map(|block| block.statements.iter()) {
            if let Some(written) = Self::try_state_write(statement, Some(definitions)) {
                if is_resume_state(written) {
                    found = Some(written);
                    continue;
                }
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    if let SemanticExpressionKind::Constant { value: raw, .. } = &value.kind {
                        if !return_locals.contains(id) {
                            if let Some(written) = try_int_value(raw) {
                                let written = written as i32;
                                if is_resume_state(written) && !(written == 1 && found.is_some()) {
                                    found = Some(written);
                                }
                            }
                        }
                    }
                }
            }
        }
        found
    }

    /// `return abi.return_cast(x21)` 里的 `x21 = 1` 是 MoveNext 的「还有下一截」，不是 state。
    fn result_locals(expression: &SemanticExpression) -> Vec<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => vec![*id],
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && !arguments.is_empty() => {
                Self::result_locals(&arguments[0])
            }
            _ => Vec::new(),
        }
    }

    /// yield 块及其后只做协议收尾的块，按跳转顺序排成一串。
    fn protocol_chain(
        start: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Vec<SemanticBlock> {
        let mut chain: Vec<SemanticBlock> = Vec::new();
        let mut current = start.id;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(current) && chain.len() < 16 {
            let Some(block) = blocks.get(&current) else {
                break;
            };
            if !chain.is_empty() && !Self::is_protocol_block(block) {
                break;
            }
            chain.push(block.clone());
            current = match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => *target_block,
                _ => -1,
            };
        }
        chain
    }

    /// 协议串上最后一次 `<>1__state` 写进去的值。
    fn try_chain_state_value(
        chain: &[SemanticBlock],
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
    ) -> Option<i32> {
        let (position, value) = Self::try_chain_state_register(chain)?;
        if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
            return try_int64(&value).map(|state| state as i32);
        }
        let SemanticExpressionKind::Local {
            id: register_id, ..
        } = &value.kind
        else {
            return None;
        };
        let resolved = Self::resolve_in_chain(chain, position, *register_id, blocks, predecessors)?;
        Some(resolved as i32)
    }

    /// 协议串上最后一次字段形式的 `<>1__state` 写：位置（串内块序号、语句序号）与写入的值。
    fn try_chain_state_register(
        chain: &[SemanticBlock],
    ) -> Option<((usize, usize), SemanticExpression)> {
        for block_index in (0..chain.len()).rev() {
            let statements = &chain[block_index].statements;
            for index in (0..statements.len()).rev() {
                if let SemanticStatementKind::Assign { target, value } = &statements[index].kind {
                    if let SemanticExpressionKind::Field { key, .. } = &target.kind {
                        if key.name.contains("1__state")
                            && matches!(
                                value.kind,
                                SemanticExpressionKind::Constant { .. }
                                    | SemanticExpressionKind::Local { .. }
                            )
                        {
                            return Some(((block_index, index), (**value).clone()));
                        }
                    }
                }
            }
        }
        None
    }

    fn resolve_in_chain(
        chain: &[SemanticBlock],
        position: (usize, usize),
        register: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
    ) -> Option<i64> {
        let mut local = register;
        for block_index in (0..=position.0).rev() {
            let statements = &chain[block_index].statements;
            let end = if block_index == position.0 {
                position.1
            } else {
                statements.len()
            };
            match Self::resolve_in_block(statements, end, &mut local) {
                Resolution::Found(value) => return Some(value),
                Resolution::Unknown => return None,
                Resolution::NotHere => {}
            }
        }
        let mut budget: i32 = 256;
        Self::resolve_from_predecessors(
            chain[0].id,
            local,
            blocks,
            predecessors,
            &mut HashSet::new(),
            &mut budget,
        )
    }

    /// 从 `end` 往前找 `local` 的赋值；拷贝 `r = q` 改追 q。
    fn resolve_in_block(
        statements: &[SemanticStatement],
        end: usize,
        local: &mut i32,
    ) -> Resolution {
        for index in (0..end.min(statements.len())).rev() {
            let SemanticStatementKind::Assign { target, value } = &statements[index].kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if *id != *local {
                continue;
            }
            if let SemanticExpressionKind::Local { id: copied, .. } = &value.kind {
                *local = *copied;
                continue;
            }
            return match try_int64(value) {
                Some(constant) => Resolution::Found(constant),
                None => Resolution::Unknown,
            };
        }
        Resolution::NotHere
    }

    fn resolve_from_predecessors(
        block: i32,
        local: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
        visiting: &mut HashSet<i32>,
        budget: &mut i32,
    ) -> Option<i64> {
        *budget -= 1;
        if *budget < 0 || !visiting.insert(block) {
            return None;
        }
        let sources = predecessors.get(&block)?;
        if sources.is_empty() {
            return None;
        }
        let mut agreed: Option<i64> = None;
        let mut distinct_sources: Vec<i32> = Vec::new();
        for source in sources {
            if !distinct_sources.contains(source) {
                distinct_sources.push(*source);
            }
        }
        for source in distinct_sources {
            let predecessor = blocks.get(&source)?;
            let mut traced = local;
            let value = match Self::resolve_in_block(
                &predecessor.statements,
                predecessor.statements.len(),
                &mut traced,
            ) {
                Resolution::Found(found) => Some(found),
                Resolution::NotHere => Self::resolve_from_predecessors(
                    source,
                    traced,
                    blocks,
                    predecessors,
                    visiting,
                    budget,
                ),
                Resolution::Unknown => None,
            };
            match (value, agreed) {
                (Some(found), None) => agreed = Some(found),
                (Some(found), Some(existing)) if found == existing => {}
                _ => return None,
            }
        }
        visiting.remove(&block);
        agreed
    }

    fn statement_predecessors(method: &SemanticMethod) -> HashMap<i32, Vec<i32>> {
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            let mut seen: HashSet<i32> = HashSet::new();
            for successor in statement_successors(block) {
                if seen.insert(successor) {
                    predecessors.entry(successor).or_default().push(block.id);
                }
            }
        }
        predecessors
    }

    /// clang 会把几处相同的 yield return 收成一个块：前驱给的常量不一致时按前驱抄成几份。
    fn split_merged_yields(method: &SemanticMethod) -> SemanticMethod {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let predecessors = Self::statement_predecessors(method);
        let mut next_id = method
            .blocks
            .iter()
            .map(|block| block.id)
            .max()
            .unwrap_or(-1)
            + 1;
        let mut replaced: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut added: Vec<SemanticBlock> = Vec::new();

        for yield_block in &method.blocks {
            if !Self::writes_current(yield_block) {
                continue;
            }
            let Some(sources) = predecessors.get(&yield_block.id) else {
                continue;
            };
            let mut distinct_sources: Vec<i32> = Vec::new();
            for source in sources {
                if !distinct_sources.contains(source) {
                    distinct_sources.push(*source);
                }
            }
            if distinct_sources.len() < 2 {
                continue;
            }

            let chain = Self::protocol_chain(yield_block, &blocks);
            let Some((position, value)) = Self::try_chain_state_register(&chain) else {
                continue;
            };
            let SemanticExpressionKind::Local {
                id: register_id, ..
            } = &value.kind
            else {
                continue;
            };

            // 寄存器在串里就定下来了：各前驱给什么都一样，不用拆。
            let mut local = *register_id;
            let mut in_chain = false;
            for block_index in (0..=position.0).rev() {
                let statements = &chain[block_index].statements;
                let end = if block_index == position.0 {
                    position.1
                } else {
                    statements.len()
                };
                if !matches!(
                    Self::resolve_in_block(statements, end, &mut local),
                    Resolution::NotHere
                ) {
                    in_chain = true;
                    break;
                }
            }
            if in_chain {
                continue;
            }

            let mut values: Vec<Option<i64>> = Vec::new();
            for &source in &distinct_sources {
                let mut traced = local;
                let mut budget = 256;
                values.push(
                    match Self::resolve_in_block(
                        &blocks[&source].statements,
                        blocks[&source].statements.len(),
                        &mut traced,
                    ) {
                        Resolution::Found(found) => Some(found),
                        Resolution::NotHere => Self::resolve_from_predecessors(
                            source,
                            traced,
                            &blocks,
                            &predecessors,
                            &mut HashSet::new(),
                            &mut budget,
                        ),
                        Resolution::Unknown => None,
                    },
                );
            }
            if values.iter().any(|value| value.is_none()) {
                continue;
            }
            let mut distinct_values: Vec<i64> = Vec::new();
            for value in values.iter().copied().flatten() {
                if !distinct_values.contains(&value) {
                    distinct_values.push(value);
                }
            }
            if distinct_values.len() < 2 {
                continue;
            }

            for &source in distinct_sources.iter().skip(1) {
                let copy = SemanticBlock {
                    id: next_id,
                    statements: yield_block.statements.clone(),
                    exception_successors: yield_block.exception_successors.clone(),
                };
                next_id += 1;
                added.push(copy);
                let origin = replaced
                    .get(&source)
                    .cloned()
                    .unwrap_or_else(|| blocks[&source].clone());
                replaced.insert(
                    source,
                    Self::retarget(
                        &origin,
                        yield_block.id,
                        added.last().expect("just pushed").id,
                    ),
                );
            }
        }

        if added.is_empty() {
            return method.clone();
        }

        let mut result = method.clone();
        result.blocks = method
            .blocks
            .iter()
            .map(|block| {
                replaced
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone())
            })
            .collect();
        result.blocks.extend(added);
        result
    }

    fn retarget(block: &SemanticBlock, from: i32, to: i32) -> SemanticBlock {
        SemanticBlock {
            id: block.id,
            statements: Arc::from(
                block
                    .statements
                    .iter()
                    .map(|statement| match &statement.kind {
                        SemanticStatementKind::Branch { target_block } if *target_block == from => {
                            SemanticStatement {
                                kind: SemanticStatementKind::Branch { target_block: to },
                                evidence: statement.evidence.clone(),
                            }
                        }
                        SemanticStatementKind::ConditionalBranch {
                            condition,
                            true_block,
                            false_block,
                        } if *true_block == from || *false_block == from => SemanticStatement {
                            kind: SemanticStatementKind::ConditionalBranch {
                                condition: condition.clone(),
                                true_block: if *true_block == from { to } else { *true_block },
                                false_block: if *false_block == from {
                                    to
                                } else {
                                    *false_block
                                },
                            },
                            evidence: statement.evidence.clone(),
                        },
                        _ => statement.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            exception_successors: block.exception_successors.clone(),
        }
    }

    fn is_protocol_block(block: &SemanticBlock) -> bool {
        for statement in block.statements.iter() {
            if matches!(
                statement.kind,
                SemanticStatementKind::Branch { .. } | SemanticStatementKind::Return { .. }
            ) {
                continue;
            }
            if Self::is_iterator_protocol_residue(statement)
                || matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if name.as_ref() == "store.unknown")
                || Self::is_compiler_bookkeeping(statement).is_some()
                || Self::try_state_write(statement, None).is_some()
            {
                continue;
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(
                        value.kind,
                        SemanticExpressionKind::Constant { .. }
                            | SemanticExpressionKind::Unknown { .. }
                            | SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::RuntimeIntrinsic { .. }
                    )
                {
                    continue;
                }
            }
            return false;
        }
        true
    }

    /// current 的写屏障实参换回字段、地址赋值删掉，屏障才认得出是协议的一部分。
    fn forward_current_address(method: &SemanticMethod) -> SemanticMethod {
        fn barrier_of(statement: &SemanticStatement) -> Option<SemanticExpression> {
            match &statement.kind {
                SemanticStatementKind::Expression { value }
                    if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if matches!(name.as_ref(), "il2cpp.write_barrier" | "il2cpp.memory_barrier")
                            && !arguments.is_empty()) =>
                {
                    Some((**value).clone())
                }
                _ => None,
            }
        }

        let mut addresses: HashMap<i32, SemanticExpression> = HashMap::new();
        let mut assigned: HashMap<i32, i32> = HashMap::new();
        let mut reads: HashMap<i32, i32> = HashMap::new();
        let mut barrier_reads: HashMap<i32, i32> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    *assigned.entry(*id).or_insert(0) += 1;
                    if let SemanticExpressionKind::Field {
                        key,
                        is_static: false,
                        receiver,
                        ..
                    } = &value.kind
                    {
                        if key.name.contains("2__current")
                            && matches!(
                                receiver.as_ref().map(|item| &item.kind),
                                Some(SemanticExpressionKind::Parameter { index: -1, .. })
                            )
                        {
                            addresses.insert(*id, (**value).clone());
                        }
                    }
                }
            }
            let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { value, .. } => vec![value.clone()],
                _ => SemanticExpressionWalk::roots(statement),
            };
            for local in roots
                .iter()
                .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
            {
                *reads.entry(local).or_insert(0) += 1;
            }
            if let Some(barrier) = barrier_of(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &barrier.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                        *barrier_reads.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }

        let forwarded: HashSet<i32> = addresses
            .keys()
            .copied()
            .filter(|id| {
                assigned.get(id).copied().unwrap_or(0) == 1
                    && barrier_reads.get(id).is_some_and(|uses| {
                        *uses > 0 && reads.get(id).copied().unwrap_or(0) == *uses
                    })
            })
            .collect();
        if forwarded.is_empty() {
            return method.clone();
        }

        let mut result = method.clone();
        result.blocks = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .filter_map(|statement| {
                        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                if forwarded.contains(id) {
                                    return None;
                                }
                            }
                        }
                        if let Some(barrier) = barrier_of(statement) {
                            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                                &barrier.kind
                            {
                                if let SemanticExpressionKind::Local { id: address_id, .. } =
                                    &arguments[0].kind
                                {
                                    if forwarded.contains(address_id) {
                                        let mut new_barrier = barrier.clone();
                                        if let SemanticExpressionKind::RuntimeIntrinsic {
                                            arguments: args,
                                            ..
                                        } = &mut new_barrier.kind
                                        {
                                            let mut new_args = args.to_vec();
                                            new_args[0] = addresses[address_id].clone();
                                            *args = Arc::from(new_args);
                                        }
                                        return Some(SemanticStatement {
                                            kind: SemanticStatementKind::Expression {
                                                value: Arc::new(new_barrier),
                                            },
                                            evidence: statement.evidence.clone(),
                                        });
                                    }
                                }
                            }
                        }
                        Some(statement.clone())
                    })
                    .collect();
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        result
    }

    /// `this.<>2__current` 的多条子字段连续写合成整颗对象初始化器写。
    fn coalesce_current_struct_writes(method: &SemanticMethod) -> SemanticMethod {
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut current_root: Option<SemanticExpression> = None;
            let mut writes: Vec<(usize, SemanticExpression, SemanticExpression)> = Vec::new();
            let mut has_whole_write = false;
            let mut aborted = false;

            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    if let SemanticExpressionKind::Field {
                        key,
                        is_static: false,
                        receiver,
                        ..
                    } = &target.kind
                    {
                        if key.name.contains("2__current")
                            && matches!(
                                receiver.as_ref().map(|item| &item.kind),
                                Some(SemanticExpressionKind::Parameter { index: -1, .. })
                            )
                        {
                            has_whole_write = true;
                            break;
                        }
                    }
                    if let SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(root),
                        ..
                    } = &target.kind
                    {
                        if let SemanticExpressionKind::Field {
                            key: root_key,
                            is_static: false,
                            receiver: root_receiver,
                            ..
                        } = &root.kind
                        {
                            if root_key.name.contains("2__current")
                                && matches!(
                                    root_receiver.as_ref().map(|item| &item.kind),
                                    Some(SemanticExpressionKind::Parameter { index: -1, .. })
                                )
                                && matches!(root.ty, TypeConstraint::ManagedValue { .. })
                            {
                                if current_root.is_none() {
                                    current_root = Some((**root).clone());
                                } else if field_key_of(&current_root.clone().expect("checked"))
                                    != *root_key
                                {
                                    aborted = true;
                                    break;
                                }
                                if writes.iter().any(|(_, subfield, _)| {
                                    field_key_of(subfield) == field_key_of(target)
                                }) {
                                    aborted = true;
                                    break;
                                }
                                if let SemanticStatementKind::Assign { value, .. } = &statement.kind
                                {
                                    writes.push((index, (**target).clone(), (**value).clone()));
                                }
                            }
                        }
                    }
                }
            }

            let Some(current_root) = current_root else {
                continue;
            };
            if has_whole_write || aborted || writes.is_empty() {
                continue;
            }
            let TypeConstraint::ManagedValue {
                ty: struct_type, ..
            } = &current_root.ty
            else {
                continue;
            };
            let struct_type = struct_type.clone();

            // 确认块里没有在首尾子字段写之间读取 `<>2__current`。
            let first_index = writes[0].0;
            let last_index = writes[writes.len() - 1].0;
            let write_indices: HashSet<usize> = writes.iter().map(|(index, _, _)| *index).collect();
            let mut unsafe_middle = false;
            for index in first_index..=last_index {
                if write_indices.contains(&index) {
                    continue;
                }
                if SemanticExpressionWalk::all_statement(&block.statements[index])
                    .iter()
                    .any(|node| matches!(&node.kind, SemanticExpressionKind::Field { key, .. } if key.name.contains("2__current")))
                {
                    unsafe_middle = true;
                    break;
                }
            }
            if unsafe_middle {
                continue;
            }

            let initializer = new_object_initializer(
                struct_type,
                writes.iter().map(|(_, _, value)| value.clone()).collect(),
                writes
                    .iter()
                    .map(|(_, subfield, _)| field_key_of(subfield))
                    .collect(),
                writes
                    .iter()
                    .map(|(_, subfield, _)| subfield.ty.clone())
                    .collect(),
                &current_root.evidence,
            );
            let whole_assign = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(current_root.clone()),
                    value: Arc::new(initializer),
                },
                evidence: current_root.evidence.clone(),
            };
            let mut next_statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                if index == last_index {
                    next_statements.push(whole_assign.clone());
                    continue;
                }
                if write_indices.contains(&index) {
                    continue;
                }
                next_statements.push(statement.clone());
            }
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(next_statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if rewritten.is_empty() {
            method.clone()
        } else {
            keep_reachable(method, &rewritten)
        }
    }

    fn is_iterator_protocol_residue(statement: &SemanticStatement) -> bool {
        if let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        {
            if name.as_ref() == "store.unknown" && !arguments.is_empty() {
                if let Some(stored) = SemanticConstants::try_constant_int64(&arguments[0]) {
                    if (-2..=64).contains(&stored) {
                        return true;
                    }
                }
            }
        }

        // current 是带引用的值类型时写完字段还补一次 GC 写屏障：协议的一部分。
        if let SemanticStatementKind::Expression { value } = &statement.kind {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            {
                let current_barrier = match arguments.first().map(|item| &item.kind) {
                    Some(SemanticExpressionKind::Field { key, .. }) => {
                        key.name.contains("2__current")
                    }
                    _ => false,
                };
                if matches!(
                    name.as_ref(),
                    "il2cpp.write_barrier" | "il2cpp.memory_barrier"
                ) && current_barrier
                {
                    return true;
                }
            }
        }

        matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "arm64.store_writeback"))
    }

    /// MoveNext 入口常是一条栈帧算术再跳进状态开关。停在真正的分发块（或跳过运行期初始化钻石）。
    fn dispatcher_start(
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        state_locals: &HashSet<i32>,
    ) -> i32 {
        let definitions = SemanticDefinitions::collect(method);
        let mut current = method.entry_block_id;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(current) {
            let Some(block) = blocks.get(&current) else {
                return method.entry_block_id;
            };
            let mentions_state_branch = block.statements.iter().any(|stmt| {
                matches!(&stmt.kind, SemanticStatementKind::ConditionalBranch { condition, .. }
                    if Self::mentions_state(condition, state_locals))
            });
            if Self::is_dispatcher_block(block, state_locals) || mentions_state_branch {
                return current;
            }
            if let Some(join) =
                Self::try_skip_runtime_init_diamond(block, blocks, &definitions, current)
            {
                if join != current && !seen.contains(&join) {
                    current = join;
                    continue;
                }
            }
            if !Self::is_thin_prologue(block) {
                return method.entry_block_id;
            }
            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => current = *target_block,
                _ => return method.entry_block_id,
            }
        }
        method.entry_block_id
    }

    /// 入口处「常量地址取位」的初始化钻石。
    fn try_skip_runtime_init_diamond(
        block: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
        definitions: &Definitions,
        entry: i32,
    ) -> Option<i32> {
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &block.statements.last()?.kind
        else {
            return None;
        };
        if !Self::is_constant_address_bit_test(condition, block, definitions) {
            return None;
        }
        let join = Self::try_meet(*true_block, *false_block, blocks, entry)?;
        if join == entry {
            return None;
        }
        (Self::is_thin_path(*true_block, join, blocks, entry)
            || Self::is_thin_path(*false_block, join, blocks, entry))
        .then_some(join)
    }

    /// 读完全由常量算出的地址，再跟 0 比最低位。
    fn is_constant_address_bit_test(
        condition: &SemanticExpression,
        block: &SemanticBlock,
        definitions: &Definitions,
    ) -> bool {
        let test: SemanticExpression;
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &condition.kind
        {
            if matches!(name.as_ref(), "arm64.tbnz" | "arm64.tbz")
                && arguments.len() >= 2
                && SemanticConstants::try_constant_int64(&arguments[1]) == Some(0)
            {
                test = arguments[0].clone();
            } else {
                return false;
            }
        } else if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        {
            if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
                return false;
            }
            if SemanticConstants::try_constant_int64(right) == Some(0) {
                test = (**left).clone();
            } else if SemanticConstants::try_constant_int64(left) == Some(0) {
                test = (**right).clone();
            } else {
                return false;
            }
        } else {
            return false;
        }

        let mut value = Self::resolve_local(&test, block, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        {
            if operator.as_ref() == "&" && SemanticConstants::try_constant_int64(right) == Some(1) {
                value = Self::resolve_local(left, block, definitions);
            }
        }

        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.starts_with("load.")
                && !arguments.is_empty()
                && arguments.iter().all(|argument| Self::is_constant_tree(argument, definitions)))
    }

    /// ARM64 上同一个物理寄存器会先装标志、后面又拿去写 state：入口块里那次赋值才是位测。
    fn resolve_local(
        expression: &SemanticExpression,
        block: &SemanticBlock,
        definitions: &Definitions,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            for statement in block.statements.iter().rev() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == *id)
                    {
                        return (**value).clone();
                    }
                }
            }
        }
        (*SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)).clone()
    }

    fn is_constant_tree(expression: &SemanticExpression, definitions: &Definitions) -> bool {
        let value = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        match &value.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                Self::is_constant_tree(left, definitions)
                    && Self::is_constant_tree(right, definitions)
            }
            _ => false,
        }
    }

    /// 两侧同步往前走，先被两边都碰到的块就是汇合点。
    fn try_meet(
        left: i32,
        right: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        forbidden: i32,
    ) -> Option<i32> {
        if left == right {
            return (left != forbidden).then_some(left);
        }
        let mut left_seen: HashSet<i32> = HashSet::from([left]);
        let mut right_seen: HashSet<i32> = HashSet::from([right]);
        let mut left_queue: std::collections::VecDeque<i32> =
            std::collections::VecDeque::from([left]);
        let mut right_queue: std::collections::VecDeque<i32> =
            std::collections::VecDeque::from([right]);
        let mut steps = 0;
        while (!left_queue.is_empty() || !right_queue.is_empty()) && steps < 48 {
            if let Some(join) = Self::expand_meet(
                &mut left_queue,
                &mut left_seen,
                &right_seen,
                blocks,
                forbidden,
            ) {
                return Some(join);
            }
            if let Some(join) = Self::expand_meet(
                &mut right_queue,
                &mut right_seen,
                &left_seen,
                blocks,
                forbidden,
            ) {
                return Some(join);
            }
            steps += 1;
        }
        None
    }

    fn expand_meet(
        pending: &mut std::collections::VecDeque<i32>,
        seen: &mut HashSet<i32>,
        other: &HashSet<i32>,
        blocks: &HashMap<i32, SemanticBlock>,
        forbidden: i32,
    ) -> Option<i32> {
        let current = pending.pop_front()?;
        let block = blocks.get(&current)?;
        for successor in Self::branch_successors(block) {
            if successor == forbidden || !seen.insert(successor) {
                continue;
            }
            if other.contains(&successor) {
                return Some(successor);
            }
            pending.push_back(successor);
        }
        None
    }

    fn is_thin_path(
        start: i32,
        join: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        forbidden: i32,
    ) -> bool {
        if start == join {
            return true;
        }
        let mut current = start;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut hops = 0;
        while seen.insert(current) && current != join && current != forbidden && hops < 8 {
            hops += 1;
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            if !Self::is_thin_prologue(block) {
                return false;
            }
            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => current = *target_block,
                _ => return false,
            }
        }
        current == join
    }

    fn branch_successors(block: &SemanticBlock) -> Vec<i32> {
        let mut result = Vec::new();
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => result.push(*target_block),
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    result.push(*true_block);
                    result.push(*false_block);
                }
                _ => {}
            }
        }
        result
    }

    fn is_thin_prologue(block: &SemanticBlock) -> bool {
        if block.statements.is_empty()
            || !matches!(
                block.statements.last().map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::Branch { .. })
            )
        {
            return false;
        }
        for statement in &block.statements[..block.statements.len() - 1] {
            if Self::is_local_function_declaration(statement) {
                continue;
            }
            // this 溢出到帧上：还在分发之前，不是用户语句。
            if matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { arguments, .. }
                if matches!(arguments.first().map(|item| &item.kind), Some(SemanticExpressionKind::Parameter { index: -1, .. })))
            {
                continue;
            }
            let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
                return false;
            };
            for expression in SemanticExpressionWalk::all(Some(value)) {
                if matches!(
                    expression.kind,
                    SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
                ) || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "call.unknown" | "call.indirect" | "object_new"))
                {
                    return false;
                }
            }
        }
        true
    }

    fn try_follow_dispatcher(
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        definitions: &Definitions,
        entry: i32,
        state: i32,
        state_locals: &HashSet<i32>,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> Option<i32> {
        let mut current = entry;
        let mut dispatched = false;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut values = DispatchEvaluation::new(state, definitions.clone());
        while seen.insert(current) {
            let block = blocks.get(&current)?;
            // 跳转表分发：只有一条 br 的块，按表的选择子取 case 目标（表外走守卫给的 default）。
            if switches.is_some()
                && matches!(
                    block.statements.last().map(|stmt| &stmt.kind),
                    Some(SemanticStatementKind::IndirectBranch { .. })
                )
                && block.statements[..block.statements.len() - 1]
                    .iter()
                    .all(|stmt| Self::is_dispatcher_payload(stmt, state_locals))
            {
                let table = switches.and_then(|provider| provider.get_switch(method, block))?;
                for statement in &block.statements[..block.statements.len() - 1] {
                    values.step(statement);
                }
                let selected = values.evaluate(&table.selector)?;
                dispatched = true;
                current = table
                    .cases
                    .iter()
                    .find(|case| SemanticConstants::try_int64(&case.matched) == Some(selected))
                    .map(|case| case.target_block)
                    .unwrap_or(table.default_block);
                continue;
            }

            // 走到解不出的 br：落点不知道，不能把分发块自己当成恢复点。
            if matches!(
                block.statements.last().map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::IndirectBranch { .. })
            ) {
                return None;
            }

            if !Self::is_dispatcher_block(block, state_locals) {
                // 一步状态分支都没走过绝不能把入口块自己当作所有状态的恢复点。
                if !dispatched {
                    return None;
                }
                return Some(current);
            }

            for statement in block.statements.iter() {
                values.step(statement);
            }

            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => {
                    dispatched = true;
                    current = *target_block;
                }
                Some(SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                }) => {
                    let taken = values.try_condition(condition)?;
                    dispatched = true;
                    current = if taken { *true_block } else { *false_block };
                }
                _ => return None,
            }
        }
        None
    }

    /// 分发块里除了分支以外允许的句子。
    fn is_dispatcher_payload(statement: &SemanticStatement, state_locals: &HashSet<i32>) -> bool {
        if Self::is_local_function_declaration(statement) {
            return true;
        }
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Self::mentions_state(value, state_locals)
                    || Self::mentions_this_capture(value)
                    || Self::is_this_parameter(value)
                    || Self::is_prologue_value(value)
            }
            SemanticStatementKind::StoreIntrinsic { .. } => true,
            SemanticStatementKind::Expression { value } => {
                matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("store."))
            }
            _ => Self::is_frame_value_initialization(statement),
        }
    }

    fn is_dispatcher_block(block: &SemanticBlock, state_locals: &HashSet<i32>) -> bool {
        if block.statements.is_empty() {
            return false;
        }
        let mut saw_state = false;
        for statement in block.statements.iter() {
            if Self::is_local_function_declaration(statement) {
                continue;
            }
            match &statement.kind {
                SemanticStatementKind::Branch { .. } => {}
                SemanticStatementKind::ConditionalBranch { condition, .. }
                    if Self::mentions_state(condition, state_locals) =>
                {
                    saw_state = true;
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    if Self::mentions_state(value, state_locals) {
                        saw_state = true;
                    } else if Self::mentions_this_capture(value)
                        || Self::is_this_parameter(value)
                        || Self::is_prologue_value(value)
                    {
                        // 允许的序言赋值。
                    } else {
                        return false;
                    }
                }
                SemanticStatementKind::StoreIntrinsic { .. } => {}
                SemanticStatementKind::Expression { value } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("store.")) =>
                    {}
                _ => {
                    if Self::is_frame_value_initialization(statement) {
                        continue;
                    }
                    return false;
                }
            }
        }
        saw_state
    }

    fn is_this_parameter(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        )
    }

    /// 入口处给值类型帧局部的字段清零 / 置常量：是初始化，不是用户语句。
    fn is_frame_value_initialization(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
        if matches!(&target.kind, SemanticExpressionKind::Field { is_static: false, receiver, .. }
            if Self::frame_value_root(receiver.as_deref()).is_some())
            && Self::is_prologue_value(value)
            && !SemanticExpressionWalk::all(Some(value)).iter().any(|node| {
                matches!(node.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. })
            }))
    }

    fn frame_value_root(expression: Option<&SemanticExpression>) -> Option<i32> {
        let mut current = expression?;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(outer),
                    ..
                } if matches!(current.ty, TypeConstraint::ManagedValue { .. }) => {
                    current = outer;
                }
                SemanticExpressionKind::Local { id, .. }
                    if matches!(current.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    return Some(*id);
                }
                _ => return None,
            }
        }
    }

    /// 入口块里可以挪到新入口的值：不调用、不分配、不读内存。
    fn is_prologue_value(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .all(|item| {
                !matches!(
                    item.kind,
                    SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
                ) && !matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "call.unknown" | "call.indirect" | "object_new"))
                    && !matches!(&item.kind, SemanticExpressionKind::Field { .. }
                        if !Self::of_default_value(item))
            })
    }

    fn of_default_value(field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field { receiver, .. } = &field.kind else {
            return false;
        };
        let mut current: Option<&SemanticExpression> = receiver.as_deref();
        while let Some(SemanticExpressionKind::Field {
            receiver: outer, ..
        }) = current.map(|item| &item.kind)
        {
            current = outer.as_deref();
        }
        match current.map(|item| &item.kind) {
            Some(SemanticExpressionKind::RuntimeIntrinsic { name, .. }) => {
                matches!(name.as_ref(), "Default" | "Uninitialized")
            }
            _ => false,
        }
    }

    fn mentions_state(expression: &SemanticExpression, state_locals: &HashSet<i32>) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|item| match &item.kind {
                SemanticExpressionKind::Field { key, .. } => key.name.contains("1__state"),
                SemanticExpressionKind::Local { id, .. } => state_locals.contains(id),
                _ => false,
            })
    }

    fn mentions_this_capture(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|item| {
                matches!(&item.kind, SemanticExpressionKind::Field { key, .. }
                if key.name.contains("4__this"))
            })
    }

    fn try_state_write(
        statement: &SemanticStatement,
        definitions: Option<&Definitions>,
    ) -> Option<i32> {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if let SemanticExpressionKind::Field { key, receiver, .. } = &target.kind {
                if key.name.contains("1__state") {
                    let receiver_ok = receiver.is_none()
                        || receiver
                            .as_ref()
                            .is_some_and(|item| Self::is_this_state_address(item, definitions, 0));
                    if receiver_ok {
                        if let Some(state) = try_int64(value) {
                            return Some(state as i32);
                        }
                    }
                }
            }
        }

        // ARM64 上 1__state 常被降成 store_writeback + store.unknown(N, ptr, -8)。
        if let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        {
            if name.as_ref() == "store.unknown" && arguments.len() >= 2 {
                if let Some(state) = SemanticConstants::try_constant_int64(&arguments[0]) {
                    if (-2..=64).contains(&state)
                        && Self::is_this_state_address(&arguments[1], definitions, 0)
                    {
                        return Some(state as i32);
                    }
                }
            }
        }
        None
    }

    fn is_this_state_address(
        address: &SemanticExpression,
        definitions: Option<&Definitions>,
        depth: usize,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        match &address.kind {
            SemanticExpressionKind::Parameter { index: -1, .. } => true,
            SemanticExpressionKind::Local { id, .. } => definitions
                .and_then(|defs| defs.get(id))
                .is_some_and(|defined| {
                    Self::is_this_state_address(defined, definitions, depth + 1)
                }),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.store_writeback" | "ptr.add" | "arm64.add"
            ) =>
            {
                arguments
                    .first()
                    .is_some_and(|inner| Self::is_this_state_address(inner, definitions, depth + 1))
            }
            SemanticExpressionKind::Binary { operator, left, .. }
                if matches!(operator.as_ref(), "+" | "-") =>
            {
                Self::is_this_state_address(left, definitions, depth + 1)
            }
            _ => false,
        }
    }

    fn is_protocol_result_assign(
        statement: &SemanticStatement,
        protocol_locals: &HashSet<i32>,
    ) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if protocol_locals.contains(id))
                && matches!(&value.kind, SemanticExpressionKind::Constant { .. })
                && try_int64(value).is_some_and(|number| matches!(number, 0 | 1)))
    }

    fn protocol_locals(block: &SemanticBlock) -> HashSet<i32> {
        let mut locals: HashSet<i32> = HashSet::new();
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &value.kind {
                    locals.insert(*id);
                }
            }
        }
        locals
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(-1)
            + 1
    }

    /// C# `IsCompilerBookkeeping(statement, out current, out currentFieldType)`：
    /// Some((current, field_type)) 当语句是簿记；current 非空表示它写了 `<>2__current`。
    pub(crate) fn is_compiler_bookkeeping(
        statement: &SemanticStatement,
    ) -> Option<(Option<SemanticExpression>, Option<TypeConstraint>)> {
        // 显示类自己的 `<>4__this` 是用户捕获，不是状态机簿记。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if let SemanticExpressionKind::Field { key, .. } = &target.kind {
                if DisplayClassLambdaFolding::is_display_class_name(Some(&key.declaring_type.name))
                {
                    return None;
                }
                if key.name.contains("2__current") {
                    return Some((Some((**value).clone()), Some(target.ty.clone())));
                }
                if CompilerGeneratedNames::is_state_machine_field(Some(&key.name))
                    || key.name.contains("1__state")
                {
                    return Some((None, None));
                }
            }
        }
        None
    }

    /// 同一块里已经收成 `new WaitForSeconds(x)` 时优先用它作 yield 值。
    fn prefer_yielded_object(
        yielded: &SemanticExpression,
        statements: &[SemanticStatement],
        block: &SemanticBlock,
    ) -> Option<SemanticExpression> {
        if !matches!(&yielded.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "call.unknown" && !arguments.is_empty())
        {
            return None;
        }
        for statement in statements.iter().chain(block.statements.iter()) {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            if let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind {
                if Self::same_yielded_type(yielded, object_type) {
                    return Some(match &target.kind {
                        SemanticExpressionKind::Local { .. } => (**target).clone(),
                        _ => (**value).clone(),
                    });
                }
            }
        }
        None
    }

    fn same_yielded_type(yielded: &SemanticExpression, created: &TypeKey) -> bool {
        for node in SemanticExpressionWalk::all(Some(&Arc::new(yielded.clone()))) {
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &node.kind {
                // C# SameYieldedType (IteratorStateMachineFolding.cs:4736)：先认
                // `metadata.type:`/`typeof:` usage 名（parse_type_usage_name）。
                if let Some(full_name) = parse_type_usage_name(name) {
                    if CompilerGeneratedNames::same(
                        &CompilerGeneratedNames::nested_simple_name(&full_name),
                        &created.name,
                    ) {
                        return true;
                    }
                }
            }
        }
        matches!(&yielded.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if CompilerGeneratedNames::same(&key.name, &created.name))
    }

    pub(crate) fn is_yield(statement: &SemanticStatement) -> bool {
        let is_yield_value = |expression: &SemanticExpression| {
            matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "yield.return" | "yield.break"))
        };
        match &statement.kind {
            SemanticStatementKind::Expression { value } => is_yield_value(value),
            SemanticStatementKind::Return { value: Some(value) } => is_yield_value(value),
            _ => false,
        }
    }

    pub(crate) fn has_yield(method: &SemanticMethod) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(Self::is_yield)
    }

    pub(crate) fn yield_return(
        value: &SemanticExpression,
        evidence: &EvidenceSet,
        current_field_type: Option<&TypeConstraint>,
    ) -> SemanticStatement {
        let value = if Self::is_null_yield(value, current_field_type) {
            SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::Null,
                    written_to_register: false,
                },
                ty: TypeConstraint::ManagedReference {
                    ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            }
        } else {
            value.clone()
        };
        SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("yield.return"),
                        arguments: Arc::from(vec![value.clone()]),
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
                    ty: value.ty.clone(),
                    evidence: evidence.clone(),
                }),
            },
            evidence: evidence.clone(),
        }
    }

    /// `IEnumerator.Current = 0` 在引用类型迭代器上是空引用；值类型迭代器的 0 是真实数值。
    pub(crate) fn is_null_yield(
        value: &SemanticExpression,
        current_field_type: Option<&TypeConstraint>,
    ) -> bool {
        if matches!(
            &value.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) {
            return true;
        }
        if matches!(
            current_field_type,
            Some(
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            )
        ) {
            return false;
        }
        if matches!(
            value.ty,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        ) {
            return false;
        }
        try_int64(value) == Some(0)
    }

    /// 把 statement 挪到 yield 之前会不会改了 yield 出去的值。
    pub(crate) fn may_affect(statement: &SemanticStatement, yielded: &SemanticExpression) -> bool {
        let value: &SemanticExpression = match &yielded.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "yield.return" && arguments.len() == 1 => &arguments[0],
            _ => yielded,
        };
        let mentioned: HashSet<i32> = SemanticExpressionWalk::all_statement(statement)
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let touches_memory = matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if !matches!(target.kind, SemanticExpressionKind::Local { .. }))
            || SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::NewObject { .. }
                            | SemanticExpressionKind::NewArray { .. }
                            | SemanticExpressionKind::RuntimeIntrinsic { .. }
                    )
                });
        SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => mentioned.contains(id),
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. } => false,
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. } => touches_memory,
                _ => true,
            })
    }

    pub(crate) fn yield_break(evidence: &EvidenceSet) -> SemanticStatement {
        SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("yield.break"),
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
                    ty: TypeConstraint::Unknown {
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                })),
            },
            evidence: evidence.clone(),
        }
    }

    /// 跨 yield 的字段写 `this.<x>5__2 = v` 抬成一个局部的赋值。
    fn rewrite_assign(
        assign: &SemanticStatement,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        hoisted: &mut HashMap<String, SemanticExpression>,
        next_local: &mut i32,
    ) -> SemanticStatement {
        let SemanticStatementKind::Assign {
            target: assign_target,
            value: assign_value,
        } = &assign.kind
        else {
            return assign.clone();
        };
        let value =
            Self::substitute_expr(assign_value, captures, enclosing_this, hoisted, next_local);
        let Some(key) = Self::try_hoist_user_field(assign_target) else {
            // 跨 yield 的值类型局部常按子字段写入：沿接收者链向上找到根状态机用户字段并提前登记。
            if let Some((root_field, root_key)) =
                Self::try_find_root_hoistable_field(assign_target, captures)
            {
                if !hoisted.contains_key(&root_key) {
                    let local = make_local(
                        *next_local,
                        CompilerGeneratedNames::user_capture_name(Some(&root_key)).or_else(|| {
                            (!CompilerGeneratedNames::is_wrap_field(Some(&root_key)))
                                .then(|| root_key.clone())
                        }),
                        root_field.ty.clone(),
                        root_field.evidence.clone(),
                    );
                    *next_local += 1;
                    hoisted.insert(root_key, local);
                }
            }
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(Self::substitute_expr(
                        assign_target,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    )),
                    value: Arc::new(value),
                },
                evidence: assign.evidence.clone(),
            };
        };

        if !hoisted.contains_key(&key) {
            let local = make_local(
                *next_local,
                CompilerGeneratedNames::user_capture_name(Some(&key)).or_else(|| {
                    (!CompilerGeneratedNames::is_wrap_field(Some(&key))).then(|| key.clone())
                }),
                value.ty.clone(),
                value.evidence.clone(),
            );
            *next_local += 1;
            hoisted.insert(key.clone(), local);
        }
        let local = hoisted[&key].clone();
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(local),
                value: Arc::new(value),
            },
            evidence: assign.evidence.clone(),
        }
    }

    /// 跨 yield 的用户局部在状态机上是 `<x>5__N`：有右值的字段写抬成局部。
    fn try_hoist_user_field(target: &SemanticExpression) -> Option<String> {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &target.kind
        else {
            return None;
        };
        if *is_static
            || !Self::is_move_next_receiver(receiver.as_deref())
            || CompilerGeneratedNames::is_state_machine_field(Some(&key.name))
            || key.name.contains("2__current")
            || key.name.contains("1__state")
            || key.name.contains("4__this")
        {
            return None;
        }
        Some(CompilerGeneratedNames::normalize(&key.name))
    }

    fn try_find_root_hoistable_field(
        target: &SemanticExpression,
        captures: &HashMap<String, SemanticExpression>,
    ) -> Option<(SemanticExpression, String)> {
        let mut current: &SemanticExpression = target;
        while let SemanticExpressionKind::Field { key, receiver, .. } = &current.kind {
            if let Some(hoist_key) = Self::try_hoist_user_field(current) {
                if !captures.contains_key(&key.name.to_string())
                    && !captures.contains_key(&hoist_key)
                {
                    return Some((current.clone(), hoist_key));
                }
            }
            current = receiver.as_ref()?;
        }
        None
    }

    /// 跨 yield 字段常和一个普通局部装着同一个值：同块里改写成拷贝（不调合并，交给干扰图）。
    fn merge_hoisted_copies(
        method: &SemanticMethod,
        hoisted: &HashMap<String, SemanticExpression>,
    ) -> SemanticMethod {
        let hoisted_ids: HashSet<i32> = hoisted.values().map(local_id_of).collect();
        if hoisted_ids.is_empty() {
            return method.clone();
        }

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for index in 0..block.statements.len() {
                let statement = &block.statements[index];
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: hoisted_id, .. } = &target.kind else {
                    continue;
                };
                if !hoisted_ids.contains(hoisted_id)
                    || matches!(value.kind, SemanticExpressionKind::Local { .. })
                    || !Self::is_side_effect_free_local(value)
                {
                    continue;
                }
                let Some(twin) = Self::earlier_twin(block, index, value, &hoisted_ids) else {
                    continue;
                };
                let list = statements.get_or_insert_with(|| block.statements.to_vec());
                list[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(twin),
                    },
                    evidence: statement.evidence.clone(),
                };
            }
            if let Some(statements) = statements {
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

        if rewritten.is_empty() {
            method.clone()
        } else {
            keep_reachable(method, &rewritten)
        }
    }

    fn earlier_twin(
        block: &SemanticBlock,
        index: usize,
        value: &SemanticExpression,
        hoisted_ids: &HashSet<i32>,
    ) -> Option<SemanticExpression> {
        let mentioned: HashSet<i32> = SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        for earlier in (0..index).rev() {
            let SemanticStatementKind::Assign {
                target,
                value: assigned,
            } = &block.statements[earlier].kind
            else {
                return None;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                return None;
            };
            if !Self::is_side_effect_free_local(assigned) {
                return None;
            }
            if !hoisted_ids.contains(target_id) && same_value(assigned, value) {
                return Some((**target).clone());
            }
            if mentioned.contains(target_id) {
                return None;
            }
        }
        None
    }

    /// 只读：局部、形参、常量、字段 / 元素读、运算。
    fn is_side_effect_free_local(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .all(|item| {
                matches!(
                    item.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                        | SemanticExpressionKind::Unary { .. }
                        | SemanticExpressionKind::Binary { .. }
                )
            })
    }

    fn apply_hoisted_names(
        method: &SemanticMethod,
        hoisted: &HashMap<String, SemanticExpression>,
    ) -> SemanticMethod {
        let mut replacements: HashMap<i32, SemanticExpression> = HashMap::new();
        for local in hoisted.values() {
            if let SemanticExpressionKind::Local {
                id,
                preferred_name: Some(name),
                ..
            } = &local.kind
            {
                if !name.is_empty() {
                    replacements.insert(*id, local.clone());
                }
            }
        }
        if replacements.is_empty() {
            method.clone()
        } else {
            Self::rewrite_locals(method, &replacements, &HashSet::new())
        }
    }

    fn rewrite_locals(
        method: &SemanticMethod,
        replacements: &HashMap<i32, SemanticExpression>,
        drop_assigns: &HashSet<i32>,
    ) -> SemanticMethod {
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| {
                    !(matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if drop_assigns.contains(id))))
                })
                .map(|statement| Self::rename_locals_statement(statement, replacements))
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }
        keep_reachable(method, &rewritten)
    }

    fn rename_locals_statement(
        statement: &SemanticStatement,
        replacements: &HashMap<i32, SemanticExpression>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::rename_locals_expr(target, replacements),
                    value: Self::rename_locals_expr(value, replacements),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rename_locals_expr(value, replacements),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value
                        .as_ref()
                        .map(|item| Self::rename_locals_expr(item, replacements)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rename_locals_expr(value, replacements),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rename_locals_expr(condition, replacements),
                    true_block: *true_block,
                    false_block: *false_block,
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
                    arguments: rename_all(arguments, replacements),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rename_locals_expr(
        expression: &Arc<SemanticExpression>,
        replacements: &HashMap<i32, SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let renamed: Arc<SemanticExpression> =
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                replacements
                    .get(id)
                    .map(|item| Arc::new(item.clone()))
                    .unwrap_or_else(|| expression.clone())
            } else {
                expression.clone()
            };
        match &renamed.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => rebuild_call(
                &renamed,
                receiver
                    .as_ref()
                    .map(|item| Self::rename_locals_expr(item, replacements)),
                rename_all(arguments, replacements),
            ),
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut rebuilt = (*renamed).clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut rebuilt.kind {
                    *slot = receiver
                        .as_ref()
                        .map(|item| Self::rename_locals_expr(item, replacements));
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut rebuilt = (*renamed).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut rebuilt.kind
                {
                    *l = Self::rename_locals_expr(left, replacements);
                    *r = Self::rename_locals_expr(right, replacements);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut rebuilt = (*renamed).clone();
                if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                    *slot = Self::rename_locals_expr(operand, replacements);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut rebuilt = (*renamed).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = rename_all(arguments, replacements);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let mut rebuilt = (*renamed).clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: a,
                    index: i,
                    second: s,
                    ..
                } = &mut rebuilt.kind
                {
                    *a = Self::rename_locals_expr(array, replacements);
                    *i = Self::rename_locals_expr(index, replacements);
                    *s = second
                        .as_ref()
                        .map(|item| Self::rename_locals_expr(item, replacements));
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut rebuilt = (*renamed).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = rename_all(arguments, replacements);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Lambda {
                body,
                graph,
                structured_body,
                ..
            } => {
                let mut rebuilt = (*renamed).clone();
                if let SemanticExpressionKind::Lambda {
                    body: b,
                    graph: g,
                    structured_body: sb,
                    ..
                } = &mut rebuilt.kind
                {
                    *b = Arc::from(
                        body.iter()
                            .map(|item| Self::rename_locals_statement(item, replacements))
                            .collect::<Vec<_>>(),
                    );
                    *g = graph.as_ref().map(|item| {
                        Arc::new(Self::map_graph(item, &mut |stmt| {
                            Self::rename_locals_statement(stmt, replacements)
                        }))
                    });
                    *sb = structured_body.as_deref().map(|structured| {
                        Box::new(StructuredExpressionMap::map(
                            structured,
                            &|expr: Arc<SemanticExpression>| {
                                Self::rename_locals_expr(&expr, replacements)
                            },
                            Some(&|stmt: &SemanticStatement| {
                                Self::rename_locals_statement(stmt, replacements)
                            }),
                        ))
                    });
                }
                Arc::new(rebuilt)
            }
            _ => renamed,
        }
    }

    fn substitute_statement(
        statement: &SemanticStatement,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        hoisted: &mut HashMap<String, SemanticExpression>,
        next_local: &mut i32,
    ) -> SemanticStatement {
        Self::substitute_statement_with_counter(
            statement,
            captures,
            enclosing_this,
            hoisted,
            next_local,
        )
    }

    fn substitute_statement_with_counter(
        statement: &SemanticStatement,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        hoisted: &mut HashMap<String, SemanticExpression>,
        next_local: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { .. } => {
                Self::rewrite_assign(statement, captures, enclosing_this, hoisted, next_local)
            }
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(Self::substitute_expr_inner(
                        value,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    )),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value.as_ref().map(|item| {
                        Arc::new(Self::substitute_expr_inner(
                            item,
                            captures,
                            enclosing_this,
                            hoisted,
                            next_local,
                        ))
                    }),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Arc::new(Self::substitute_expr_inner(
                        value,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    )),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Arc::new(Self::substitute_expr_inner(
                        condition,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    )),
                    true_block: *true_block,
                    false_block: *false_block,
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
                    arguments: substitute_all(
                        arguments,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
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

    fn substitute_expr(
        expression: &SemanticExpression,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        hoisted: &mut HashMap<String, SemanticExpression>,
        next_local: &mut i32,
    ) -> SemanticExpression {
        Self::substitute_expr_inner(
            &Arc::new(expression.clone()),
            captures,
            enclosing_this,
            hoisted,
            next_local,
        )
    }

    fn substitute_expr_inner(
        expression: &Arc<SemanticExpression>,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        hoisted: &mut HashMap<String, SemanticExpression>,
        next_local: &mut i32,
    ) -> SemanticExpression {
        // 状态机的 this 被当成值抄进了寄存器：宿主是实例方法时，就是宿主的 this。
        if matches!(
            &expression.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) && Self::is_move_next_receiver(Some(expression))
        {
            if let Some(host) = enclosing_this {
                if !Self::is_state_machine_typed(&host.ty) {
                    return host.clone();
                }
            }
        }

        if let SemanticExpressionKind::Field { key, receiver, .. } = &expression.kind {
            let name: &str = key.name.as_ref();
            // 只认状态机自己的 `<>4__this`。
            if name.contains("4__this") && Self::is_state_machine_own_capture(expression) {
                // 就地折 MoveNext 时 this 就是状态机：源码读的是 `<>4__this` 字段。
                if let Some(machine_this) = enclosing_this {
                    if Self::is_state_machine_typed(&machine_this.ty) {
                        let mut rebuilt = (**expression).clone();
                        if let SemanticExpressionKind::Field { receiver: slot, .. } =
                            &mut rebuilt.kind
                        {
                            *slot = Some(Arc::new(machine_this.clone()));
                        }
                        return rebuilt;
                    }
                }
                if let Some(other) = enclosing_this {
                    return other.clone();
                }
            }

            if Self::is_move_next_receiver(receiver.as_deref()) {
                if let Some(captured) = captures.get(name) {
                    return captured.clone();
                }
                if let Some(captured) = captures.get(&CompilerGeneratedNames::normalize(name)) {
                    return captured.clone();
                }
            }

            if Self::is_move_next_receiver(receiver.as_deref())
                && !CompilerGeneratedNames::is_state_machine_field(Some(name))
                && !name.contains("2__current")
                && !name.contains("1__state")
            {
                let field_key = CompilerGeneratedNames::normalize(name);
                if let Some(hoisted_local) = hoisted.get(&field_key) {
                    return hoisted_local.clone();
                }
                // 就地折 MoveNext 时 this 就是状态机：源码读的是字段，没有对应的写就不要抬成未赋值局部。
                if let Some(machine_this) = enclosing_this {
                    if Self::is_state_machine_typed(&machine_this.ty) {
                        let mut rebuilt = (**expression).clone();
                        if let SemanticExpressionKind::Field { receiver: slot, .. } =
                            &mut rebuilt.kind
                        {
                            *slot = Some(Arc::new(machine_this.clone()));
                        }
                        return rebuilt;
                    }
                }
                let local = make_local(
                    *next_local,
                    CompilerGeneratedNames::user_capture_name(Some(name))
                        .or_else(|| Some(field_key.clone())),
                    expression.ty.clone(),
                    expression.evidence.clone(),
                );
                *next_local += 1;
                hoisted.insert(field_key, local.clone());
                return local;
            }
        }

        // 子表达式与 SemanticExpressionWalk.Children 一一对应。
        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                structure_return,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Call {
                    receiver: slot_r,
                    arguments: slot_a,
                    structure_return: slot_s,
                    ..
                } = &mut rebuilt.kind
                {
                    *slot_r = receiver.as_ref().map(|item| {
                        Arc::new(Self::substitute_expr_inner(
                            item,
                            captures,
                            enclosing_this,
                            hoisted,
                            next_local,
                        ))
                    });
                    *slot_a =
                        substitute_all(arguments, captures, enclosing_this, hoisted, next_local);
                    *slot_s = structure_return.as_ref().map(|item| {
                        Arc::new(Self::substitute_expr_inner(
                            item,
                            captures,
                            enclosing_this,
                            hoisted,
                            next_local,
                        ))
                    });
                }
                rebuilt
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut rebuilt.kind {
                    *slot = receiver.as_ref().map(|item| {
                        Arc::new(Self::substitute_expr_inner(
                            item,
                            captures,
                            enclosing_this,
                            hoisted,
                            next_local,
                        ))
                    });
                }
                rebuilt
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut rebuilt.kind
                {
                    *l = Arc::new(Self::substitute_expr_inner(
                        left,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    ));
                    *r = Arc::new(Self::substitute_expr_inner(
                        right,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    ));
                }
                rebuilt
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args =
                        substitute_all(arguments, captures, enclosing_this, hoisted, next_local);
                }
                rebuilt
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments,
                structure_return,
                float_registers,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args,
                    structure_return: slot_s,
                    float_registers: slot_f,
                    ..
                } = &mut rebuilt.kind
                {
                    *args =
                        substitute_all(arguments, captures, enclosing_this, hoisted, next_local);
                    *slot_s = structure_return.as_ref().map(|item| {
                        Arc::new(Self::substitute_expr_inner(
                            item,
                            captures,
                            enclosing_this,
                            hoisted,
                            next_local,
                        ))
                    });
                    *slot_f = substitute_all(
                        float_registers,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    );
                }
                rebuilt
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::NewArray {
                    length: l,
                    extra_lengths: el,
                    elements: elems,
                    ..
                } = &mut rebuilt.kind
                {
                    *l = Arc::new(Self::substitute_expr_inner(
                        length,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    ));
                    *el = substitute_all(
                        extra_lengths,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    );
                    *elems =
                        substitute_all(elements, captures, enclosing_this, hoisted, next_local);
                }
                rebuilt
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: a,
                    index: i,
                    second: s,
                    ..
                } = &mut rebuilt.kind
                {
                    *a = Arc::new(Self::substitute_expr_inner(
                        array,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    ));
                    *i = Arc::new(Self::substitute_expr_inner(
                        index,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    ));
                    *s = second.as_ref().map(|item| {
                        Arc::new(Self::substitute_expr_inner(
                            item,
                            captures,
                            enclosing_this,
                            hoisted,
                            next_local,
                        ))
                    });
                }
                rebuilt
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Await { expression: slot } = &mut rebuilt.kind {
                    *slot = Arc::new(Self::substitute_expr_inner(
                        inner,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    ));
                }
                rebuilt
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                    *slot = Arc::new(Self::substitute_expr_inner(
                        operand,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    ));
                }
                rebuilt
            }
            SemanticExpressionKind::Lambda { .. } => Self::substitute_lambda_expression(
                expression,
                captures,
                enclosing_this,
                hoisted,
                next_local,
            ),
            _ => (**expression).clone(),
        }
    }

    fn substitute_lambda_expression(
        lambda: &SemanticExpression,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        hoisted: &mut HashMap<String, SemanticExpression>,
        next_local: &mut i32,
    ) -> SemanticExpression {
        let SemanticExpressionKind::Lambda {
            body,
            graph,
            structured_body,
            ..
        } = &lambda.kind
        else {
            return lambda.clone();
        };
        let body_stmts: Vec<SemanticStatement> = body
            .iter()
            .map(|item| {
                Self::substitute_statement_with_counter(
                    item,
                    captures,
                    enclosing_this,
                    hoisted,
                    next_local,
                )
            })
            .collect();
        let mut rebuilt = (*lambda).clone();
        if let SemanticExpressionKind::Lambda {
            body: b,
            graph: g,
            structured_body: sb,
            ..
        } = &mut rebuilt.kind
        {
            *b = Arc::from(body_stmts);
            *g = graph.as_ref().map(|existing| {
                Arc::new(Self::map_graph(existing, &mut |stmt| {
                    Self::substitute_statement_with_counter(
                        stmt,
                        captures,
                        enclosing_this,
                        hoisted,
                        next_local,
                    )
                }))
            });
            *sb = structured_body.as_deref().map(|existing| {
                let hoisted_cell = RefCell::new(std::mem::take(hoisted));
                let next_cell = Cell::new(*next_local);
                let map_expr = |expr: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                    let mut current = hoisted_cell.borrow_mut();
                    let mut next = next_cell.get();
                    let mapped = Self::substitute_expr_inner(
                        &expr,
                        captures,
                        enclosing_this,
                        &mut *current,
                        &mut next,
                    );
                    next_cell.set(next);
                    Arc::new(mapped)
                };
                let map_stmt = |stmt: &SemanticStatement| -> SemanticStatement {
                    let mut current = hoisted_cell.borrow_mut();
                    let mut next = next_cell.get();
                    let mapped = Self::substitute_statement_with_counter(
                        stmt,
                        captures,
                        enclosing_this,
                        &mut *current,
                        &mut next,
                    );
                    next_cell.set(next);
                    mapped
                };
                let mapped = StructuredExpressionMap::map(existing, &map_expr, Some(&map_stmt));
                *hoisted = hoisted_cell.into_inner();
                *next_local = next_cell.get();
                Box::new(mapped)
            });
        }
        rebuilt
    }

    fn is_leftover_residue(statement: &SemanticStatement) -> bool {
        if matches!(
            statement.kind,
            SemanticStatementKind::Branch { .. }
                | SemanticStatementKind::ConditionalBranch { .. }
                | SemanticStatementKind::Return { .. }
                | SemanticStatementKind::Throw { .. }
                | SemanticStatementKind::IndirectBranch { .. }
        ) {
            return false;
        }
        if Self::is_yield(statement) {
            return false;
        }
        if let Some((current, _)) = Self::is_compiler_bookkeeping(statement) {
            if current.is_none() {
                return true;
            }
        }
        if Self::is_finally_call(statement) || Self::is_machine_protocol_store(statement) {
            return true;
        }
        Self::mentions_protocol_state_in_unknown_call(statement)
    }

    pub(crate) fn is_finally_call(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|expr| match &expr.kind {
                SemanticExpressionKind::Call {
                    method,
                    display_name,
                    ..
                } => {
                    let called = method
                        .as_ref()
                        .map(|key| key.name.clone())
                        .unwrap_or_else(|| display_name.clone());
                    CompilerGeneratedNames::is_iterator_finally_method(Some(&called))
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    CompilerGeneratedNames::is_iterator_finally_method(Some(name))
                }
                _ => false,
            })
    }

    fn is_machine_protocol_store(statement: &SemanticStatement) -> bool {
        let arguments: &[SemanticExpression] = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } if name.starts_with("store.") => arguments,
            SemanticStatementKind::Expression { value } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("store.")) => {
                match &value.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments,
                    _ => &[],
                }
            }
            _ => &[],
        };
        !arguments.is_empty()
            && arguments
                .iter()
                .any(|argument| Self::is_state_machine_instance(Some(argument)))
    }

    fn mentions_protocol_state_in_unknown_call(statement: &SemanticStatement) -> bool {
        let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Expression { value } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.unknown") =>
            {
                vec![value.clone()]
            }
            SemanticStatementKind::Assign { value, .. } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.unknown") =>
            {
                vec![value.clone()]
            }
            _ => Vec::new(),
        };
        roots
            .iter()
            .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
            .any(|item| matches!(&item.kind, SemanticExpressionKind::Field { key, .. } if key.name.contains("1__state")))
    }

    /// 这个 `<>4__this` 是状态机自己的字段，而不是显示类的。
    fn is_state_machine_own_capture(field: &SemanticExpression) -> bool {
        let request = field;
        let SemanticExpressionKind::Field { key, receiver, .. } = &request.kind else {
            return false;
        };
        let owner = &key.declaring_type.name;
        if DisplayClassLambdaFolding::is_display_class_name(Some(owner)) {
            return false;
        }
        if DisplayClassLambdaFolding::is_state_machine_name(Some(owner)) {
            return receiver.is_none() || Self::is_move_next_receiver(receiver.as_deref());
        }
        receiver.is_none()
            || receiver.as_ref().is_some_and(|item| {
                matches!(
                    item.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) && (Self::is_state_machine_typed(&item.ty)
                    || matches!(item.ty, TypeConstraint::Unknown { .. }))
            })
            || Self::is_state_machine_instance(receiver.as_deref())
    }

    /// MoveNext 的 this。定型成别的类的 this 不是。
    pub(crate) fn is_move_next_receiver(expression: Option<&SemanticExpression>) -> bool {
        match expression {
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Parameter { index: -1, .. },
                ty: self_type,
                ..
            }) => {
                !(matches!(
                    self_type,
                    TypeConstraint::ManagedReference { ty: Some(_), .. }
                ) && !Self::is_state_machine_typed(self_type))
                    || Self::is_state_machine_instance(expression)
            }
            _ => Self::is_state_machine_instance(expression),
        }
    }

    /// 折回宿主之后还在的状态机实例。
    fn is_state_machine_instance(expression: Option<&SemanticExpression>) -> bool {
        let Some(expression) = expression else {
            return false;
        };
        if Self::is_state_machine_typed(&expression.ty) {
            return true;
        }
        matches!(&expression.kind, SemanticExpressionKind::Unknown { reason, .. }
            if reason.contains("未声明参数索引 -1"))
    }

    fn is_state_machine_typed(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                DisplayClassLambdaFolding::is_state_machine_name(Some(&key.name))
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                DisplayClassLambdaFolding::is_state_machine_name(Some(&key.name))
            }
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                DisplayClassLambdaFolding::is_state_machine_name(Some(&key.name))
            }
            _ => false,
        }
    }

    fn rebind_host_parameters(method: &SemanticMethod) -> SemanticMethod {
        let parameters = Self::host_parameters(method);
        if parameters.is_empty() {
            return method.clone();
        }

        let locals: HashMap<i32, SemanticExpression> = if Self::has_yield(method) {
            let distinct_params: Vec<SemanticExpression> = {
                let mut seen: HashSet<i32> = HashSet::new();
                parameters
                    .values()
                    .filter(|param| {
                        let index = match &param.kind {
                            SemanticExpressionKind::Parameter { index, .. } => *index,
                            _ => -2,
                        };
                        seen.insert(index)
                    })
                    .cloned()
                    .collect()
            };
            Self::unique_type_locals(method, &distinct_params)
        } else {
            HashMap::new()
        };
        if parameters.is_empty() && locals.is_empty() {
            return method.clone();
        }

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rebind_statement(statement, &parameters, &locals);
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

        if rewritten.is_empty() {
            method.clone()
        } else {
            keep_reachable(method, &rewritten)
        }
    }

    fn host_parameters(method: &SemanticMethod) -> HashMap<String, SemanticExpression> {
        let mut parameters: HashMap<String, SemanticExpression> = HashMap::new();
        for parameter in method.parameters.iter() {
            if let SemanticExpressionKind::Parameter { index, name } = &parameter.kind {
                if *index < 0 || name.is_empty() {
                    continue;
                }
                parameters.insert(name.to_string(), parameter.clone());
                parameters.insert(CompilerGeneratedNames::normalize(name), parameter.clone());
            }
        }
        parameters
    }

    fn try_host_parameter(
        field_name: &str,
        parameters: &HashMap<String, SemanticExpression>,
    ) -> Option<SemanticExpression> {
        let user = CompilerGeneratedNames::user_capture_name(Some(field_name))?;
        if user.is_empty() {
            return None;
        }
        parameters
            .get(&user)
            .or_else(|| parameters.get(&CompilerGeneratedNames::normalize(&user)))
            .cloned()
    }

    fn unique_type_locals(
        method: &SemanticMethod,
        parameters: &[SemanticExpression],
    ) -> HashMap<i32, SemanticExpression> {
        // 必须递归收集所有嵌套 lambda 内部的局部赋值。
        let mut assigned: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            Self::collect_assigned_locals(statement, &mut assigned);
        }

        let mut used: HashMap<i32, SemanticExpression> = HashMap::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                if !assigned.contains(id) {
                    used.entry(*id).or_insert_with(|| (*node).clone());
                }
            }
        }

        let mut referenced_params: HashSet<i32> = HashSet::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Parameter { index, .. } = &node.kind {
                if *index >= 0 {
                    referenced_params.insert(*index);
                }
            }
        }

        let mut copies: HashMap<i32, SemanticExpression> = HashMap::new();
        for (local_id, local) in &used {
            if let Some(named) = Self::match_host_parameter_by_name(local, parameters) {
                copies.insert(*local_id, named);
                continue;
            }
            // 仅凭类型唯一匹配把未赋值局部代换成宿主形参风险极高（三条守卫与 C# 一致）。
            if Self::has_distinct_user_local_name(match &local.kind {
                SemanticExpressionKind::Local { preferred_name, .. } => preferred_name.as_deref(),
                _ => None,
            }) || matches!(
                local.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Unknown { .. }
            ) {
                continue;
            }

            let mut found_match: Option<SemanticExpression> = None;
            let mut found = 0;
            for parameter in parameters {
                if !Self::same_user_type(&local.ty, &parameter.ty) {
                    continue;
                }
                found_match = Some(parameter.clone());
                found += 1;
                if found > 1 {
                    break;
                }
            }
            if found == 1 {
                if let Some(matched) = &found_match {
                    if let SemanticExpressionKind::Parameter { index, .. } = &matched.kind {
                        if !referenced_params.contains(index) {
                            copies.insert(*local_id, matched.clone());
                        }
                    }
                }
            }
        }
        copies
    }

    fn match_host_parameter_by_name(
        local: &SemanticExpression,
        parameters: &[SemanticExpression],
    ) -> Option<SemanticExpression> {
        let preferred = match &local.kind {
            SemanticExpressionKind::Local { preferred_name, .. } => preferred_name.as_deref(),
            _ => None,
        };
        let name = CompilerGeneratedNames::user_capture_name(preferred)
            .or_else(|| preferred.map(str::to_string))?;
        if name.is_empty() {
            return None;
        }
        let mut matched: Option<SemanticExpression> = None;
        for parameter in parameters {
            let SemanticExpressionKind::Parameter {
                name: param_name, ..
            } = &parameter.kind
            else {
                continue;
            };
            if !CompilerGeneratedNames::same(&name, param_name)
                && !CompilerGeneratedNames::same(
                    &CompilerGeneratedNames::normalize(&name),
                    &CompilerGeneratedNames::normalize(param_name),
                )
            {
                continue;
            }
            if matched.is_some() {
                return None;
            }
            matched = Some(parameter.clone());
        }
        matched
    }

    fn collect_assigned_locals(statement: &SemanticStatement, assigned: &mut HashSet<i32>) {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                assigned.insert(*id);
            }
        }
        for node in SemanticExpressionWalk::all_statement(statement) {
            let SemanticExpressionKind::Lambda {
                body,
                graph,
                structured_body,
                ..
            } = &node.kind
            else {
                continue;
            };
            for inner in body.iter() {
                Self::collect_assigned_locals(inner, assigned);
            }
            if let Some(graph) = graph {
                for inner in graph
                    .blocks
                    .iter()
                    .flat_map(|block| block.statements.iter())
                {
                    Self::collect_assigned_locals(inner, assigned);
                }
            }
            if let Some(structured) = structured_body.as_deref() {
                Self::collect_assigned_locals_from_structured(structured, assigned);
            }
        }
    }

    fn collect_assigned_locals_from_structured(
        statement: &StructuredStatement,
        assigned: &mut HashSet<i32>,
    ) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                Self::collect_assigned_locals(statement, assigned);
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::collect_assigned_locals_from_structured(item, assigned);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_assigned_locals_from_structured(then, assigned);
                if let Some(otherwise) = otherwise {
                    Self::collect_assigned_locals_from_structured(otherwise, assigned);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. } => {
                Self::collect_assigned_locals_from_structured(body, assigned);
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                Self::collect_assigned_locals(initializer, assigned);
                Self::collect_assigned_locals(iterator, assigned);
                Self::collect_assigned_locals_from_structured(body, assigned);
            }
            StructuredStatement::ForEach { item, body, .. } => {
                if let Some(item) = item {
                    if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                        assigned.insert(*id);
                    }
                }
                Self::collect_assigned_locals_from_structured(body, assigned);
            }
            StructuredStatement::Using { resource, body, .. } => {
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                    assigned.insert(*id);
                }
                Self::collect_assigned_locals_from_structured(body, assigned);
            }
            StructuredStatement::Switch {
                cases, default, ..
            } => {
                for arm in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = arm {
                        Self::collect_assigned_locals_from_structured(body, assigned);
                    }
                }
                Self::collect_assigned_locals_from_structured(default, assigned);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                ..
            } => {
                if let Some(exception) = exception {
                    if let SemanticExpressionKind::Local { id, .. } = &exception.kind {
                        assigned.insert(*id);
                    }
                }
                Self::collect_assigned_locals_from_structured(body, assigned);
                Self::collect_assigned_locals_from_structured(handler, assigned);
            }
            _ => {}
        }
    }

    fn same_user_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        if TypeConstraintShape::same(Some(left), Some(right)) {
            return true;
        }
        let (Some(left_key), Some(right_key)) = (type_key_of(left), type_key_of(right)) else {
            return false;
        };
        if !CompilerGeneratedNames::same_type_name(&left_key.name, &right_key.name) {
            return false;
        }
        // 若两侧都带有闭合泛型实参，必须逐项匹配。
        if !left_key.generic_arguments.is_empty() && !right_key.generic_arguments.is_empty() {
            return same_closed_type_key(&left_key, &right_key);
        }
        true
    }

    fn has_distinct_user_local_name(name: Option<&str>) -> bool {
        let Some(name) = name.filter(|name| !name.trim().is_empty()) else {
            return false;
        };
        let cleaned = CompilerGeneratedNames::user_capture_name(Some(name))
            .unwrap_or_else(|| name.to_string());
        if cleaned.is_empty() || cleaned.starts_with("local") {
            return false;
        }
        // ARM64 寄存器 / 临时名不算明确用户变量名。
        let first = cleaned.as_bytes()[0];
        if matches!(first, b'x' | b'w' | b's' | b'd' | b'q' | b'v' | b't' | b'r')
            && cleaned.len() >= 2
            && cleaned.as_bytes()[1].is_ascii_digit()
        {
            return false;
        }
        true
    }

    fn rebind_statement(
        statement: &SemanticStatement,
        parameters: &HashMap<String, SemanticExpression>,
        locals: &HashMap<i32, SemanticExpression>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                // 写的字段本身不换，它的接收者照换。
                let new_target = match &target.kind {
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } => {
                        let mut rebuilt = (**target).clone();
                        if let SemanticExpressionKind::Field { receiver: slot, .. } =
                            &mut rebuilt.kind
                        {
                            *slot = Some(Self::rebind_expr(receiver, parameters, locals));
                        }
                        Arc::new(rebuilt)
                    }
                    SemanticExpressionKind::Field { .. } => target.clone(),
                    _ => Self::rebind_expr(target, parameters, locals),
                };
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target,
                        value: Self::rebind_expr(value, parameters, locals),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rebind_expr(value, parameters, locals),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value
                        .as_ref()
                        .map(|item| Self::rebind_expr(item, parameters, locals)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rebind_expr(value, parameters, locals),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rebind_expr(condition, parameters, locals),
                    true_block: *true_block,
                    false_block: *false_block,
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
                    arguments: rebind_all(arguments, parameters, locals),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rebind_expr(
        expression: &Arc<SemanticExpression>,
        parameters: &HashMap<String, SemanticExpression>,
        locals: &HashMap<i32, SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            if let Some(copied) = locals.get(id) {
                return Arc::new(copied.clone());
            }
        }

        if let SemanticExpressionKind::Field { key, receiver, .. } = &expression.kind {
            if let Some(captured) = Self::try_host_parameter(&key.name, parameters) {
                if Self::is_state_machine_instance(receiver.as_deref())
                    || DisplayClassLambdaFolding::is_state_machine_name(Some(
                        &key.declaring_type.name,
                    ))
                {
                    return Arc::new(captured);
                }
            }
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => rebuild_call(
                expression,
                receiver
                    .as_ref()
                    .map(|item| Self::rebind_expr(item, parameters, locals)),
                rebind_all(arguments, parameters, locals),
            ),
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut rebuilt.kind {
                    *slot = receiver
                        .as_ref()
                        .map(|item| Self::rebind_expr(item, parameters, locals));
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut rebuilt.kind
                {
                    *l = Self::rebind_expr(left, parameters, locals);
                    *r = Self::rebind_expr(right, parameters, locals);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                    *slot = Self::rebind_expr(operand, parameters, locals);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = rebind_all(arguments, parameters, locals);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = rebind_all(arguments, parameters, locals);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Lambda {
                body,
                graph,
                structured_body,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Lambda {
                    body: b,
                    graph: g,
                    structured_body: sb,
                    ..
                } = &mut rebuilt.kind
                {
                    *b = Arc::from(
                        body.iter()
                            .map(|item| Self::rebind_statement(item, parameters, locals))
                            .collect::<Vec<_>>(),
                    );
                    *g = graph.as_ref().map(|item| {
                        Arc::new(Self::map_graph(item, &mut |stmt| {
                            Self::rebind_statement(stmt, parameters, locals)
                        }))
                    });
                    *sb = structured_body.as_deref().map(|structured| {
                        Box::new(StructuredExpressionMap::map(
                            structured,
                            &|expr: Arc<SemanticExpression>| {
                                Self::rebind_expr(&expr, parameters, locals)
                            },
                            Some(&|stmt: &SemanticStatement| {
                                Self::rebind_statement(stmt, parameters, locals)
                            }),
                        ))
                    });
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::Await { expression: slot } = &mut rebuilt.kind {
                    *slot = Self::rebind_expr(inner, parameters, locals);
                }
                Arc::new(rebuilt)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let mut rebuilt = (**expression).clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: a,
                    index: i,
                    second: s,
                    ..
                } = &mut rebuilt.kind
                {
                    *a = Self::rebind_expr(array, parameters, locals);
                    *i = Self::rebind_expr(index, parameters, locals);
                    *s = second
                        .as_ref()
                        .map(|item| Self::rebind_expr(item, parameters, locals));
                }
                Arc::new(rebuilt)
            }
            _ => expression.clone(),
        }
    }
}

/// 分发路径求值（C# `DispatchEvaluation`）。
struct DispatchEvaluation {
    entry_state: i64,
    definitions: Definitions,
    locals: HashMap<i32, Option<i64>>,
    state: Option<i64>,
}

impl DispatchEvaluation {
    fn new(entry_state: i32, definitions: Definitions) -> Self {
        Self {
            entry_state: entry_state as i64,
            definitions,
            locals: HashMap::new(),
            state: Some(entry_state as i64),
        }
    }

    fn step(&mut self, statement: &SemanticStatement) {
        if let Some(written) =
            IteratorStateMachineFolding::try_state_write(statement, Some(&self.definitions))
        {
            self.state = Some(written as i64);
            return;
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                let evaluated = self.value(value, true, 0);
                self.locals.insert(*id, evaluated);
            }
        }
    }

    fn evaluate(&self, expression: &SemanticExpression) -> Option<i64> {
        self.value_with(expression, true, 0)
    }

    fn try_condition(&self, condition: &SemanticExpression) -> Option<bool> {
        self.value_with(condition, true, 0).map(|value| value != 0)
    }

    fn value(&self, expression: &SemanticExpression, on_path: bool, depth: usize) -> Option<i64> {
        self.value_with(expression, on_path, depth)
    }

    fn value_with(
        &self,
        expression: &SemanticExpression,
        on_path: bool,
        depth: usize,
    ) -> Option<i64> {
        const MAXIMUM_DEPTH: usize = 16;
        if depth > MAXIMUM_DEPTH {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Field { key, .. } if key.name.contains("1__state") => {
                Some(if on_path {
                    self.state?
                } else {
                    self.entry_state
                })
            }
            SemanticExpressionKind::Local { id, .. } if on_path => match self.locals.get(id) {
                Some(known) => *known,
                None => self
                    .definitions
                    .get(id)
                    .and_then(|definition| self.value_with(definition, false, depth + 1)),
            },
            SemanticExpressionKind::Local { id, .. } => self
                .definitions
                .get(id)
                .and_then(|definition| self.value_with(definition, on_path, depth + 1)),
            SemanticExpressionKind::Constant { value, .. } => match value {
                ConstValue::Bool(flag) => Some(if *flag { 1 } else { 0 }),
                _ => try_int64(expression),
            },
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } => {
                let operand_value = self.value_with(operand, on_path, depth + 1)?;
                match operator.as_ref() {
                    "!" => Some(if operand_value == 0 { 1 } else { 0 }),
                    "-" => Some(truncate_value(-operand_value, &expression.ty)),
                    "~" => Some(truncate_value(!operand_value, &expression.ty)),
                    "cast" | "conv" => Some(truncate_value(operand_value, &expression.ty)),
                    _ => None,
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let left_value = self.value_with(left, on_path, depth + 1)?;
                let right_value = self.value_with(right, on_path, depth + 1)?;
                combine_values(
                    operator,
                    &expression.ty,
                    left,
                    right,
                    left_value,
                    right_value,
                )
            }
            _ => None,
        }
    }
}

fn combine_values(
    operator: &str,
    ty: &TypeConstraint,
    left_expr: &SemanticExpression,
    right_expr: &SemanticExpression,
    left: i64,
    right: i64,
) -> Option<i64> {
    if let Some(relation) = compare_values(operator, &left_expr.ty, &right_expr.ty, left, right) {
        return Some(if relation { 1 } else { 0 });
    }
    let value: i64 = match operator {
        "+" => left.wrapping_add(right),
        "-" => left.wrapping_sub(right),
        "*" => left.wrapping_mul(right),
        "&" => left & right,
        "|" => left | right,
        "^" => left ^ right,
        "<<" if (0..64).contains(&right) => left << right,
        ">>" if (0..64).contains(&right) => left >> right,
        "&&" => {
            if left != 0 && right != 0 {
                1
            } else {
                0
            }
        }
        "||" => {
            if left != 0 || right != 0 {
                1
            } else {
                0
            }
        }
        _ => return None,
    };
    Some(truncate_value(value, ty))
}

fn compare_values(
    operator: &str,
    left_ty: &TypeConstraint,
    right_ty: &TypeConstraint,
    left: i64,
    right: i64,
) -> Option<bool> {
    if !matches!(
        operator,
        "==" | "!="
            | "<"
            | ">"
            | "<="
            | ">="
            | "eq"
            | "ne"
            | "lt"
            | "gt"
            | "le"
            | "ge"
            | "ceq"
            | "cne"
            | "clt"
            | "cgt"
            | "cle"
            | "cge"
    ) {
        return None;
    }
    let width = std::cmp::max(value_width(left_ty), value_width(right_ty));
    let mask: u64 = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let compare = if is_unsigned_type(left_ty) || is_unsigned_type(right_ty) {
        ((left as u64) & mask).cmp(&((right as u64) & mask))
    } else {
        sign_extend(left, width).cmp(&sign_extend(right, width))
    };
    use std::cmp::Ordering;
    Some(match operator {
        "==" | "eq" | "ceq" => compare == Ordering::Equal,
        "!=" | "ne" | "cne" => compare != Ordering::Equal,
        "<" | "lt" | "clt" => compare == Ordering::Less,
        ">" | "gt" | "cgt" => compare == Ordering::Greater,
        "<=" | "le" | "cle" => compare != Ordering::Greater,
        _ => compare != Ordering::Less,
    })
}

/// 按表达式类型的宽度截断（按符号性扩回 64 位）；宽度未知时按 32 位。
fn truncate_value(value: i64, ty: &TypeConstraint) -> i64 {
    let width = value_width(ty);
    if is_unsigned_type(ty) {
        if width >= 64 {
            value
        } else {
            ((value as u64) & ((1u64 << width) - 1)) as i64
        }
    } else {
        sign_extend(value, width)
    }
}

fn value_width(ty: &TypeConstraint) -> i32 {
    match ty {
        TypeConstraint::Integer { width, .. } if *width > 0 && *width <= 64 => *width,
        _ => 32,
    }
}

fn is_unsigned_type(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    )
}

fn sign_extend(value: i64, width: i32) -> i64 {
    if width >= 64 {
        value
    } else {
        (value << (64 - width)) >> (64 - width)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Resolution {
    Found(i64),
    Unknown,
    NotHere,
}

fn is_resume_state(state: i32) -> bool {
    (1..=64).contains(&state)
}

/// 编译器自己起名的提升槽（`<x>5__N` 用户局部、`<8__N` 闭包、`<7__wrapN`）启动方法不写，从零开始。
fn is_zeroed_key(key: &str) -> bool {
    // Regex `^(_.+_5__\d+|__8__\d+)$` 的手写等价。
    let digits_ok = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if let Some(rest) = key.strip_prefix("__8__") {
        if digits_ok(rest) {
            return true;
        }
    }
    if key.starts_with('_') {
        if let Some(mark) = key.rfind("_5__") {
            if mark > 1 && digits_ok(&key[mark + 4..]) {
                return true;
            }
        }
    }
    false
}

fn field_key_of(expression: &SemanticExpression) -> khymics_core::model::FieldKey {
    match &expression.kind {
        SemanticExpressionKind::Field { key, .. } => key.clone(),
        _ => khymics_core::model::FieldKey::new(TypeKey::new("", "", ""), ""),
    }
}

/// 值类型对象初始化器（`new T { f = v }` 形状）。
fn new_object_initializer(
    created: TypeKey,
    values: Vec<SemanticExpression>,
    members: Vec<khymics_core::model::FieldKey>,
    parameter_types: Vec<TypeConstraint>,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: created.clone(),
            arguments: Arc::from(values),
            parameter_types: Arc::from(parameter_types),
            members: Arc::from(members),
            collection_items: Arc::from(Vec::new()),
        },
        ty: TypeConstraint::ManagedValue {
            ty: created,
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    }
}

fn local_id_of(expression: &SemanticExpression) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

fn make_local(
    id: i32,
    preferred_name: Option<String>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id,
            preferred_name: preferred_name.map(Arc::from),
            ssa_identity: 0,
        },
        ty,
        evidence,
    }
}

fn default_intrinsic(ty: &TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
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
        ty: ty.clone(),
        evidence: evidence.clone(),
    }
}

/// 折回之后的体从第一次进入（状态 0）开始走：序言里读 `<>1__state` 得到的就是 0。
fn initial_state_assign(statement: SemanticStatement) -> SemanticStatement {
    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
        if let SemanticExpressionKind::Field { key, .. } = &value.kind {
            if key.name.as_ref() == "<>1__state" {
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I32(0),
                                written_to_register: false,
                            },
                            ty: value.ty.clone(),
                            evidence: value.evidence.clone(),
                        }),
                    },
                    evidence: statement.evidence.clone(),
                };
            }
        }
    }
    statement
}

fn rebuild_call(
    expression: &SemanticExpression,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Arc<[SemanticExpression]>,
) -> Arc<SemanticExpression> {
    let mut rebuilt = expression.clone();
    if let SemanticExpressionKind::Call {
        receiver: slot_r,
        arguments: slot_a,
        ..
    } = &mut rebuilt.kind
    {
        *slot_r = receiver;
        *slot_a = arguments;
    }
    Arc::new(rebuilt)
}

fn rename_all(
    expressions: &[SemanticExpression],
    replacements: &HashMap<i32, SemanticExpression>,
) -> Arc<[SemanticExpression]> {
    Arc::from(
        expressions
            .iter()
            .map(|expression| {
                (*IteratorStateMachineFolding::rename_locals_expr(
                    &Arc::new(expression.clone()),
                    replacements,
                ))
                .clone()
            })
            .collect::<Vec<_>>(),
    )
}

fn substitute_all(
    expressions: &[SemanticExpression],
    captures: &HashMap<String, SemanticExpression>,
    enclosing_this: Option<&SemanticExpression>,
    hoisted: &mut HashMap<String, SemanticExpression>,
    next_local: &mut i32,
) -> Arc<[SemanticExpression]> {
    Arc::from(
        expressions
            .iter()
            .map(|expression| {
                IteratorStateMachineFolding::substitute_expr_inner_pub(
                    &Arc::new(expression.clone()),
                    captures,
                    enclosing_this,
                    hoisted,
                    next_local,
                )
            })
            .collect::<Vec<_>>(),
    )
}

fn rebind_all(
    expressions: &[SemanticExpression],
    parameters: &HashMap<String, SemanticExpression>,
    locals: &HashMap<i32, SemanticExpression>,
) -> Arc<[SemanticExpression]> {
    Arc::from(
        expressions
            .iter()
            .map(|expression| {
                (*IteratorStateMachineFolding::rebind_expr(
                    &Arc::new(expression.clone()),
                    parameters,
                    locals,
                ))
                .clone()
            })
            .collect::<Vec<_>>(),
    )
}

fn same_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Constant { value: a, .. },
            SemanticExpressionKind::Constant { value: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Field {
                key: ak,
                receiver: ar,
                is_static: as_,
            },
            SemanticExpressionKind::Field {
                key: bk,
                receiver: br,
                is_static: bs,
            },
        ) => {
            ak == bk
                && as_ == bs
                && match (ar, br) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_value(a, b),
                    _ => false,
                }
        }
        (
            SemanticExpressionKind::Call {
                display_name: ad,
                method: am,
                receiver: ar,
                arguments: aa,
                ..
            },
            SemanticExpressionKind::Call {
                display_name: bd,
                method: bm,
                receiver: br,
                arguments: ba,
                ..
            },
        ) => {
            ad == bd
                && (am.is_none() || bm.is_none() || am == bm)
                && match (ar, br) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_value(a, b),
                    _ => false,
                }
                && aa.len() == ba.len()
                && aa.iter().zip(ba.iter()).all(|(a, b)| same_value(a, b))
        }
        (
            SemanticExpressionKind::NewObject {
                object_type: at,
                arguments: aa,
                members: am,
                collection_items: ac,
                ..
            },
            SemanticExpressionKind::NewObject {
                object_type: bt,
                arguments: ba,
                members: bm,
                collection_items: bc,
                ..
            },
        ) => {
            at == bt
                && am == bm
                && ac == bc
                && aa.len() == ba.len()
                && aa.iter().zip(ba.iter()).all(|(a, b)| same_value(a, b))
        }
        _ => false,
    }
}

fn try_int_value(value: &ConstValue) -> Option<i64> {
    SemanticConstants::try_int64_value(value)
}

fn same_closed_type_key(left: &TypeKey, right: &TypeKey) -> bool {
    if !CompilerGeneratedNames::same_type_name(&left.name, &right.name) {
        return false;
    }
    if left.generic_arguments.is_empty() || right.generic_arguments.is_empty() {
        return true;
    }
    if left.generic_arguments.len() != right.generic_arguments.len() {
        return false;
    }
    left.generic_arguments
        .iter()
        .zip(right.generic_arguments.iter())
        .all(|(a, b)| same_closed_type_key(a, b))
}

fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

/// C# `FactDbVirtualDispatchResolver.TryParseTypeUsageName`
/// (FactDbVirtualDispatchResolver.cs:1147) 的 Rust 镜像已在
/// `allocation_ctor_folding::try_parse_type_usage_name` 落地
/// （`metadata.type:{Assembly}:{FullName}` / `metadata.type::{FullName}` /
/// `typeof:` 前缀）；此处只取全名分量。
fn parse_type_usage_name(name: &str) -> Option<String> {
    super::allocation_ctor_folding::try_parse_type_usage_name(name).map(|(_, full_name)| full_name)
}

/// NOTE(port): `IInstanceFieldLookup as IStateMachineAttributeLookup` 的向下转型
/// 在 Rust 里没有等价物；`SemanticResolverSet` 现有 `instance_fields` /
/// `static_fields` / `method_returns` / `runtime_structure_facts` 四槽均无
/// 状态机特性槽，`apply(..., fields: Option<&dyn IInstanceFieldLookup>)` 也
/// 只收得到字段查询 trait object。接线需在 semantic_resolvers.rs 给
/// `SemanticResolverSet` 加
/// `pub state_machine_attributes: Option<Arc<dyn IStateMachineAttributeLookup>>`
/// 及其 `state_machine_attributes_adapter()`，并给 `apply` 增加
/// `state_machines: Option<&dyn IStateMachineAttributeLookup>` 形参，
/// 届时以 `try_get_state_machine(&method.method)` 替代本恒 None 的存根
/// （C# IteratorStateMachineFolding.cs:74-77）。
pub(crate) trait AsStateMachineLookupForIterator {
    fn state_machine_of_for_iterator(
        &self,
        method: &khymics_core::model::MethodKey,
    ) -> Option<(StateMachineAttributeKind, TypeKey)>;
}

impl<T: IInstanceFieldLookup + ?Sized> AsStateMachineLookupForIterator for T {
    fn state_machine_of_for_iterator(
        &self,
        _method: &khymics_core::model::MethodKey,
    ) -> Option<(StateMachineAttributeKind, TypeKey)> {
        None
    }
}

impl IteratorStateMachineFolding {
    pub(crate) fn substitute_expr_inner_pub(
        expression: &Arc<SemanticExpression>,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        hoisted: &mut HashMap<String, SemanticExpression>,
        next_local: &mut i32,
    ) -> SemanticExpression {
        Self::substitute_expr_inner(expression, captures, enclosing_this, hoisted, next_local)
    }
}
