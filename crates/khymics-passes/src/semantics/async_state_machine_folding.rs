//! Port of `Khymics.Decompiler/Semantics/AsyncStateMachineFolding.cs`.
//!
//! 把 C# 编译器生成的 async 状态机折回 `async` 方法体。
//!
//! 启动方法只是 `new d__N(); builder.Start(); return builder.Task`。真正的语句在
//! `MoveNext` 里，被拆成 state switch、`GetAwaiter` / `IsCompleted` /
//! `AwaitUnsafeOnCompleted` / `GetResult`。这些都是编译器约定，任意 Unity
//! IL2CPP 游戏都一样。对不上就原样保留，由外壳继续发诚实占位。
//!
//! NOTE(port): `AsyncStateMachineGraph.Reconstruct` 的块图重建主体未移植
//! （见 async_state_machine_graph.rs），本文件 Apply 在其返回空块时原样保留
//! 启动方法，与 C# 的 Reject 路径一致。本文件的识别层（builder / 协议存储 /
//! 启动方法扫描 / 捕获代换）按 C# 原样移植。
//! `SemanticCallNames`（Wave 0）与 `CompilerGeneratedNames` 子集在本文件内联；

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    SyntheticNoreturn, TypeConstraint,
};
use khymics_core::model::{DiagnosticBag, MethodKey, TypeKey};

use super::async_state_machine_graph::{AsyncStateMachineGraph, ISwitchStructureProvider};
use super::display_class_lambda_folding::DisplayClassLambdaFolding;
use super::i_state_machine_attribute_lookup::StateMachineAttributeKind;
use super::loop_counter_sinking::try_int64;
use super::semantic_resolvers::{IClosureMethodResolver, IInstanceFieldLookup};

#[derive(Clone, Debug)]
pub struct AsyncStateMachineFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 启动方法里分配的显示类：分配表达式 + 已写入的字段表。
#[derive(Clone, Debug)]
pub struct KickoffDisplayInit {
    pub allocation: SemanticExpression,
    pub field_writes: Vec<(SemanticExpression, SemanticExpression)>,
}

pub struct AsyncStateMachineFolding;

thread_local! {
    /// C# 的 `AsyncLocal<TypeKey?> s_activeBuilderType`。
    static ACTIVE_BUILDER_TYPE: RefCell<Option<TypeKey>> = const { RefCell::new(None) };
}

pub struct ActiveBuilderScope {
    previous: Option<TypeKey>,
}

impl Drop for ActiveBuilderScope {
    fn drop(&mut self) {
        ACTIVE_BUILDER_TYPE.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
    }
}

fn active_builder_type() -> Option<TypeKey> {
    ACTIVE_BUILDER_TYPE.with(|slot| slot.borrow().clone())
}

impl AsyncStateMachineFolding {
    /// 折回成功时记在宿主方法上的诊断码：体是从 async 状态机折回来的，发射时要带 `async`。
    pub const FOLDED_DIAGNOSTIC: &'static str = "SEM_ASYNC_FOLDED";

    pub fn apply(
        method: SemanticMethod,
        closures: Option<&dyn IClosureMethodResolver>,
        fields: Option<&dyn IInstanceFieldLookup>,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> AsyncStateMachineFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::CLOSURE) {
            return AsyncStateMachineFoldingResult {
                method,
                folded: 0,
            };
        }
        // 跳过状态机自身的编译器协议成员，但允许嵌套异步局部函数被正常折叠。
        let attr = fields.and_then(|fields| fields.state_machine_of(&method.method));
        if let Some((kind, _)) = &attr {
            if *kind == StateMachineAttributeKind::Iterator {
                return AsyncStateMachineFoldingResult { method, folded: 0 };
            }
        }

        let is_async_iterator = attr
            .as_ref()
            .is_some_and(|(kind, _)| *kind == StateMachineAttributeKind::AsyncIterator)
            || Self::is_async_iterator_return(&method.return_type);
        if closures.is_none()
            || Self::is_state_machine_protocol_method(&method.method)
            || !(attr.is_some()
                || Self::looks_async(&method)
                || Self::starts_async_machine(&method, fields)
                || is_async_iterator)
        {
            return AsyncStateMachineFoldingResult { method, folded: 0 };
        }
        let closures = closures.expect("checked above");

        let found = Self::try_find_state_machine(&method);
        let found_in_kickoff = found.is_some();
        let (mut allocated, captures, kickoff_displays) = match found {
            Some((machine, captures, displays)) => (machine, captures, displays),
            None => (TypeKey::new("", "", ""), HashMap::new(), HashMap::new()),
        };
        if let Some((_, attr_machine)) = &attr {
            // 元数据 [AsyncStateMachine(typeof(T))] 是权威来源。
            if !found_in_kickoff || !TypeKey::same_definition(&allocated, attr_machine) {
                allocated = attr_machine.clone();
            }
        } else if !found_in_kickoff {
            return AsyncStateMachineFoldingResult { method, folded: 0 };
        }

        if Self::is_own_machine(&method, &allocated) {
            return AsyncStateMachineFoldingResult { method, folded: 0 };
        }
        let Some(move_next) = closures.resolve_closure(
            &Self::move_next_usage(&allocated),
            &method.method.declaring_type,
        ) else {
            return AsyncStateMachineFoldingResult { method, folded: 0 };
        };

        let enclosing_this = method
            .parameters
            .iter()
            .find(|parameter| {
                matches!(
                    &parameter.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                )
            })
            .cloned();

        // 在 MoveNext 的 CFG 上摘掉状态机簿记、块结构不动。
        let graph = AsyncStateMachineGraph::reconstruct(
            &move_next,
            &captures,
            enclosing_this.as_ref(),
            &method.method,
            fields,
            switches,
            &kickoff_displays,
            is_async_iterator,
            Some(closures),
        );
        if graph.is_empty() {
            return AsyncStateMachineFoldingResult { method, folded: 0 };
        }

        let mut structured = method.clone();
        structured.entry_block_id = graph[0].id;
        structured.blocks = graph
            .iter()
            .map(|block| {
                Self::retype_zero_returns(
                    block,
                    &method.return_type,
                    &method.method.declaring_type,
                    fields,
                )
            })
            .collect();
        Self::mark_folded(&method, &mut structured);

        AsyncStateMachineFoldingResult {
            method: structured,
            folded: 1,
        }
    }

    fn mark_folded(kickoff: &SemanticMethod, folded: &mut SemanticMethod) {
        folded.diagnostics.extend_from(&kickoff.diagnostics);
        folded
            .diagnostics
            .info(Self::FOLDED_DIAGNOSTIC, "async 状态机已折回宿主方法", None);
    }

    /// 这个方法的体是从 async 状态机折回来的（见 FOLDED_DIAGNOSTIC）。
    pub fn is_folded(diagnostics: &[khymics_core::model::DecompilerDiagnostic]) -> bool {
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code.as_ref() == Self::FOLDED_DIAGNOSTIC)
    }

    /// 方法体里 `return` 出去的值的类型（ECMA-334 §15.15）。
    pub fn body_return_type(
        method: &SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<TypeConstraint> {
        if !Self::is_folded(&method.diagnostics.items()) && !Self::contains_top_level_await(method)
        {
            return Some(method.return_type.clone());
        }

        let evidence = method.return_type.evidence().clone();
        let Some(result) = Self::task_result(&method.return_type) else {
            return Some(TypeConstraint::ManagedValue {
                ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                evidence,
            });
        };

        if let Some(primitive) = Self::primitive_task_result(&result, &evidence) {
            return Some(primitive);
        }

        let fields = fields?;
        let is_value = fields.is_value_type(&result, Some(&method.method.declaring_type))?;
        if is_value {
            if let Some(underlying) =
                Self::try_enum_underlying(fields, &result, &method.method.declaring_type, &evidence)
            {
                return Some(TypeConstraint::Enum {
                    ty: result,
                    underlying: Box::new(underlying),
                    evidence,
                });
            }
        }

        Some(if is_value {
            TypeConstraint::ManagedValue {
                ty: result,
                evidence,
            }
        } else {
            TypeConstraint::ManagedReference {
                ty: Some(result),
                evidence,
            }
        })
    }

    fn try_enum_underlying(
        fields: &dyn IInstanceFieldLookup,
        result: &TypeKey,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        let fields_list = fields.value_type_instance_fields(result, Some(context))?;
        if fields_list.len() == 1 && fields_list[0].key.name.as_ref() == "value__" {
            return Some(match &fields_list[0].ty {
                TypeConstraint::Integer { .. } => fields_list[0].ty.clone(),
                _ => TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
            });
        }
        None
    }

    fn contains_top_level_await(method: &SemanticMethod) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::roots)
            .any(|expression| {
                SemanticExpressionWalk::evaluated(Some(&expression))
                    .iter()
                    .any(|node| matches!(node.kind, SemanticExpressionKind::Await { .. }))
            })
    }

    fn primitive_task_result(result: &TypeKey, evidence: &EvidenceSet) -> Option<TypeConstraint> {
        let full_name = result.full_name();
        let integer =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            };
        match full_name.as_str() {
            "System.Boolean" => Some(integer(1, Signedness::Unsigned, false)),
            "System.Byte" => Some(integer(8, Signedness::Unsigned, false)),
            "System.SByte" => Some(integer(8, Signedness::Signed, false)),
            "System.Char" => Some(integer(16, Signedness::Unsigned, true)),
            "System.UInt16" => Some(integer(16, Signedness::Unsigned, false)),
            "System.Int16" => Some(integer(16, Signedness::Signed, false)),
            "System.UInt32" => Some(integer(32, Signedness::Unsigned, false)),
            "System.Int32" => Some(integer(32, Signedness::Signed, false)),
            "System.UInt64" => Some(integer(64, Signedness::Unsigned, false)),
            "System.Int64" => Some(integer(64, Signedness::Signed, false)),
            "System.Single" => Some(TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            }),
            "System.Double" => Some(TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            }),
            _ => None,
        }
    }

    /// `SetResult(0)` 折成的 `return 0`：按元数据判 T 是值类型还是引用类型给常量定型。
    fn retype_zero_returns(
        block: &SemanticBlock,
        return_type: &TypeConstraint,
        context: &TypeKey,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticBlock {
        let Some(fields) = fields else {
            return block.clone();
        };
        let Some(result) = Self::task_result(return_type) else {
            return block.clone();
        };
        let Some(is_value) = fields.is_value_type(&result, Some(context)) else {
            return block.clone();
        };
        if !block.statements.iter().any(Self::is_zero_return) {
            return block.clone();
        }

        let evidence = return_type.evidence().clone();
        let typed = if is_value {
            match Self::try_enum_underlying(fields, &result, context, &evidence) {
                Some(underlying) => TypeConstraint::Enum {
                    ty: result.clone(),
                    underlying: Box::new(underlying),
                    evidence: evidence.clone(),
                },
                None => TypeConstraint::ManagedValue {
                    ty: result,
                    evidence: evidence.clone(),
                },
            }
        } else {
            TypeConstraint::ManagedReference {
                ty: Some(result),
                evidence: evidence.clone(),
            }
        };

        let statements: Vec<SemanticStatement> = block
            .statements
            .iter()
            .map(|statement| {
                if Self::is_zero_return(statement) {
                    if let SemanticStatementKind::Return { value: Some(zero) } = &statement.kind {
                        let new_value = SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: if is_value {
                                    match &zero.kind {
                                        SemanticExpressionKind::Constant { value, .. } => {
                                            value.clone()
                                        }
                                        _ => khymics_core::ir::ConstValue::Null,
                                    }
                                } else {
                                    khymics_core::ir::ConstValue::Null
                                },
                                written_to_register: false,
                            },
                            ty: typed.clone(),
                            evidence: zero.evidence.clone(),
                        };
                        return SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: Some(Arc::new(new_value)),
                            },
                            evidence: statement.evidence.clone(),
                        };
                    }
                }
                statement.clone()
            })
            .collect();

        SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: block.exception_successors.clone(),
        }
    }

    fn is_zero_return(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Return { value: Some(value) } = &statement.kind else {
            return false;
        };
        matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && matches!(
                value.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
            )
            && try_int64(value) == Some(0)
    }

    /// 返回类型是否为异步迭代器契约（`IAsyncEnumerable<T>` / `IAsyncEnumerator<T>`）。
    pub fn is_async_iterator_return(return_type: &TypeConstraint) -> bool {
        match return_type {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                key.name.starts_with("IAsyncEnumerable") || key.name.starts_with("IAsyncEnumerator")
            }
            _ => false,
        }
    }

    /// 任务型返回类型的唯一类型实参（排除 `IAsyncEnumerable<T>`）。
    fn task_result(return_type: &TypeConstraint) -> Option<TypeKey> {
        if Self::is_async_iterator_return(return_type) {
            return None;
        }
        match return_type {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.generic_arguments.len() == 1 =>
            {
                Some(key.generic_arguments[0].clone())
            }
            TypeConstraint::ManagedValue { ty: key, .. } if key.generic_arguments.len() == 1 => {
                Some(key.generic_arguments[0].clone())
            }
            _ => None,
        }
    }

    pub fn is_bookkeeping(statement: &SemanticStatement) -> bool {
        Self::is_compiler_bookkeeping(statement)
    }

    pub fn is_suspend(statement: &SemanticStatement) -> bool {
        Self::is_await_suspend(statement)
    }

    pub fn try_awaiter_source(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        Self::try_get_awaiter(statement)
    }

    pub fn try_completion(
        statement: &SemanticStatement,
    ) -> Option<(Option<Arc<SemanticExpression>>, EvidenceSet)> {
        Self::try_set_result(statement).map(|value| (value, statement.evidence.clone()))
    }

    pub fn is_set_exception(statement: &SemanticStatement) -> bool {
        match Self::call_expression(statement) {
            Some(call) => {
                Self::is_builder_call(Some(call.as_ref()))
                    && is_method_name(&call, &["SetException"])
            }
            None => false,
        }
    }

    pub fn rewrite_wrapper(
        expression: Arc<SemanticExpression>,
        enclosing: &MethodKey,
        enclosing_this: Option<&SemanticExpression>,
        resolve_base_wrapper: Option<&dyn Fn(&SemanticExpression) -> Option<MethodKey>>,
    ) -> Arc<SemanticExpression> {
        Self::rewrite_async_wrapper(expression, enclosing, enclosing_this, resolve_base_wrapper)
    }

    fn is_state_machine_protocol_method(method: &MethodKey) -> bool {
        if !DisplayClassLambdaFolding::is_state_machine_name(Some(&method.declaring_type.name)) {
            return false;
        }
        let simple = match method.name.rfind('.') {
            Some(index) => &method.name[index + 1..],
            None => method.name.as_ref(),
        };
        matches!(
            simple,
            "MoveNext"
                | "SetStateMachine"
                | "Dispose"
                | "DisposeAsync"
                | "Reset"
                | "GetEnumerator"
                | "GetAsyncEnumerator"
                | "MoveNextAsync"
                | "get_Current"
                | ".ctor"
        )
    }

    /// 判定调用是否真正作用在状态机编译器构造器上；严格排除用户的 CompletionSource。
    pub fn is_builder_call(expression: Option<&SemanticExpression>) -> bool {
        ACTIVE_BUILDER_TYPE.with(|_| {});
        match expression.map(|expr| &expr.kind) {
            Some(SemanticExpressionKind::Call {
                method, receiver, ..
            }) => {
                if let Some(method_key) = method {
                    if Self::is_user_completion_source_type(&method_key.declaring_type) {
                        return false;
                    }
                }
                if let Some(receiver) = receiver {
                    if Self::is_user_completion_source_expr(receiver) {
                        return false;
                    }
                    if Self::is_builder_receiver_expr(receiver) {
                        return true;
                    }
                }
                method.as_ref().is_some_and(|method_key| {
                    Self::is_compiler_async_builder_type(&method_key.declaring_type)
                })
            }
            Some(SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }) => {
                if let Some(first) = arguments.first() {
                    if Self::is_user_completion_source_expr(first) {
                        return false;
                    }
                    if Self::is_builder_receiver_expr(first) {
                        return true;
                    }
                }
                let active_name = active_builder_type().map(|ty| ty.name.to_string());
                for argument in arguments.iter() {
                    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &argument.kind {
                        if name.starts_with("metadata.method:") {
                            if name.contains("TaskCompletionSource")
                                || (name.contains("UniTaskCompletionSource")
                                    && !name.contains("AutoResetUniTaskCompletionSource"))
                            {
                                return false;
                            }
                            if name.contains("MethodBuilder")
                                || name.contains("ManualResetValueTaskSourceCore")
                                || name.contains("AutoResetUniTaskCompletionSource")
                                || name.contains("AsyncUniTask")
                                || name.contains("StateMachineRunnerPromise")
                                || active_name.as_ref().is_some_and(|active| {
                                    !active.is_empty() && name.contains(active.as_str())
                                })
                            {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// 当前正在重建的状态机从元数据/IR 解析出的实际 `<>t__builder` 字段类型。
    pub fn push_active_builder_type(builder_type: Option<TypeKey>) -> ActiveBuilderScope {
        let previous = ACTIVE_BUILDER_TYPE
            .with(|slot| std::mem::replace(&mut *slot.borrow_mut(), builder_type));
        ActiveBuilderScope { previous }
    }

    pub fn resolve_state_machine_builder_type(
        move_next: &SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<TypeKey> {
        if let Some(fields) = fields {
            for name in ["<>t__builder", "t__builder", "_t__builder", "__t__builder"] {
                if let Some(binding) = fields.find_instance_field_by_name(
                    &move_next.method.declaring_type,
                    name,
                    Some(&move_next.method.declaring_type),
                ) {
                    if let Some(found) = AsyncStateMachineGraph::type_of(&binding.ty) {
                        return Some(found);
                    }
                }
            }
        }

        for node in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Field { key, .. } = &node.kind {
                if key.name.contains("t__builder") {
                    if let Some(inferred) = AsyncStateMachineGraph::type_of(&node.ty) {
                        return Some(inferred);
                    }
                }
            }
        }
        None
    }

    pub fn is_compiler_async_builder_type(ty: &TypeKey) -> bool {
        if Self::is_user_completion_source_type(ty) {
            return false;
        }
        if let Some(active) = active_builder_type() {
            if !active.name.is_empty() && TypeKey::same_definition(ty, &active) {
                return true;
            }
        }
        ty.name.contains("MethodBuilder")
            || ty.name.starts_with("ManualResetValueTaskSourceCore")
            || ty.name.starts_with("AutoResetUniTaskCompletionSource")
            || ty.name.starts_with("AsyncUniTask")
            || ty.name.starts_with("IStateMachineRunnerPromise")
            || ty.name.contains("StateMachineRunnerPromise")
            || ((ty.namespace.as_ref() == "System.Runtime.CompilerServices"
                || ty.namespace.as_ref() == "Cysharp.Threading.Tasks.CompilerServices")
                && (ty.name.contains("Builder") || ty.name.contains("StateMachineRunner")))
    }

    fn is_user_completion_source_type(ty: &TypeKey) -> bool {
        ty.name.starts_with("TaskCompletionSource")
            || (ty.name.contains("CompletionSource")
                && !ty.name.starts_with("AutoResetUniTaskCompletionSource"))
    }

    fn is_user_completion_source_expr(expr: &SemanticExpression) -> bool {
        match &expr.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_user_completion_source_type(key)
            }
            TypeConstraint::ManagedValue { ty, .. } => Self::is_user_completion_source_type(ty),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                Self::is_user_completion_source_type(key)
            }
            _ => false,
        }
    }

    fn is_builder_receiver_expr(expr: &SemanticExpression) -> bool {
        let mut current = expr;
        if let SemanticExpressionKind::AddressOf { target } = &current.kind {
            current = target;
        }
        if let SemanticExpressionKind::Field { key, receiver, .. } = &current.kind {
            let field_name: &str = key.name.as_ref();
            if field_name.contains("t__builder")
                || field_name.contains("v__promiseOfValueOrEnd")
                || (matches!(field_name, "runnerPromise" | "core" | "promise")
                    && receiver
                        .as_ref()
                        .is_some_and(|parent| Self::is_builder_receiver_expr(parent)))
            {
                return true;
            }
        }
        match &current.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_compiler_async_builder_type(key)
            }
            TypeConstraint::ManagedValue { ty, .. } => Self::is_compiler_async_builder_type(ty),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                Self::is_compiler_async_builder_type(key)
            }
            _ => false,
        }
    }

    pub fn substitute_captures_statement(
        statement: &SemanticStatement,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        self_aliases: Option<&HashSet<i32>>,
    ) -> SemanticStatement {
        Self::substitute_statement(statement, captures, enclosing_this, self_aliases)
    }

    pub fn substitute_captures_expression(
        expression: Arc<SemanticExpression>,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        self_aliases: Option<&HashSet<i32>>,
    ) -> Arc<SemanticExpression> {
        Self::substitute_expression(expression, captures, enclosing_this, self_aliases)
    }

    pub fn statement_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        Self::call_expression(statement)
    }

    pub fn is_own_machine_field(
        field_key: &khymics_core::model::FieldKey,
        receiver_type: Option<&TypeKey>,
        state_machine: &TypeKey,
    ) -> bool {
        let _ = receiver_type;
        field_key.declaring_type == *state_machine
            || field_key.declaring_type.name == state_machine.name
            // 泛型状态机：字段键记的是定义，状态机类型按实例写。
            || TypeKey::same_definition(&field_key.declaring_type, state_machine)
            // 完全共享实例的状态机类型来自 il2cpp 的类型名：两边都收回实参表、去掉元数后缀再比。
            || (field_key.declaring_type.namespace == state_machine.namespace
                && super::compiler_generated_names::CompilerGeneratedNames::same(
                    &definition_name(&field_key.declaring_type),
                    &definition_name(state_machine),
                ))
    }

    pub fn looks_async(method: &SemanticMethod) -> bool {
        let mut has_machine = false;
        let mut has_start = false;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let mut found = false;
            SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                if found {
                    return;
                }
                if Self::is_async_marker(expression) {
                    found = true;
                    return;
                }
                if let Some(name) = type_name_of(expression) {
                    if DisplayClassLambdaFolding::is_state_machine_name(Some(&name)) {
                        has_machine = true;
                    }
                }
            });
            if found {
                return true;
            }

            let call = Self::call_expression(statement);
            if let Some(call_expr) = &call {
                if is_method_name(
                    call_expr,
                    &[
                        "AwaitUnsafeOnCompleted",
                        "AwaitOnCompleted",
                        "SetResult",
                        "SetException",
                    ],
                ) {
                    return true;
                }
                if is_method_name(call_expr, &["Start"]) {
                    has_start = true;
                }
            }
        }
        has_machine && has_start
    }

    /// NOTE(port): IL2CPP_NO_DIRECT_ASYNC_START 环境变量的 C# 静态初始化在 Rust 里
    /// 读进程环境（`std::env::var`），语义一致。
    pub fn starts_async_machine(
        method: &SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let Some(fields) = fields else {
            return false;
        };
        if crate::cached_env!("IL2CPP_NO_DIRECT_ASYNC_START") == Some("1")
        {
            return false;
        }

        let mut has_move_next = false;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let Some(call) = Self::call_expression(statement) {
                if let SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    arguments,
                    ..
                } = &call.kind
                {
                    if arguments.is_empty() && is_method_name(&call, &["MoveNext"]) {
                        has_move_next = true;
                        if let Some(machine) = type_key_of(receiver) {
                            if DisplayClassLambdaFolding::is_state_machine_name(Some(&machine.name))
                                && Self::machine_belongs_to_method(&machine, &method.method)
                                && Self::has_builder_field(
                                    fields,
                                    &machine,
                                    &method.method.declaring_type,
                                )
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            let has_metadata_move_next =
                SemanticExpressionWalk::any_statement(statement, &mut |expr| {
                    matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("metadata.method:") && name.ends_with("::MoveNext"))
                });
            if has_metadata_move_next {
                has_move_next = true;
            }
        }

        if has_move_next {
            if let Some(found_machine) = Self::find_state_machine_type(method) {
                if Self::machine_belongs_to_method(&found_machine, &method.method)
                    && Self::has_builder_field(
                        fields,
                        &found_machine,
                        &method.method.declaring_type,
                    )
                {
                    return true;
                }
            }
        }
        false
    }

    fn machine_belongs_to_method(machine: &TypeKey, method: &MethodKey) -> bool {
        let full_name: &str = machine.name.as_ref();
        let simple = nested_simple_name(full_name);
        let method_name: &str = method.name.as_ref();
        let method_declaring: &str = method.declaring_type.name.as_ref();

        // 显示类内部嵌套的状态机只能归属显示类自身的方法。
        let machine_in_display_class = full_name.contains("DisplayClass");
        let method_in_display_class = method_declaring.contains("DisplayClass");
        if machine_in_display_class && !method_in_display_class {
            return false;
        }

        // async lambda / 局部函数的状态机只能匹配对应的 lambda / 局部函数。
        let is_lambda_or_local = |name: &str| {
            name.contains(">b__")
                || name.contains(">g__")
                || name.contains("_b__")
                || name.contains("_g__")
        };
        if is_lambda_or_local(&simple) && !is_lambda_or_local(method_name) {
            return false;
        }
        true
    }

    /// 状态机类型上有没有 `<>t__builder`。
    fn has_builder_field(
        fields: &dyn IInstanceFieldLookup,
        machine: &TypeKey,
        context: &TypeKey,
    ) -> bool {
        ["<>t__builder", "t__builder", "_t__builder", "__t__builder"]
            .iter()
            .any(|name| {
                fields
                    .find_instance_field_by_name(machine, name, Some(context))
                    .is_some()
            })
    }

    fn is_async_marker(expression: &SemanticExpression) -> bool {
        if let SemanticExpressionKind::Field { key, .. } = &expression.kind {
            if key.name.contains("t__builder") || key.name.contains("u__") {
                return true;
            }
        }
        let name: Option<String> = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => Some(name.to_string()),
            SemanticExpressionKind::Call { display_name, .. } => Some(display_name.to_string()),
            SemanticExpressionKind::NewObject { object_type, .. } => {
                Some(object_type.name.to_string())
            }
            _ => match &expression.ty {
                TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                    Some(key.name.to_string())
                }
                TypeConstraint::ManagedValue { ty: key, .. } => Some(key.name.to_string()),
                _ => None,
            },
        };
        name.is_some_and(|name| {
            name.contains("AsyncTaskMethodBuilder")
                || name.contains("AsyncValueTaskMethodBuilder")
                || name.contains("AsyncVoidMethodBuilder")
                || name.contains("AsyncIteratorMethodBuilder")
                || name.contains("AsyncUniTaskMethodBuilder")
                || name.contains("AsyncUniTaskVoidMethodBuilder")
                || name.ends_with("MethodBuilder")
                || name.contains("MethodBuilder`")
                || name.contains("t__builder")
        })
    }

    fn move_next_usage(ty: &TypeKey) -> String {
        let assembly: &str = ty.assembly.as_ref();
        let simple = nested_simple_name(&ty.name);
        let full_name = if simple != ty.name.as_ref() {
            if ty.namespace.is_empty() {
                simple.clone()
            } else {
                format!("{}.{}", ty.namespace, simple)
            }
        } else if ty.namespace.is_empty() {
            ty.name.to_string()
        } else {
            format!("{}.{}", ty.namespace, ty.name)
        };
        if assembly.is_empty() {
            format!("metadata.method::{full_name}::MoveNext")
        } else {
            format!("metadata.method:{assembly}:{full_name}::MoveNext")
        }
    }

    fn try_find_state_machine(
        method: &SemanticMethod,
    ) -> Option<(
        TypeKey,
        HashMap<String, SemanticExpression>,
        HashMap<String, KickoffDisplayInit>,
    )> {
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
                            && Self::machine_belongs_to_method(object_type, &method.method)
                        {
                            machine_type = Some(object_type.clone());
                            local_id = Some(*id);
                            break;
                        }
                    }
                    if let Some(name) = type_name_of(value) {
                        if DisplayClassLambdaFolding::is_state_machine_name(Some(&name)) {
                            let candidate = type_key_of(value).unwrap_or_else(|| {
                                TypeKey::new(
                                    method.method.declaring_type.assembly.clone(),
                                    method.method.declaring_type.namespace.clone(),
                                    nested_simple_name(&name),
                                )
                            });
                            if Self::machine_belongs_to_method(&candidate, &method.method) {
                                machine_type = Some(candidate);
                                local_id = Some(*id);
                                break;
                            }
                        }
                    }
                }
            }
        }

        let machine_type = match machine_type {
            Some(found) => found,
            None => {
                let found = Self::find_state_machine_type(method)?;
                if !Self::machine_belongs_to_method(&found, &method.method) {
                    return None;
                }
                found
            }
        };
        if machine_type.name.is_empty() {
            return None;
        }

        // 收集启动方法里分配的显示类局部与字段写。
        let mut display_allocations: HashMap<i32, SemanticExpression> = HashMap::new();
        let mut display_field_writes: HashMap<i32, Vec<(SemanticExpression, SemanticExpression)>> =
            HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    if let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind {
                        if DisplayClassLambdaFolding::is_display_class_name(Some(&object_type.name))
                        {
                            display_allocations.insert(*id, (**value).clone());
                        }
                    } else if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "Default" | "Uninitialized"))
                    {
                        if let TypeConstraint::ManagedValue {
                            ty: struct_type, ..
                        } = &target.ty
                        {
                            if DisplayClassLambdaFolding::is_display_class_name(Some(
                                &struct_type.name,
                            )) {
                                display_allocations.insert(*id, (**value).clone());
                            }
                        }
                    }
                }
                if let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } = &target.kind
                {
                    if let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind {
                        let owner_is_display = display_allocations.contains_key(owner_id)
                            || matches!(&receiver.ty, TypeConstraint::ManagedValue { ty, .. }
                                if DisplayClassLambdaFolding::is_display_class_name(Some(&ty.name)));
                        if owner_is_display
                            && (Self::is_kickoff_argument(value)
                                || matches!(value.kind, SemanticExpressionKind::Constant { .. }))
                        {
                            if !display_allocations.contains_key(owner_id) {
                                if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) {
                                    display_allocations.insert(
                                        *owner_id,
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
                                            ty: receiver.ty.clone(),
                                            evidence: target.evidence.clone(),
                                        },
                                    );
                                }
                            }
                            display_field_writes
                                .entry(*owner_id)
                                .or_default()
                                .push(((**target).clone(), (**value).clone()));
                        }
                    }
                }
            }
        }

        let mut captures: HashMap<String, SemanticExpression> = HashMap::new();
        let mut kickoff_displays: HashMap<String, KickoffDisplayInit> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Field { receiver, key, .. } = &target.kind {
                    if !Self::is_state_machine_receiver(
                        receiver.as_deref(),
                        local_id,
                        &machine_type,
                    ) {
                        continue;
                    }
                    let field_name: &str = key.name.as_ref();
                    if Self::is_kickoff_argument(value) {
                        captures.insert(field_name.to_string(), (**value).clone());
                        captures.insert(normalize(field_name), (**value).clone());
                        if let Some(marker) = field_name.find("3__") {
                            if marker + 3 < field_name.len() {
                                let bare_param = &field_name[marker + 3..];
                                captures
                                    .entry(bare_param.to_string())
                                    .or_insert_with(|| (**value).clone());
                                captures
                                    .entry(normalize(bare_param))
                                    .or_insert_with(|| (**value).clone());
                            }
                        }
                    } else if let SemanticExpressionKind::Local {
                        id: captured_display,
                        ..
                    } = &value.kind
                    {
                        if let Some(display_alloc) = display_allocations.get(captured_display) {
                            let init = KickoffDisplayInit {
                                allocation: display_alloc.clone(),
                                field_writes: display_field_writes
                                    .get(captured_display)
                                    .cloned()
                                    .unwrap_or_default(),
                            };
                            kickoff_displays.insert(field_name.to_string(), init.clone());
                            kickoff_displays.insert(normalize(field_name), init);
                        }
                    } else if let SemanticExpressionKind::NewObject { object_type, .. } =
                        &value.kind
                    {
                        if DisplayClassLambdaFolding::is_display_class_name(Some(&object_type.name))
                        {
                            let init = KickoffDisplayInit {
                                allocation: (**value).clone(),
                                field_writes: Vec::new(),
                            };
                            kickoff_displays.insert(field_name.to_string(), init.clone());
                            kickoff_displays.insert(normalize(field_name), init);
                        }
                    }
                }
            }
        }

        // Roslyn 把形参抄进同名字段：启动方法里那次写即使认不出，按名字也对得上。
        for parameter in method.parameters.iter() {
            if let SemanticExpressionKind::Parameter { index, name } = &parameter.kind {
                if *index >= 0 && !name.is_empty() {
                    captures
                        .entry(name.to_string())
                        .or_insert_with(|| parameter.clone());
                }
            }
        }

        Some((machine_type, captures, kickoff_displays))
    }

    /// 启动方法写进状态机的值里，只有形参（含 this）算「捕获」。
    fn is_kickoff_argument(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => Self::is_kickoff_argument(receiver),
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "cast" | "copy" | "sign_extend" | "zero_extend" | "truncate"
            ) =>
            {
                Self::is_kickoff_argument(operand)
            }
            _ => false,
        }
    }

    fn find_state_machine_type(method: &SemanticMethod) -> Option<TypeKey> {
        for expression in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let Some(key) = type_key_of(&expression) {
                if DisplayClassLambdaFolding::is_state_machine_name(Some(&key.name)) {
                    return Some(key);
                }
            }
            if let Some(name) = type_name_of(&expression) {
                if DisplayClassLambdaFolding::is_state_machine_name(Some(&name)) {
                    return Some(TypeKey::new(
                        method.method.declaring_type.assembly.clone(),
                        method.method.declaring_type.namespace.clone(),
                        nested_simple_name(&name),
                    ));
                }
            }
        }
        None
    }

    fn is_state_machine_receiver(
        receiver: Option<&SemanticExpression>,
        local_id: Option<i32>,
        ty: &TypeKey,
    ) -> bool {
        if let Some(receiver) = receiver {
            if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                if local_id == Some(*id) {
                    return true;
                }
            }
            if let Some(key) = type_key_of(receiver) {
                return nested_simple_name(&key.name) == nested_simple_name(&ty.name)
                    || normalize(&nested_simple_name(&key.name))
                        == normalize(&nested_simple_name(&ty.name));
            }
        }
        false
    }

    fn is_own_machine(method: &SemanticMethod, machine: &TypeKey) -> bool {
        normalize(&nested_simple_name(&method.method.declaring_type.name))
            == normalize(&nested_simple_name(&machine.name))
    }

    /// 写入的目标落在状态机自己的协议存储之下。
    pub fn is_protocol_storage_write(statement: &SemanticStatement) -> bool {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            if let SemanticExpressionKind::Field { .. } = &target.kind {
                return Self::protocol_root(target).is_some();
            }
        }
        false
    }

    /// 读的是状态机协议存储（或它的子字段）。
    pub fn is_protocol_storage_read(field: &SemanticExpression) -> bool {
        Self::protocol_root(field).is_some()
    }

    fn protocol_root(field: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current: &SemanticExpression = field;
        for _ in 0..8 {
            let SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } = &current.kind
            else {
                return None;
            };
            if let Some(receiver_expr) = receiver {
                if matches!(
                    &receiver_expr.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) && !*is_static
                    && DisplayClassLambdaFolding::is_state_machine_name(Some(
                        &key.declaring_type.name,
                    ))
                {
                    let name: &str = key.name.as_ref();
                    let is_protocol = name.contains("1__state")
                        || name.contains("t__builder")
                        || name.contains("v__promiseOfValueOrEnd")
                        || name.contains("w__disposeMode")
                        || name.contains("l__initialThreadId")
                        || name.contains("x__combinedTokens")
                        || is_u_field_name(name);
                    return is_protocol.then(|| current.clone());
                }
                current = receiver_expr;
            } else {
                return None;
            }
        }
        None
    }

    fn is_compiler_bookkeeping(statement: &SemanticStatement) -> bool {
        if Self::is_protocol_storage_write(statement) {
            return true;
        }

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            if let SemanticExpressionKind::Field { key, receiver, .. } = &target.kind {
                // 只有状态机自己的字段才是簿记。
                let owner = &key.declaring_type.name;
                let receiver_is_this = receiver.as_ref().is_some_and(|item| {
                    matches!(
                        &item.kind,
                        SemanticExpressionKind::Parameter { index: -1, .. }
                    )
                });
                let owned_by_state_machine =
                    DisplayClassLambdaFolding::is_state_machine_name(Some(owner))
                        || (!DisplayClassLambdaFolding::is_display_class_name(Some(owner))
                            && receiver_is_this);
                if owned_by_state_machine && is_state_machine_field_name(&key.name) {
                    return true;
                }
            }
        }

        if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
            if let SemanticExpressionKind::Field { key, .. } = &value.kind {
                if key.name.contains("1__state") {
                    return true;
                }
            }
        }

        if let SemanticStatementKind::Throw { value, .. } = &statement.kind {
            if SyntheticNoreturn::is_throw_value(value) {
                return true;
            }
        }

        false
    }

    fn is_await_suspend(statement: &SemanticStatement) -> bool {
        match Self::call_expression(statement) {
            Some(call) => is_method_name(
                &call,
                &[
                    "AwaitUnsafeOnCompleted",
                    "AwaitOnCompleted",
                    "SetStateMachine",
                ],
            ),
            None => false,
        }
    }

    fn try_get_awaiter(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let call = Self::call_expression(statement)?;
        if !is_method_name(&call, &["GetAwaiter"]) {
            return None;
        }
        // 扩展方法形的 `GetAwaiter(this AsyncOperation op)`：被 await 的是那个实参。
        if let SemanticExpressionKind::Call {
            receiver: None,
            arguments,
            ..
        } = &call.kind
        {
            if arguments.len() == 1 {
                return Some(Arc::new(arguments[0].clone()));
            }
        }
        Some(instance_receiver(&call).unwrap_or_else(|| call.clone()))
    }

    fn rewrite_async_wrapper(
        expression: Arc<SemanticExpression>,
        enclosing: &MethodKey,
        enclosing_this: Option<&SemanticExpression>,
        resolve_base_wrapper: Option<&dyn Fn(&SemanticExpression) -> Option<MethodKey>>,
    ) -> Arc<SemanticExpression> {
        if enclosing.name.is_empty()
            || !DisplayClassLambdaFolding::is_async_wrapper_method(
                method_name(&expression).as_deref(),
            )
        {
            return expression;
        }
        let target_method = resolve_base_wrapper
            .and_then(|resolve| resolve(&expression))
            .unwrap_or_else(|| enclosing.clone());
        Self::base_call(
            &expression,
            &target_method,
            enclosing_this,
            &expression.evidence,
        )
    }

    fn base_call(
        original: &SemanticExpression,
        target_method: &MethodKey,
        enclosing_this: Option<&SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let default_task = TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new(
                "mscorlib.dll",
                "System.Threading.Tasks",
                "Task",
            )),
            evidence: evidence.clone(),
        };
        let (arguments, parameter_types, return_type): (
            Vec<SemanticExpression>,
            Arc<[TypeConstraint]>,
            TypeConstraint,
        ) = match &original.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => {
                let return_type = if matches!(original.ty, TypeConstraint::Unknown { .. }) {
                    default_task
                } else {
                    original.ty.clone()
                };
                (arguments.to_vec(), parameter_types.clone(), return_type)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut builder: Vec<SemanticExpression> = Vec::new();
                for argument in arguments.iter().skip(1) {
                    if matches!(&argument.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.starts_with("metadata.method:"))
                    {
                        continue;
                    }
                    builder.push(argument.clone());
                }
                let return_type = if matches!(original.ty, TypeConstraint::Unknown { .. }) {
                    default_task
                } else {
                    original.ty.clone()
                };
                (builder, Arc::from(Vec::new()), return_type)
            }
            _ => {
                let return_type = if matches!(original.ty, TypeConstraint::Unknown { .. }) {
                    default_task
                } else {
                    original.ty.clone()
                };
                (Vec::new(), Arc::from(Vec::new()), return_type)
            }
        };

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(target_method.clone()),
                display_name: target_method.name.clone(),
                receiver: enclosing_this.map(|item| Arc::new(item.clone())),
                arguments: Arc::from(arguments),
                dispatch: CallDispatch::Base,
                parameter_types,
                structure_return: None,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            ty: return_type,
            evidence: evidence.clone(),
        })
    }

    fn try_set_result(statement: &SemanticStatement) -> Option<Option<Arc<SemanticExpression>>> {
        let call = Self::call_expression(statement)?;
        if !is_method_name(&call, &["SetResult"]) || !Self::is_builder_call(Some(&call)) {
            return None;
        }
        Some(Self::result_argument(&call))
    }

    fn result_argument(call: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        match &call.kind {
            SemanticExpressionKind::Call { arguments, .. } if !arguments.is_empty() => {
                Some(Arc::new(arguments[0].clone()))
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if arguments.len() >= 3 => {
                Some(Arc::new(arguments[1].clone()))
            }
            _ => None,
        }
    }

    fn call_expression(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Return { value } => value.clone(),
            _ => None,
        }
    }

    /// 把 MoveNext 里对状态机字段的读写换成外层的形参 / 局部 / this。
    fn substitute_statement(
        statement: &SemanticStatement,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        self_aliases: Option<&HashSet<i32>>,
    ) -> SemanticStatement {
        SemanticExpressionMap::map_statement(statement, &|expression| {
            Self::substitute_leaf(expression, captures, enclosing_this, self_aliases)
        })
    }

    fn substitute_expression(
        expression: Arc<SemanticExpression>,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        self_aliases: Option<&HashSet<i32>>,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionMap::map(expression, &|item| {
            Self::substitute_leaf(item, captures, enclosing_this, self_aliases)
        })
    }

    fn substitute_leaf(
        expression: Arc<SemanticExpression>,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        self_aliases: Option<&HashSet<i32>>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if !Self::is_this(receiver, self_aliases) {
            return expression;
        }
        if enclosing_this.is_some_and(|outer| {
            Arc::ptr_eq(receiver, &Arc::new(outer.clone())) || **receiver == *outer
        }) {
            // 接收者已经是代换进来的外层 this：不能再塌一层。
            return expression;
        }
        if !Self::is_state_machine_this(receiver) {
            return expression;
        }

        let name: &str = key.name.as_ref();
        if name.contains("4__this") {
            if let Some(outer) = enclosing_this {
                return Arc::new(outer.clone());
            }
        }
        if let Some(captured) = captures.get(name) {
            return Arc::new(captured.clone());
        }
        if let Some(captured) = captures.get(&normalize(name)) {
            return Arc::new(captured.clone());
        }
        expression
    }

    fn is_this(expression: &SemanticExpression, self_aliases: Option<&HashSet<i32>>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Parameter { index: -1, .. })
            || (self_aliases.is_some_and(|aliases| {
                matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if aliases.contains(id))
            }))
    }

    /// MoveNext 自己的 this：类型是编译器生成的状态机；类型说不出来时照旧当它是。
    fn is_state_machine_this(receiver: &SemanticExpression) -> bool {
        match &receiver.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_machine_type_name(key)
            }
            TypeConstraint::ManagedValue { ty, .. } => Self::is_machine_type_name(ty),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => Self::is_machine_type_name(key),
            _ => true,
        }
    }

    fn is_machine_type_name(ty: &TypeKey) -> bool {
        DisplayClassLambdaFolding::is_state_machine_name(Some(&ty.name))
            || DisplayClassLambdaFolding::is_state_machine_name(Some(&ty.full_name()))
    }
}

/// NOTE(port): `IInstanceFieldLookup as IStateMachineAttributeLookup` 的向下转型
/// 在 Rust 里没有等价物；适配器（F8）直接实现该 trait 后由 lead 在此处接线，
/// 目前返回 None（元数据属性路径留待接线）。
pub(crate) trait AsStateMachineLookup {
    fn state_machine_of(
        &self,
        method: &khymics_core::model::MethodKey,
    ) -> Option<(StateMachineAttributeKind, TypeKey)>;
}

impl<T: IInstanceFieldLookup + ?Sized> AsStateMachineLookup for T {
    fn state_machine_of(
        &self,
        _method: &khymics_core::model::MethodKey,
    ) -> Option<(StateMachineAttributeKind, TypeKey)> {
        None
    }
}

fn is_u_field_name(name: &str) -> bool {
    // Regex `(^|[<>_])u__\d+$` 的手写等价。
    let Some(mark) = name.rfind("u__") else {
        return false;
    };
    if mark > 0 && !matches!(name.as_bytes()[mark - 1], b'<' | b'>' | b'_') {
        return false;
    }
    let digits = &name[mark + 3..];
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

/// NOTE(port): `SemanticCallNames`（Wave 0 foundation）的内联子集。
// C# partial surface; currently unwired.
#[allow(dead_code)]
pub(crate) fn simple_name(name: &str) -> String {
    let mut current = name;
    if let Some(tick) = current.find('`') {
        current = &current[..tick];
    }
    if let Some(token) = current.find('[') {
        current = &current[..token];
    }
    if let Some(separator) = current.rfind("::") {
        current = &current[separator + 2..];
    }
    if let Some(generic) = current.find('<') {
        if generic > 0 && current.ends_with('>') {
            current = &current[..generic];
        }
    }
    match current.rfind('.') {
        Some(dot) => current[dot + 1..].to_string(),
        None => current.to_string(),
    }
}

/// 转发到已移植的 `SemanticCallNames.MethodName`（传 `Some(expr)`）。
pub(crate) fn method_name(expression: &SemanticExpression) -> Option<String> {
    super::semantic_call_names::SemanticCallNames::method_name(Some(expression))
}

pub(crate) fn is_method_name(expression: &SemanticExpression, names: &[&str]) -> bool {
    super::semantic_call_names::SemanticCallNames::is_method(Some(expression), names)
}

/// 转发到已移植的 `SemanticCallNames.InstanceReceiver`（返回引用 → 克隆成 Arc）。
pub(crate) fn instance_receiver(
    expression: &SemanticExpression,
) -> Option<Arc<SemanticExpression>> {
    Some(Arc::new(
        super::semantic_call_names::SemanticCallNames::instance_receiver(expression).clone(),
    ))
}

pub(crate) fn normalize(name: &str) -> String {
    super::compiler_generated_names::CompilerGeneratedNames::normalize(name)
}

pub(crate) fn nested_simple_name(name: &str) -> String {
    super::compiler_generated_names::CompilerGeneratedNames::nested_simple_name(name)
}

/// 类型键的定义名：打印形实参收回实参表、去掉元数后缀，只留嵌套类型自己的名字。
fn definition_name(ty: &TypeKey) -> String {
    super::printed_generic_type_keys::PrintedGenericTypeKeys::strip_arity(
        &super::compiler_generated_names::CompilerGeneratedNames::nested_simple_name(
            &super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(ty.clone()).name,
        ),
    )
}

fn is_state_machine_field_name(name: &str) -> bool {
    super::compiler_generated_names::CompilerGeneratedNames::is_state_machine_field(Some(name))
}

/// C# `TypeKeyOf`（含 `FactDbVirtualDispatchResolver.TryParseTypeUsageName` 的
/// `metadata.type:` / `typeof:` intrinsic 分支）。
pub(crate) fn type_key_of(expression: &SemanticExpression) -> Option<TypeKey> {
    match &expression.kind {
        SemanticExpressionKind::NewObject { object_type, .. } => Some(object_type.clone()),
        SemanticExpressionKind::Field { key, .. }
            if DisplayClassLambdaFolding::is_state_machine_name(Some(&key.declaring_type.name)) =>
        {
            Some(key.declaring_type.clone())
        }
        _ => match &expression.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => {
                if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
                    && let Some((assembly, full_name)) =
                        khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_type_usage_name(
                            name,
                        )
                {
                    return khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::type_key_from_full_name(
                        &assembly,
                        &full_name,
                    );
                }
                None
            }
        },
    }
}

pub(crate) fn type_name_of(expression: &SemanticExpression) -> Option<String> {
    // C# 先判 `metadata.type:` / `typeof:` intrinsic（TryParseTypeUsageName），
    // 再走 NewObject / call.unknown / 类型约束。
    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
        && let Some((_, full_name)) =
            khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_type_usage_name(
                name,
            )
    {
        return Some(nested_simple_name(&full_name));
    }
    match &expression.kind {
        SemanticExpressionKind::NewObject { object_type, .. } => Some(object_type.name.to_string()),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "call.unknown" && !arguments.is_empty() => {
            type_name_of(&arguments[0])
        }
        _ => match &expression.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.name.to_string()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.name.to_string()),
            _ => None,
        },
    }
}

// DiagnosticBag 只在 mark_folded 里经 DecompilerDiagnostic 间接使用。
#[allow(dead_code)]
fn _diagnostics_marker(_: &DiagnosticBag) {}
