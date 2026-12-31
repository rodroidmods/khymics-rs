//! Port of `Khymics.Decompiler/Semantics/ArrayEmptyFolding.cs` (745 lines).
//!
//! 把 `Array.Empty<T>()` 的 il2cpp 形状收成一次泛型调用。
//!
//! C# 的 `lookup as IMethodReturnTypeLookup`（`TryReplaceEmptyCacheArguments` /
//! `DeclaredElement` 的签名一臂）经 `IStaticFieldLookup::method_return_type_lookup`
//! 从同一适配器取；`declared_element` 本体按 `IMethodReturnTypeLookup` 写好。
//! `SharedGenericUseFolding.UsageInstantiationArgument` 在 `shared_generic_use_folding.rs` 未落地，
//! 此处为同名本地镜像（与 `method_info_call_folding.rs` 的镜像同源）。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, ManagedArrayType, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionRewrite, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext;
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IMethodReturnTypeLookup, IStaticFieldLookup};
use super::shared_generic_use_folding::SharedGenericUseFolding;

/// C# `record ArrayEmptyFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct ArrayEmptyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct ArrayEmptyFolding;

fn array_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Array")
}

fn object_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Object")
}

impl ArrayEmptyFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> ArrayEmptyFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::NEW_ARRAY) {
            return ArrayEmptyFoldingResult {
                method,
                folded: 0,
            };
        }
        let mut method = method;
        let mut total: i32 = 0;
        for _round in 0..4 {
            let once = Self::apply_once(&method, lookup);
            if once.folded == 0 {
                return if total == 0 {
                    once
                } else {
                    ArrayEmptyFoldingResult {
                        method,
                        folded: total,
                    }
                };
            }
            total += once.folded;
            method = once.method;
        }
        ArrayEmptyFoldingResult {
            method,
            folded: total,
        }
    }

    fn apply_once(
        method: &SemanticMethod,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> ArrayEmptyFoldingResult {
        let definitions = SemanticDefinitions::collect(method);
        let empty_locals = Self::collect_empty_locals(method, &definitions, lookup);
        // 当前方法或它的声明类型是泛型时，裸类型形参（`Array.Empty<T>()` 的 T）才在作用域里。
        let scope = PrintedGenericTypeKeys::type_parameters_in_scope(&method.method);
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for original in block.statements.iter() {
                // 先认「真的调了一次」的形状（见 DirectCall）：它的两个操作数都是那枚 usage，下面按「读缓存」的链去收会各收成一个 Empty()。
                let statement = SemanticExpressionRewrite::statement(
                    original,
                    &|expression: Arc<SemanticExpression>| {
                        Self::direct_call(
                            expression,
                            &definitions,
                            scope,
                            lookup,
                            &method.method,
                            &folded,
                        )
                    },
                    false,
                );
                changed |= statement != *original;
                let expression_value: Option<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Expression { value } => Some(value.clone()),
                    _ => None,
                };
                if let Some(value) = &expression_value {
                    if Self::is_empty_initializer_call(&statement, &definitions)
                        || Self::is_empty_call_or_walk(
                            value,
                            &definitions,
                            lookup,
                            Some(&empty_locals),
                        )
                    {
                        folded.set(folded.get() + 1);
                        changed = true;
                        continue;
                    }
                }

                let assign_parts: Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> =
                    match &statement.kind {
                        SemanticStatementKind::Assign { target, value } => {
                            Some((target.clone(), value.clone()))
                        }
                        _ => None,
                    };
                if let Some((assign_target, assign_value)) = assign_parts {
                    let mut value = SemanticExpressionRewrite::expression(
                        assign_value.clone(),
                        &|expression: Arc<SemanticExpression>| {
                            Self::rewrite(
                                expression,
                                &definitions,
                                lookup,
                                &empty_locals,
                                scope,
                                &folded,
                            )
                        },
                        false,
                    );
                    if Self::is_empty_call_or_walk(
                        &assign_target,
                        &definitions,
                        lookup,
                        Some(&empty_locals),
                    ) && Self::is_empty_call_or_walk(
                        &value,
                        &definitions,
                        lookup,
                        Some(&empty_locals),
                    ) {
                        folded.set(folded.get() + 1);
                        changed = true;
                        continue;
                    }

                    // 赋给 IReadOnlyList<T> / IEnumerable<T> 这样的目标：T 就是目标的类型实参（`CachedStates = Array.Empty<IState>()`）。
                    if let SemanticExpressionKind::Call {
                        generic_arguments_proven: false,
                        inlined_accessor: guessed_inlined,
                        ..
                    } = &value.kind
                    {
                        let guessed_evidence = value.evidence.clone();
                        let guessed_inlined = *guessed_inlined;
                        if Self::is_empty_call(&value)
                            && let TypeConstraint::ManagedReference {
                                ty: Some(target_key),
                                ..
                            } = &assign_target.ty
                            && target_key.is_constructed()
                            && target_key.arguments().len() == 1
                        {
                            let element = target_key.arguments()[0].clone();
                            value = Arc::new(Self::with_call_flags(
                                Self::empty_call(&element, &guessed_evidence),
                                true,
                                guessed_inlined,
                            ));
                        }
                    }

                    if Arc::ptr_eq(&value, &assign_value) {
                        statements.push(statement);
                        continue;
                    }

                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: assign_target,
                            value,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    continue;
                }

                let next = SemanticExpressionRewrite::statement(
                    &statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::rewrite(
                            expression,
                            &definitions,
                            lookup,
                            &empty_locals,
                            scope,
                            &folded,
                        )
                    },
                    false,
                );
                changed |= next != statement;
                statements.push(next);
            }

            if changed {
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

        if folded.get() == 0 {
            ArrayEmptyFoldingResult {
                method: method.clone(),
                folded: 0,
            }
        } else {
            ArrayEmptyFoldingResult {
                method: SemanticReachability::keep_reachable(method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    /// <summary>
    /// 完全共享的方法体里 <c>Array.Empty&lt;T&gt;()</c> 没有内联成读缓存：T 运行时才知道，是经 RGCTX 方法项的一次真调用
    /// <c>mi-&gt;methodPointer(mi)</c>（没有用户实参，隐藏实参就是那枚 usage）。这就是那次调用本身，元素类型是 usage 写明的实例
    /// （类型格里那一个实参）。按「读缓存空数组」的链去收，调用目标和隐藏的 MethodInfo 各成一个 <c>Empty()</c>，
    /// 剩下一条 <c>call.indirect(Empty(), Empty())</c>。
    /// </summary>
    fn direct_call(
        expression: Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        scope: bool,
        lookup: Option<&dyn IStaticFieldLookup>,
        current: &MethodKey,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        // 直接调用形式 `call.unknown(EmptyUsage, ...)`（如未内联的泛型 `Array.Empty<T>()`）：
        // 唯一真参数是隐藏 MethodInfo usage，后续寄存器残留无副作用时一并折叠为 `Array.Empty<T>()`。
        let direct_parts: Option<(Arc<SemanticExpression>, EvidenceSet)> = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "call.unknown" && !arguments.is_empty() => {
                let hidden = Arc::new(arguments[0].clone());
                let leftovers_are_registers = arguments[1..]
                    .iter()
                    .all(|argument| Self::is_register_value(&argument.kind));
                let usage = SemanticDefinitions::deref(&hidden, definitions);
                if leftovers_are_registers && Self::is_empty_usage(&usage) {
                    Some((usage, expression.evidence.clone()))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((direct_usage, direct_evidence)) = direct_parts {
            folded.set(folded.get() + 1);
            let direct_element = Self::usage_instantiation_argument(&direct_usage)
                .and_then(|key| Self::closed(Some(key), scope))
                .or_else(|| {
                    Self::closed(
                        Self::rgctx_instance_element(&direct_usage, definitions, lookup, current),
                        scope,
                    )
                });
            let proven = direct_element.is_some();
            return Arc::new(Self::with_call_flags(
                Self::empty_call(
                    &direct_element.unwrap_or_else(object_type),
                    &direct_evidence,
                ),
                proven,
                InlinedAccessorKind::None,
            ));
        }

        // Array.Empty<T>() 没有用户形参，被调方只读 x0（隐藏的 MethodInfo）：按 ABI 猜进实参表、夹在中间的那几个寄存器值
        // （blr 时 x1 里留着的旧 MethodInfo，UniTask.WhenAll<T> 的 `Array.Empty<T>()`）不是实参。它们只是寄存器里的值、没有副作用时照收。
        let call_parts: Option<(
            Arc<SemanticExpression>,
            Arc<SemanticExpression>,
            EvidenceSet,
        )> = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "call.indirect" && arguments.len() >= 2 => {
                let hidden = Arc::new(arguments[0].clone());
                let target = Arc::new(arguments[arguments.len() - 1].clone());
                let leftovers_are_registers = arguments[1..arguments.len() - 1]
                    .iter()
                    .all(|argument| Self::is_register_value(&argument.kind));
                let usage = SemanticDefinitions::deref(&hidden, definitions);
                let pointer = SemanticDefinitions::deref(&target, definitions);
                let pointer_ok = match &pointer.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name: pointer_name,
                        arguments: pointer_arguments,
                        ..
                    } if pointer_name.as_ref() == "load.unknown" => {
                        pointer_arguments.len() <= 2
                            && !(pointer_arguments.len() == 2
                                && SemanticConstants::try_int64(&pointer_arguments[1]) != Some(0))
                    }
                    _ => false,
                };
                let owner_ok = match &pointer.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: pointer_arguments,
                        ..
                    } if pointer_ok && !pointer_arguments.is_empty() => {
                        let owner = Arc::new(pointer_arguments[0].clone());
                        let pointed = SemanticDefinitions::deref(&owner, definitions);
                        match (&usage.kind, &pointed.kind) {
                            (
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    name: usage_name, ..
                                },
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    name: pointed_name, ..
                                },
                            ) => pointed_name == usage_name,
                            _ => false,
                        }
                    }
                    _ => false,
                };
                if leftovers_are_registers
                    && matches!(&usage.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                    && Self::is_empty_usage(&usage)
                    && owner_ok
                {
                    Some((usage, pointer, expression.evidence.clone()))
                } else {
                    None
                }
            }
            _ => None,
        };
        let Some((usage, _pointer, call_evidence)) = call_parts else {
            return expression;
        };

        folded.set(folded.get() + 1);
        let element = Self::usage_instantiation_argument(&usage)
            .and_then(|key| Self::closed(Some(key), scope))
            .or_else(|| {
                Self::closed(
                    Self::rgctx_instance_element(&usage, definitions, lookup, current),
                    scope,
                )
            });
        // 这一条是真的调了一次（bl），不是读缓存。
        let proven = element.is_some();
        Arc::new(Self::with_call_flags(
            Self::empty_call(&element.unwrap_or_else(object_type), &call_evidence),
            proven,
            InlinedAccessorKind::None,
        ))
    }

    /// <summary>
    /// usage 读自本方法的 RGCTX 表（<c>metadata.method:…Empty`1(method-&gt;rgctx_data, 槽 × 指针宽)</c>）：那一项 metadata 写明了实例
    /// （完全共享的 <c>WhenAll&lt;T&gt;</c> 里是 <c>Array.Empty&lt;T&gt;</c>，T 是本方法的类型形参），它的类型实参就是元素类型。
    /// usage 结点自己的类型说不出来时用（以前退成 <c>Array.Empty&lt;object&gt;()</c>）。
    /// </summary>
    fn rgctx_instance_element(
        usage: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IStaticFieldLookup>,
        current: &MethodKey,
    ) -> Option<TypeKey> {
        let lookup = lookup?;
        let pointer = lookup.pointer_size()?;
        let rgctx_data = lookup.method_info_rgctx_data_displacement()?;
        if pointer <= 0 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &usage.kind else {
            return None;
        };
        if arguments.len() != 2 {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[1])?;
        if offset < 0 || offset % pointer != 0 {
            return None;
        }
        let table = Arc::new(arguments[0].clone());
        let loaded = SemanticDefinitions::deref(&table, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: load_arguments,
            ..
        } = &loaded.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" || load_arguments.len() != 2 {
            return None;
        }
        let table_offset = SemanticConstants::try_int64(&load_arguments[1])?;
        if table_offset != rgctx_data {
            return None;
        }
        let owner = Arc::new(load_arguments[0].clone());
        let pointed = SemanticDefinitions::deref(&owner, definitions);
        match &pointed.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "runtime.methodinfo" && arguments.is_empty() => {}
            _ => return None,
        }
        let slot_index = i32::try_from(offset / pointer).ok()?;
        let binding = lookup.find_rgctx_slot(current, slot_index)?;
        let method = binding.method?;
        if method.arguments().len() == 1 {
            Some(method.arguments()[0].clone())
        } else {
            None
        }
    }

    /// 只是寄存器里的值（局部、形参、常量、说不清的占位）：求值没有副作用。
    fn is_register_value(kind: &SemanticExpressionKind) -> bool {
        matches!(
            kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Unknown { .. }
        )
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IStaticFieldLookup>,
        empty_locals: &HashSet<i32>,
        scope: bool,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        // 实例已经证明了的 Empty 调用（usage 写明的 T、形参签名定的 object）不再按所在位置的类型重猜一遍。
        if matches!(
            &expression.kind,
            SemanticExpressionKind::Call {
                generic_arguments_proven: true,
                ..
            }
        ) && Self::is_empty_call(&expression)
        {
            return expression;
        }

        // C# `lookup as IMethodReturnTypeLookup`：经 `IStaticFieldLookup` 的借用面取。
        let signatures: Option<&dyn IMethodReturnTypeLookup> = lookup
            .and_then(|lookup| lookup.method_return_type_lookup())
            .map(|signatures| signatures as &dyn IMethodReturnTypeLookup);

        let unary_parts: Option<(Arc<SemanticExpression>, TypeConstraint, EvidenceSet)> =
            match &expression.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "as" | "cast" | "conv") =>
                {
                    let operand_walk =
                        Self::is_empty_walk(operand, definitions, lookup, Some(empty_locals));
                    let derefed = SemanticDefinitions::deref(operand, definitions);
                    let cache_hit = matches!(&derefed.kind, SemanticExpressionKind::Field { .. })
                        && Self::is_empty_array_cache_field(&derefed, false);
                    if operand_walk || cache_hit {
                        Some((
                            operand.clone(),
                            expression.ty.clone(),
                            expression.evidence.clone(),
                        ))
                    } else {
                        None
                    }
                }
                _ => None,
            };
        if let Some((operand, unary_ty, unary_evidence)) = unary_parts {
            folded.set(folded.get() + 1);
            let from_cache = match &operand.kind {
                SemanticExpressionKind::Field { key, .. } => {
                    Self::element_from_cache_type(&key.declaring_type)
                }
                _ => None,
            };
            let element = Self::closed(Self::element_of(&unary_ty), scope)
                .or_else(|| Self::closed(from_cache, scope))
                .unwrap_or_else(object_type);
            return Arc::new(Self::empty_call(&element, &unary_evidence));
        }

        if Self::is_open_empty_call(&expression) {
            folded.set(folded.get() + 1);
            let element =
                Self::closed(Self::element_of(&expression.ty), scope).unwrap_or_else(object_type);
            return Arc::new(Self::empty_call(&element, &expression.evidence.clone()));
        }

        if matches!(&expression.kind, SemanticExpressionKind::Field { .. })
            && Self::is_empty_array_cache_field(&expression, false)
        {
            folded.set(folded.get() + 1);
            let declaring = match &expression.kind {
                SemanticExpressionKind::Field { key, .. } => key.declaring_type.clone(),
                _ => TypeKey::default(),
            };
            let element = Self::closed(Self::element_of(&expression.ty), scope)
                .or_else(|| Self::closed(Self::element_from_cache_type(&declaring), scope))
                .unwrap_or_else(object_type);
            return Arc::new(Self::empty_call(&element, &expression.evidence.clone()));
        }

        if matches!(&expression.kind, SemanticExpressionKind::Call { .. })
            && let Some(replaced) =
                Self::try_replace_empty_cache_arguments(&expression, definitions, signatures, scope)
        {
            folded.set(folded.get() + 1);
            return replaced;
        }

        if !Self::is_empty_walk(&expression, definitions, lookup, Some(empty_locals)) {
            return expression;
        }

        // 定义就是元素已证明的那次 Empty 调用（RGCTX 项写明的 `Array.Empty<T>`）：用它本身，不按用处的类型重猜——用处常是个说不清类型的
        // 寄存器局部，重猜就退成了 `Array.Empty<object>()`（UniTask.WhenAll<T> 的 `FromResult(Array.Empty<T>())`）。
        if matches!(&expression.kind, SemanticExpressionKind::Local { .. }) {
            let derefed = SemanticDefinitions::deref(&expression, definitions);
            if matches!(
                &derefed.kind,
                SemanticExpressionKind::Call {
                    generic_arguments_proven: true,
                    ..
                }
            ) && Self::is_empty_call(&derefed)
            {
                folded.set(folded.get() + 1);
                return derefed;
            }
        }

        folded.set(folded.get() + 1);
        let element =
            Self::closed(Self::element_of(&expression.ty), scope).unwrap_or_else(object_type);
        Arc::new(Self::empty_call(&element, &expression.evidence.clone()))
    }

    /// <summary>
    /// 推出来的元素类型是不在作用域里的裸类型形参（缓存字段 <c>EmptyArray&lt;T&gt;.Value</c> 没代换的 <c>T[]</c>）时等于没推出来，
    /// 交给下一个来源。
    /// </summary>
    fn closed(element: Option<TypeKey>, scope: bool) -> Option<TypeKey> {
        match element {
            Some(key) if !scope && SemanticMethodContext::is_bare_type_parameter(&key) => None,
            other => other,
        }
    }

    /// <summary>
    /// 类初始化折掉守卫之后，未就绪侧常留下一条
    /// <c>call.unknown("Empty")</c> / <c>call.Empty()</c>。源码里没有这次调用。
    /// </summary>
    fn is_empty_initializer_call(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let value: Option<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
            _ => None,
        };
        let Some(value) = value else {
            return false;
        };

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(
                name.as_ref(),
                "call.unknown" | "call.Empty" | "call.Empty`1"
            )
        {
            return arguments.is_empty()
                || arguments.iter().all(|argument| {
                    let derefed =
                        SemanticDefinitions::deref(&Arc::new(argument.clone()), definitions);
                    Self::is_empty_usage(&derefed)
                });
        }

        Self::is_open_empty_call(&value)
            && matches!(&value.kind, SemanticExpressionKind::Call { arguments, .. } if arguments.is_empty())
    }

    fn is_empty_call_or_walk(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IStaticFieldLookup>,
        empty_locals: Option<&HashSet<i32>>,
    ) -> bool {
        Self::is_empty_call(expression)
            || Self::is_empty_walk(expression, definitions, lookup, empty_locals)
            || (matches!(&expression.kind, SemanticExpressionKind::Field { .. })
                && Self::is_empty_array_cache_field(expression, false))
    }

    /// C# `internal static bool IsEmptyCall`.
    pub(crate) fn is_empty_call(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Call {
            method: Some(method),
            display_name,
            arguments,
            ..
        } if display_name.as_ref() == "Empty"
            && Self::is_array_type(&method.declaring_type)
            && arguments.is_empty())
    }

    fn is_open_empty_call(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Call {
            method: Some(key),
            display_name,
            arguments,
            ..
        } if display_name.as_ref() == "Empty"
            && Self::is_array_type(&key.declaring_type)
            && !key.is_constructed()
            && arguments.is_empty())
    }

    fn collect_empty_locals(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> HashSet<i32> {
        let mut writes: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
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
            writes.entry(*id).or_default().push(value.clone());
        }

        let mut empty = HashSet::new();
        for (id, values) in &writes {
            if values.is_empty()
                || !values
                    .iter()
                    .all(|value| Self::is_empty_root(value, definitions, lookup))
            {
                continue;
            }
            empty.insert(*id);
        }
        empty
    }

    fn is_empty_root(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> bool {
        Self::is_empty_call(expression)
            || Self::is_empty_walk(expression, definitions, lookup, None)
            || {
                let derefed = SemanticDefinitions::deref(expression, definitions);
                matches!(&derefed.kind, SemanticExpressionKind::Field { .. })
                    && Self::is_empty_array_cache_field(&derefed, false)
            }
    }

    fn is_empty_walk(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IStaticFieldLookup>,
        empty_locals: Option<&HashSet<i32>>,
    ) -> bool {
        let mut current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(empty_locals) = empty_locals
            && empty_locals.contains(id)
        {
            return true;
        }

        let mut saw_rgctx = false;
        for _depth in 0..10 {
            if Self::is_empty_usage(&current) {
                return true;
            }

            if let SemanticExpressionKind::ArrayElement { array, .. } = &current.kind {
                current = SemanticDefinitions::deref(array, definitions);
                continue;
            }

            if Self::is_empty_call(&current) {
                return true;
            }

            if let Some((inner, offset)) = Self::match_load(&current) {
                let basis = SemanticDefinitions::deref(&inner, definitions);
                // MethodInfo 已经收成 Array.Empty() 之后，后面还挂着
                // klass/static_fields 那几枪，整条链仍是空数组。
                if Self::is_empty_usage(&basis) || Self::is_empty_call(&basis) {
                    current = basis;
                    continue;
                }

                if Self::is_method_or_class_table(offset, lookup) {
                    saw_rgctx |= Self::is_rgctx_table(offset, lookup);
                    current = basis;
                    continue;
                }

                if saw_rgctx
                    && let Some(pointer) = lookup.and_then(|lookup| lookup.pointer_size())
                    && pointer > 0
                    && offset >= 0
                    && offset % pointer == 0
                    && offset / pointer < 16
                {
                    current = basis;
                    continue;
                }

                return false;
            }

            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() == 1
            {
                let slot = Arc::new(arguments[0].clone());
                current = SemanticDefinitions::deref(&slot, definitions);
                continue;
            }

            return false;
        }

        false
    }

    fn match_load(expression: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() < 2 {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[1])?;
        Some((Arc::new(arguments[0].clone()), offset))
    }

    fn is_method_or_class_table(offset: i64, lookup: Option<&dyn IStaticFieldLookup>) -> bool {
        let Some(lookup) = lookup else {
            return false;
        };
        lookup.method_info_rgctx_data_displacement() == Some(offset)
            || lookup.method_info_klass_displacement() == Some(offset)
            || lookup.class_rgctx_data_displacement() == Some(offset)
            || lookup.static_fields_displacement() == Some(offset)
    }

    fn is_rgctx_table(offset: i64, lookup: Option<&dyn IStaticFieldLookup>) -> bool {
        let Some(lookup) = lookup else {
            return false;
        };
        lookup.method_info_rgctx_data_displacement() == Some(offset)
            || lookup.class_rgctx_data_displacement() == Some(offset)
    }

    fn is_empty_usage(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return false;
        };
        match Self::try_parse_usage_name(name) {
            Some((_assembly, full_name, method_name)) => {
                method_name == "Empty" && Self::is_array_full_name(&full_name)
            }
            None => false,
        }
    }

    fn is_array_type(ty: &TypeKey) -> bool {
        ty.name.as_ref() == "Array"
            && (ty.namespace.as_ref() == "System" || ty.namespace.is_empty())
    }

    fn is_array_full_name(full_name: &str) -> bool {
        full_name == "System.Array" || full_name == "Array" || full_name.ends_with(".Array")
    }

    /// <summary>
    /// BCL 里空数组缓存：<c>EmptyArray&lt;T&gt;.Value</c> 就是
    /// <c>Array.Empty&lt;T&gt;()</c>。<c>EmptyInternalEnumerator&lt;T&gt;.Value</c>
    /// 是空枚举器单例，只有这次值已经被当成 <c>T[]</c> 用时才收——
    /// 那是 MethodInfo 走到了错误的静态字段，源码仍是 Empty。
    /// </summary>
    fn is_empty_array_cache_field(expression: &SemanticExpression, array_value: bool) -> bool {
        let SemanticExpressionKind::Field { key, is_static, .. } = &expression.kind else {
            return false;
        };
        if !*is_static || !Self::is_cache_value_name(&key.name) {
            return false;
        }

        let declaring = key.declaring_type.name.as_ref();
        if Self::contains_cache_name(declaring, "EmptyArray") {
            return true;
        }

        Self::contains_cache_name(declaring, "EmptyInternalEnumerator")
            && (!array_value || ManagedArrayType::is_array(&expression.ty))
    }

    fn peel_casts(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression;
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(operator.as_ref(), "as" | "cast" | "conv") {
                break;
            }
            current = operand.clone();
        }
        current
    }

    /// <summary>
    /// 被调方法<b>声明</b>的第 <paramref name="index"/> 个形参是 <c>X[]</c> 时的 X（开放签名，不代换任何实参）。签名里有类型形参时
    /// metadata 代换不了、整份为空——那一格可能是被共享实现擦成 <c>object[]</c> 的 <c>T[]</c>，不算证明；形参全是具体类型时
    /// <c>params object[]</c> 的空实参就是 <c>Array.Empty&lt;object&gt;()</c>（<c>AndroidJavaObject.Call&lt;T&gt;(string, params object[])</c>）。
    /// </summary>
    fn declared_element(
        call: &SemanticExpression,
        index: usize,
        signatures: Option<&dyn IMethodReturnTypeLookup>,
        scope: bool,
    ) -> Option<TypeKey> {
        let signatures = signatures?;
        let SemanticExpressionKind::Call { method, .. } = &call.kind else {
            return None;
        };
        let method = method.as_ref()?;
        let mut open = method.clone();
        open.generic_arguments = Arc::from(Vec::<TypeKey>::new());
        let mut declaring = open.declaring_type.clone();
        declaring.generic_arguments = Arc::from(Vec::<TypeKey>::new());
        open.declaring_type = declaring;
        let declared = signatures.method_parameter_types(&open)?;
        if index < declared.len() {
            Self::closed(Self::element_of(&declared[index]), scope)
        } else {
            None
        }
    }

    fn try_replace_empty_cache_arguments(
        call: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        signatures: Option<&dyn IMethodReturnTypeLookup>,
        scope: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let (arguments, parameter_types) = match &call.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => (arguments.clone(), parameter_types.clone()),
            _ => return None,
        };
        if arguments.is_empty() {
            return None;
        }

        // 每趟对每次调用的每个实参都走到这里，几乎全都不是空数组：被调签名（metadata 里逐个形参代换）只给候选实参查，
        // 实参表也等真要改时才复制。以前每个实参先查签名，这一趟占了整个导出四成多的临时分配。
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for index in 0..arguments.len() {
            let peeled = Self::peel_casts(Arc::new(arguments[index].clone()));
            let argument = SemanticDefinitions::deref(&peeled, definitions);

            // 实参已经按缓存字段的类型收成了 Array.Empty（自底向上，字段先于外层调用被改写）：T 只是按值的类型猜的，
            // 被调签名证明得出时换成证明过的那个。
            if matches!(
                &argument.kind,
                SemanticExpressionKind::Call {
                    generic_arguments_proven: false,
                    ..
                }
            ) && Self::is_empty_call(&argument)
            {
                let Some(proven) = Self::declared_element(call, index, signatures, scope) else {
                    continue;
                };
                let evidence = argument.evidence.clone();
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = Self::with_call_flags(
                    Self::empty_call(&proven, &evidence),
                    true,
                    InlinedAccessorKind::Getter,
                );
                continue;
            }

            let cache_ty = match &argument.kind {
                SemanticExpressionKind::Field { .. }
                    if Self::is_empty_array_cache_field(&argument, false) =>
                {
                    argument.ty.clone()
                }
                _ => continue,
            };
            let declaring = match &argument.kind {
                SemanticExpressionKind::Field { key, .. } => key.declaring_type.clone(),
                _ => TypeKey::default(),
            };
            let cache_evidence = argument.evidence.clone();

            let from_signature = Self::declared_element(call, index, signatures, scope);
            let parameter = if !parameter_types.is_empty() && index < parameter_types.len() {
                parameter_types[index].clone()
            } else {
                cache_ty
            };
            let element = from_signature
                .clone()
                .or_else(|| Self::closed(Self::element_of(&parameter), scope))
                .or_else(|| Self::closed(Self::element_from_cache_type(&declaring), scope))
                .unwrap_or_else(object_type);
            let builder = builder.get_or_insert_with(|| arguments.to_vec());
            builder[index] = Self::with_call_flags(
                Self::empty_call(&element, &cache_evidence),
                from_signature.is_some(),
                InlinedAccessorKind::Getter,
            );
        }

        let builder = builder?;
        let SemanticExpression { kind, ty, evidence } = (**call).clone();
        let new_kind = match kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                dispatch,
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
                ..
            } => SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments: Arc::from(builder),
                dispatch,
                parameter_types: parameter_types.clone(),
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
            },
            other => other,
        };
        Some(Arc::new(SemanticExpression {
            kind: new_kind,
            ty,
            evidence,
        }))
    }

    fn is_cache_value_name(name: &str) -> bool {
        matches!(
            name,
            "Value" | "value" | "_value" | "s_emptyArray" | "Empty"
        )
    }

    fn contains_cache_name(declaring: &str, token: &str) -> bool {
        declaring.contains(token)
    }

    fn element_from_cache_type(declaring: &TypeKey) -> Option<TypeKey> {
        if declaring.arguments().len() == 1 {
            return Some(declaring.arguments()[0].clone());
        }

        let name = declaring.name.as_ref();
        let open = name.find('<');
        let close = name.rfind('>');
        if let (Some(open), Some(close)) = (open, close)
            && open > 0
            && close > open + 1
        {
            let argument = &name[(open + 1)..close];
            let last = argument.rfind('.');
            return Some(TypeKey::new(
                declaring.assembly.clone(),
                if last.is_some_and(|position| position > 0) {
                    &argument[..last.unwrap()]
                } else {
                    "System"
                },
                if last.is_some_and(|position| position > 0) {
                    &argument[(last.unwrap() + 1)..]
                } else {
                    argument
                },
            ));
        }

        None
    }

    fn element_of(ty: &TypeConstraint) -> Option<TypeKey> {
        if let Some(element) = ManagedArrayType::try_element(ty) {
            return match &element {
                TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
                TypeConstraint::ManagedValue { ty: value, .. } => Some(value.clone()),
                TypeConstraint::Enum { ty: enumerated, .. } => Some(enumerated.clone()),
                _ => ManagedArrayType::key_of(&element),
            };
        }

        if let TypeConstraint::ManagedReference {
            ty: Some(array), ..
        } = ty
            && ManagedArrayType::is_array(ty)
        {
            let mut result = array.clone();
            result.name = Arc::from(array.name.trim_end_matches(['[', ']', ',']).to_string());
            return Some(result);
        }

        None
    }

    /// <summary>
    /// 收成的 <c>Array.Empty&lt;T&gt;()</c>。默认标成内联读：二进制里只是读了一次 <c>EmptyArray&lt;T&gt;.Value</c> 这个静态字段（方法体被内联了），
    /// 与折回的静态取值器同账（<see cref="InlinedAccessorPurity.IsPureStaticLoad"/>）——求值没有副作用，结果没人用就是残渣。
    /// 真调了一次的那条路（<see cref="DirectCall"/>）自己把标记清掉。
    /// </summary>
    fn empty_call(element: &TypeKey, evidence: &EvidenceSet) -> SemanticExpression {
        let array_created = ManagedArrayType::try_create(&TypeConstraint::ManagedReference {
            ty: Some(element.clone()),
            evidence: evidence.clone(),
        });
        let resolved_array_type = match array_created {
            Some(array) if !array.name.is_empty() => array,
            _ => TypeKey {
                assembly: element.assembly.clone(),
                namespace: element.namespace.clone(),
                name: Arc::from(format!("{}[]", element.name)),
                generic_arguments: element.generic_arguments.clone(),
            },
        };
        let mut method = MethodKey::new(array_type(), "Empty");
        method.generic_arity = 1;
        method.generic_arguments = Arc::from(vec![element.clone()]);
        SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(method),
                display_name: Arc::from("Empty"),
                receiver: None,
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                structure_return: None,
                inlined_accessor: InlinedAccessorKind::Getter,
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
            ty: TypeConstraint::ManagedReference {
                ty: Some(resolved_array_type),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }
    }

    fn with_call_flags(
        mut expression: SemanticExpression,
        proven: bool,
        inlined_accessor: InlinedAccessorKind,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::Call {
            generic_arguments_proven,
            inlined_accessor: slot,
            ..
        } = &mut expression.kind
        {
            *generic_arguments_proven = proven;
            *slot = inlined_accessor;
        }
        expression
    }

    /// C# `SharedGenericUseFolding.UsageInstantiationArgument` 的本地镜像（见文件头 NOTE）。
    fn usage_instantiation_argument(usage: &Arc<SemanticExpression>) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { usage_method, .. } = &usage.kind else {
            return None;
        };
        if let Some(method) = usage_method {
            return Self::call_instantiation_argument(method);
        }
        if let TypeConstraint::ManagedReference {
            ty: Some(legacy), ..
        } = &usage.ty
        {
            return Some(legacy.clone());
        }
        None
    }

    /// C# `SharedGenericUseFolding.CallInstantiationArgument` 的本地镜像。
    fn call_instantiation_argument(method: &MethodKey) -> Option<TypeKey> {
        if method.generic_arguments.len() == 1 {
            let argument = &method.generic_arguments[0];
            if let Some(witness) = SharedGenericUseFolding::concrete_witness(Some(argument)) {
                return Some(witness);
            }
            if SharedGenericUseFolding::is_type_parameter(argument) {
                return Some(argument.clone());
            }
        }
        None
    }

    /// C# `FactDbVirtualDispatchResolver.TryParseUsageName` 的本地镜像（在
    /// `method_info_call_folding.rs` / `semantic_call_names.rs` 同源）。
    fn try_parse_usage_name(name: &str) -> Option<(String, String, String)> {
        // Delegates to the canonical frontend port (see khymics-frontend).
        khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_usage_name(name)
    }
}
