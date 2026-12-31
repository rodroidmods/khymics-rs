//! Port of `Khymics.Decompiler/Semantics/DisplayClassLambdaFolding.StructClosures.cs`
//! (partial sibling of `display_class_lambda_folding.rs`).
//!
//! 已落地：`ApplyStructClosuresOfStateMachine`（31–95）、`PrepareStructClosures`
//! （101–309）、`ForwardStructClosureCopies`（318–445）、
//! `NormalizeSingleFieldStructClosureReads`（454–644）、`ScanStructClosureBody`、
//! `RootStructClosureField`、`ImmutableCapture`、`OnlyStructClosureUses`、
//! `IsStructClosureBookkeeping` / `AddressOf`、`TryScalarizeStructParameter` /
//! `TryScalarizeForwardedNestedLocalFunctions`、`WithoutStatements`、
//! `RewriteStructClosureHosts`（1039–1099）。
//!
//! `ApplyCore` 与 `TryBuildLocalFunction`（`DisplayClassLambdaFolding.cs`
//! 96 / 764）在 central-file (`display_class_lambda_folding.rs`) 落地，本文件
//! 的调用点走同一 impl 的 central 方法；central 的下游 `ApplyOnce` /
//! `TryBuildLambda` 同样已落地（直线与块图两条代换链）。
//! NOTE(port): 用到的小助手（`NextScalarLocalId`、`RootParameter`、
//! `ByRefArguments`、`MethodUsage`、`TryCapture`、`IsThis`、`TraceClosure`、
//! `IsLocalFunctionDeclaration`）定义在 Scalarize partial 的同一 impl 上
//! （见该文件头 NOTE）。

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::compiler_generated_names::CompilerGeneratedNames;
use super::display_class_lambda_folding::{
    DisplayClassLambdaFolding, DisplayClassLambdaFoldingResult,
};
use super::semantic_constants::SemanticConstants;
use super::semantic_dump::SemanticDump;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IClosureMethodResolver;
use super::semantic_substitution::SemanticSubstitution;

/// 结构体闭包：局部、其形参下标、字段名 → 表达式。
#[derive(Clone, Debug)]
pub struct StructClosure {
    pub local: i32,
    pub parameter: i32,
    pub fields: IndexMap<Arc<str>, SemanticExpression>,
}

impl DisplayClassLambdaFolding {
    /// <summary>
    /// 迭代器 / async 方法里的结构体闭包要跨 yield 活着，Roslyn 把它提升成状态机的字段（<c>this.&lt;&gt;8__1</c>），调用局部函数时交出这个字段的地址。
    /// 状态机折回宿主之后提升的字段就是局部变量：先把它当成局部，走同一条结构体闭包的路；局部函数没全部建出来时（实例还在），整趟不算，按原样重做。
    /// </summary>
    pub fn apply_struct_closures_of_state_machine(
        method: &SemanticMethod,
        closures: &dyn IClosureMethodResolver,
    ) -> Option<DisplayClassLambdaFoldingResult> {
        if !Self::is_state_machine_name(Some(&method.method.declaring_type.name)) {
            return None;
        }

        let next_id = RefCell::new(Self::next_scalar_local_id(method));
        let fresh: RefCell<IndexMap<FieldKey, SemanticExpression>> = RefCell::new(IndexMap::new());
        let localized = SemanticExpressionMap::map_method(method, &|expression| {
            let (key, ty) = match &expression.kind {
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } if matches!(
                    &receiver.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) && matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if Self::is_display_class_name(Some(&ty.name))) =>
                {
                    (key.clone(), expression.ty.clone())
                }
                _ => return expression,
            };

            let mut fresh = fresh.borrow_mut();
            if let Some(local) = fresh.get(&key) {
                return Arc::new(local.clone());
            }
            let mut next = next_id.borrow_mut();
            let local = SemanticExpression::local(*next, None, ty, expression.evidence.clone());
            *next += 1;
            fresh.insert(key, local.clone());
            Arc::new(local)
        });
        let fresh = fresh.into_inner();
        if fresh.is_empty() {
            return None;
        }

        // 这颗值抄进寄存器又没人读（`x1 = this.<>8__1`，按地址传的时候算出来的）：不是用处。
        let ids: HashSet<i32> = fresh
            .values()
            .filter_map(|local| match &local.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let mut read: IndexMap<i32, i32> = IndexMap::new();
        for block in &localized.blocks {
            for statement in block.statements.iter() {
                SemanticSubstitution::count_uses_statement(statement, &mut read);
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &localized.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| {
                    !(matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if !read.contains_key(id))
                            && matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if ids.contains(id))))
                })
                .cloned()
                .collect();
            if kept.len() != block.statements.len() {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        kept,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let result = Self::apply_core(
            if rewritten.is_empty() {
                localized
            } else {
                SemanticReachability::keep_reachable(&localized, &rewritten)
            },
            closures,
        );
        let still_used = result
            .method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if ids.contains(id))
            });
        if still_used { None } else { Some(result) }
    }

    /// <summary>
    /// 找出外层里的结构体闭包、先把用到它们的局部函数建好（成功的放进 <paramref name="declarations"/>），返回成功的局部函数键 → 闭包。
    /// 外层本身在 <see cref="RewriteStructClosureHosts"/> 里改。
    /// </summary>
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_struct_closures(
        method: &SemanticMethod,
        enclosing: &TypeKey,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        closures: &dyn IClosureMethodResolver,
        display_locals: &mut HashSet<i32>,
        declarations: &mut IndexMap<MethodKey, (String, SemanticExpression, TypeConstraint)>,
    ) -> IndexMap<MethodKey, StructClosure> {
        let mut accepted: IndexMap<MethodKey, StructClosure> = IndexMap::new();
        let statements: Vec<SemanticStatement> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .cloned()
            .collect();
        let mut sites: IndexMap<i32, IndexMap<MethodKey, (i32, SemanticExpression)>> =
            IndexMap::new();
        let mut conflicting: HashSet<i32> = HashSet::new();
        for statement in &statements {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let Some(key) = (match &expression.kind {
                    SemanticExpressionKind::Call {
                        method: Some(key), ..
                    } => Some(key.clone()),
                    _ => None,
                }) else {
                    continue;
                };
                if Self::local_function_name(Some(&key.name)).is_none() {
                    continue;
                }
                let SemanticExpressionKind::Call { arguments, .. } = &expression.kind else {
                    continue;
                };
                for (index, argument) in arguments.iter().enumerate() {
                    let (local_id, display) = match &argument.kind {
                        SemanticExpressionKind::Local { id, .. } => (
                            *id,
                            matches!(&argument.ty, TypeConstraint::ManagedValue { ty, .. }
                                if Self::is_display_class_name(Some(&ty.name))),
                        ),
                        _ => continue,
                    };
                    if !display {
                        continue;
                    }
                    let keys = sites.entry(local_id).or_default();
                    if let Some(seen) = keys.get(&key)
                        && seen.0 != index as i32
                    {
                        conflicting.insert(local_id);
                    }
                    keys.insert(key.clone(), (index as i32, expression.as_ref().clone()));
                }
            }
        }

        if sites.is_empty() {
            return accepted;
        }

        let assigned_parameters = Self::assigned_parameters_of(method);

        let mut next_id = Self::next_scalar_local_id(method);
        for (id, keys) in &sites {
            let id = *id;
            let (only_uses, blocking) = Self::only_struct_closure_uses(&statements, id, keys);
            if conflicting.contains(&id) || !only_uses {
                Self::trace_closure(&format!(
                    "结构体闭包 #{id} 在外层还有别的用处，不展开：{}",
                    blocking
                        .as_ref()
                        .map(|stmt| SemanticDump::statement(stmt))
                        .unwrap_or_default()
                ));
                continue;
            }

            // 字段：外层写进去的值（连同所在块与位置），与外层/每个局部函数体里经该结构体闭包的全部读写与变异。
            let mut host_writes: IndexMap<Arc<str>, Vec<(i32, i32, SemanticExpression)>> =
                IndexMap::new();
            let mut types: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
            let mut body_writes: HashSet<String> = HashSet::new();
            for block in &method.blocks {
                for (position, statement) in block.statements.iter().enumerate() {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Field {
                            key,
                            receiver: Some(receiver),
                            ..
                        } = &target.kind
                        && matches!(&receiver.kind, SemanticExpressionKind::Local { id: owner, .. } if *owner == id)
                    {
                        host_writes.entry(key.name.clone()).or_default().push((
                            block.id,
                            position as i32,
                            value.as_ref().clone(),
                        ));
                    } else if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && let Some(nested_host_field) =
                            Self::root_struct_closure_field(target, Some(id), None)
                    {
                        // 例如 `closure.vec.x = 1;` 或 `closure.<>4__this.x = 1;`：属于外层对该字段的变异！
                        body_writes.insert(nested_host_field.to_string());
                    }

                    // 外层将 `closure.x` 以 ref/out、AddressOf 或值类型变异方法接收者传出：不能当 ImmutableCapture 转发！
                    for by_ref_arg in Self::by_ref_arguments(statement) {
                        if let Some(by_ref_field) =
                            Self::root_struct_closure_field(&by_ref_arg, Some(id), None)
                        {
                            body_writes.insert(by_ref_field.to_string());
                        }
                    }

                    for expr in SemanticExpressionWalk::all_statement(statement) {
                        if let SemanticExpressionKind::Field {
                            key,
                            receiver: Some(receiver),
                            ..
                        } = &expr.kind
                            && matches!(&receiver.kind, SemanticExpressionKind::Local { id: recv_id, .. } if *recv_id == id)
                        {
                            types
                                .entry(key.name.clone())
                                .or_insert_with(|| expr.as_ref().clone());
                        } else if let SemanticExpressionKind::AddressOf { target } = &expr.kind
                            && let Some(addr_field) =
                                Self::root_struct_closure_field(target, Some(id), None)
                        {
                            body_writes.insert(addr_field.to_string());
                        } else if let SemanticExpressionKind::Call {
                            receiver: Some(recv),
                            ..
                        } = &expr.kind
                            && matches!(recv.ty, TypeConstraint::ManagedValue { .. })
                            && let Some(mut_field) =
                                Self::root_struct_closure_field(recv, Some(id), None)
                        {
                            body_writes.insert(mut_field.to_string());
                        }
                    }
                }
            }

            let mut resolved = true;
            for (key, (index, _)) in keys {
                let usage = Self::method_usage(key);
                let Some(closure) = closures.resolve_closure(&usage, enclosing) else {
                    resolved = false;
                    break;
                };
                let closure_statements: Vec<SemanticStatement> = closure
                    .blocks
                    .iter()
                    .flat_map(|block| block.statements.iter())
                    .cloned()
                    .collect();
                Self::scan_struct_closure_body(
                    closure_statements.iter(),
                    *index,
                    &mut body_writes,
                    &mut types,
                );
            }

            if !resolved {
                continue;
            }

            let mut map: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
            let first_id = next_id;
            for (name, field) in &types {
                let user_name = CompilerGeneratedNames::user_capture_name(Some(name));
                let forwarded = if body_writes.contains(name.as_ref()) {
                    None
                } else {
                    Self::immutable_capture(host_writes.get(name.as_ref()), &assigned_parameters)
                };
                let value = match forwarded {
                    Some(value) => value,
                    None => {
                        let local = SemanticExpression::local(
                            next_id,
                            Some(Arc::from(user_name.unwrap_or_else(|| name.to_string()))),
                            field.ty.clone(),
                            field.evidence.clone(),
                        );
                        next_id += 1;
                        local
                    }
                };
                map.insert(name.clone(), value);
            }

            let mut built: IndexMap<MethodKey, (String, SemanticExpression, TypeConstraint)> =
                IndexMap::new();
            for (key, (index, sample)) in keys {
                let closure_struct = StructClosure {
                    local: id,
                    parameter: *index,
                    fields: map.clone(),
                };
                let built_one = Self::local_function_name(Some(&key.name)).and_then(|name| {
                    Self::try_build_local_function(
                        sample,
                        &name,
                        enclosing,
                        assignments,
                        enclosing_locals,
                        enclosing_values,
                        captures,
                        closures,
                        display_locals,
                        Some(&closure_struct),
                    )
                    .map(|(body, return_type)| (name, body, return_type))
                });
                match built_one {
                    Some(declaration) => {
                        built.insert(key.clone(), declaration);
                    }
                    None => {
                        built.clear();
                        break;
                    }
                }
            }

            if built.len() != keys.len() {
                next_id = first_id;
                Self::trace_closure(&format!("结构体闭包 #{id} 的局部函数建不出来，不展开"));
                continue;
            }

            for (key, declaration) in built {
                declarations.insert(key.clone(), declaration);
                accepted.insert(
                    key.clone(),
                    StructClosure {
                        local: id,
                        parameter: keys[&key].0,
                        fields: map.clone(),
                    },
                );
            }
        }

        accepted
    }

    /// <summary>
    /// 外层里结构体闭包的整份拷贝：<c>copy = closure; …; x = copy.floors;</c>（GameCamera.PushOutOfColliders）。二进制里是调用之后
    /// 从闭包栈槽读出偏移 0 的那个字段放进 callee-saved 寄存器、几块之后才用；访存那边把这次 ldr 定成了读整个结构体，
    /// 用处成了取字段，要到后面的字段前推才收掉——那时闭包早已折过。拷贝只有这一次定义、别处只当字段读的接收者时，
    /// 在拷贝处只读出用到的那几个字段（<c>t = closure.floors</c>），后面的 <c>copy.floors</c> 读 <c>t</c>：值就是拷贝那一刻的字段，
    /// 不用管中间有没有写闭包。
    /// </summary>
    pub(crate) fn forward_struct_closure_copies(method: SemanticMethod) -> SemanticMethod {
        let statements: Vec<SemanticStatement> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .cloned()
            .collect();
        let mut closures_passed: HashSet<i32> = HashSet::new();
        for statement in &statements {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Call {
                    method: Some(key),
                    arguments,
                    ..
                } = &expression.kind
                    && Self::local_function_name(Some(&key.name)).is_some()
                {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && matches!(&argument.ty, TypeConstraint::ManagedValue { ty, .. }
                                if Self::is_display_class_name(Some(&ty.name)))
                        {
                            closures_passed.insert(*id);
                        }
                    }
                }
            }
        }
        if closures_passed.is_empty() {
            return method;
        }

        // 定义按 (BlockId, StmtIndex) 记录拷贝语句位置（C# 用引用相等）。
        let mut definitions: IndexMap<i32, Vec<((i32, i32), SemanticStatement)>> = IndexMap::new();
        let mut occurrences: IndexMap<i32, i32> = IndexMap::new();
        let mut as_receiver: IndexMap<i32, i32> = IndexMap::new();
        let mut field_writes: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for (position, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    definitions
                        .entry(*id)
                        .or_default()
                        .push(((block.id, position as i32), statement.clone()));
                }

                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } = &target.kind
                    && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                {
                    field_writes.insert(*id);
                }

                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        *occurrences.entry(*id).or_insert(0) += 1;
                    } else if let SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } = &expression.kind
                        && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                    {
                        *as_receiver.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }

        // 拷贝 → 它被读到的字段（按首次出现的顺序）。
        let mut copies: IndexMap<i32, ((i32, i32), SemanticStatement, Vec<SemanticExpression>)> =
            IndexMap::new();
        for (id, defined) in &definitions {
            if defined.len() != 1 {
                continue;
            }
            let (location, copy) = &defined[0];
            let source_id = match &copy.kind {
                SemanticStatementKind::Assign { value, .. } => match &value.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => continue,
                },
                _ => continue,
            };
            if !closures_passed.contains(&source_id)
                || source_id == *id
                || field_writes.contains(id)
                || occurrences.get(id).copied().unwrap_or(0)
                    != 1 + as_receiver.get(id).copied().unwrap_or(0)
            {
                continue;
            }

            let mut fields: Vec<SemanticExpression> = Vec::new();
            for statement in &statements {
                for field in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        ..
                    } = &field.kind
                        && matches!(&receiver.kind, SemanticExpressionKind::Local { id: owner, .. } if owner == id)
                        && !fields.iter().any(|seen| {
                            matches!(&seen.kind, SemanticExpressionKind::Field { key: seen_key, .. } if seen_key == key)
                        })
                    {
                        fields.push(field.as_ref().clone());
                    }
                }
            }

            if !fields.is_empty() {
                copies.insert(*id, (*location, copy.clone(), fields));
            }
        }

        if copies.is_empty() {
            return method;
        }

        let mut next_id = Self::next_scalar_local_id(&method);
        let mut scalars: IndexMap<(i32, FieldKey), SemanticExpression> = IndexMap::new();
        for (id, (_, _, fields)) in &copies {
            for field in fields {
                let key = match &field.kind {
                    SemanticExpressionKind::Field { key, .. } => key.clone(),
                    _ => continue,
                };
                let local = SemanticExpression::local(
                    next_id,
                    None,
                    field.ty.clone(),
                    field.evidence.clone(),
                );
                next_id += 1;
                scalars.insert((*id, key), local);
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut next: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (position, statement) in block.statements.iter().enumerate() {
                let copy_hit = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. })
                            && matches!(&value.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let target_id = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        copies
                            .get(&target_id)
                            .filter(|(location, _, _)| *location == (block.id, position as i32))
                            .map(|(_, _, fields)| {
                                (target_id, value.as_ref().clone(), fields.clone())
                            })
                    }
                    _ => None,
                };
                if let Some((target_id, source, fields)) = copy_hit {
                    for field in &fields {
                        let (key, is_static) = match &field.kind {
                            SemanticExpressionKind::Field { key, is_static, .. } => {
                                (key.clone(), *is_static)
                            }
                            _ => continue,
                        };
                        let scalar = scalars[&(target_id, key.clone())].clone();
                        let field_read = SemanticExpression {
                            kind: SemanticExpressionKind::Field {
                                key,
                                receiver: Some(Arc::new(source.clone())),
                                is_static,
                            },
                            ty: field.ty.clone(),
                            evidence: field.evidence.clone(),
                        };
                        next.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(scalar),
                                value: Arc::new(field_read),
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    changed = true;
                    continue;
                }

                let mapped = SemanticExpressionMap::map_statement(statement, &|expression| {
                    if let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        ..
                    } = &expression.kind
                        && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                        && let Some(scalar) = scalars.get(&(*id, key.clone()))
                    {
                        return Arc::new(scalar.clone());
                    }
                    expression
                });
                changed |= mapped != *statement;
                next.push(mapped);
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        next,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        Self::trace_closure(&format!(
            "结构体闭包的整份拷贝拆成了 {} 个字段读",
            scalars.len()
        ));
        SemanticReachability::keep_reachable(&method, &rewritten)
    }

    /// <summary>
    /// 单字段结构体闭包（例如 <c>struct __c__DisplayClass0_0 { public Foo x; }</c>）按 ECMA-335 布局只有偏移 0 上一个字段：
    /// 帧恢复遇到从同一栈槽直接读出的 8 字节指针/标量时常直接定成整颗结构体局部，导致把该字段传给普通方法/构造器时写成
    /// <c>new Bar(display)</c> 或 <c>Baz((Foo)(object)display)</c>，进而触发 <see cref="OnlyStructClosureUses"/> 否决标量展开。
    /// 若某个结构体闭包局部在本方法里只访问过唯一一个标量/引用字段 <c>f</c>，则把除局部函数闭包实参位和结构体自身簿记外
    /// 对该局部的值读取统一还原为 <c>display.f</c>。
    /// </summary>
    pub(crate) fn normalize_single_field_struct_closure_reads(
        method: SemanticMethod,
    ) -> SemanticMethod {
        let statements: Vec<SemanticStatement> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .cloned()
            .collect();
        let mut passed_sites: IndexMap<i32, HashSet<(MethodKey, i32)>> = IndexMap::new();
        for statement in &statements {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::Call {
                    method: Some(key),
                    arguments,
                    ..
                } = &expression.kind
                else {
                    continue;
                };
                if Self::local_function_name(Some(&key.name)).is_none() {
                    continue;
                }
                for (index, argument) in arguments.iter().enumerate() {
                    if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                        && matches!(&argument.ty, TypeConstraint::ManagedValue { ty, .. }
                            if Self::is_display_class_name(Some(&ty.name)))
                    {
                        passed_sites
                            .entry(*id)
                            .or_default()
                            .insert((key.clone(), index as i32));
                    }
                }
            }
        }

        if passed_sites.is_empty() {
            return method;
        }

        let mut single_field: IndexMap<i32, SemanticExpression> = IndexMap::new();
        for id in passed_sites.keys() {
            let mut seen_field: Option<SemanticExpression> = None;
            let mut multiple = false;
            for statement in &statements {
                for field in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        ..
                    } = &field.kind
                    else {
                        continue;
                    };
                    if matches!(&receiver.kind, SemanticExpressionKind::Local { id: owner, .. } if owner == id)
                    {
                        match &seen_field {
                            None => seen_field = Some(field.as_ref().clone()),
                            Some(seen) => {
                                let seen_name = match &seen.kind {
                                    SemanticExpressionKind::Field { key, .. } => key.name.clone(),
                                    _ => unreachable!(),
                                };
                                if seen_name.as_ref() != key.name.as_ref() {
                                    multiple = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if multiple {
                    break;
                }
            }

            if !multiple
                && let Some(seen) = &seen_field
                && matches!(
                    seen.ty,
                    TypeConstraint::ManagedReference { .. }
                        | TypeConstraint::Integer { .. }
                        | TypeConstraint::Float { .. }
                        | TypeConstraint::Enum { .. }
                )
            {
                single_field.insert(*id, seen.clone());
            }
        }

        if single_field.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut next: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if single_field
                    .keys()
                    .any(|id| Self::is_struct_closure_bookkeeping(statement, *id))
                {
                    next.push(statement.clone());
                    continue;
                }

                let mapped = match &statement.kind {
                    SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if single_field.contains_key(id)) => {
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: Arc::new(Self::rewrite_single_field_expr(
                                    value,
                                    false,
                                    &single_field,
                                    &passed_sites,
                                )),
                            },
                            evidence: statement.evidence.clone(),
                        }
                    }
                    SemanticStatementKind::Assign { target, value } => SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(Self::rewrite_single_field_expr(
                                target,
                                false,
                                &single_field,
                                &passed_sites,
                            )),
                            value: Arc::new(Self::rewrite_single_field_expr(
                                value,
                                false,
                                &single_field,
                                &passed_sites,
                            )),
                        },
                        evidence: statement.evidence.clone(),
                    },
                    SemanticStatementKind::Expression { value } => SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: Arc::new(Self::rewrite_single_field_expr(
                                value,
                                false,
                                &single_field,
                                &passed_sites,
                            )),
                        },
                        evidence: statement.evidence.clone(),
                    },
                    SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(Arc::new(Self::rewrite_single_field_expr(
                                value,
                                false,
                                &single_field,
                                &passed_sites,
                            ))),
                        },
                        evidence: statement.evidence.clone(),
                    },
                    SemanticStatementKind::Throw {
                        value,
                        runtime_raised,
                        is_rethrow,
                    } => SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: Arc::new(Self::rewrite_single_field_expr(
                                value,
                                false,
                                &single_field,
                                &passed_sites,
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
                            condition: Arc::new(Self::rewrite_single_field_expr(
                                condition,
                                false,
                                &single_field,
                                &passed_sites,
                            )),
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    },
                    _ => statement.clone(),
                };
                changed |= mapped != *statement;
                next.push(mapped);
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        next,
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

    /// C# `NormalizeSingleFieldStructClosureReads` 里的本地 `RewriteExpr`（514–602）。
    fn rewrite_single_field_expr(
        expr: &SemanticExpression,
        in_struct_closure_receiver: bool,
        single_field: &IndexMap<i32, SemanticExpression>,
        passed_sites: &IndexMap<i32, HashSet<(MethodKey, i32)>>,
    ) -> SemanticExpression {
        match &expr.kind {
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let is_closure_rec = receiver.as_ref().is_some_and(|rec| {
                    matches!(&rec.kind, SemanticExpressionKind::Local { id, .. } if single_field.contains_key(id))
                });
                match receiver {
                    Some(rec) => SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: Some(Arc::new(Self::rewrite_single_field_expr(
                                rec,
                                is_closure_rec,
                                single_field,
                                passed_sites,
                            ))),
                            is_static: *is_static,
                        },
                        ty: expr.ty.clone(),
                        evidence: expr.evidence.clone(),
                    },
                    None => expr.clone(),
                }
            }
            SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                ..
            } => {
                let next_rec = receiver.as_ref().map(|r| {
                    Arc::new(Self::rewrite_single_field_expr(
                        r,
                        false,
                        single_field,
                        passed_sites,
                    ))
                });
                let mut changed_args = false;
                let mut next_args: Vec<SemanticExpression> = Vec::new();
                for (i, arg) in arguments.iter().enumerate() {
                    let is_closure_arg = method.as_ref().is_some_and(|mkey| {
                        matches!(&arg.kind, SemanticExpressionKind::Local { id, .. }
                            if passed_sites.get(id).is_some_and(|site_set| site_set.contains(&(mkey.clone(), i as i32))))
                    });
                    let mapped_arg = if is_closure_arg {
                        arg.clone()
                    } else {
                        Self::rewrite_single_field_expr(arg, false, single_field, passed_sites)
                    };
                    changed_args |= mapped_arg != *arg;
                    next_args.push(mapped_arg);
                }
                let rec_unchanged = match (&next_rec, receiver) {
                    (None, None) => true,
                    (Some(next), Some(orig)) => {
                        Arc::ptr_eq(next, orig) || next.as_ref() == orig.as_ref()
                    }
                    _ => false,
                };
                if !changed_args && rec_unchanged {
                    expr.clone()
                } else {
                    rebuilt_call(expr, next_rec, Arc::from(next_args))
                }
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let next_args: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|a| Self::rewrite_single_field_expr(a, false, single_field, passed_sites))
                    .collect();
                if next_args.as_slice() == &arguments[..] {
                    expr.clone()
                } else {
                    SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: Arc::from(next_args),
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expr.ty.clone(),
                        evidence: expr.evidence.clone(),
                    }
                }
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "cast" => {
                let mapped_inner =
                    Self::rewrite_single_field_expr(operand, false, single_field, passed_sites);
                if &mapped_inner != operand.as_ref()
                    && matches!(mapped_inner.kind, SemanticExpressionKind::Field { .. })
                    && expr.ty == mapped_inner.ty
                {
                    return mapped_inner;
                }
                if &mapped_inner == operand.as_ref() {
                    expr.clone()
                } else {
                    SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: Arc::new(mapped_inner),
                        },
                        ty: expr.ty.clone(),
                        evidence: expr.evidence.clone(),
                    }
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let mapped_inner =
                    Self::rewrite_single_field_expr(operand, false, single_field, passed_sites);
                if &mapped_inner == operand.as_ref() {
                    expr.clone()
                } else {
                    SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: Arc::new(mapped_inner),
                        },
                        ty: expr.ty.clone(),
                        evidence: expr.evidence.clone(),
                    }
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left =
                    Self::rewrite_single_field_expr(left, false, single_field, passed_sites);
                let new_right =
                    Self::rewrite_single_field_expr(right, false, single_field, passed_sites);
                if &new_left == left.as_ref() && &new_right == right.as_ref() {
                    expr.clone()
                } else {
                    SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: Arc::new(new_left),
                            right: Arc::new(new_right),
                        },
                        ty: expr.ty.clone(),
                        evidence: expr.evidence.clone(),
                    }
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let arr = Self::rewrite_single_field_expr(array, false, single_field, passed_sites);
                let idx = Self::rewrite_single_field_expr(index, false, single_field, passed_sites);
                let sec = second
                    .as_ref()
                    .map(|s| Self::rewrite_single_field_expr(s, false, single_field, passed_sites));
                let sec_unchanged = match (&sec, second) {
                    (None, None) => true,
                    (Some(s), Some(orig)) => s == orig.as_ref(),
                    _ => false,
                };
                if &arr == array.as_ref() && &idx == index.as_ref() && sec_unchanged {
                    expr.clone()
                } else {
                    SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: Arc::new(arr),
                            index: Arc::new(idx),
                            second: sec.map(Arc::new),
                            extra_indices: extra_indices.clone(),
                        },
                        ty: expr.ty.clone(),
                        evidence: expr.evidence.clone(),
                    }
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } => {
                let next_args: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|a| Self::rewrite_single_field_expr(a, false, single_field, passed_sites))
                    .collect();
                if next_args.as_slice() == &arguments[..] {
                    expr.clone()
                } else {
                    SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: Arc::from(next_args),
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
                        ty: expr.ty.clone(),
                        evidence: expr.evidence.clone(),
                    }
                }
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let mapped =
                    Self::rewrite_single_field_expr(inner, false, single_field, passed_sites);
                if &mapped == inner.as_ref() {
                    expr.clone()
                } else {
                    SemanticExpression {
                        kind: SemanticExpressionKind::Await {
                            expression: Arc::new(mapped),
                        },
                        ty: expr.ty.clone(),
                        evidence: expr.evidence.clone(),
                    }
                }
            }
            SemanticExpressionKind::Local { id, .. }
                if !in_struct_closure_receiver && single_field.contains_key(id) =>
            {
                let template = single_field[id].clone();
                let (key, is_static) = match &template.kind {
                    SemanticExpressionKind::Field { key, is_static, .. } => {
                        (key.clone(), *is_static)
                    }
                    _ => unreachable!(),
                };
                SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key,
                        receiver: Some(Arc::new(expr.clone())),
                        is_static,
                    },
                    ty: template.ty.clone(),
                    evidence: expr.evidence.clone(),
                }
            }
            _ => expr.clone(),
        }
    }

    fn scan_struct_closure_body<'a>(
        statements: impl IntoIterator<Item = &'a SemanticStatement>,
        param_index: i32,
        body_writes: &mut HashSet<String>,
        types: &mut IndexMap<Arc<str>, SemanticExpression>,
    ) {
        for statement in statements {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let Some(written_field) =
                    Self::root_struct_closure_field(target, None, Some(param_index))
            {
                body_writes.insert(written_field.to_string());
            }

            for by_ref_arg in Self::by_ref_arguments(statement) {
                if let Some(by_ref_field) =
                    Self::root_struct_closure_field(&by_ref_arg, None, Some(param_index))
                {
                    body_writes.insert(by_ref_field.to_string());
                }
            }

            for expr in SemanticExpressionWalk::all_statement(statement) {
                match &expr.kind {
                    SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        ..
                    } if matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index == param_index) =>
                    {
                        types
                            .entry(key.name.clone())
                            .or_insert_with(|| expr.as_ref().clone());
                    }
                    SemanticExpressionKind::AddressOf { target }
                        if Self::root_struct_closure_field(target, None, Some(param_index))
                            .is_some() =>
                    {
                        if let Some(addr_field) =
                            Self::root_struct_closure_field(target, None, Some(param_index))
                        {
                            body_writes.insert(addr_field.to_string());
                        }
                    }
                    SemanticExpressionKind::Call {
                        receiver: Some(recv),
                        ..
                    } if matches!(recv.ty, TypeConstraint::ManagedValue { .. })
                        && Self::root_struct_closure_field(recv, None, Some(param_index))
                            .is_some() =>
                    {
                        if let Some(mut_field) =
                            Self::root_struct_closure_field(recv, None, Some(param_index))
                        {
                            body_writes.insert(mut_field.to_string());
                        }
                    }
                    SemanticExpressionKind::Lambda { .. } => {
                        Self::scan_struct_closure_body(
                            expr.body_statements(),
                            param_index,
                            body_writes,
                            types,
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    /// <summary>
    /// 剥离嵌套值类型字段链（如 <c>closure.vec.x</c> / <c>closure.&lt;&gt;4__this.x</c>），返回直接落在结构体闭包上的字段名；
    /// 若经引用类型字段再写其成员（如 <c>closure.obj.prop = v</c>），则闭包字段本身未被变异，返回 null。
    /// </summary>
    fn root_struct_closure_field(
        expression: &SemanticExpression,
        local_id: Option<i32>,
        param_index: Option<i32>,
    ) -> Option<Arc<str>> {
        let mut chain: Vec<&SemanticExpression> = Vec::new();
        let mut current = expression;
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &current.kind
        {
            chain.push(current);
            current = receiver;
        }

        if chain.is_empty() {
            return None;
        }

        let root_matches = (local_id.is_some_and(|lid| {
            matches!(&current.kind, SemanticExpressionKind::Local { id, .. } if *id == lid)
        })) || (param_index.is_some_and(|pid| {
            matches!(&current.kind, SemanticExpressionKind::Parameter { index, .. } if *index == pid)
        }));
        if !root_matches {
            return None;
        }

        let direct_field = chain[chain.len() - 1];
        if chain.len() >= 2 && matches!(direct_field.ty, TypeConstraint::ManagedReference { .. }) {
            return None;
        }

        match &direct_field.kind {
            SemanticExpressionKind::Field { key, .. } => Some(key.name.clone()),
            _ => None,
        }
    }

    /// <summary>
    /// 外层写进这个字段的都是同一个不会变的值——<c>this</c>，或从没被改写过的形参（Roslyn 把捕获的形参抄进闭包：
    /// <c>closure.from = from</c>）——时就是那个值本身，捕获不必另开局部。结构体闭包整颗清零，同一块里先于它的清零写
    /// （<c>closure.&lt;&gt;4__this = 0; closure.&lt;&gt;4__this = this</c>）不算另一个值。体里也写过的字段不在此列（调用方判）。
    /// </summary>
    fn immutable_capture(
        writes: Option<&Vec<(i32, i32, SemanticExpression)>>,
        assigned_parameters: &HashSet<i32>,
    ) -> Option<SemanticExpression> {
        fn immutable(value: &SemanticExpression, assigned: &HashSet<i32>) -> bool {
            DisplayClassLambdaFolding::is_this(value)
                || matches!(&value.kind, SemanticExpressionKind::Parameter { index, .. }
                    if *index >= 0 && !assigned.contains(index))
        }
        fn zero(value: &SemanticExpression) -> bool {
            matches!(value.kind, SemanticExpressionKind::Constant { .. })
                && SemanticConstants::try_int64(value) == Some(0)
        }
        let writes = writes?;
        let real = writes.iter().find(|write| !zero(&write.2))?;
        let first = &real.2;
        if !immutable(first, assigned_parameters) {
            return None;
        }

        for write in writes {
            let same = if Self::is_this(first) {
                Self::is_this(&write.2)
            } else {
                let first_index = match &first.kind {
                    SemanticExpressionKind::Parameter { index, .. } => Some(*index),
                    _ => None,
                };
                matches!(&write.2.kind, SemanticExpressionKind::Parameter { index, .. }
                    if Some(*index) == first_index)
            };
            let initializes = zero(&write.2) && write.0 == real.0 && write.1 < real.1;
            if !same && !initializes {
                return None;
            }
        }

        Some(first.clone())
    }

    /// <summary>外层里这个局部只出现在字段读写、零值初始化、写屏障与它的地址、局部函数调用的那一位实参上。</summary>
    fn only_struct_closure_uses(
        statements: &[SemanticStatement],
        id: i32,
        keys: &IndexMap<MethodKey, (i32, SemanticExpression)>,
    ) -> (bool, Option<SemanticStatement>) {
        for statement in statements {
            if Self::is_struct_closure_bookkeeping(statement, id) {
                continue;
            }

            let masked = SemanticExpressionMap::map_statement(statement, &|expression| {
                match &expression.kind {
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } if matches!(&receiver.kind, SemanticExpressionKind::Local { id: owner, .. } if *owner == id) =>
                    {
                        Arc::new(zero_constant(expression.ty.clone(), expression.evidence.clone()))
                    }
                    SemanticExpressionKind::Call {
                        method: Some(key),
                        arguments,
                        ..
                    } if keys.get(key).is_some_and(|site| {
                        site.0 >= 0
                            && (site.0 as usize) < arguments.len()
                            && matches!(&arguments[site.0 as usize].kind, SemanticExpressionKind::Local { id: passed, .. } if *passed == id)
                    }) =>
                    {
                        let site = keys[key].0 as usize;
                        let mut next_args: Vec<SemanticExpression> =
                            arguments.iter().cloned().collect();
                        next_args[site] = zero_constant(
                            arguments[site].ty.clone(),
                            expression.evidence.clone(),
                        );
                        // rebuilt_call 的 receiver=None 表示接收者不变。
                        Arc::new(rebuilt_call(
                            &expression,
                            None,
                            Arc::from(next_args),
                        ))
                    }
                    _ => expression,
                }
            });
            if SemanticExpressionWalk::all_statement(&masked).iter().any(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::Local { id: other, .. } if *other == id)
            }) {
                return (false, Some(statement.clone()));
            }
        }

        (true, None)
    }

    /// <summary>零值初始化（<c>closure = default</c>）、写屏障（地址是它本身或它的字段地址）、只喂写屏障的预索引地址。</summary>
    fn is_struct_closure_bookkeeping(statement: &SemanticStatement, id: i32) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id)
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "Default" | "Uninitialized"))
            }
            SemanticStatementKind::Expression { value } => {
                matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if name.as_ref() == "il2cpp.write_barrier" && !arguments.is_empty())
                    && match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                            Self::address_of(
                                &arguments[0],
                                &|root| matches!(&root.kind, SemanticExpressionKind::Local { id: local, .. } if *local == id),
                            )
                        }
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// <summary>地址是这个值本身，或它加一个常数（<c>ptr.add(closure, 8)</c>：字段的地址）。</summary>
    fn address_of(
        address: &SemanticExpression,
        is_root: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        is_root(address)
            || (matches!(&address.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "ptr.add" && arguments.len() == 2
                    && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }))
                && match &address.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                        is_root(&arguments[0])
                    }
                    _ => false,
                })
    }

    /// <summary>
    /// 局部函数体里的结构体闭包形参：字段读写换成捕获，写屏障去掉，形参从参数表里拿掉。形参还有别的用处（含没有捕获的字段）就不收；
    /// 体里写过的字段不会捕获成 this / 形参（<see cref="ImmutableCapture"/> 的调用方先排除了）。
    /// </summary>
    pub(crate) fn try_scalarize_struct_parameter(
        lambda: &SemanticExpression,
        closure: &StructClosure,
    ) -> Option<SemanticExpression> {
        let (parameters, _body, _graph) = match &lambda.kind {
            SemanticExpressionKind::Lambda {
                parameters,
                body,
                graph,
                ..
            } => (parameters.clone(), body.clone(), graph.clone()),
            _ => return None,
        };
        if closure.parameter < 0 || closure.parameter as usize >= parameters.len() {
            return None;
        }

        let parameter = match &parameters[closure.parameter as usize].kind {
            SemanticExpressionKind::Parameter { index, .. } => *index,
            _ => return None,
        };
        fn is_closure(expression: &SemanticExpression, parameter: i32) -> bool {
            matches!(&expression.kind, SemanticExpressionKind::Parameter { index, .. } if *index == parameter)
        }
        // 嵌套局部函数转发同一个结构体闭包形参（如 SetupSeparator(..., ref d0) 调 SetupEventIsOver(ref d0)）：
        // 递归先展开嵌套局部函数体里的对应形参，再把所有调它的 LocalFunction 调用点上的该实参去掉。
        let lambda =
            Self::try_scalarize_forwarded_nested_local_functions(lambda, closure, parameter)?;

        fn bookkeeping(statement: &SemanticStatement, parameter: i32) -> bool {
            matches!(&statement.kind, SemanticStatementKind::Expression { value }
                if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if name.as_ref() == "il2cpp.write_barrier" && !arguments.is_empty()))
                && match &statement.kind {
                    SemanticStatementKind::Expression { value } => match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                            DisplayClassLambdaFolding::address_of(&arguments[0], &|root| {
                                is_closure(root, parameter)
                            })
                        }
                        _ => false,
                    },
                    _ => false,
                }
        }

        let (body_now, graph_now) = match &lambda.kind {
            SemanticExpressionKind::Lambda { body, graph, .. } => (body.clone(), graph.clone()),
            _ => return None,
        };
        let filtered_body: Arc<[SemanticStatement]> = if body_now.is_empty() {
            body_now.clone()
        } else {
            Arc::from(
                body_now
                    .iter()
                    .filter(|statement| !bookkeeping(statement, parameter))
                    .cloned()
                    .collect::<Vec<SemanticStatement>>(),
            )
        };
        let filtered_graph = graph_now.as_ref().map(|graph| {
            Arc::new(Self::without_statements(graph, &|stmt| {
                bookkeeping(stmt, parameter)
            }))
        });
        let filtered = rebuilt_lambda(&lambda, parameters.clone(), filtered_body, filtered_graph);

        let mapped = SemanticExpressionMap::map(Arc::new(filtered), &|expression| {
            let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                key,
                ..
            } = &expression.kind
            else {
                return expression;
            };
            if !is_closure(receiver, parameter) {
                return expression;
            }
            match Self::try_capture(&closure.fields, &key.name) {
                Some(captured) => Arc::new(captured),
                None => expression,
            }
        });
        let leftover = SemanticExpressionWalk::all(Some(&mapped))
            .iter()
            .any(|expression| is_closure(expression, parameter));
        if leftover {
            Self::trace_closure("结构体闭包形参收不掉：体里还有别的用处");
            return None;
        }

        let mapped_owned = mapped.as_ref().clone();
        let (mapped_parameters, mapped_body, mapped_graph) = match &mapped_owned.kind {
            SemanticExpressionKind::Lambda {
                parameters,
                body,
                graph,
                ..
            } => (parameters.clone(), body.clone(), graph.clone()),
            _ => return None,
        };
        let mut next_parameters: Vec<SemanticExpression> =
            mapped_parameters.iter().cloned().collect();
        next_parameters.remove(closure.parameter as usize);
        Some(rebuilt_lambda(
            &mapped_owned,
            Arc::from(next_parameters),
            mapped_body,
            mapped_graph,
        ))
    }

    /// <summary>
    /// 外层局部函数体把结构体闭包形参 <paramref name="parameter"/> 原样转传给声明在体内的嵌套局部函数
    /// （<c>local.function:Inner</c>）：检查每一处对该嵌套局部函数的调用都在同一实参位传了它，
    /// 递归把内层该形参标量替换，并同步裁掉外层各调用点与内层声明上的这一位。
    /// </summary>
    fn try_scalarize_forwarded_nested_local_functions(
        lambda: &SemanticExpression,
        closure: &StructClosure,
        parameter: i32,
    ) -> Option<SemanticExpression> {
        // 嵌套声明按名字收。
        let mut nested_declarations: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
        let SemanticExpressionKind::Lambda { graph, .. } = &lambda.kind else {
            return None;
        };
        let _ = graph;
        for statement in lambda.body_statements() {
            if let Some(nested_name) = Self::is_local_function_declaration(statement)
                && let SemanticStatementKind::Expression { value } = &statement.kind
                && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind
                && arguments.len() == 1
                && matches!(arguments[0].kind, SemanticExpressionKind::Lambda { .. })
            {
                nested_declarations.insert(Arc::from(nested_name), arguments[0].clone());
            }
        }

        if nested_declarations.is_empty() {
            return Some(lambda.clone());
        }

        let mut forwarded_sites: IndexMap<Arc<str>, i32> = IndexMap::new();
        let mut conflicted: HashSet<Arc<str>> = HashSet::new();
        for statement in lambda.body_statements() {
            if Self::is_local_function_declaration(statement).is_some() {
                continue;
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::Call {
                    dispatch,
                    display_name,
                    arguments,
                    ..
                } = &expression.kind
                else {
                    continue;
                };
                if *dispatch != CallDispatch::LocalFunction
                    || !nested_declarations.contains_key(display_name.as_ref())
                {
                    continue;
                }
                let call_name = display_name.clone();
                let mut matched_index: i32 = -1;
                for (index, argument) in arguments.iter().enumerate() {
                    if matches!(&argument.kind, SemanticExpressionKind::Parameter { index, .. } if *index == parameter)
                    {
                        if matched_index >= 0 {
                            conflicted.insert(call_name.clone());
                            break;
                        }
                        matched_index = index as i32;
                    }
                }

                if matched_index < 0 {
                    if forwarded_sites.contains_key(call_name.as_ref()) {
                        conflicted.insert(call_name);
                    }
                    continue;
                }

                if let Some(existing) = forwarded_sites.get(call_name.as_ref())
                    && *existing != matched_index
                {
                    conflicted.insert(call_name);
                } else {
                    forwarded_sites.insert(call_name, matched_index);
                }
            }
        }

        for bad in &conflicted {
            forwarded_sites.shift_remove(bad.as_ref());
        }

        if forwarded_sites.is_empty() {
            return Some(lambda.clone());
        }

        let mut scalarized_nested: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
        for (nested_name, arg_index) in &forwarded_sites {
            let inner_closure = StructClosure {
                local: closure.local,
                parameter: *arg_index,
                fields: closure.fields.clone(),
            };
            let scalarized_inner = Self::try_scalarize_struct_parameter(
                &nested_declarations[nested_name.as_ref()],
                &inner_closure,
            )?;
            scalarized_nested.insert(nested_name.clone(), scalarized_inner);
        }

        fn rewrite_statement(
            statement: &SemanticStatement,
            scalarized_nested: &IndexMap<Arc<str>, SemanticExpression>,
            forwarded_sites: &IndexMap<Arc<str>, i32>,
        ) -> SemanticStatement {
            if let Some(nested_name) =
                DisplayClassLambdaFolding::is_local_function_declaration(statement)
                && let Some(replacement) = scalarized_nested.get(nested_name.as_str())
                && let SemanticStatementKind::Expression { value } = &statement.kind
            {
                return SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(rebuilt_intrinsic(
                            value,
                            Arc::from(vec![replacement.clone()]),
                        )),
                    },
                    evidence: statement.evidence.clone(),
                };
            }

            SemanticExpressionMap::map_statement(statement, &|expression| {
                let SemanticExpressionKind::Call {
                    dispatch,
                    display_name,
                    arguments,
                    parameter_types,
                    ..
                } = &expression.kind
                else {
                    return expression;
                };
                if *dispatch != CallDispatch::LocalFunction {
                    return expression;
                }
                let Some(drop_index) = forwarded_sites.get(display_name.as_ref()).copied() else {
                    return expression;
                };
                if drop_index < 0 || drop_index as usize >= arguments.len() {
                    return expression;
                }
                let mut next_args: Vec<SemanticExpression> = arguments.iter().cloned().collect();
                next_args.remove(drop_index as usize);
                let next_types: Arc<[TypeConstraint]> = if parameter_types.is_empty()
                    || drop_index as usize >= parameter_types.len()
                {
                    parameter_types.clone()
                } else {
                    let mut types: Vec<TypeConstraint> = parameter_types.iter().cloned().collect();
                    types.remove(drop_index as usize);
                    Arc::from(types)
                };
                Arc::new(rebuilt_call_full(
                    &expression,
                    Arc::from(next_args),
                    next_types,
                ))
            })
        }

        let (lambda_body, lambda_graph) = match &lambda.kind {
            SemanticExpressionKind::Lambda { body, graph, .. } => (body.clone(), graph.clone()),
            _ => return None,
        };
        if let Some(graph) = &lambda_graph {
            let mut rebuilt = SemanticMethod::new(
                graph.method.clone(),
                graph.is_static,
                graph.return_type.clone(),
                graph.parameters.clone(),
            );
            rebuilt.entry_block_id = graph.entry_block_id;
            for block in &graph.blocks {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        rewrite_statement(statement, &scalarized_nested, &forwarded_sites)
                    })
                    .collect();
                rebuilt.add_block(SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ));
            }
            Some(rebuilt_lambda(
                lambda,
                match &lambda.kind {
                    SemanticExpressionKind::Lambda { parameters, .. } => parameters.clone(),
                    _ => unreachable!(),
                },
                lambda_body,
                Some(Arc::new(rebuilt)),
            ))
        } else {
            let statements: Vec<SemanticStatement> = lambda_body
                .iter()
                .map(|statement| rewrite_statement(statement, &scalarized_nested, &forwarded_sites))
                .collect();
            Some(rebuilt_lambda(
                lambda,
                match &lambda.kind {
                    SemanticExpressionKind::Lambda { parameters, .. } => parameters.clone(),
                    _ => unreachable!(),
                },
                Arc::from(statements),
                None,
            ))
        }
    }

    fn without_statements(
        graph: &SemanticMethod,
        drop: &dyn Fn(&SemanticStatement) -> bool,
    ) -> SemanticMethod {
        let mut copy = SemanticMethod::new(
            graph.method.clone(),
            graph.is_static,
            graph.return_type.clone(),
            graph.parameters.clone(),
        );
        copy.entry_block_id = graph.entry_block_id;
        for block in &graph.blocks {
            if block.statements.iter().any(|statement| drop(statement)) {
                let kept: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .filter(|statement| !drop(statement))
                    .cloned()
                    .collect();
                copy.add_block(SemanticBlock::with_exception_successors(
                    block.id,
                    kept,
                    block.exception_successors.clone(),
                ));
            } else {
                copy.add_block(block.clone());
            }
        }

        copy
    }

    /// <summary>
    /// 外层：展开了的结构体闭包的字段读写换成捕获，零值初始化、写屏障、往捕获成 this / 形参的字段里写（那就是那个值本身）不留。
    /// 调用点上的实参在 <see cref="FoldLocalFunctions"/> 改写调用时已经去掉。
    /// </summary>
    pub(crate) fn rewrite_struct_closure_hosts(
        method: SemanticMethod,
        closures: &IndexMap<MethodKey, StructClosure>,
    ) -> SemanticMethod {
        let mut maps: IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>> = IndexMap::new();
        for closure in closures.values() {
            maps.entry(closure.local)
                .or_insert_with(|| closure.fields.clone());
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut retyped_copies: IndexMap<i32, TypeConstraint> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let bookkeeping = maps
                    .keys()
                    .any(|id| Self::is_struct_closure_bookkeeping(statement, *id));
                let forwarded_write = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Field { receiver: Some(receiver), key, .. }
                            if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if maps.contains_key(id))) =>
                    {
                        let (owner, name) = match &target.kind {
                            SemanticExpressionKind::Field {
                                key,
                                receiver: Some(receiver),
                                ..
                            } => match &receiver.kind {
                                SemanticExpressionKind::Local { id, .. } => (*id, key.name.clone()),
                                _ => unreachable!(),
                            },
                            _ => unreachable!(),
                        };
                        Self::try_capture(&maps[&owner], &name).is_some_and(|forwarded| {
                            !matches!(forwarded.kind, SemanticExpressionKind::Local { .. })
                        })
                    }
                    _ => false,
                };
                if bookkeeping || forwarded_write {
                    changed = true;
                    continue;
                }

                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    if let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        is_static: false,
                        ..
                    } = &expression.kind
                        && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                        && let Some(captures) = maps.get(id)
                        && let Some(captured) = Self::try_capture(captures, &key.name)
                    {
                        return Arc::new(captured);
                    }
                    expression
                });
                if next != *statement
                    && let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&target.ty, TypeConstraint::ManagedValue { ty, .. }
                        if ty.name.contains("DisplayClass"))
                    && !matches!(
                        value.ty,
                        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                    )
                    && !matches!(&value.ty, TypeConstraint::ManagedValue { ty, .. }
                        if ty.name.contains("DisplayClass"))
                {
                    retyped_copies.insert(*id, value.ty.clone());
                }
                changed |= next != *statement;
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

        let updated = if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        if retyped_copies.is_empty() {
            return updated;
        }

        SemanticExpressionMap::map_method(&updated, &|expression| {
            if let SemanticExpressionKind::Local {
                id,
                preferred_name,
                ssa_identity,
            } = &expression.kind
                && let Some(new_type) = retyped_copies.get(id)
            {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: *id,
                        preferred_name: preferred_name.clone(),
                        ssa_identity: *ssa_identity,
                    },
                    ty: new_type.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }
}

fn zero_constant(ty: TypeConstraint, evidence: EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::I64(0),
            written_to_register: false,
        },
        ty,
        evidence,
    }
}

/// 在原 Call 上换接收者/实参，其余字段（类型、证据、其余 Call 元数据）原样保留。
fn rebuilt_call(
    original: &SemanticExpression,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Arc<[SemanticExpression]>,
) -> SemanticExpression {
    // NOTE(port): receiver=None 表示接收者不变（`only_struct_closure_uses` 只换实参时传 None）。
    match &original.kind {
        SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: orig_receiver,
            dispatch,
            parameter_types,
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
        } => SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.or_else(|| orig_receiver.clone()),
                arguments,
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: original.ty.clone(),
            evidence: original.evidence.clone(),
        },
        _ => original.clone(),
    }
}

fn rebuilt_call_full(
    original: &SemanticExpression,
    arguments: Arc<[SemanticExpression]>,
    parameter_types: Arc<[TypeConstraint]>,
) -> SemanticExpression {
    match &original.kind {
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
        } => SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments,
                dispatch: *dispatch,
                parameter_types,
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: original.ty.clone(),
            evidence: original.evidence.clone(),
        },
        _ => original.clone(),
    }
}

fn rebuilt_lambda(
    original: &SemanticExpression,
    parameters: Arc<[SemanticExpression]>,
    body: Arc<[SemanticStatement]>,
    graph: Option<Arc<SemanticMethod>>,
) -> SemanticExpression {
    match &original.kind {
        SemanticExpressionKind::Lambda {
            delegate_type,
            type_parameters,
            structured_body,
            ..
        } => SemanticExpression {
            kind: SemanticExpressionKind::Lambda {
                delegate_type: delegate_type.clone(),
                parameters,
                body,
                graph,
                structured_body: structured_body.clone(),
                type_parameters: type_parameters.clone(),
            },
            ty: original.ty.clone(),
            evidence: original.evidence.clone(),
        },
        _ => original.clone(),
    }
}

fn rebuilt_intrinsic(
    original: &SemanticExpression,
    arguments: Arc<[SemanticExpression]>,
) -> SemanticExpression {
    match &original.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
            ..
        } => SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments,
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
            ty: original.ty.clone(),
            evidence: original.evidence.clone(),
        },
        _ => original.clone(),
    }
}
