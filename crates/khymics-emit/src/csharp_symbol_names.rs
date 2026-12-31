//! Port of `Khymics.Decompiler/Emit/CSharpSymbolNames.cs`.
//!
//! The C# class is mutable state behind `&self`-style calls (parameter /
//! local allocation tables, a used-name set, a synthetic-local counter).
//! The E1 call-site contract fixes the methods on `&self` (the table is
//! `Arc`-shared between the emitter and the statement emitter), so the
//! state lives behind a `Mutex`: `CSharpSymbolNames` stays `Send + Sync`
//! without weakening the statement emitter's `unsafe impl Send/Sync` NOTE.
//!
//! NOTE(port): `NestedLambdaBodies.Of` reads the structured bodies from
//! the core IR carrier (`Lambda.structured_body`, filled by the
//! structurer); definitions inside those bodies are collected exactly
//! like the C#.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_passes::structuring::structured_ast::StructuredStatement;

use super::csharp_names::CSharpNames;

struct Inner {
    parameters: HashMap<i32, String>,
    parameter_types: HashMap<i32, TypeConstraint>,
    locals: HashMap<i32, String>,
    defined_locals: HashSet<i32>,
    used: HashSet<String>,
    suggested: HashMap<i32, String>,
    synthetic_local_id: i32,
}

pub struct CSharpSymbolNames {
    inner: Mutex<Inner>,
    allow_this: bool,
}

impl CSharpSymbolNames {
    pub fn new(
        parameters: &[SemanticExpression],
        allow_this: bool,
        body: &StructuredStatement,
        suggested: HashMap<i32, String>,
    ) -> Self {
        let mut defined_locals = HashSet::new();
        Self::collect_definitions(body, &mut defined_locals);

        let mut inner = Inner {
            parameters: HashMap::new(),
            parameter_types: HashMap::new(),
            locals: HashMap::new(),
            defined_locals,
            used: HashSet::from(["_".to_string(), "__block".to_string()]),
            suggested,
            synthetic_local_id: -10000,
        };

        let mut ordered: Vec<&SemanticExpression> = parameters.iter().collect();
        ordered.sort_by_key(|p| parameter_index(p).unwrap_or(0));
        for parameter in ordered {
            let Some((index, name)) = parameter_index_name(parameter) else {
                continue;
            };
            if !inner.parameters.contains_key(&index) {
                let allocated = allocate(
                    &mut inner.used,
                    &CSharpNames::identifier(Some(&name), &format!("arg{index}")),
                    &format!("arg{index}"),
                );
                inner.parameters.insert(index, allocated);
                inner.parameter_types.insert(index, parameter.ty.clone());
            }
        }

        Self {
            inner: Mutex::new(inner),
            allow_this,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// 方法签名里这个形参声明成的类型（写名字时就是它；使用处的类型可能只是寄存器视图）。
    pub fn declared_parameter_type(&self, index: i32) -> Option<TypeConstraint> {
        self.lock().parameter_types.get(&index).cloned()
    }

    pub fn allow_this(&self) -> bool {
        self.allow_this
    }

    pub fn is_defined(&self, local: &SemanticExpression) -> bool {
        match local_id(local) {
            Some(id) => self.lock().defined_locals.contains(&id),
            None => false,
        }
    }

    /// 发射期为临时拆分语句（例如 CS1612 值类型属性返回值修改）分配不与 SSA 局部冲突的合成局部，并登记为已定义。
    pub fn allocate_synthetic_local(
        &self,
        preferred: &str,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        let mut inner = self.lock();
        let id = inner.synthetic_local_id;
        inner.synthetic_local_id -= 1;
        let name = allocate(
            &mut inner.used,
            &CSharpNames::identifier(Some(preferred), "value"),
            "value",
        );
        inner.locals.insert(id, name.clone());
        inner.defined_locals.insert(id);
        SemanticExpression::local(id, Some(name.into()), ty.clone(), evidence.clone())
    }

    /// 发射时算作有定义的局部（直接赋值、out 实参、foreach / using 头、lambda 体里的赋值）。
    /// 其余局部的读写成「未定义局部值」，不在这里声明。
    pub fn defined_locals(body: &StructuredStatement) -> HashSet<i32> {
        let mut result = HashSet::new();
        Self::collect_definitions(body, &mut result);
        result
    }

    pub fn try_parameter(&self, parameter: &SemanticExpression) -> Option<String> {
        let (index, _) = parameter_index_name(parameter)?;
        self.lock().parameters.get(&index).cloned()
    }

    /// 发射 lambda 体时临时挂上闭包形参。外层方法的同号形参要让开，否则
    /// `(action) => action.Foo()` 会变成 `Unknown("未声明参数索引 0")`。
    ///
    /// NOTE(port): as in C#, the names allocated for the scope stay in the
    /// used-set after the scope drops (the C# `ParameterScope.Dispose`
    /// only restores the parameter tables); the guard keeps the allocated
    /// list for parity.
    pub fn enter_parameters(&self, parameters: &[SemanticExpression]) -> ParameterScope<'_> {
        let mut inner = self.lock();
        let mut saved: Vec<(i32, Option<String>, Option<TypeConstraint>)> = Vec::new();
        let mut allocated: Vec<String> = Vec::new();

        let mut ordered: Vec<&SemanticExpression> = parameters.iter().collect();
        ordered.sort_by_key(|p| parameter_index(p).unwrap_or(0));
        for parameter in ordered {
            let Some((index, name)) = parameter_index_name(parameter) else {
                continue;
            };
            saved.push((
                index,
                inner.parameters.get(&index).cloned(),
                inner.parameter_types.get(&index).cloned(),
            ));
            let base_name = CSharpNames::identifier(Some(&name), &format!("arg{index}"));
            let allocated_name = allocate(&mut inner.used, &base_name, &format!("arg{index}"));
            allocated.push(allocated_name.clone());
            inner.parameters.insert(index, allocated_name);
            inner.parameter_types.insert(index, parameter.ty.clone());
        }

        ParameterScope {
            names: self,
            saved,
            allocated,
        }
    }

    pub fn parameter(&self, parameter: &SemanticExpression) -> String {
        let (index, name) = parameter_index_name(parameter).unwrap_or((-1, String::new()));
        let mut inner = self.lock();
        if let Some(existing) = inner.parameters.get(&index) {
            return existing.clone();
        }

        let allocated = allocate(
            &mut inner.used,
            &CSharpNames::identifier(Some(&name), &format!("arg{index}")),
            &format!("arg{index}"),
        );
        inner.parameters.insert(index, allocated.clone());
        allocated
    }

    pub fn local(&self, expr: &SemanticExpression) -> String {
        let (id, preferred) = match &expr.kind {
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => (*id, preferred_name.as_ref().map(|n| n.to_string())),
            _ => (-1, None),
        };
        let mut inner = self.lock();
        if let Some(existing) = inner.locals.get(&id) {
            return existing.clone();
        }

        // 按来源起的名字优先于寄存器名：`lastUpdateCrit` 与 `v0_v509` 指的是同一个值，
        // 但只有前者说得出这个值是什么。
        let suggested = inner.suggested.get(&id).cloned().or(preferred);
        let allocated = allocate(
            &mut inner.used,
            &CSharpNames::identifier(suggested.as_deref(), &format!("v{id}")),
            &format!("v{id}"),
        );
        inner.locals.insert(id, allocated.clone());
        allocated
    }

    fn collect_definitions(statement: &StructuredStatement, result: &mut HashSet<i32>) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                Self::collect_from_statement(statement, result);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_definitions(child, result);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::collect_from_header(condition, result);
                Self::collect_definitions(then, result);
                if let Some(otherwise) = otherwise {
                    Self::collect_definitions(otherwise, result);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::collect_from_header(condition, result);
                Self::collect_definitions(body, result);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect_from_header(condition, result);
                Self::collect_definitions(body, result);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                Self::collect_from_statement(initializer, result);
                for extra in extra_initializers.iter() {
                    Self::collect_from_statement(extra, result);
                }

                Self::collect_from_header(condition, result);
                Self::collect_from_statement(iterator, result);
                for extra in extra_iterators.iter() {
                    Self::collect_from_statement(extra, result);
                }

                Self::collect_definitions(body, result);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                // foreach 的循环变量由语句自己定义。
                if let Some(element) = item {
                    if let Some(id) = local_id(element) {
                        result.insert(id);
                    }
                }

                Self::collect_from_header(collection, result);
                Self::collect_definitions(body, result);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                // using 的资源局部由语句自己定义。
                if let Some(id) = local_id(resource) {
                    result.insert(id);
                }

                Self::collect_from_header(initializer, result);
                Self::collect_definitions(body, result);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::collect_from_header(selector, result);
                for case in cases.iter() {
                    match case {
                        StructuredStatement::SwitchCase { body, .. } => {
                            Self::collect_definitions(body, result);
                        }
                        other => Self::collect_definitions(other, result),
                    }
                }

                Self::collect_definitions(default, result);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                if let Some(caught) = exception {
                    if let Some(id) = local_id(caught) {
                        result.insert(id);
                    }
                }

                Self::collect_definitions(body, result);
                Self::collect_definitions(handler, result);
                for clause in catches.iter() {
                    if let Some(clause_caught) = &clause.exception {
                        if let Some(id) = local_id(clause_caught) {
                            result.insert(id);
                        }
                    }

                    if let Some(filter) = &clause.filter {
                        Self::collect_from_header(filter, result);
                    }

                    Self::collect_definitions(&clause.body, result);
                }

                if let Some(fin) = finally {
                    Self::collect_definitions(fin, result);
                }
            }
            _ => {}
        }
    }

    /// 语句头上的式子（条件、集合、选择子）：out 实参，和式子里 lambda 体的赋值。
    fn collect_from_header(header: &std::sync::Arc<SemanticExpression>, result: &mut HashSet<i32>) {
        Self::collect_out_locals_expression(header, result);
        for nested in nested_lambda_bodies_of_expression(header) {
            Self::collect_definitions(&nested, result);
        }
    }

    fn collect_from_statement(statement: &SemanticStatement, result: &mut HashSet<i32>) {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            if let Some(id) = local_id(target) {
                result.insert(id);
            }
        }

        Self::collect_out_locals_statement(statement, result);
        for nested in nested_lambda_bodies_of_statement(statement) {
            Self::collect_definitions(&nested, result);
        }
    }

    fn collect_out_locals_statement(statement: &SemanticStatement, result: &mut HashSet<i32>) {
        for expression in SemanticExpressionWalk::all_statement(statement) {
            Self::collect_out_locals_expression(&expression, result);
        }
    }

    fn collect_out_locals_expression(
        expression: &std::sync::Arc<SemanticExpression>,
        result: &mut HashSet<i32>,
    ) {
        for item in SemanticExpressionWalk::all(Some(expression)) {
            Self::collect_out_locals_of(&item, result);
        }
    }

    fn collect_out_locals_of(item: &SemanticExpression, result: &mut HashSet<i32>) {
        let (args, param_types): (&[SemanticExpression], &[TypeConstraint]) = match &item.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => (arguments, parameter_types),
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => (arguments, parameter_types),
            _ => return,
        };

        if param_types.is_empty() || args.is_empty() {
            return;
        }

        let count = args.len().min(param_types.len());
        for index in 0..count {
            if let TypeConstraint::ManagedByRef { direction, .. } = &param_types[index] {
                if *direction != ByRefDirection::In {
                    if let Some(id) = local_id(&args[index]) {
                        result.insert(id);
                    }
                }
            }
        }
    }
}

/// C# `CSharpSymbolNames.ParameterScope : IDisposable`.
pub struct ParameterScope<'a> {
    names: &'a CSharpSymbolNames,
    saved: Vec<(i32, Option<String>, Option<TypeConstraint>)>,
    /// Allocated while entering the scope. Retained for parity with the C#
    /// scope; dispose does not free these names from the used-set.
    #[allow(dead_code)]
    allocated: Vec<String>,
}

impl ParameterScope<'_> {
    pub fn restore(&mut self) {
        if self.saved.is_empty() {
            return;
        }
        let saved = std::mem::take(&mut self.saved);
        let mut inner = self.names.lock();
        for (index, name, ty) in saved {
            match name {
                None => {
                    inner.parameters.remove(&index);
                }
                Some(name) => {
                    inner.parameters.insert(index, name);
                }
            }

            match ty {
                None => {
                    inner.parameter_types.remove(&index);
                }
                Some(ty) => {
                    inner.parameter_types.insert(index, ty);
                }
            }
        }
    }
}

impl Drop for ParameterScope<'_> {
    fn drop(&mut self) {
        self.restore();
    }
}

/// 名字撞了就在后面加序号（`num`、`num2`……）。同名的值在一段代码里往往确实是
/// 同一类东西，编号比拼上寄存器号好读；序号也用完了才退回带来源的后缀。
fn allocate(used: &mut HashSet<String>, preferred: &str, suffix: &str) -> String {
    if used.insert(preferred.to_string()) {
        return preferred.to_string();
    }

    let stem = preferred.trim_start_matches('@');
    let separator = if stem.chars().last().is_some_and(|c| c.is_ascii_digit()) {
        "_"
    } else {
        ""
    };
    for ordinal in 2..=64 {
        let candidate = format!("{stem}{separator}{ordinal}");
        if used.insert(candidate.clone()) {
            return CSharpNames::identifier(Some(&candidate), stem);
        }
    }

    let safe_suffix = CSharpNames::identifier(Some(suffix), "value");
    let safe_suffix = safe_suffix.trim_start_matches('@').to_string();
    let mut candidate = format!("{stem}_{safe_suffix}");
    let mut index = 2;
    while !used.insert(candidate.clone()) {
        candidate = format!("{stem}_{safe_suffix}_{index}");
        index += 1;
    }

    CSharpNames::identifier(Some(&candidate), &safe_suffix)
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn parameter_index(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Parameter { index, .. } => Some(*index),
        _ => None,
    }
}

fn parameter_index_name(expression: &SemanticExpression) -> Option<(i32, String)> {
    match &expression.kind {
        SemanticExpressionKind::Parameter { index, name } => Some((*index, name.to_string())),
        _ => None,
    }
}

/// C# `NestedLambdaBodies.Of(SemanticExpression)`: the structured body of
/// every lambda in the expression (walk descends into structured bodies).
fn nested_lambda_bodies_of_expression(expression: &SemanticExpression) -> Vec<StructuredStatement> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .filter_map(|item| lambda_structured_body(item))
        .collect()
}

/// C# `NestedLambdaBodies.Of(SemanticStatement)`: one walk over the
/// statement's expressions, each lambda's structured body once.
fn nested_lambda_bodies_of_statement(statement: &SemanticStatement) -> Vec<StructuredStatement> {
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .filter_map(|item| lambda_structured_body(item))
        .collect()
}

/// The `structured_body` of one expression when it is a lambda carrying
/// one (C# `.OfType<Lambda>().Select(StructuredBody).Where(not null)`).
fn lambda_structured_body(expression: &SemanticExpression) -> Option<StructuredStatement> {
    match &expression.kind {
        SemanticExpressionKind::Lambda {
            structured_body: Some(body),
            ..
        } => Some((**body).clone()),
        _ => None,
    }
}
