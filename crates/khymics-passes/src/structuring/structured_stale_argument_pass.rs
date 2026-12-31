//! Port of `Khymics.Decompiler/Structuring/StructuredStaleArgumentPass.cs`
//! (390 lines): 寄存器里碰巧留着的实参写成形参类型的 default。
//!
//! 被调方不读的形参，死实参消除之后调用方就不设它，寄存器里还是别的东西：入口时的形参、
//! 别的标量局部，或者刚为类初始化 / 内联的类型转换加载的类型指针。接到这个引用类型的
//! 形参上既不是上行转换，可验证的 IL 又写不出不带 castclass 的下行，所以不可能是源码的
//! 实参：写成形参类型的 default（引用就是 null）。只认这几种一定是寄存器残留的值。
//!
//! 但沿结构化树带着「此处已证 x 是 T」的事实走（`if ((x as T) != null)` 的 then、
//! `if ((x as T) == null) return …;` 之后）：在那里这个实参是 `(T)x`，不是残留。
//! 只对整个方法里不再被赋值的形参 / 局部记事实。
//!
//! NOTE(port): C# `lambda.StructuredBody` 对应核心 `SemanticExpressionKind::Lambda`
//! 的 `structured_body` 字段；`StableVariables` 的 lambda 语句同时收
//! `BodyStatements` 与 `StructuredExpressionWalk::semantics(structured_body)` 两路。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreExpressionMap, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::callee_outlining_facts::ICalleeOutliningFacts;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;
use crate::semantics::semantic_variable_writes::SemanticVariableWrites;
use crate::semantics::shared_generic_use_folding::SharedGenericUseFolding;

use super::expression_inlining_pass::ExpressionInliningPass;
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredStaleArgumentPass : IStructuredResugaringPass`。
pub struct StructuredStaleArgumentPass;

impl Default for StructuredStaleArgumentPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredStaleArgumentPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredStaleArgumentPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let walker = Walker {
            lookup: context.field_lookup.as_deref(),
            callees: context.callees.as_deref(),
            declaring: context.semantic.method.declaring_type.clone(),
            type_handles: Self::type_handle_locals(&body),
            stable: Self::stable_variables(&body, &context.semantic),
        };
        Box::new(walker.block(&body, HashMap::new()))
    }
}

/// C# `Walker` 私有类。
struct Walker<'a> {
    lookup: Option<&'a dyn IInstanceFieldLookup>,
    callees: Option<&'a dyn ICalleeOutliningFacts>,
    declaring: TypeKey,
    type_handles: HashSet<i32>,
    stable: HashSet<String>,
}

impl Walker<'_> {
    fn block(
        &self,
        block: &StructuredStatement,
        facts: HashMap<String, TypeKey>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut facts = facts;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            // 标签之后可能是从别处跳进来的：前面那些检查不一定走过。
            if matches!(statement, StructuredStatement::Label { .. }) {
                facts = HashMap::new();
            }

            output.push(self.statement(statement, &facts));
            // `if ((x as T) == null) return …;` 之后 x 就是 T；then 一定转移走、else 不转移时同理取 then 的反面。
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } = statement
            {
                let then_exits = StructuredContinuation::ends_with_transfer(then);
                let else_exits = otherwise
                    .as_ref()
                    .is_some_and(|otherwise| StructuredContinuation::ends_with_transfer(otherwise));
                if then_exits && !else_exits {
                    facts = self.with(&facts, condition, false);
                } else if else_exits && !then_exits {
                    facts = self.with(&facts, condition, true);
                }
            }
        }

        StructuredStatement::Block {
            statements: Arc::from(output),
            evidence: evidence.clone(),
        }
    }

    fn statement(
        &self,
        statement: &StructuredStatement,
        facts: &HashMap<String, TypeKey>,
    ) -> StructuredStatement {
        fn map_expression(
            walker: &Walker<'_>,
            expression: Arc<SemanticExpression>,
            facts: &HashMap<String, TypeKey>,
        ) -> Arc<SemanticExpression> {
            CoreExpressionMap::map(expression, &|node: Arc<SemanticExpression>| {
                walker.expression(node, facts)
            })
        }
        fn map_semantic(
            walker: &Walker<'_>,
            semantic: &SemanticStatement,
            facts: &HashMap<String, TypeKey>,
        ) -> SemanticStatement {
            CoreExpressionMap::map_statement(semantic, &|node: Arc<SemanticExpression>| {
                walker.expression(node, facts)
            })
        }

        match statement {
            StructuredStatement::Block { .. } => self.block(statement, facts.clone()),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: map_expression(self, condition.clone(), facts),
                then: Box::new(self.block(then, self.with(facts, condition, true))),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(self.block(otherwise, self.with(facts, condition, false)))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: map_expression(self, condition.clone(), facts),
                body: Box::new(self.block(body, facts.clone())),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body, facts.clone())),
                condition: map_expression(self, condition.clone(), facts),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
            } => StructuredStatement::For {
                initializer: map_semantic(self, initializer, facts),
                extra_initializers: if extra_initializers.is_empty() {
                    extra_initializers.clone()
                } else {
                    Arc::from(
                        extra_initializers
                            .iter()
                            .map(|extra| map_semantic(self, extra, facts))
                            .collect::<Vec<_>>(),
                    )
                },
                condition: map_expression(self, condition.clone(), facts),
                iterator: map_semantic(self, iterator, facts),
                extra_iterators: if extra_iterators.is_empty() {
                    extra_iterators.clone()
                } else {
                    Arc::from(
                        extra_iterators
                            .iter()
                            .map(|extra| map_semantic(self, extra, facts))
                            .collect::<Vec<_>>(),
                    )
                },
                body: Box::new(self.block(body, facts.clone())),
                evidence: evidence.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: map_expression(self, collection.clone(), facts),
                body: Box::new(self.block(body, facts.clone())),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: map_expression(self, initializer.clone(), facts),
                body: Box::new(self.block(body, facts.clone())),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: map_expression(self, selector.clone(), facts),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.block(body, facts.clone())),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.block(default, facts.clone())),
                evidence: evidence.clone(),
            },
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
                body: Box::new(self.block(body, facts.clone())),
                handler: Box::new(self.block(handler, facts.clone())),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause: &CatchClause| CatchClause {
                                body: Box::new(self.block(&clause.body, facts.clone())),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause
                                    .filter
                                    .as_ref()
                                    .map(|filter| map_expression(self, filter.clone(), facts)),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(self.block(fin, facts.clone()))),
                is_fault: *is_fault,
            },
            _ => StructuredExpressionMap::map(
                statement,
                &|node: Arc<SemanticExpression>| self.expression(node, facts),
                None::<&fn(&SemanticStatement) -> SemanticStatement>,
            ),
        }
    }

    /// 条件成立（`positive`）或不成立时得出的「x 是 T」；只认 `(x as T) != null` 及其反面、`&&` 的各项。
    fn with(
        &self,
        facts: &HashMap<String, TypeKey>,
        condition: &SemanticExpression,
        positive: bool,
    ) -> HashMap<String, TypeKey> {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                self.with(facts, operand, !positive)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" && positive => {
                let facts = self.with(facts, left, true);
                self.with(&facts, right, true)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" && !positive => {
                let facts = self.with(facts, left, false);
                self.with(&facts, right, false)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=") => {
                let tested_type = match &left.kind {
                    SemanticExpressionKind::Unary {
                        operator: as_operator,
                        operand,
                        ..
                    } if as_operator.as_ref() == "as" => match &left.ty {
                        TypeConstraint::ManagedReference {
                            ty: Some(type_key), ..
                        } => Some((operand.clone(), type_key.clone())),
                        _ => None,
                    },
                    _ => None,
                };
                let is_null_constant = matches!(&right.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::Null | ConstValue::I64(0) | ConstValue::I32(0)));
                if let Some((tested, type_key)) = tested_type
                    && is_null_constant
                    && ((operator.as_ref() == "!=") == positive)
                    && let Some(key) = key(&tested)
                    && self.stable.contains(&key)
                {
                    let mut facts = facts.clone();
                    facts.insert(key, type_key);
                    return facts;
                }
                facts.clone()
            }
            _ => facts.clone(),
        }
    }

    fn expression(
        &self,
        expression: Arc<SemanticExpression>,
        facts: &HashMap<String, TypeKey>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            parameter_types: types,
            arguments,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if types.is_empty() || types.len() != arguments.len() {
            return expression;
        }
        let types = types.clone();
        let mut rewritten: Vec<SemanticExpression> = arguments.iter().cloned().collect();
        for index in 0..arguments.len() {
            if !StructuredStaleArgumentPass::is_stale(
                &arguments[index],
                &types[index],
                self.lookup,
                &self.declaring,
                &self.type_handles,
            ) {
                continue;
            }

            // 已证是 T（或 T 的子类）的形参 / 局部：它就是源码里那个转型后的值。
            let proven_cast = key(&arguments[index]).and_then(|key| {
                let proven = facts.get(&key)?.clone();
                let TypeConstraint::ManagedReference {
                    ty: Some(target), ..
                } = &types[index]
                else {
                    return None;
                };
                if TypeKey::same_definition(&proven, target)
                    || self.lookup.is_some_and(|lookup| {
                        lookup.is_assignable_to(&proven, target, Some(&self.declaring))
                            == Some(true)
                    })
                {
                    Some(proven)
                } else {
                    None
                }
            });
            if let Some(proven) = proven_cast {
                rewritten[index] = SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: Arc::new(arguments[index].clone()),
                    },
                    TypeConstraint::ManagedReference {
                        ty: Some(proven),
                        evidence: arguments[index].evidence.clone(),
                    },
                    arguments[index].evidence.clone(),
                );
                continue;
            }

            // 若能查到被调方方法体且被调方实际读取该形参，则绝不是被 LTO 消掉的死实参——
            // 绝不静默把真实实参替换成 default/null！
            if Self::is_callee_known_to_read_parameter(&expression, index as i32, self.callees) {
                continue;
            }

            rewritten[index] = SemanticExpression::new(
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
                types[index].clone(),
                arguments[index].evidence.clone(),
            );
        }

        if rewritten == arguments.iter().cloned().collect::<Vec<_>>() {
            return expression;
        }
        let mut node = (*expression).clone();
        if let SemanticExpressionKind::Call {
            arguments: node_arguments,
            ..
        } = &mut node.kind
        {
            *node_arguments = Arc::from(rewritten);
        }
        Arc::new(node)
    }

    fn is_callee_known_to_read_parameter(
        call: &SemanticExpression,
        parameter_index: i32,
        callees: Option<&dyn ICalleeOutliningFacts>,
    ) -> bool {
        let Some(callees) = callees else {
            return false;
        };
        let SemanticExpressionKind::Call {
            dispatch,
            method: Some(method),
            ..
        } = &call.kind
        else {
            return false;
        };
        if *dispatch != CallDispatch::Direct {
            return false;
        }
        let Some(member) = callees.resolve_method(method) else {
            return false;
        };
        let Some(callee_body) = callees.member_body(&member) else {
            return false;
        };

        callee_body
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Parameter { index, .. } if *index == parameter_index as i32)
            })
    }
}

fn key(expression: &SemanticExpression) -> Option<String> {
    match &expression.kind {
        SemanticExpressionKind::Parameter { index, .. } => Some(format!("p{index}")),
        SemanticExpressionKind::Local { id, .. } => Some(format!("l{id}")),
        _ => None,
    }
}

/// `StructuredEntryTestedDoWhilePass.Children` 的本地镜像（见文件头口径）。
fn children_of(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut output = vec![(**then).clone()];
            if let Some(otherwise) = otherwise {
                output.push((**otherwise).clone());
            }
            output
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut output: Vec<StructuredStatement> = cases
                .iter()
                .map(|item| match item {
                    StructuredStatement::SwitchCase { body, .. } => (**body).clone(),
                    other => other.clone(),
                })
                .collect();
            output.push((**default).clone());
            output
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            let mut output = vec![(**body).clone()];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    output.push((*clause.body).clone());
                }
            } else if matches!(&**handler, StructuredStatement::Block { statements, .. } if !statements.is_empty())
            {
                output.push((**handler).clone());
            }
            if let Some(fin) = finally {
                output.push((**fin).clone());
            }
            output
        }
        _ => Vec::new(),
    }
}

impl StructuredStaleArgumentPass {
    /// 整个方法里不再被赋值的形参（一次都没有）与只赋值一次的局部：对它们记下的类型事实一路成立。
    fn stable_variables(body: &StructuredStatement, method: &SemanticMethod) -> HashSet<String> {
        #[derive(Default)]
        struct Assigned {
            map: HashMap<String, i32>,
        }
        impl Assigned {
            fn add(&mut self, key: String, delta: i32) {
                *self.map.entry(key).or_insert(0) += delta;
            }
            fn record(&mut self, statement: &SemanticStatement) {
                let writes = SemanticVariableWrites::of(statement);
                for id in writes.locals.iter() {
                    self.add(format!("l{id}"), 1);
                }
                for index in writes.parameters.iter() {
                    self.add(format!("p{index}"), 2);
                }
            }
            fn count(&mut self, statement: &StructuredStatement) {
                match statement {
                    StructuredStatement::Semantic { statement, .. } => {
                        self.record(statement);
                    }
                    StructuredStatement::For {
                        initializer,
                        extra_initializers,
                        iterator,
                        extra_iterators,
                        ..
                    } => {
                        self.record(initializer);
                        for extra in extra_initializers.iter() {
                            self.record(extra);
                        }
                        self.record(iterator);
                        for extra in extra_iterators.iter() {
                            self.record(extra);
                        }
                    }
                    StructuredStatement::ForEach {
                        item: Some(item), ..
                    } => {
                        if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                            self.add(format!("l{id}"), 2);
                        }
                    }
                    StructuredStatement::Using { resource, .. } => {
                        if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                            self.add(format!("l{id}"), 2);
                        }
                    }
                    StructuredStatement::Try {
                        exception, catches, ..
                    } => {
                        if let Some(ex) = exception
                            && let SemanticExpressionKind::Local { id, .. } = &ex.kind
                        {
                            self.add(format!("l{id}"), 2);
                        }
                        for clause in catches.iter() {
                            if let Some(ce) = &clause.exception
                                && let SemanticExpressionKind::Local { id, .. } = &ce.kind
                            {
                                self.add(format!("l{id}"), 2);
                            }
                        }
                    }
                    _ => {}
                }

                for child in children_of(statement) {
                    self.count(&child);
                }
            }
        }

        let mut assigned = Assigned::default();
        assigned.count(body);
        // lambda 体里写过的局部/形参随时可能被回调修改，不能当稳定变量。
        for captured_local in ExpressionInliningPass::captured_writes(body) {
            assigned.add(format!("l{captured_local}"), 2);
        }

        for lambda in StructuredExpressionWalk::all(body) {
            let SemanticExpressionKind::Lambda {
                structured_body, ..
            } = &lambda.kind
            else {
                continue;
            };
            let structured_statements = structured_body
                .as_deref()
                .map(StructuredExpressionWalk::semantics)
                .unwrap_or_default();
            for stmt in lambda
                .body_statements()
                .into_iter()
                .chain(structured_statements.iter())
            {
                for param_idx in SemanticVariableWrites::of(stmt).parameters.iter() {
                    assigned.add(format!("p{param_idx}"), 2);
                }
            }
        }
        let mut stable: HashSet<String> = HashSet::new();
        for parameter in method.parameters.iter() {
            if let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind
                && !assigned.map.contains_key(&format!("p{index}"))
            {
                stable.insert(format!("p{index}"));
            }
        }

        for (key, count) in assigned.map.iter() {
            if key.starts_with('l') && *count == 1 {
                stable.insert(key.clone());
            }
        }

        stable
    }

    /// 每次赋值都是类型指针的局部（元数据读出来定型成那个类，发射成 `Type t = typeof(T)`）。
    fn type_handle_locals(body: &StructuredStatement) -> HashSet<i32> {
        fn visit(
            statement: &StructuredStatement,
            handles: &mut HashSet<i32>,
            others: &mut HashSet<i32>,
        ) {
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
                if StructuredStaleArgumentPass::is_type_handle(value) {
                    handles.insert(*id);
                } else {
                    others.insert(*id);
                }
            }

            for child in children_of(statement) {
                visit(&child, handles, others);
            }
        }

        let mut handles: HashSet<i32> = HashSet::new();
        let mut others: HashSet<i32> = HashSet::new();
        visit(body, &mut handles, &mut others);
        handles.retain(|id| !others.contains(id));
        handles
    }

    fn is_type_handle(value: &SemanticExpression) -> bool {
        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("metadata.type:") || name.starts_with("typeof:"))
    }

    fn is_stale(
        argument: &SemanticExpression,
        declared: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        declaring: &TypeKey,
        type_handles: &HashSet<i32>,
    ) -> bool {
        let TypeConstraint::ManagedReference {
            ty: Some(target), ..
        } = declared
        else {
            return false;
        };
        if target.assembly.is_empty()
            || (target.namespace.as_ref() == "System" && target.name.as_ref() == "Object")
        {
            return false;
        }

        let holds_type = target.namespace.as_ref() == "System"
            && matches!(target.name.as_ref(), "Type" | "MemberInfo" | "RuntimeType");
        match &argument.kind {
            SemanticExpressionKind::RuntimeIntrinsic { .. } if Self::is_type_handle(argument) => {
                !holds_type
            }
            SemanticExpressionKind::Local { id, .. } if type_handles.contains(id) => !holds_type,
            SemanticExpressionKind::Local { .. }
                if matches!(
                    argument.ty,
                    TypeConstraint::Float { .. } | TypeConstraint::Enum { .. }
                ) || matches!(&argument.ty, TypeConstraint::Integer { width, .. } if *width <= 32) =>
            {
                true
            }
            SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => match &argument.ty {
                TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. } => true,
                TypeConstraint::ManagedReference {
                    ty: Some(source), ..
                } => {
                    !source.assembly.is_empty()
                        && !(source.namespace.as_ref() == "System"
                            && source.name.as_ref() == "Object")
                        && !Self::mentions_type_parameter(source)
                        && !Self::mentions_type_parameter(target)
                        && !(TypeKey::same_definition(source, target)
                            && Self::mentions_shared_object_argument(target))
                        && if ManagedArrayType::is_array_key(source) {
                            !ManagedArrayType::is_array_key(target)
                                && !matches!(
                                    target.name.as_ref(),
                                    "Array"
                                        | "IEnumerable"
                                        | "ICollection"
                                        | "IList"
                                        | "IEnumerable`1"
                                        | "ICollection`1"
                                        | "IList`1"
                                        | "IReadOnlyList`1"
                                        | "IReadOnlyCollection`1"
                                )
                        } else {
                            lookup.is_some_and(|lookup| {
                                lookup.is_assignable_to(source, target, Some(declaring))
                                    == Some(false)
                            }) && lookup.is_none_or(|lookup| {
                                lookup.is_assignable_to(target, source, Some(declaring))
                                    != Some(true)
                            })
                        }
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn mentions_type_parameter(key: &TypeKey) -> bool {
        SharedGenericUseFolding::is_type_parameter(key)
            || (!key.arguments().is_empty()
                && key.arguments().iter().any(Self::mentions_type_parameter))
    }

    fn mentions_shared_object_argument(key: &TypeKey) -> bool {
        !key.arguments().is_empty()
            && key.arguments().iter().any(|argument| {
                (argument.namespace.as_ref() == "System" && argument.name.as_ref() == "Object")
                    || Self::mentions_shared_object_argument(argument)
            })
    }
}
