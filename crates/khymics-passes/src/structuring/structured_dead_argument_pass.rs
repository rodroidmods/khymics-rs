//! Port of `Khymics.Decompiler/Structuring/StructuredDeadArgumentPass.cs` (123 lines):
//! LTO 的死实参消除：被调方不读的形参，调用方不再准备寄存器，但实参的计算还在（有调用，删不掉）：
//! <c>_ = des + "," + sys.ToString(); staMgr.SendAdEvent(0, null, false);</c>。
//! 紧挨着的这次调用上有一格写着默认值，被调方的体确实不读这一格、类型又对得上（只有一格对得上）：值就是这一格的实参。被调方不读，放回去行为不变。
//! 判据只来自被调方自己的体和形参类型。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticAbi, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::semantics::callee_outlining_facts::ICalleeOutliningFacts;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::shared_generic_use_folding::SharedGenericUseFolding;

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

pub(crate) static C_DA_PAIRS: crate::prof::Counter = crate::prof::Counter::new("da.pairs");
pub(crate) static C_DA_WITH_ARG: crate::prof::Counter = crate::prof::Counter::new("da.with_arg");
pub(crate) static C_DA_READ: crate::prof::Counter = crate::prof::Counter::new("da.read_params");
pub(crate) static C_DA_READ_NONE: crate::prof::Counter = crate::prof::Counter::new("da.read_none");

/// C# `StructuredDeadArgumentPass : IStructuredResugaringPass`。
pub struct StructuredDeadArgumentPass;

impl IStructuredResugaringPass for StructuredDeadArgumentPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        match context.callees.as_deref() {
            Some(facts) => {
                let mut read_cache: HashMap<MethodKey, Option<Arc<HashSet<i32>>>> = HashMap::new();
                Box::new(Self::block(&body, facts, &mut read_cache))
            }
            None => body,
        }
    }
}

impl StructuredDeadArgumentPass {
    /// C# `Block`。
    fn block(
        block: &StructuredStatement,
        facts: &dyn ICalleeOutliningFacts,
        read_cache: &mut HashMap<MethodKey, Option<Arc<HashSet<i32>>>>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| Self::nested(statement, facts, read_cache))
            .collect();
        let mut changed = output.iter().ne(statements.iter());

        let mut index = 0;
        while index + 1 < output.len() {
            let pair = Self::try_pair(&output, index, facts, read_cache);
            if let Some(rewritten_next) = pair {
                output[index + 1] = rewritten_next;
                output.remove(index);
                changed = true;
            }
            index += 1;
        }

        if changed {
            StructuredStatementFactory::block(output)
        } else {
            block.clone()
        }
    }

    /// 一对相邻语句的试折：index 句是 Expression 且类型非 Unknown，index+1 句带 Call 且能填死实参。
    fn try_pair(
        output: &[StructuredStatement],
        index: usize,
        facts: &dyn ICalleeOutliningFacts,
        read_cache: &mut HashMap<MethodKey, Option<Arc<HashSet<i32>>>>,
    ) -> Option<StructuredStatement> {
        let discarded = match &output[index] {
            StructuredStatement::Semantic { statement, .. }
                if matches!(
                    &statement.kind,
                    SemanticStatementKind::Expression { value } if !matches!(value.ty, TypeConstraint::Unknown { .. })
                ) =>
            {
                let SemanticStatementKind::Expression { value } = &statement.kind else {
                    unreachable!("checked above")
                };
                value.clone()
            }
            _ => return None,
        };
        let (following_evidence, next) = match &output[index + 1] {
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => (evidence, statement),
            _ => return None,
        };
        let call = Self::carried(next)?;
        let rewritten = Self::with_argument(&call, &discarded, facts, read_cache)?;
        Some(StructuredStatement::Semantic {
            statement: Self::replaced(next, rewritten),
            evidence: following_evidence.clone(),
        })
    }

    /// C# `Nested`。
    fn nested(
        statement: &StructuredStatement,
        facts: &dyn ICalleeOutliningFacts,
        read_cache: &mut HashMap<MethodKey, Option<Arc<HashSet<i32>>>>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement, facts, read_cache),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::block(then, facts, read_cache)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::block(otherwise, facts, read_cache))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::block(body, facts, read_cache)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::block(body, facts, read_cache)),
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
                body: Box::new(Self::block(body, facts, read_cache)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::block(body, facts, read_cache)),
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
                initializer: initializer.clone(),
                body: Box::new(Self::block(body, facts, read_cache)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| match case {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::block(body, facts, read_cache)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::block(default, facts, read_cache)),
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
                body: Box::new(Self::block(body, facts, read_cache)),
                handler: Box::new(Self::block(handler, facts, read_cache)),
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
                            .map(|clause| CatchClause {
                                body: Box::new(Self::block(&clause.body, facts, read_cache)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::block(fin, facts, read_cache))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// C# `Carried`。
    fn carried(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Assign { value, .. }
            | SemanticStatementKind::Return { value: Some(value) }
                if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                Some(match &statement.kind {
                    SemanticStatementKind::Expression { value }
                    | SemanticStatementKind::Assign { value, .. } => value.clone(),
                    SemanticStatementKind::Return { value } => value.clone().unwrap(),
                    _ => unreachable!("checked above"),
                })
            }
            _ => None,
        }
    }

    /// C# `Replaced`。
    fn replaced(statement: &SemanticStatement, call: Arc<SemanticExpression>) -> SemanticStatement {
        let kind = match &statement.kind {
            SemanticStatementKind::Expression { .. } => {
                SemanticStatementKind::Expression { value: call }
            }
            SemanticStatementKind::Assign { target, .. } => SemanticStatementKind::Assign {
                target: target.clone(),
                value: call,
            },
            SemanticStatementKind::Return { .. } => {
                SemanticStatementKind::Return { value: Some(call) }
            }
            _ => return statement.clone(),
        };
        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    /// 被调方读了哪些形参：只取决于被调方自己的体，跨方法复用（以前每个调用方方法都重取
    /// 本体深拷贝并重走全部表达式）。只缓存拿得到体的结果：提升失败可能是暂时性的。
    fn read_parameters(
        method: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Arc<HashSet<i32>>> {
        static CACHE: std::sync::OnceLock<
            std::sync::Mutex<HashMap<MethodKey, Option<Arc<HashSet<i32>>>>>,
        > = std::sync::OnceLock::new();
        let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
        if let Some(cached) = cache.lock().ok().and_then(|guard| guard.get(method).cloned()) {
            return cached;
        }
        let computed = C_DA_READ.time(|| {
            facts.resolve_method(method).and_then(|member| {
                facts.member_body(&member).map(|body| {
                let mut read: HashSet<i32> = HashSet::new();
                for block in body.blocks.iter() {
                    for statement in block.statements.iter() {
                        SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
                            if let SemanticExpressionKind::Parameter { index, .. } = &node.kind {
                                read.insert(*index);
                            }
                        });
                    }
                }
                    Arc::new(read)
                })
            })
        });
        if computed.is_none() {
            C_DA_READ_NONE.count();
        }
        if computed.is_some()
            && let Ok(mut guard) = cache.lock()
        {
            guard.insert(method.clone(), computed.clone());
        }
        computed
    }

    /// C# `WithArgument`。
    fn with_argument(
        call: &Arc<SemanticExpression>,
        value: &SemanticExpression,
        facts: &dyn ICalleeOutliningFacts,
        read_cache: &mut HashMap<MethodKey, Option<Arc<HashSet<i32>>>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver,
            arguments,
            parameter_types,
            dispatch,
            ..
        } = &call.kind
        else {
            return None;
        };
        if *dispatch != CallDispatch::Direct
            || parameter_types.is_empty()
            || parameter_types.len() != arguments.len()
            || receiver
                .as_ref()
                .is_some_and(|receiver| !Self::is_stable(receiver))
        {
            return None;
        }
        // 同一被调方的「读了哪些形参」在整棵结构化树上只算一次；以前每个相邻对都重取
        // 本体（深拷贝）并重走全部表达式（大方法上被采样到秒级）。
        let read = if let Some(cached) = read_cache.get(method) {
            cached.clone()?
        } else {
            let computed = Self::read_parameters(method, facts);
            read_cache.insert(method.clone(), computed.clone());
            computed?
        };
        let slots: Vec<usize> = (0..arguments.len())
            .filter(|&index| {
                Self::is_default(&arguments[index])
                    && !read.contains(&(index as i32))
                    && Self::fits(&value.ty, &parameter_types[index])
            })
            .collect();
        // 实参从左到右求值：这一格前面的实参不能有副作用，否则挪到它们后面就换了先后。
        if slots.len() == 1 && arguments[..slots[0]].iter().all(Self::is_stable) {
            let mut rewritten = (**call).clone();
            if let SemanticExpressionKind::Call {
                arguments: rewritten_arguments,
                ..
            } = &mut rewritten.kind
            {
                let mut items: Vec<SemanticExpression> = rewritten_arguments.to_vec();
                items[slots[0]] = value.clone();
                *rewritten_arguments = Arc::from(items);
            }
            return Some(Arc::new(rewritten));
        }
        None
    }

    /// C# `IsDefault`。
    fn is_default(argument: &SemanticExpression) -> bool {
        matches!(
            &argument.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"
        ) || (matches!(argument.kind, SemanticExpressionKind::Unknown { .. })
            && SemanticAbi::is_placeholder(argument))
            || matches!(
                &argument.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Null | ConstValue::Bool(false),
                    ..
                }
            )
            || SemanticConstants::try_int64(argument) == Some(0)
    }

    /// C# `IsStable`。
    fn is_stable(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
        )
    }

    /// C# `Fits`。
    fn fits(value: &TypeConstraint, parameter: &TypeConstraint) -> bool {
        match (value, parameter) {
            // 共享泛型的读（`List<string>` 的 get_Item）类型还是 T / object。
            (
                TypeConstraint::ManagedReference { ty: from, .. },
                TypeConstraint::ManagedReference { ty: Some(to), .. },
            ) => {
                from.as_ref()
                    .is_some_and(|known| TypeKey::same_definition(known, to))
                    || SharedGenericUseFolding::may_hold_shared_argument(value)
            }
            (
                TypeConstraint::ManagedValue { ty: from, .. },
                TypeConstraint::ManagedValue { ty: to, .. },
            ) => TypeKey::same_definition(from, to),
            (
                TypeConstraint::Integer { width: from, .. },
                TypeConstraint::Integer { width: to, .. },
            ) => from == to,
            (
                TypeConstraint::Float { width: from, .. },
                TypeConstraint::Float { width: to, .. },
            ) => from == to,
            (TypeConstraint::Enum { ty: from, .. }, TypeConstraint::Enum { ty: to, .. }) => {
                TypeKey::same_definition(from, to)
            }
            _ => false,
        }
    }
}
