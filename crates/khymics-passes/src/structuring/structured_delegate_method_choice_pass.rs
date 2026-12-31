//! Port of `Khymics.Decompiler/Structuring/StructuredDelegateMethodChoicePass.cs` (169 lines):
//! 委托构造的方法在运行时才选定：clang 把各分支末尾一样的 <c>X(new D(this, M))</c> 合并成一份，方法指针成了分支里各赋一次的局部
//! （MainMenu.InitializeMainMenu：<c>if (mix) x2 = LoadMixLevels; else if (lock) x2 = LoadLockLevels; …; mode.InitializeUI(new UnityAction(this, x2));</c>），
//! 或者成了一次选择（GameUI.Initialize：<c>new UnityAction(this, isChallengeMode ? GoForDirectHomeScreen : OnNextClick)</c>）。
//! C# 没有「方法指针」值：发射出来是 <c>object x2 = …; new UnityAction(this, (long)x2)</c>，编不过（CS0428 / CS0149 / CS8917）。
//! <para>
//! 把委托构造分到每一个方法上：局部的每次赋值改成 <c>x2 = new D(this, M)</c>（局部随之定成委托类型，唯一的那次构造换成 x2）；
//! 选择改成两颗委托的选择。委托构造没有副作用，目标只求一次（选择只走一臂；局部各赋值处的目标与构造处是同一个值：this、
//! 静态方法的空目标、没被改写过的形参），换个位置看不出差别。
//! 判据只看 IR：方法实参是 <c>metadata.method</c> 用法（只有委托构造才拿方法指针当实参），局部的其余赋值只能是 Uninitialized / Default 占位。
//! </para>

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
};

use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredDelegateMethodChoicePass : IStructuredResugaringPass`。
pub struct StructuredDelegateMethodChoicePass;

impl IStructuredResugaringPass for StructuredDelegateMethodChoicePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let choices = Self::choices(&body);
        if choices.is_empty()
            && !StructuredExpressionWalk::all(&body)
                .iter()
                .any(|node| Self::is_selected_delegate(node))
        {
            return body;
        }

        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        let mapped = StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| {
                if Self::is_selected_delegate(&expression) {
                    return Self::split_select(&expression);
                }
                if let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind
                    && arguments.len() == 2
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[1].kind
                    && choices.contains_key(id)
                {
                    let mut local = arguments[1].clone();
                    local.ty = expression.ty.clone();
                    return Arc::new(local);
                }
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && let Some(creation) = choices.get(id)
                {
                    let mut rewritten = (*expression).clone();
                    rewritten.ty = creation.ty.clone();
                    return Arc::new(rewritten);
                }
                expression
            },
            none,
        );
        if choices.is_empty() {
            Box::new(mapped)
        } else {
            Box::new(Self::map_assignments(&mapped, &|assign| {
                Self::rewrite_assign(assign, &choices)
            }))
        }
    }
}

impl StructuredDelegateMethodChoicePass {
    /// C# `MapAssignments` 里对单句 Assign 的改写。
    fn rewrite_assign(
        assign: &SemanticStatement,
        choices: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> SemanticStatement {
        let SemanticStatementKind::Assign { target, value } = &assign.kind else {
            return assign.clone();
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return assign.clone();
        };
        let Some(creation) = choices.get(id) else {
            return assign.clone();
        };
        if !Self::is_method_usage(value) && !Self::is_selected_method(value) {
            return assign.clone();
        }
        let with_value = Self::creation_with_method(creation, value);
        let new_value = if Self::is_method_usage(value) {
            with_value
        } else {
            Self::split_select(&with_value)
        };
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: new_value,
            },
            evidence: assign.evidence.clone(),
        }
    }

    /// `creation with { Arguments = [creation.Arguments[0], value] }`。
    fn creation_with_method(
        creation: &Arc<SemanticExpression>,
        value: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        let mut rewritten = (**creation).clone();
        if let SemanticExpressionKind::NewObject { arguments, .. } = &mut rewritten.kind {
            let first = arguments[0].clone();
            *arguments = Arc::from(vec![first, value.clone()]);
        }
        Arc::new(rewritten)
    }

    /// <summary>
    /// 每次赋值都是方法用法（至少一次）、方法用法的选择或占位，所有的读都是同一种委托、同一目标的构造的方法实参（两个分支各自构造好几颗、只有方法不同，
    /// clang 合成一份，方法选一次）、构造的目标稳定的局部 → 那次构造。构造好几次的共用一颗委托：委托按目标和方法比较，看不出差别。
    /// </summary>
    fn choices(body: &StructuredStatement) -> HashMap<i32, Arc<SemanticExpression>> {
        let assignments = Self::assignments(body);
        let mut fits: HashMap<i32, bool> = HashMap::new();
        let mut usages: HashSet<i32> = HashSet::new();
        for assign in &assignments {
            let SemanticStatementKind::Assign { target, value } = &assign.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            let usage = Self::is_method_usage(value) || Self::is_selected_method(value);
            if usage {
                usages.insert(*id);
            }
            let previous = fits.get(id).copied().unwrap_or(true);
            fits.insert(*id, previous && (usage || Self::is_placeholder(value)));
        }

        let mut reassigned: HashSet<i32> = HashSet::new();
        let mut definitions: HashMap<i32, i32> = HashMap::new();
        for assign in &assignments {
            let SemanticStatementKind::Assign { target, .. } = &assign.kind else {
                continue;
            };
            match &target.kind {
                SemanticExpressionKind::Parameter { index, .. } => {
                    reassigned.insert(*index);
                }
                SemanticExpressionKind::Local { id, .. } => {
                    *definitions.entry(*id).or_insert(0) += 1;
                }
                _ => {}
            }
        }
        let counts = StructuredExpressionWalk::count_locals(body);

        // 按方法实参的那颗局部分组（C# GroupBy 保序取 First；此处用 IndexMap 保插入序）。
        let mut groups: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for node in StructuredExpressionWalk::all(body) {
            let SemanticExpressionKind::NewObject {
                arguments, members, ..
            } = &node.kind
            else {
                continue;
            };
            if arguments.len() == 2
                && members.is_empty()
                && let SemanticExpressionKind::Local { id, .. } = &arguments[1].kind
            {
                groups.entry(*id).or_default().push(node.clone());
            }
        }

        let mut choices: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (key, group) in &groups {
            let first = &group[0];
            let SemanticExpressionKind::NewObject {
                object_type: first_type,
                arguments: first_arguments,
                ..
            } = &first.kind
            else {
                unreachable!("checked above")
            };
            if fits.get(key).copied().unwrap_or(false)
                && usages.contains(key)
                && counts.get(key).copied().unwrap_or(0)
                    == definitions.get(key).copied().unwrap_or(0) + group.len() as i32
                && Self::is_stable_target(&first_arguments[0], &reassigned)
                && group.iter().all(|creation| {
                    matches!(&creation.kind, SemanticExpressionKind::NewObject { object_type, arguments, .. }
                        if object_type == first_type
                            && StructuralEquality::equal_expression(&arguments[0], &first_arguments[0]))
                })
            {
                choices.insert(*key, first.clone());
            }
        }
        choices
    }

    /// <summary>赋给局部的一次选择，两臂都是方法用法。</summary>
    fn is_selected_method(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if arguments.len() == 3
                    && SemanticSubstitution::is_select(name)
                    && Self::is_method_usage(&arguments[1])
                    && Self::is_method_usage(&arguments[2])
        )
    }

    /// <summary>委托的目标在各赋值处与构造处是同一个值：this / 没被改写过的形参，或常量（静态方法的空目标）。</summary>
    fn is_stable_target(target: &SemanticExpression, reassigned: &HashSet<i32>) -> bool {
        match &target.kind {
            SemanticExpressionKind::Parameter { index, .. } => !reassigned.contains(index),
            SemanticExpressionKind::Constant { .. } => true,
            _ => false,
        }
    }

    /// <summary><c>new D(t, c ? M1 : M2)</c>：两臂都是方法用法（目标求一次：选择只走一臂）。</summary>
    fn is_selected_delegate(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::NewObject {
            arguments, members, ..
        } = &expression.kind
        else {
            return false;
        };
        if arguments.len() != 2 || !members.is_empty() {
            return false;
        }
        matches!(
            &arguments[1].kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments: select_arguments, .. }
                if select_arguments.len() == 3
                    && SemanticSubstitution::is_select(name)
                    && Self::is_method_usage(&select_arguments[1])
                    && Self::is_method_usage(&select_arguments[2])
        )
    }

    /// C# `SplitSelect`。
    fn split_select(creation: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::NewObject { arguments, .. } = &creation.kind else {
            return creation.clone();
        };
        let select = &arguments[1];
        let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
            name,
            arguments: select_arguments,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
        } = &select.kind
        else {
            return creation.clone();
        };
        let first_creation = Self::creation_with_method(creation, &select_arguments[1]);
        let second_creation = Self::creation_with_method(creation, &select_arguments[2]);
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: Arc::from(vec![
                    select_arguments[0].clone(),
                    (*first_creation).clone(),
                    (*second_creation).clone(),
                ]),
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
            ty: creation.ty.clone(),
            evidence: select.evidence.clone(),
        })
    }

    /// C# `IsMethodUsage`。
    fn is_method_usage(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("metadata.method:")
        )
    }

    /// C# `IsPlaceholder`。
    fn is_placeholder(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if (name.as_ref() == "Uninitialized" || name.as_ref() == "Default")
                    && arguments.is_empty()
        )
    }

    /// C# `Assignments`。
    fn assignments(statement: &StructuredStatement) -> Vec<SemanticStatement> {
        match statement {
            StructuredStatement::Semantic { statement, .. }
                if matches!(statement.kind, SemanticStatementKind::Assign { .. }) =>
            {
                vec![statement.clone()]
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().flat_map(Self::assignments).collect()
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                let mut output = vec![initializer.clone(), iterator.clone()];
                output.extend(Self::assignments(body));
                output
            }
            _ => children(statement)
                .iter()
                .flat_map(Self::assignments)
                .collect(),
        }
    }

    /// C# `MapAssignments`。
    fn map_assignments<F>(block: &StructuredStatement, map: &F) -> StructuredStatement
    where
        F: Fn(&SemanticStatement) -> SemanticStatement,
    {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(statements.iter().map(|statement| match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } if matches!(semantic.kind, SemanticStatementKind::Assign { .. }) => {
                StructuredStatement::Semantic {
                    statement: map(semantic),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: map(initializer),
                condition: condition.clone(),
                iterator: map(iterator),
                body: Box::new(Self::map_assignments(body, map)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            _ => StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                Self::map_assignments(child, map)
            }),
        }))
    }
}

/// C# `Children`（借 MapChildren 收集直接子块）。
fn children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    let collected: RefCell<Vec<StructuredStatement>> = RefCell::new(Vec::new());
    StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
        collected.borrow_mut().push(child.clone());
        child.clone()
    });
    collected.into_inner()
}
