//! Port of `Khymics.Decompiler/Structuring/RegisterMotionPass.cs` (516 lines):
//! 把"只在寄存器上算"的赋值往前挪，挪到它的操作数刚算出来的地方。
//!
//! 编译器排指令时会把无关的运算往后拖（填流水线、复用寄存器），源码里紧挨着的一句于是被
//! 别的语句隔开：
//! ```text
//! v1 = _pauseDurationCrit;
//! _pauseDurationCrit = 0f;      // 源码里这句在最后
//! v8 = v509 - v1;               // 源码里这句紧跟着上面的读
//! ```
//! 中间隔着一条语句，"定义紧邻使用"就不成立，表达式代入一句也折不动，读者只能自己把
//! 三行拼回一行。
//!
//! 只挪纯寄存器运算：操作数全是局部、形参、常量，不读堆也不写任何东西。这种表达式挪到哪里
//! 都观察不出差别——前提是别越过对它的操作数的写，也别越过对它目标的读写。整数除法与取余
//! 例外：它们会抛，越过一次可能抛的调用就改变了先抛哪个。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::expression_inlining_pass::ExpressionInliningPass;
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structured_try_scope::StructuredTryScope;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `RegisterMotionPass : IStructuredResugaringPass`。
pub struct RegisterMotionPass;

impl Default for RegisterMotionPass {
    fn default() -> Self {
        Self
    }
}

impl RegisterMotionPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_block(
        block: &StructuredStatement,
        captured: &HashSet<i32>,
        in_try: bool,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = statements
            .iter()
            .map(|stmt| Self::rewrite_nested(stmt, captured, in_try))
            .collect();
        let suspension_results = Self::suspension_results(&statements);
        for index in 1..statements.len() {
            let copy_of_local_defined_above = Self::copied_local(&statements[index]).is_some_and(
                |copied| {
                    statements[..index].iter().any(|statement| {
                        matches!(statement, StructuredStatement::Semantic { statement: inner, .. } if Self::defined(inner) == Some(copied))
                    })
                },
            );
            let mut moved = index;
            while moved > 0
                && !Self::reads_suspension_result(&statements[moved - 1], &suspension_results)
                && Self::can_swap(
                    &statements[moved - 1],
                    &statements[moved],
                    copy_of_local_defined_above,
                    captured,
                    in_try,
                )
            {
                statements.swap(moved - 1, moved);
                moved -= 1;
            }
        }

        StructuredStatementFactory::block(statements)
    }

    /// 存着 await 结果的局部（以及由它算出来的局部）。`x = await …; Use(x)` 把 x 代回去之后
    /// Use 那句就是挂起点，越过它和越过 await 是一回事：循环尾的自增会排到挂起之前。
    fn suspension_results(statements: &[StructuredStatement]) -> HashSet<i32> {
        let mut results: HashSet<i32> = HashSet::new();
        for statement in statements {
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
                let walk_all = SemanticExpressionWalk::all(Some(value));
                let is_suspension = walk_all.iter().any(|node| Self::is_suspension(node));
                if is_suspension
                    || Self::reads_expression(value)
                        .iter()
                        .any(|r| results.contains(r))
                {
                    results.insert(*id);
                }
            }
        }

        results
    }

    fn reads_suspension_result(statement: &StructuredStatement, results: &HashSet<i32>) -> bool {
        results.len() > 0
            && matches!(statement, StructuredStatement::Semantic { statement: inner, .. } if Self::reads_statement(inner).iter().any(|r| results.contains(r)))
    }

    /// `field = t` / `u = t` 里被抄出去的那个 t。
    fn copied_local(statement: &StructuredStatement) -> Option<i32> {
        if let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
            && let SemanticExpressionKind::Local { id, .. } = &value.kind
            && Self::is_pure_location(target)
        {
            return Some(*id);
        }
        None
    }

    fn rewrite_nested(
        statement: &StructuredStatement,
        captured: &HashSet<i32>,
        in_try: bool,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, captured, in_try),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, captured, in_try)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise, captured, in_try))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, captured, in_try)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, captured, in_try)),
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
                body: Box::new(Self::rewrite_block(body, captured, in_try)),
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
                body: Box::new(Self::rewrite_block(body, captured, true)),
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
                body: Box::new(Self::rewrite_block(body, captured, true)),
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
                                body: Box::new(Self::rewrite_block(body, captured, in_try)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, captured, in_try)),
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
                body: Box::new(Self::rewrite_block(body, captured, true)),
                handler: Box::new(Self::rewrite_block(
                    handler,
                    captured,
                    in_try || finally.is_some(),
                )),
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
                                body: Box::new(Self::rewrite_block(
                                    &clause.body,
                                    captured,
                                    in_try || finally.is_some(),
                                )),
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
                    .map(|fin| Box::new(Self::rewrite_block(fin, captured, in_try))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// `later` 能不能挪到 `earlier` 之前。两种可以动的语句：纯寄存器运算赋给局部（往操作数
    /// 旁边靠），以及 `field = t` / `u = t` 这种把拷贝写出去的句子（往 `t = …` 旁边靠）。
    /// 后者是编译器在覆写字段之前先把旧值抄进寄存器；挪到覆写之前，后面的代入就能写成源码里的
    /// `LastInputWasDrag = isDragging; isDragging = false`。拷贝只在 `t = …` 就在这个块里更早处
    /// 时才往上靠（`copyDefinedAbove`）：t 定义在别处（循环里算出来的结果）时挪上去靠不到任何
    /// 东西，只会把 `r.a = x; r.b = t; r.c = y` 这种按字段顺序写好的句子打乱。
    fn can_swap(
        earlier: &StructuredStatement,
        later: &StructuredStatement,
        copy_defined_above: bool,
        captured: &HashSet<i32>,
        in_try: bool,
    ) -> bool {
        let (assign_target, assign_value) = match later {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } => (target, value),
            _ => return false,
        };
        let StructuredStatement::Semantic {
            statement: previous,
            ..
        } = earlier
        else {
            return false;
        };

        // 绝不可把语句挪到 return / throw / branch 之前。
        if matches!(
            previous.kind,
            SemanticStatementKind::Return { .. }
                | SemanticStatementKind::Throw { .. }
                | SemanticStatementKind::Branch { .. }
                | SemanticStatementKind::ConditionalBranch { .. }
                | SemanticStatementKind::IndirectBranch { .. }
        ) {
            return false;
        }

        // await / yield return 是挂起点（await 还可能在那里抛出）：越过它，循环体尾的自增就挪到了挂起之前，
        // 源码的语句次序变了，await 异常路上看到的局部值也变了。
        if SemanticExpressionWalk::all_statement(previous)
            .iter()
            .any(|node| Self::is_suspension(node))
        {
            return false;
        }

        let target_local = match &assign_target.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        };
        // try/using/foreach 体内，绝不可把对局部/字段的写提前挪到可能抛异常的语句之前（catch/finally 会观察到提前写入的值）。
        if in_try && StructuredTryScope::may_throw(earlier) {
            return false;
        }

        // 被 lambda 捕获的局部写不可越过调用（回调可能读到它）。
        if target_local.is_some_and(|id| captured.contains(&id)) && Self::has_call(previous) {
            return false;
        }

        // 值类型形参的字段写 `p.x = t` 不能越过对 `p` 的读/写（引用类型形参包括 `this` 的字段写改的是堆对象字段而非形参本身，
        // 同字段别名已由 TouchesStorage 守住，不能因此拦住 `this.b = copy` 越过 `this.a = x`）。
        if target_local.is_none()
            && let Some(target_param) = Self::root_parameter_node(assign_target)
            && !matches!(target_param.ty, TypeConstraint::ManagedReference { .. })
            && let SemanticExpressionKind::Parameter {
                index: target_index,
                ..
            } = &target_param.kind
        {
            let target_index = *target_index;
            if Self::writes_parameter(previous, target_index)
                || SemanticExpressionWalk::all_statement(previous).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Parameter { index, .. } if *index == target_index)
                })
            {
                return false;
            }
        }
        let move_copy_use = matches!(assign_value.kind, SemanticExpressionKind::Local { .. })
            && Self::is_pure_location(assign_target);
        if move_copy_use && !copy_defined_above {
            // 抄的是别处算出来的值：既不按拷贝往定义靠，也不能当纯寄存器运算往上飘——
            // 那会把 `r.b = t` 一路推到块顶，越过前面的 `r.a = x`。
            return false;
        }

        let move_register = target_local.is_some() && Self::is_register_pure(assign_value);
        if !move_register && !move_copy_use {
            return false;
        }

        if move_copy_use
            && (Self::has_call(previous) || Self::touches_storage(previous, assign_target))
        {
            return false;
        }

        let reads = Self::reads_expression(assign_value);
        let defined = Self::defined(previous);
        // 后面的写不能越过前面的读：`Use(i); i = i + 1` 若对调，循环体就先改 i。
        // 以前只在「前面也是给局部赋值」时检查，纯调用 / 表达式当 earlier 就被放过了。
        if let Some(target_id) = target_local
            && ((defined.is_some_and(|written| written == target_id))
                || Self::reads_statement(previous).contains(&target_id))
        {
            return false;
        }

        // 字段写 `t.z = w` 写的是 t 的存储：越过 `t = v` 就被整体赋值盖掉（引用类型则改到了旧对象上）；
        // 值类型的 t 还不能越过对 t 的整体读（`u = t` 抄走的是旧的 z）。
        if target_local.is_none()
            && let Some(root) = Self::root_local(assign_target)
            && matches!(&root.kind, SemanticExpressionKind::Local { id, .. } if defined == Some(*id) || Self::is_value_storage(root) && Self::reads_statement(previous).contains(id))
        {
            return false;
        }

        // 反过来，读值类型 t 的寄存器运算不能越过前面对 t 某个字段的写。
        if let SemanticStatementKind::Assign {
            target: field_written,
            ..
        } = &previous.kind
            && let SemanticExpressionKind::Field { .. } = &field_written.kind
            && let Some(partial) = Self::root_local(field_written)
            && Self::is_value_storage(partial)
            && matches!(&partial.kind, SemanticExpressionKind::Local { id, .. } if reads.contains(id))
        {
            return false;
        }

        // 形参也是存储（被重新赋值的形参、写调用方变量的 out / ref 形参）：读它的运算不能越过对它的写
        // （TextureDetector.GetTextureIndex：`terrain = GetComponent(); x21 = terrain;` 对调之后测的是 out 形参的旧值）。
        if SemanticExpressionWalk::all(Some(assign_value))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Parameter { index, .. } if Self::writes_parameter(previous, *index))
            })
        {
            return false;
        }

        // 局部同理：按 out / ref 交给调用的局部在调用里被写（`TryParse(s, out r); o = (object)r` 对调之后装的是旧的 r）。
        if reads
            .iter()
            .any(|read| Self::passes_local_by_reference(previous, *read))
        {
            return false;
        }

        match defined {
            None => true,
            Some(source) => !reads.contains(&source),
        }
    }

    /// 语句有没有把局部 `id` 按地址交给调用：形参类型是 ByRef；不知道形参类型时，
    /// 不是引用类型的局部保守按会写算（帧槽恢复把 `&t` 写成了 t 本身）。
    fn passes_local_by_reference(statement: &SemanticStatement, id: i32) -> bool {
        for node in SemanticExpressionWalk::all_statement(statement) {
            let (arguments, parameters): (&[SemanticExpression], &[TypeConstraint]) =
                match &node.kind {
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
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => (arguments, &[]),
                    _ => continue,
                };
            for (at, argument) in arguments.iter().enumerate() {
                if let SemanticExpressionKind::Local { id: passed_id, .. } = &argument.kind
                    && *passed_id == id
                {
                    let by_ref = if !parameters.is_empty()
                        && at < parameters.len()
                        && !matches!(parameters[at], TypeConstraint::Unknown { .. })
                    {
                        matches!(parameters[at], TypeConstraint::ManagedByRef { .. })
                    } else {
                        !matches!(argument.ty, TypeConstraint::ManagedReference { .. })
                    };
                    if by_ref {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// 语句会不会改写形参 `index`：整句赋给它或它上面的字段，或把它按地址交给调用
    /// （形参类型是 ByRef；不知道时不是引用类型的形参保守按会写算）。
    fn writes_parameter(statement: &SemanticStatement, index: i32) -> bool {
        let assigned = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if Self::root_parameter(target) == Some(index));
        if assigned {
            return true;
        }
        for node in SemanticExpressionWalk::all_statement(statement) {
            let (arguments, parameters): (&[SemanticExpression], &[TypeConstraint]) =
                match &node.kind {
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
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => (arguments, &[]),
                    _ => continue,
                };
            for (at, argument) in arguments.iter().enumerate() {
                if let SemanticExpressionKind::Parameter {
                    index: passed_index,
                    ..
                } = &argument.kind
                    && *passed_index == index
                {
                    let by_ref = if !parameters.is_empty()
                        && at < parameters.len()
                        && !matches!(parameters[at], TypeConstraint::Unknown { .. })
                    {
                        matches!(parameters[at], TypeConstraint::ManagedByRef { .. })
                    } else {
                        !matches!(argument.ty, TypeConstraint::ManagedReference { .. })
                    };
                    if by_ref {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn root_parameter(expression: &SemanticExpression) -> Option<i32> {
        Self::root_parameter_node(expression).and_then(|node| match &node.kind {
            SemanticExpressionKind::Parameter { index, .. } => Some(*index),
            _ => None,
        })
    }

    fn root_parameter_node(expression: &SemanticExpression) -> Option<&SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Parameter { .. } => Some(expression),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::root_parameter_node(receiver),
            _ => None,
        }
    }

    fn is_suspension(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Await { .. })
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "yield.return" || name.as_ref() == "yield.break")
    }

    /// 字段访问沿接收者一路走到的局部：`t.a.z` 的 t。
    fn root_local(expression: &SemanticExpression) -> Option<&SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => Some(expression),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::root_local(receiver),
            _ => None,
        }
    }

    /// 字段就长在局部自己的存储里：不是已知的引用类型都按值类型算。
    fn is_value_storage(local: &SemanticExpression) -> bool {
        !matches!(local.ty, TypeConstraint::ManagedReference { .. })
    }

    fn is_pure_location(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_register_pure(receiver),
            _ => false,
        }
    }

    fn has_call(statement: &SemanticStatement) -> bool {
        matches!(
            statement.kind,
            SemanticStatementKind::MemoryFence { .. }
                | SemanticStatementKind::StoreIntrinsic { .. }
        ) || SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|item| {
                matches!(
                    item.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                        | SemanticExpressionKind::Lambda { .. }
                        | SemanticExpressionKind::Await { .. }
                        | SemanticExpressionKind::Dereference { .. }
                        | SemanticExpressionKind::AddressOf { .. }
                        | SemanticExpressionKind::RuntimeIntrinsic { .. }
                )
            })
    }

    fn touches_storage(statement: &SemanticStatement, target: &SemanticExpression) -> bool {
        if matches!(
            statement.kind,
            SemanticStatementKind::MemoryFence { .. }
                | SemanticStatementKind::StoreIntrinsic { .. }
        ) {
            return true;
        }

        if let SemanticStatementKind::Assign {
            target: written, ..
        } = &statement.kind
            && (matches!(written.kind, SemanticExpressionKind::Dereference { .. })
                || Self::overlaps_storage(written, target))
        {
            return true;
        }

        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|item| {
                matches!(item.kind, SemanticExpressionKind::Dereference { .. })
                    || Self::overlaps_storage(item, target)
            })
    }

    /// 两处存储相等，或一处是另一处值类型前缀字段（如 `this.pos` 与 `this.pos.x`）的祖先。
    fn overlaps_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if Self::same_storage(left, right) {
            return true;
        }

        let mut cur = left;
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &cur.kind
            && matches!(receiver.kind, SemanticExpressionKind::Field { .. })
        {
            if Self::same_storage(receiver, right) {
                return true;
            }
            cur = receiver;
        }

        let mut cur = right;
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &cur.kind
            && matches!(receiver.kind, SemanticExpressionKind::Field { .. })
        {
            if Self::same_storage(left, receiver) {
                return true;
            }
            cur = receiver;
        }

        false
    }

    fn same_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: first_id, .. },
                SemanticExpressionKind::Local { id: second_id, .. },
            ) => first_id == second_id,
            (
                SemanticExpressionKind::Parameter {
                    index: first_index, ..
                },
                SemanticExpressionKind::Parameter {
                    index: second_index,
                    ..
                },
            ) => first_index == second_index,
            (
                SemanticExpressionKind::Field {
                    key: first_key,
                    receiver: first_receiver,
                    is_static: first_static,
                },
                SemanticExpressionKind::Field {
                    key: second_key,
                    receiver: second_receiver,
                    is_static: second_static,
                },
            ) => {
                first_key == second_key
                    && first_static == second_static
                    && (*first_static
                        || Self::may_alias_receivers(
                            first_receiver.as_deref(),
                            second_receiver.as_deref(),
                        ))
            }
            _ => false,
        }
    }

    /// 两个实例字段接收者是否可能指向同一内存：引用类型局部/形参之间（如 `p.x` 与 `q.x`）在运行时完全可能
    /// `p == q` 互为别名；只有两个明确的、互不相同的按值栈局部才可判定不重叠。
    fn may_alias_receivers(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(a), Some(b))
                if matches!(&a.kind, SemanticExpressionKind::Local { .. })
                    && matches!(&b.kind, SemanticExpressionKind::Local { .. }) =>
            {
                if let (
                    SemanticExpressionKind::Local { id: a_id, .. },
                    SemanticExpressionKind::Local { id: b_id, .. },
                ) = (&a.kind, &b.kind)
                {
                    if a_id == b_id {
                        return true;
                    }
                    if matches!(a.ty, TypeConstraint::ManagedValue { .. })
                        && matches!(b.ty, TypeConstraint::ManagedValue { .. })
                    {
                        return false;
                    }
                }
                true
            }
            (Some(pa), Some(pb))
                if matches!(&pa.kind, SemanticExpressionKind::Parameter { .. })
                    && matches!(&pb.kind, SemanticExpressionKind::Parameter { .. }) =>
            {
                if let (
                    SemanticExpressionKind::Parameter {
                        index: pa_index, ..
                    },
                    SemanticExpressionKind::Parameter {
                        index: pb_index, ..
                    },
                ) = (&pa.kind, &pb.kind)
                {
                    if pa_index == pb_index {
                        return true;
                    }
                    if *pa_index >= 0
                        && *pb_index >= 0
                        && matches!(pa.ty, TypeConstraint::ManagedValue { .. })
                        && matches!(pb.ty, TypeConstraint::ManagedValue { .. })
                    {
                        return false;
                    }
                }
                true
            }
            _ => true,
        }
    }

    /// 只在寄存器上算的表达式：局部、形参、常量，以及它们之间的运算。读字段、读数组、
    /// 调用、分配、可能抛出的转型与自增自减都不算——那些依赖堆的状态或改变异常顺序。
    fn is_register_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            // 整数除法与取余会抛，越过一次可能抛的语句就改变了先抛哪个。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
                matches!(expression.ty, TypeConstraint::Float { .. })
                    && Self::is_register_pure(left)
                    && Self::is_register_pure(right)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_register_pure(left) && Self::is_register_pure(right)
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "cast"
                        | "unbox"
                ) && Self::is_register_pure(operand)
            }
            _ => false,
        }
    }

    /// 这条语句写的局部；不写局部时为 null。
    fn defined(statement: &SemanticStatement) -> Option<i32> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            },
            _ => None,
        }
    }

    fn reads_statement(statement: &SemanticStatement) -> HashSet<i32> {
        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        SemanticSubstitution::count_uses_statement(statement, &mut uses);
        uses.keys().copied().collect()
    }

    fn reads_expression(expression: &Arc<SemanticExpression>) -> HashSet<i32> {
        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        SemanticSubstitution::count_uses_expression(expression, &mut uses);
        uses.keys().copied().collect()
    }
}

impl IStructuredResugaringPass for RegisterMotionPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let captured = ExpressionInliningPass::captured_writes(&body);
        Box::new(Self::rewrite_block(&body, &captured, false))
    }
}
