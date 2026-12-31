//! Port of `Khymics.Decompiler/Structuring/StructuredLocalWrites.cs` (208 lines):
//! 一条语句会不会改写某个局部的值。整体赋值之外还有：
//! - 值类型局部的字段写：`t.m00 = x` 改的就是 t 这颗值（引用类型局部的字段写改的是对象，不算）；
//! - 以它为地址的存储；
//! - 作为实参交给调用：形参是 ref / out / in（按地址传）；形参类型不知道时，值类型局部保守按会写算。
//!
//! 拷贝 `t = s` 只能在 t、s 都没被这样改写之前把 t 换成 s。

use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use crate::semantics::by_ref_field_address_folding::ByRefFieldAddressFolding;
use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::structured_ast::StructuredStatement;

/// C# `StructuredLocalWrites`（internal static）。
pub struct StructuredLocalWrites;

impl StructuredLocalWrites {
    pub fn writes(statement: &StructuredStatement, id: i32) -> bool {
        Self::writes_same(statement, &local_numbered(id))
    }

    /// 同上，对认出的那一个局部或按值形参（C# `same` 谓词）。
    pub fn writes_same<F>(statement: &StructuredStatement, same: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> bool,
    {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                Self::writes_statement_same(statement, same)
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(|item| Self::writes_same(item, same))
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::passes(condition, same)
                    || Self::writes_same(then, same)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::writes_same(otherwise, same))
            }
            StructuredStatement::While {
                condition, body, ..
            } => Self::passes(condition, same) || Self::writes_same(body, same),
            StructuredStatement::DoWhile {
                condition, body, ..
            } => Self::passes(condition, same) || Self::writes_same(body, same),
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                Self::writes_statement_same(initializer, same)
                    || (!extra_initializers.is_empty()
                        && extra_initializers
                            .iter()
                            .any(|extra| Self::writes_statement_same(extra, same)))
                    || Self::passes(condition, same)
                    || Self::writes_statement_same(iterator, same)
                    || (!extra_iterators.is_empty()
                        && extra_iterators
                            .iter()
                            .any(|extra| Self::writes_statement_same(extra, same)))
                    || Self::writes_same(body, same)
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                (item.as_ref().is_some_and(|item| same(item)))
                    || Self::passes(collection, same)
                    || Self::writes_same(body, same)
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                same(resource)
                    || Self::passes_initializer(initializer, same)
                    || Self::writes_same(body, same)
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::passes(selector, same)
                    || cases.iter().any(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return false;
                        };
                        Self::writes_same(body, same)
                    })
                    || Self::writes_same(default, same)
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                (exception.as_ref().is_some_and(|caught| same(caught)))
                    || Self::writes_same(body, same)
                    || Self::writes_same(handler, same)
                    || (!catches.is_empty()
                        && catches.iter().any(|clause| {
                            (clause.exception.as_ref().is_some_and(|caught| same(caught)))
                                || clause
                                    .filter
                                    .as_ref()
                                    .is_some_and(|filter| Self::passes(filter, same))
                                || Self::writes_same(&clause.body, same)
                        }))
                    || finally
                        .as_ref()
                        .is_some_and(|fin| Self::writes_same(fin, same))
            }
            _ => false,
        }
    }

    pub fn writes_statement(statement: &SemanticStatement, id: i32) -> bool {
        Self::writes_statement_same(statement, &local_numbered(id))
    }

    pub fn writes_expression(expression: &SemanticExpression, id: i32) -> bool {
        Self::passes_value(expression, &local_numbered(id))
    }

    /// 同上，对认出的那一个局部或按值形参（C# `same` 谓词）。
    pub fn writes_statement_same<F>(statement: &SemanticStatement, same: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> bool,
    {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::rooted(target, same)
                    || Self::passes(target, same)
                    || Self::passes(value, same)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|argument| Self::rooted(argument, same) || Self::passes_value(argument, same)),
            _ => SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|expression| Self::mutates_or_passes_by_address(expression, same)),
        }
    }

    /// 写到这个位置就是改写局部 `id`：局部本身，或值类型局部里的字段（逐层）。
    pub fn is_rooted_at(target: &SemanticExpression, id: i32) -> bool {
        Self::rooted(target, &local_numbered(id))
    }

    /// 表达式所在的栈上值类型：按值存放的值类型局部 / 形参本身，或逐层值类型字段读的那个局部 / 形参（`forward.y` → forward）。
    /// `this` 不算——值类型方法里它是调用方存储的地址。不是这样的读时为 None。
    pub fn stack_root(expression: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current = expression;
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &current.kind
            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
        {
            current = receiver.as_ref();
        }

        let is_stack = (matches!(current.kind, SemanticExpressionKind::Local { .. })
            && matches!(current.ty, TypeConstraint::ManagedValue { .. }))
            || (matches!(
                &current.kind,
                SemanticExpressionKind::Parameter { index, .. } if *index >= 0
            ) && matches!(current.ty, TypeConstraint::ManagedValue { .. }));
        if is_stack {
            Some(current.clone())
        } else {
            None
        }
    }

    /// 语句把栈上值类型 `root`（`StackRoot`，或它里面的字段）按地址交出去、被调方借此可能改写它：
    /// 当实例方法的接收者（属性取值与按 .NET 约定不改 this 的方法除外）、按 ref / out / in 传（形参类型不知道时整颗值类型实参保守按会写算）、
    /// 交给未建模的内建或存储。整颗赋值、字段写不在这里（`Writes(SemanticStatement, int)`）。
    pub fn hands_out(statement: &SemanticStatement, root: &SemanticExpression) -> bool {
        let same_root = |found: &SemanticExpression| -> bool {
            match (&found.kind, &root.kind) {
                (
                    SemanticExpressionKind::Local { id: found_id, .. },
                    SemanticExpressionKind::Local { id: root_id, .. },
                ) => found_id == root_id,
                (
                    SemanticExpressionKind::Parameter {
                        index: found_index, ..
                    },
                    SemanticExpressionKind::Parameter {
                        index: root_index, ..
                    },
                ) => found_index == root_index,
                _ => false,
            }
        };
        let within = |expression: Option<&SemanticExpression>| -> bool {
            expression.is_some_and(|expression| {
                Self::stack_root(expression).is_some_and(|found| same_root(&found))
            })
        };
        let by_address =
            |arguments: &[SemanticExpression], parameters: &[TypeConstraint]| -> bool {
                !arguments.is_empty()
                    && arguments.iter().enumerate().any(|(slot, argument)| {
                        within(Some(argument))
                            && if !parameters.is_empty()
                                && slot < parameters.len()
                                && !matches!(parameters[slot], TypeConstraint::Unknown { .. })
                            {
                                matches!(parameters[slot], TypeConstraint::ManagedByRef { .. })
                            } else {
                                matches!(argument.ty, TypeConstraint::ManagedValue { .. })
                            }
                    })
            };
        let mentions = |expression: &SemanticExpression| -> bool {
            let wrapped = Arc::new(expression.clone());
            SemanticExpressionWalk::all(Some(&wrapped))
                .iter()
                .any(|node| same_root(node))
        };

        let store_mentions = matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { arguments, .. } if arguments.iter().any(|argument| mentions(argument)));
        store_mentions
            || SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|node| match &node.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        (within(receiver.as_deref())
                            && !ByRefFieldAddressFolding::is_read_only_instance_method(node))
                            || by_address(arguments, parameter_types)
                    }
                    SemanticExpressionKind::NewObject {
                        arguments,
                        parameter_types,
                        ..
                    } => by_address(arguments, parameter_types),
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } => {
                        !SemanticSubstitution::is_select(name)
                            && !matches!(
                                name.as_ref(),
                                "int_convert" | "float_convert" | "abi.return_cast"
                            )
                            && arguments.iter().any(|argument| mentions(argument))
                    }
                    _ => false,
                })
    }

    fn rooted<F>(target: &SemanticExpression, same: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> bool,
    {
        match &target.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                same(target)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if matches!(
                receiver.ty,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedByRef { .. }
            ) =>
            {
                Self::rooted(receiver, same)
            }
            SemanticExpressionKind::Dereference { pointer }
                if matches!(&pointer.kind, SemanticExpressionKind::AddressOf { .. }) =>
            {
                if let SemanticExpressionKind::AddressOf { target: inner } = &pointer.kind {
                    Self::rooted(inner, same)
                } else {
                    unreachable!("guard checked AddressOf")
                }
            }
            _ => false,
        }
    }

    fn passes<F>(expression: &Arc<SemanticExpression>, same: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> bool,
    {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|item| Self::mutates_or_passes_by_address(item, same))
    }

    fn passes_value<F>(expression: &SemanticExpression, same: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> bool,
    {
        let wrapped = Arc::new(expression.clone());
        Self::passes(&wrapped, same)
    }

    fn passes_initializer<F>(initializer: &Arc<SemanticExpression>, same: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> bool,
    {
        Self::passes(initializer, same)
    }

    /// 表达式直接改写或按地址交出目标变量：
    /// 涵盖 `++`/`--`、取址 `&x`/`&s.f`、值类型变异实例调用 `s.Mutate()`、
    /// 调用/构造的 `ref`/`out` 实参（含 `ref s.f`）、以及闭包体内部对捕获变量的写入。
    fn mutates_or_passes_by_address<F>(expression: &SemanticExpression, same: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> bool,
    {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ) && Self::rooted(operand, same) =>
            {
                return true;
            }
            SemanticExpressionKind::AddressOf { target } if Self::rooted(target, same) => {
                return true;
            }
            SemanticExpressionKind::Lambda { structured_body, .. } => {
                // C#：有 `StructuredBody` 时优先 `Writes(structured, same)`；
                // 缺席时走 `BodyStatements`（`body_statements()` 已含直行体与 graph 全块语句）。
                let writes = match structured_body.as_deref() {
                    Some(structured) => Self::writes_same(structured, same),
                    None => expression
                        .body_statements()
                        .iter()
                        .any(|stmt| Self::writes_statement_same(stmt, same)),
                };
                if writes {
                    return true;
                }
            }
            SemanticExpressionKind::Call { receiver, .. } => {
                if let Some(receiver) = receiver
                    && matches!(
                        receiver.ty,
                        TypeConstraint::ManagedValue { .. }
                            | TypeConstraint::ManagedByRef { .. }
                            | TypeConstraint::Unknown { .. }
                    )
                    && Self::rooted(receiver, same)
                    && !ByRefFieldAddressFolding::is_read_only_instance_method(expression)
                {
                    return true;
                }
            }
            _ => {}
        }

        Self::passed_by_address(expression, same)
    }

    /// 调用把那个局部 / 形参（或其值类型子字段）交出去且可能写它：形参是 ref/out，或它是值类型/byref（按地址传）。
    fn passed_by_address<F>(expression: &SemanticExpression, same: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> bool,
    {
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && (SemanticSubstitution::is_select(name)
                || matches!(
                    name.as_ref(),
                    "int_convert"
                        | "uint_convert"
                        | "float_convert"
                        | "abi.return_cast"
                        | "Default"
                ))
        {
            return false;
        }

        let empty_arguments: &[SemanticExpression] = &[];
        let empty_parameters: &[TypeConstraint] = &[];
        let (arguments, parameters): (&[SemanticExpression], &[TypeConstraint]) =
            match &expression.kind {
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
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                    (arguments, empty_parameters)
                }
                _ => (empty_arguments, empty_parameters),
            };
        if arguments.is_empty() {
            return false;
        }

        for (index, argument) in arguments.iter().enumerate() {
            if !Self::rooted(argument, same) {
                continue;
            }

            // 形参类型已知时按它：只有 ref / out / in 是按地址；不知道时值类型或 byref 实参保守按会写算。
            // 注意：按值传入 RuntimeIntrinsic（如 call.__cxa_throw(ex, 0, 0)）的引用类型局部不是按地址传参，不改写该局部。
            let known = !parameters.is_empty()
                && index < parameters.len()
                && !matches!(parameters[index], TypeConstraint::Unknown { .. });
            if if known {
                matches!(parameters[index], TypeConstraint::ManagedByRef { .. })
            } else {
                matches!(
                    argument.ty,
                    TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedByRef { .. }
                )
            } {
                return true;
            }
        }

        false
    }
}

fn local_numbered(id: i32) -> impl Fn(&SemanticExpression) -> bool {
    move |expression: &SemanticExpression| matches!(&expression.kind, SemanticExpressionKind::Local { id: found, .. } if *found == id)
}
