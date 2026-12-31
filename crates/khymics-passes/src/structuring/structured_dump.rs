//! Port of `Khymics.Decompiler/Structuring/StructuredDump.cs` (284 lines):
//! 结构化树的紧凑文本。`render` 给诊断用（`IL2CPP_TRACE_STRUCTURE`，只写形状）；
//! `key` 给判等用（严格模式，把诊断文本省掉的都写上）。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticConversions, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind,
};
use khymics_core::model::TypeKey;

use super::structured_ast::StructuredStatement;

/// C# `StructuredDump`（internal static）。
pub struct StructuredDump;

impl StructuredDump {
    /// C# `Render`（诊断文本，strict=false）。
    pub fn render(statement: &StructuredStatement) -> String {
        Self::render_core(statement, false)
    }

    /// C# `Key`（判等键，strict=true；局部编号在里面）。
    pub fn key(statement: &StructuredStatement) -> String {
        Self::render_core(statement, true)
    }

    fn render_core(statement: &StructuredStatement, strict: bool) -> String {
        let mut builder = String::new();
        Self::render_into(statement, 0, &mut builder, strict);
        builder
    }

    fn render_into(
        statement: &StructuredStatement,
        indent: usize,
        builder: &mut String,
        strict: bool,
    ) {
        let pad = " ".repeat(indent);
        match statement {
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::render_into(child, indent, builder, strict);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                builder.push_str(&pad);
                builder.push_str("if (");
                builder.push_str(&Self::expression(condition, strict));
                builder.push_str(")\n");
                Self::render_into(then, indent + 2, builder, strict);
                if let Some(otherwise) = otherwise {
                    builder.push_str(&pad);
                    builder.push_str("else\n");
                    Self::render_into(otherwise, indent + 2, builder, strict);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                builder.push_str(&pad);
                builder.push_str("while (");
                builder.push_str(&Self::expression(condition, strict));
                builder.push_str(")\n");
                Self::render_into(body, indent + 2, builder, strict);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                builder.push_str(&pad);
                builder.push_str("do\n");
                Self::render_into(body, indent + 2, builder, strict);
                builder.push_str(&pad);
                builder.push_str("while (");
                builder.push_str(&Self::expression(condition, strict));
                builder.push_str(")\n");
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
                builder.push_str(&pad);
                builder.push_str("for (");
                builder.push_str(&Self::statement(initializer, strict));
                for extra_init in extra_initializers.iter() {
                    builder.push_str(", ");
                    builder.push_str(&Self::statement(extra_init, strict));
                }
                builder.push_str("; ");
                builder.push_str(&Self::expression(condition, strict));
                builder.push_str("; ");
                builder.push_str(&Self::statement(iterator, strict));
                for extra_iter in extra_iterators.iter() {
                    builder.push_str(", ");
                    builder.push_str(&Self::statement(extra_iter, strict));
                }
                builder.push_str(")\n");
                Self::render_into(body, indent + 2, builder, strict);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                builder.push_str(&pad);
                builder.push_str("foreach (");
                builder.push_str(&match item {
                    Some(element) => Self::expression(element, strict),
                    None => "_".to_string(),
                });
                builder.push_str(" in ");
                builder.push_str(&Self::expression(collection, strict));
                builder.push_str(")\n");
                Self::render_into(body, indent + 2, builder, strict);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                builder.push_str(&pad);
                builder.push_str("using (");
                builder.push_str(&Self::expression(resource, strict));
                builder.push_str(" = ");
                builder.push_str(&Self::expression(initializer, strict));
                builder.push_str(")\n");
                Self::render_into(body, indent + 2, builder, strict);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                builder.push_str(&pad);
                builder.push_str("switch (");
                builder.push_str(&Self::expression(selector, strict));
                builder.push_str(")\n");
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = case else {
                        continue;
                    };
                    builder.push_str(&pad);
                    builder.push_str("  case ");
                    builder.push_str(
                        &matches
                            .iter()
                            .map(|matched| Self::expression(&Arc::new(matched.clone()), strict))
                            .collect::<Vec<_>>()
                            .join(", "),
                    );
                    builder.push_str(":\n");
                    Self::render_into(body, indent + 4, builder, strict);
                }
                if let StructuredStatement::Block { statements, .. } = &**default
                    && !statements.is_empty()
                {
                    builder.push_str(&pad);
                    builder.push_str("  default:\n");
                    Self::render_into(default, indent + 4, builder, strict);
                }
            }
            StructuredStatement::Semantic { statement, .. } => {
                builder.push_str(&pad);
                builder.push_str(&Self::statement(statement, strict));
                builder.push('\n');
            }
            StructuredStatement::Break { .. } => {
                builder.push_str(&pad);
                builder.push_str("break\n");
            }
            StructuredStatement::Continue { .. } => {
                builder.push_str(&pad);
                builder.push_str("continue\n");
            }
            StructuredStatement::Goto { target_label, .. } => {
                builder.push_str(&pad);
                builder.push_str("goto ");
                builder.push_str(target_label);
                builder.push('\n');
            }
            StructuredStatement::GotoCase { case_value, .. } => {
                builder.push_str(&pad);
                match case_value {
                    Some(value) => {
                        builder.push_str("goto case ");
                        builder.push_str(&Self::expression(value, strict));
                    }
                    None => builder.push_str("goto default"),
                }
                builder.push('\n');
            }
            StructuredStatement::Label { name, .. } => {
                builder.push_str(&pad);
                builder.push_str(name);
                builder.push_str(":\n");
            }
            StructuredStatement::Try { .. } => {
                Self::render_try(statement, &pad, indent, builder, strict);
            }
            other => {
                builder.push_str(&pad);
                builder.push_str(statement_variant_name(other));
                builder.push('\n');
            }
        }
    }

    fn render_try(
        statement: &StructuredStatement,
        pad: &str,
        indent: usize,
        builder: &mut String,
        strict: bool,
    ) {
        let StructuredStatement::Try {
            body,
            handler,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
            ..
        } = statement
        else {
            unreachable!("matched Try above")
        };
        builder.push_str(pad);
        builder.push_str("try\n");
        Self::render_into(body, indent + 2, builder, strict);
        if !catches.is_empty() {
            for clause in catches.iter() {
                builder.push_str(pad);
                builder.push_str("catch");
                if clause.exception.is_some() || clause.catch_type.is_some() {
                    builder.push_str(" (");
                    builder.push_str(&match &clause.catch_type {
                        Some(caught) => crate::semantics::semantic_dump::type_name(caught),
                        None => "*".to_string(),
                    });
                    if let Some(bound) = &clause.exception {
                        builder.push(' ');
                        builder.push_str(&Self::expression(bound, strict));
                    }
                    builder.push(')');
                }
                if let Some(filter) = &clause.filter {
                    builder.push_str(" when (");
                    builder.push_str(&Self::expression(filter, strict));
                    builder.push(')');
                }
                builder.push('\n');
                Self::render_into(&clause.body, indent + 2, builder, strict);
            }
            if let Some(multi_finally) = statement.try_effective_finally() {
                builder.push_str(pad);
                builder.push_str(if *is_fault { "fault\n" } else { "finally\n" });
                Self::render_into(&multi_finally, indent + 2, builder, strict);
            }
        } else {
            // catch 头是处理器的一部分：接住什么类型、异常绑在哪颗局部上。
            builder.push_str(pad);
            builder.push_str(if *is_fault {
                "fault"
            } else if *is_finally {
                "finally"
            } else {
                "handler"
            });
            if exception.is_some() || catch_type.is_some() {
                builder.push_str(" (");
                builder.push_str(&match catch_type {
                    Some(caught) => crate::semantics::semantic_dump::type_name(caught),
                    None => "*".to_string(),
                });
                if let Some(bound) = exception {
                    builder.push(' ');
                    builder.push_str(&Self::expression(bound, strict));
                }
                builder.push(')');
            }
            builder.push('\n');
            Self::render_into(handler, indent + 2, builder, strict);
            if let Some(combined_finally) = finally
                && !std::ptr::eq(combined_finally.as_ref(), handler.as_ref())
            {
                builder.push_str(pad);
                builder.push_str(if *is_fault { "fault\n" } else { "finally\n" });
                Self::render_into(combined_finally, indent + 2, builder, strict);
            }
        }
    }

    fn statement(statement: &SemanticStatement, strict: bool) -> String {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => format!(
                "{} = {}",
                Self::expression(target, strict),
                Self::expression(value, strict)
            ),
            SemanticStatementKind::Expression { value } => Self::expression(value, strict),
            SemanticStatementKind::Return { value: Some(value) } => {
                format!("return {}", Self::expression(value, strict))
            }
            SemanticStatementKind::Return { value: None } => "return".to_string(),
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                if strict && *is_rethrow {
                    "rethrow".to_string()
                } else if strict && *runtime_raised {
                    format!("throw[rt] {}", Self::expression(value, strict))
                } else {
                    format!("throw {}", Self::expression(value, strict))
                }
            }
            SemanticStatementKind::MemoryFence { .. } => "memory_fence".to_string(),
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } => format!(
                "{}{}({})",
                name,
                Self::width(*access_width, strict),
                arguments
                    .iter()
                    .map(|arg| Self::expression(&Arc::new(arg.clone()), strict))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            SemanticStatementKind::Branch { target_block } => {
                format!("goto B{target_block}")
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => format!(
                "if ({}) B{} else B{}",
                Self::expression(condition, strict),
                true_block,
                false_block
            ),
            other => statement_kind_name(other).to_string(),
        }
    }

    fn expression(expression: &Arc<SemanticExpression>, strict: bool) -> String {
        match &expression.kind {
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => {
                let name = preferred_name
                    .as_ref()
                    .map(|name| name.as_ref())
                    .filter(|name| !name.is_empty())
                    .unwrap_or("t");
                format!("{name}#{id}")
            }
            SemanticExpressionKind::Parameter { name, .. } => name.to_string(),
            SemanticExpressionKind::Constant { value, .. } => {
                if strict {
                    Self::constant_strict(value)
                } else {
                    Self::constant_loose(value)
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => format!(
                "({} {} {})",
                Self::expression(left, strict),
                operator,
                Self::expression(right, strict)
            ),
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if strict && SemanticConversions::is_conversion(operator) => {
                format!(
                    "{}<{}>({})",
                    operator,
                    SemanticConversions::target_text_with_op(operator, Some(&expression.ty)),
                    Self::expression(operand, strict)
                )
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                format!("{}({})", operator, Self::expression(operand, strict))
            }
            SemanticExpressionKind::Await { expression: inner } => {
                format!("await({})", Self::expression(inner, strict))
            }
            SemanticExpressionKind::Lambda {
                parameters,
                structured_body,
                ..
            } => {
                let params = if strict {
                    parameters
                        .iter()
                        .map(|parameter| match &parameter.kind {
                            SemanticExpressionKind::Parameter { name, .. } => name.to_string(),
                            _ => String::new(),
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                } else {
                    String::new()
                };
                let body_text = match structured_body.as_deref() {
                    Some(structured) => format!("{{\n{}}}", Self::render_core(structured, strict)),
                    None => {
                        let body_text = expression
                            .body_statements()
                            .iter()
                            .map(|stmt| Self::statement(stmt, strict))
                            .collect::<Vec<_>>()
                            .join("; ");
                        format!("{{ {body_text} }}")
                    }
                };
                format!("({params}) => {body_text}")
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let head = match receiver {
                    None => {
                        if strict {
                            Self::qualified_type_name(&key.declaring_type)
                        } else {
                            key.declaring_type.name.to_string()
                        }
                    }
                    Some(receiver) => Self::expression(receiver, strict),
                };
                format!(
                    "{}{}.{}",
                    if strict && *is_static { "static:" } else { "" },
                    head,
                    key.name
                )
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let mut text = format!(
                    "{}[{}",
                    Self::expression(array, strict),
                    Self::expression(index, strict)
                );
                if let Some(second) = second {
                    text.push_str(", ");
                    text.push_str(&Self::expression(second, strict));
                }
                if !extra_indices.is_empty() {
                    text.push_str(", ");
                    text.push_str(
                        &extra_indices
                            .iter()
                            .map(|idx| Self::expression(&Arc::new(idx.clone()), strict))
                            .collect::<Vec<_>>()
                            .join(", "),
                    );
                }
                text.push(']');
                text
            }
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                ..
            } => {
                let head = match receiver {
                    None => {
                        if strict
                            && let Some(declaring) = method.as_ref().map(|key| &key.declaring_type)
                        {
                            format!("{}.", Self::qualified_type_name(declaring))
                        } else {
                            String::new()
                        }
                    }
                    Some(receiver) => {
                        format!("{}.", Self::expression(receiver, strict))
                    }
                };
                format!(
                    "{}{}({})",
                    head,
                    display_name,
                    arguments
                        .iter()
                        .map(|arg| Self::expression(&Arc::new(arg.clone()), strict))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if strict && name.as_ref() == "Default" && arguments.is_empty() => {
                format!(
                    "Default<{}>()",
                    SemanticConversions::target_text(Some(&expression.ty))
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } => format!(
                "{}{}({})",
                name,
                Self::width(*access_width, strict),
                arguments
                    .iter()
                    .map(|arg| Self::expression(&Arc::new(arg.clone()), strict))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                collection_items,
                ..
            } => {
                if strict {
                    let mut text = format!(
                        "new {}({})",
                        Self::qualified_type_name(object_type),
                        arguments
                            .iter()
                            .map(|arg| Self::expression(&Arc::new(arg.clone()), strict))
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                    if !members.is_empty() {
                        text.push_str(&format!(
                            " {{ {} }}",
                            members
                                .iter()
                                .map(|member| member.name.to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                    }
                    if !collection_items.is_empty() {
                        text.push_str(&format!(
                            " {{ {} }}",
                            collection_items
                                .iter()
                                .map(|item| format!(
                                    "{}/{}",
                                    item.method
                                        .as_ref()
                                        .map(|key| key.name.to_string())
                                        .unwrap_or_default(),
                                    item.arity
                                ))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ));
                    }
                    text
                } else {
                    format!(
                        "new {}({})",
                        object_type.name,
                        arguments
                            .iter()
                            .map(|arg| Self::expression(&Arc::new(arg.clone()), strict))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }
            }
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                raw_byte_elements,
            } => {
                let mut all_lengths: Vec<&SemanticExpression> = vec![length];
                all_lengths.extend(extra_lengths.iter());
                let mut text = format!(
                    "new {}[{}]",
                    if strict {
                        Self::qualified_type_name(element_type)
                    } else {
                        element_type.name.to_string()
                    },
                    all_lengths
                        .iter()
                        .map(|len| Self::expression(&Arc::new((*len).clone()), strict))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                if !elements.is_empty() {
                    text.push_str(&format!(
                        " {{ {} }}",
                        elements
                            .iter()
                            .map(|elem| Self::expression(&Arc::new(elem.clone()), strict))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
                if !raw_byte_elements.is_empty() {
                    let hex: String = raw_byte_elements
                        .iter()
                        .map(|byte| format!("{byte:02X}"))
                        .collect();
                    text.push_str(&format!(" [raw:{hex}]"));
                }
                text
            }
            SemanticExpressionKind::Dereference { pointer } => {
                if strict {
                    format!(
                        "*<{}>({})",
                        SemanticConversions::target_text(Some(&expression.ty)),
                        Self::expression(pointer, strict)
                    )
                } else {
                    format!("*({})", Self::expression(pointer, strict))
                }
            }
            SemanticExpressionKind::AddressOf { target } => {
                format!("&({})", Self::expression(target, strict))
            }
            SemanticExpressionKind::StackAlloc {
                element_type,
                count,
            } => format!(
                "stackalloc {}[{}]",
                crate::semantics::semantic_dump::type_name(element_type),
                Self::expression(count, strict)
            ),
            SemanticExpressionKind::Unknown { reason, address } => {
                let mut text = format!("unknown({reason}");
                if strict && let Some(address) = address {
                    text.push_str(&format!("@{address:X}"));
                }
                text.push(')');
                text
            }
        }
    }

    /// C# `Width`：访存宽度只写在键里；不知道（0）不写。
    fn width(width: i32, strict: bool) -> String {
        if strict && width > 0 {
            format!("/{width}")
        } else {
            String::new()
        }
    }

    fn qualified_type_name(ty: &TypeKey) -> String {
        if ty.namespace.is_empty() {
            Self::type_name(ty)
        } else {
            format!("{}.{}", ty.namespace, Self::type_name(ty))
        }
    }

    fn type_name(ty: &TypeKey) -> String {
        if ty.is_constructed() {
            format!(
                "{}<{}>",
                ty.name,
                ty.generic_arguments
                    .iter()
                    .map(Self::type_name)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        } else {
            ty.name.to_string()
        }
    }

    /// C# 非严格 `Convert.ToString(value, InvariantCulture)` 的等价面。
    fn constant_loose(value: &ConstValue) -> String {
        match value {
            ConstValue::Null => String::new(),
            ConstValue::Bool(b) => if *b { "True" } else { "False" }.to_string(),
            ConstValue::Str(text) => text.to_string(),
            ConstValue::Char(c) => c.to_string(),
            ConstValue::I8(v) => v.to_string(),
            ConstValue::I16(v) => v.to_string(),
            ConstValue::I32(v) => v.to_string(),
            ConstValue::I64(v) => v.to_string(),
            ConstValue::U8(v) => v.to_string(),
            ConstValue::U16(v) => v.to_string(),
            ConstValue::U32(v) => v.to_string(),
            ConstValue::U64(v) => v.to_string(),
            ConstValue::F32(v) => format_float32(*v),
            ConstValue::F64(v) => format_float64(*v),
            ConstValue::Type(ty) => Self::type_name(ty),
            ConstValue::Undef => String::new(),
            ConstValue::Other(text) => text.clone(),
        }
    }

    /// C# 严格 `Constant(value)`：字符串带引号、浮点带后缀、区分 -0.0/+0.0，
    /// 整数不分装箱类型。
    fn constant_strict(value: &ConstValue) -> String {
        match value {
            ConstValue::Null => "null".to_string(),
            ConstValue::Str(text) => {
                let escaped = text.replace('\\', "\\\\").replace('"', "\\\"");
                format!("\"{escaped}\"")
            }
            ConstValue::F32(v) => {
                if v.to_bits() == 0x8000_0000 {
                    "-0f".to_string()
                } else {
                    format!("{}f", format_float32(*v))
                }
            }
            ConstValue::F64(v) => {
                if v.to_bits() == 0x8000_0000_0000_0000 {
                    "-0d".to_string()
                } else {
                    format!("{}d", format_float64(*v))
                }
            }
            ConstValue::Char(c) => format!("'{}'", *c as u32),
            _ => Self::constant_loose(value),
        }
    }
}

fn format_float32(value: f32) -> String {
    // C# "R" 与 Rust Display 同为最短往返表示（指数拼写细节可能不同，仅影响诊断文本）。
    value.to_string()
}

fn format_float64(value: f64) -> String {
    value.to_string()
}

fn statement_variant_name(statement: &StructuredStatement) -> &'static str {
    match statement {
        StructuredStatement::Semantic { .. } => "Semantic",
        StructuredStatement::Block { .. } => "Block",
        StructuredStatement::If { .. } => "If",
        StructuredStatement::While { .. } => "While",
        StructuredStatement::DoWhile { .. } => "DoWhile",
        StructuredStatement::For { .. } => "For",
        StructuredStatement::ForEach { .. } => "ForEach",
        StructuredStatement::Using { .. } => "Using",
        StructuredStatement::Break { .. } => "Break",
        StructuredStatement::Continue { .. } => "Continue",
        StructuredStatement::Label { .. } => "Label",
        StructuredStatement::Goto { .. } => "Goto",
        StructuredStatement::GotoCase { .. } => "GotoCase",
        StructuredStatement::SwitchCase { .. } => "SwitchCase",
        StructuredStatement::Switch { .. } => "Switch",
        StructuredStatement::Try { .. } => "Try",
    }
}

fn statement_kind_name(kind: &SemanticStatementKind) -> &'static str {
    match kind {
        SemanticStatementKind::MemoryFence { .. } => "MemoryFence",
        SemanticStatementKind::Assign { .. } => "Assign",
        SemanticStatementKind::Expression { .. } => "Expression",
        SemanticStatementKind::Return { .. } => "Return",
        SemanticStatementKind::Throw { .. } => "Throw",
        SemanticStatementKind::StoreIntrinsic { .. } => "StoreIntrinsic",
        SemanticStatementKind::Branch { .. } => "Branch",
        SemanticStatementKind::ConditionalBranch { .. } => "ConditionalBranch",
        SemanticStatementKind::IndirectBranch { .. } => "IndirectBranch",
    }
}
