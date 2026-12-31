//! Port of `SemanticDump` from `Khymics.Decompiler/Semantics/SemanticDump.cs`
//! (158 lines): 语义 IR 的文本转储（CLI 的 `.semantic.txt` 与
//! `IL2CPP_TRACE_SEMANTIC` 共用一份格式）。只为排查服务，不参与任何折叠判断。
//!
//! NOTE(port): C# `RuntimeIntrinsic.Operation` 在 Rust IR 无对应字段，`Call`
//! 的 `<canonical>` 段省略；其余格式逐字对齐。

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

fn type_args_enabled() -> bool {
    crate::cached_env!("IL2CPP_DUMP_TYPEARGS") == Some("1")
}

fn key_name(key: &TypeKey) -> String {
    if type_args_enabled() && key.is_constructed() {
        let args: Vec<String> = key.generic_arguments.iter().map(key_name).collect();
        format!("{}<{}>", key.name, args.join(","))
    } else {
        key.name.to_string()
    }
}

pub fn type_name(ty: &TypeConstraint) -> String {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => {
            format!("ref {}", key_name(key))
        }
        TypeConstraint::ManagedReference { .. } => "ManagedReference".to_string(),
        TypeConstraint::ManagedValue { ty: key, .. } => format!("val {}", key_name(key)),
        TypeConstraint::Integer {
            width, signedness, ..
        } => format!("i{}:{:?}", width, signedness),
        TypeConstraint::Float { width, .. } => format!("f{}", width),
        TypeConstraint::NativePointer {
            pointee: Some(pointee),
            ..
        } => format!("ptr<{}>", type_name(pointee)),
        TypeConstraint::NativePointer { .. } => "ptr".to_string(),
        other => format!("{:?}", type_variant_name(other)),
    }
}

fn type_variant_name(ty: &TypeConstraint) -> &'static str {
    match ty {
        TypeConstraint::Unknown { .. } => "Unknown",
        TypeConstraint::Integer { .. } => "Integer",
        TypeConstraint::Float { .. } => "Float",
        TypeConstraint::NativePointer { .. } => "NativePointer",
        TypeConstraint::ManagedReference { .. } => "ManagedReference",
        TypeConstraint::ManagedByRef { .. } => "ManagedByRef",
        TypeConstraint::ManagedValue { .. } => "ManagedValue",
        TypeConstraint::Enum { .. } => "Enum",
        TypeConstraint::FunctionPointer { .. } => "FunctionPointer",
        TypeConstraint::Conflict { .. } => "Conflict",
    }
}

fn width_suffix(bytes: i32) -> String {
    if crate::cached_env!("IL2CPP_TRACE_WIDTHS") == Some("1") && bytes > 0 {
        format!("/{bytes}")
    } else {
        String::new()
    }
}

fn own_type(expression: &SemanticExpression) -> String {
    if crate::cached_env!("IL2CPP_TRACE_EXPRTYPES") == Some("1") {
        format!(":{}", type_name(&expression.ty))
    } else {
        String::new()
    }
}

fn signature(parameters: &[TypeConstraint]) -> String {
    if crate::cached_env!("IL2CPP_DUMP_SIGNATURES") == Some("1") && !parameters.is_empty() {
        let parts: Vec<String> = parameters
            .iter()
            .map(|parameter| match parameter {
                TypeConstraint::ManagedByRef {
                    ty: Some(referent), ..
                } => {
                    format!("byref {}", key_name(referent))
                }
                other => type_name(other),
            })
            .collect();
        format!("{{sig {}}}", parts.join(", "))
    } else {
        String::new()
    }
}

fn usage(spec: Option<&MethodKey>) -> String {
    if type_args_enabled()
        && let Some(spec) = spec
        && (spec.is_constructed() || spec.declaring_type.is_constructed())
    {
        let args = if spec.is_constructed() {
            format!(
                "<{}>",
                spec.generic_arguments
                    .iter()
                    .map(key_name)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        } else {
            String::new()
        };
        format!(
            "{{usage {}::{}{}}}",
            key_name(&spec.declaring_type),
            spec.name,
            args
        )
    } else {
        String::new()
    }
}

fn method_arguments(
    method: Option<&MethodKey>,
    usage_instance: Option<&MethodKey>,
    parameters: &[TypeConstraint],
) -> String {
    let type_args = if type_args_enabled() && method.is_some_and(|m| m.is_constructed()) {
        format!(
            "<{}>",
            method
                .unwrap()
                .generic_arguments
                .iter()
                .map(|a| a.name.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )
    } else {
        String::new()
    };
    format!(
        "{}{}{}",
        type_args,
        usage(usage_instance),
        signature(parameters)
    )
}

fn structure_return(buffer: Option<&SemanticExpression>) -> String {
    if crate::cached_env!("IL2CPP_DUMP_SRET") == Some("1")
        && let Some(buffer) = buffer
    {
        format!("[sret: {}]", expression(buffer))
    } else {
        String::new()
    }
}

fn const_type_name(value: &ConstValue) -> String {
    match value {
        ConstValue::Null => String::new(),
        ConstValue::Bool(_) => "Boolean".to_string(),
        ConstValue::Char(_) => "Char".to_string(),
        ConstValue::I8(_) => "SByte".to_string(),
        ConstValue::I16(_) => "Int16".to_string(),
        ConstValue::I32(_) => "Int32".to_string(),
        ConstValue::I64(_) => "Int64".to_string(),
        ConstValue::U8(_) => "Byte".to_string(),
        ConstValue::U16(_) => "UInt16".to_string(),
        ConstValue::U32(_) => "UInt32".to_string(),
        ConstValue::U64(_) => "UInt64".to_string(),
        ConstValue::F32(_) => "Single".to_string(),
        ConstValue::F64(_) => "Double".to_string(),
        ConstValue::Str(_) => "String".to_string(),
        ConstValue::Type(_) => "TypeKey".to_string(),
        ConstValue::Undef => String::new(),
        ConstValue::Other(_) => "String".to_string(),
    }
}

fn const_value_string(value: &ConstValue) -> String {
    match value {
        ConstValue::Null => String::new(),
        ConstValue::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        ConstValue::Char(c) => c.to_string(),
        ConstValue::I8(v) => v.to_string(),
        ConstValue::I16(v) => v.to_string(),
        ConstValue::I32(v) => v.to_string(),
        ConstValue::I64(v) => v.to_string(),
        ConstValue::U8(v) => v.to_string(),
        ConstValue::U16(v) => v.to_string(),
        ConstValue::U32(v) => v.to_string(),
        ConstValue::U64(v) => v.to_string(),
        ConstValue::F32(v) => format_float(*v as f64),
        ConstValue::F64(v) => format_float(*v),
        ConstValue::Str(s) => s.to_string(),
        ConstValue::Type(k) => k.full_name(),
        ConstValue::Undef => String::new(),
        ConstValue::Other(o) => o.clone(),
    }
}

fn format_float(v: f64) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    format!("{v}")
}

fn join_expressions(items: &[SemanticExpression]) -> String {
    items.iter().map(expression).collect::<Vec<_>>().join(", ")
}

pub fn statement(statement: &SemanticStatement) -> String {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            format!("assign {} = {}", expression(target), expression(value))
        }
        SemanticStatementKind::Expression { value } => format!("expr {}", expression(value)),
        SemanticStatementKind::Return { value: Some(value) } => {
            format!("return {}", expression(value))
        }
        SemanticStatementKind::Return { value: None } => "return".to_string(),
        SemanticStatementKind::Throw { value, .. } => format!("throw {}", expression(value)),
        SemanticStatementKind::Branch { target_block } => format!("goto B{target_block}"),
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => format!(
            "if ({}) goto B{} else B{}",
            expression(condition),
            true_block,
            false_block
        ),
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } => format!(
            "{}{}({})",
            name,
            width_suffix(*access_width),
            join_expressions(arguments)
        ),
        SemanticStatementKind::IndirectBranch { .. } => "IndirectBranch".to_string(),
        SemanticStatementKind::MemoryFence { .. } => "MemoryFence".to_string(),
    }
}

pub fn expression(expr: &SemanticExpression) -> String {
    match &expr.kind {
        SemanticExpressionKind::Constant { value, .. } => {
            let name = const_type_name(value);
            let rendered = const_value_string(value);
            match &expr.ty {
                TypeConstraint::Integer {
                    width, signedness, ..
                } => format!("{name}/i{width}:{signedness:?}={rendered}"),
                other => format!("{name}/{}={rendered}", type_variant_name(other)),
            }
        }
        SemanticExpressionKind::Local {
            id, preferred_name, ..
        } => {
            let head = match preferred_name {
                Some(name) if !name.is_empty() => format!("{name}#{id}"),
                _ => format!("t{id}"),
            };
            format!("{head}:{}", type_name(&expr.ty))
        }
        SemanticExpressionKind::Parameter { index, name } => {
            let head = if *index < 0 {
                "this".to_string()
            } else {
                name.to_string()
            };
            format!("{head}:{}", type_name(&expr.ty))
        }
        SemanticExpressionKind::Field { key, receiver, .. } => match receiver {
            None => format!(
                "{}.{}:{}",
                key.declaring_type.name,
                key.name,
                type_name(&expr.ty)
            ),
            Some(receiver) => format!(
                "{}.{}:{}",
                expression(receiver),
                key.name,
                type_name(&expr.ty)
            ),
        },
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => format!(
            "({} {} {}){}",
            expression(left),
            operator,
            expression(right),
            own_type(expr)
        ),
        SemanticExpressionKind::Unary { operator, operand } => {
            format!("{}{}{}", operator, expression(operand), own_type(expr))
        }
        SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            parameter_types,
            structure_return: sret,
            hidden_method_info,
            runtime_method_stack_offset,
            usage_instance,
            ..
        } => {
            let args = method_arguments(method.as_ref(), usage_instance.as_ref(), parameter_types);
            let joined = join_expressions(arguments);
            let head = match receiver {
                None => format!("{display_name}{args}({joined}):{}", type_name(&expr.ty)),
                Some(receiver) => format!(
                    "{}.{display_name}{args}({joined}):{}",
                    expression(receiver),
                    type_name(&expr.ty)
                ),
            };
            let hidden = match hidden_method_info {
                Some(hidden) => format!(" {{hidden {}}}", expression(hidden)),
                None => String::new(),
            };
            let on_stack = match runtime_method_stack_offset {
                Some(offset) => format!(" {{method@sp+{offset}}}"),
                None => String::new(),
            };
            format!(
                "{}{}{}{}",
                head,
                structure_return(sret.as_deref()),
                hidden,
                on_stack
            )
        }
        SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            ..
        } => format!(
            "new {}({}){}",
            key_name(object_type),
            join_expressions(arguments),
            signature(parameter_types)
        ),
        SemanticExpressionKind::Lambda {
            parameters, body, ..
        } => {
            let names: Vec<String> = parameters
                .iter()
                .map(|p| match &p.kind {
                    SemanticExpressionKind::Parameter { name, .. } => name.to_string(),
                    _ => expression(p),
                })
                .collect();
            let stmts: Vec<String> = body.iter().map(statement).collect();
            format!("({}) => {{ {} }}", names.join(", "), stmts.join("; "))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            structure_return: sret,
            float_registers,
            usage_method,
            ..
        } => {
            let mut out = format!(
                "{}{}({})",
                name,
                width_suffix(*access_width),
                join_expressions(arguments)
            );
            if !float_registers.is_empty() {
                out += &format!("[v: {}]", join_expressions(float_registers));
            }
            out += &structure_return(sret.as_deref());
            out += &usage(usage_method.as_ref());
            out
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => match second {
            Some(second) => format!(
                "{}[{}, {}]",
                expression(array),
                expression(index),
                expression(second)
            ),
            None => format!("{}[{}]", expression(array), expression(index)),
        },
        SemanticExpressionKind::NewArray {
            element_type,
            length,
            extra_lengths,
            elements,
            raw_byte_elements,
        } => {
            if !elements.is_empty() || !raw_byte_elements.is_empty() {
                // C# `HasInitializer`：元素表非空即初始化器。
                format!(
                    "new {}[] {{ {} }}",
                    element_type.name,
                    join_expressions(elements)
                )
            } else {
                let mut lengths: Vec<String> = vec![expression(length)];
                lengths.extend(extra_lengths.iter().map(expression));
                format!("new {}[{}]", element_type.name, lengths.join(", "))
            }
        }
        SemanticExpressionKind::Unknown { reason, .. } => format!("unknown({reason})"),
        other => kind_name(other).to_string(),
    }
}

fn kind_name(kind: &SemanticExpressionKind) -> &'static str {
    match kind {
        SemanticExpressionKind::Constant { .. } => "Constant",
        SemanticExpressionKind::Parameter { .. } => "Parameter",
        SemanticExpressionKind::Local { .. } => "Local",
        SemanticExpressionKind::Binary { .. } => "Binary",
        SemanticExpressionKind::Unary { .. } => "Unary",
        SemanticExpressionKind::Call { .. } => "Call",
        SemanticExpressionKind::Field { .. } => "Field",
        SemanticExpressionKind::ArrayElement { .. } => "ArrayElement",
        SemanticExpressionKind::StackAlloc { .. } => "StackAlloc",
        SemanticExpressionKind::Dereference { .. } => "Dereference",
        SemanticExpressionKind::AddressOf { .. } => "AddressOf",
        SemanticExpressionKind::NewObject { .. } => "NewObject",
        SemanticExpressionKind::NewArray { .. } => "NewArray",
        SemanticExpressionKind::Lambda { .. } => "Lambda",
        SemanticExpressionKind::Await { .. } => "Await",
        SemanticExpressionKind::RuntimeIntrinsic { .. } => "RuntimeIntrinsic",
        SemanticExpressionKind::Unknown { .. } => "Unknown",
    }
}

pub fn render(method: &SemanticMethod) -> String {
    let mut out = String::new();
    out.push_str(&method.method.to_string());
    out.push('\n');
    out.push_str(&format!(
        "entry=B{} blocks={}\n",
        method.entry_block_id,
        method.blocks.len()
    ));
    let mut blocks: Vec<&SemanticBlock> = method.blocks.iter().collect();
    blocks.sort_by_key(|b| b.id);
    for block in blocks {
        out.push_str(&format!("B{}:\n", block.id));
        if !block.exception_successors.is_empty() {
            let ids: Vec<String> = block
                .exception_successors
                .iter()
                .map(|id| format!("B{id}"))
                .collect();
            out.push_str(&format!("  exc {}\n", ids.join(",")));
        }
        for stmt in block.statements.iter() {
            out.push_str("  ");
            out.push_str(&statement(stmt));
            out.push('\n');
        }
    }
    out
}

/// C# `SemanticDump` 静态类门面（与自由函数等价，供以类型名调用的调用点）。
pub struct SemanticDump;

impl SemanticDump {
    pub fn render(method: &SemanticMethod) -> String {
        crate::semantics::semantic_dump::render(method)
    }
    pub fn statement(statement: &SemanticStatement) -> String {
        crate::semantics::semantic_dump::statement(statement)
    }
    pub fn expression(expression: &SemanticExpression) -> String {
        crate::semantics::semantic_dump::expression(expression)
    }
    pub fn type_name(ty: &TypeConstraint) -> String {
        crate::semantics::semantic_dump::type_name(ty)
    }
}
