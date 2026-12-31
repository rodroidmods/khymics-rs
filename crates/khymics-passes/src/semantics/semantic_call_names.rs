//! Port of `Khymics.Decompiler/Semantics/SemanticCallNames.cs`.
//!
//! 调用结点的简单方法名（去掉命名空间 / 泛型 / token 后缀）。
//! NOTE(port): `FactDbVirtualDispatchResolver.TryParseUsageName` 在 frontend
//! 还没移植（Metadata 缺口），这里镜像其实现先行；frontend 落地后改引它。

use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
};

pub struct SemanticCallNames;

impl SemanticCallNames {
    pub fn method_name(expression: Option<&SemanticExpression>) -> Option<String> {
        let expression = expression?;
        match &expression.kind {
            SemanticExpressionKind::Call {
                display_name,
                method,
                ..
            } => Self::simple(Some(display_name.as_ref())).or_else(|| {
                method
                    .as_ref()
                    .and_then(|method| Self::simple(Some(method.name.as_ref())))
            }),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                if let Some((_, _, method)) = try_parse_usage_name(name) {
                    return Self::simple(Some(&method));
                }
                if matches!(name.as_ref(), "call.unknown" | "call.indirect") {
                    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                        &expression.kind
                    else {
                        unreachable!()
                    };
                    for argument in arguments.iter().rev() {
                        if let Some(inner) = Self::method_name(Some(argument)) {
                            return Some(inner);
                        }
                    }
                }
                None
            }
            SemanticExpressionKind::Field { key, .. } => Self::simple(Some(key.name.as_ref())),
            _ => None,
        }
    }

    pub fn method_name_of_statement(statement: &SemanticStatement) -> Option<String> {
        let value: Option<&Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => Some(value),
            SemanticStatementKind::Expression { value } => Some(value),
            SemanticStatementKind::Return { value: Some(value) } => Some(value),
            _ => None,
        };
        Self::method_name(value.map(|value| value.as_ref()))
    }

    pub fn instance_receiver(expression: &SemanticExpression) -> &SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } => receiver.as_ref(),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.unknown" | "call.indirect")
                && !arguments.is_empty() =>
            {
                for argument in arguments.iter() {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name: inner_name, ..
                    } = &argument.kind
                        && (inner_name.as_ref().starts_with("metadata.")
                            || try_parse_usage_name(inner_name).is_some())
                    {
                        continue;
                    }
                    return argument;
                }
                &arguments[0]
            }
            _ => expression,
        }
    }

    pub fn is_method(expression: Option<&SemanticExpression>, names: &[&str]) -> bool {
        let Some(method) = Self::method_name(expression) else {
            return false;
        };
        names
            .iter()
            .any(|name| method == *name || method == format!("get_{}", name))
    }

    fn simple(name: Option<&str>) -> Option<String> {
        let mut name = name?.to_string();
        if name.is_empty() {
            return None;
        }
        if let Some(tick) = name.find('`') {
            name.truncate(tick);
        }
        if let Some(token) = name.find('[') {
            name.truncate(token);
        }
        if let Some(separator) = name.rfind("::") {
            name = name[separator + 2..].to_string();
        }
        // 泛型整体名（`AwaitUnsafeOnCompleted<TaskAwaiter, Foo.<Init>d__2>`）里 `<.>` 是
        // 嵌套类型分隔点不是泛型起头；混在中间的名字（`<Foo>b__0`）里 `<` 是形参占位。
        if let Some(generic) = name.find('<')
            && generic > 0
            && name.ends_with('>')
        {
            name.truncate(generic);
        }
        match name.rfind('.') {
            Some(dot) => Some(name[dot + 1..].to_string()),
            None => Some(name),
        }
    }
}

/// NOTE(port): 镜像 `Metadata/FactDbVirtualDispatchResolver.TryParseUsageName`
/// （frontend 落地后删除本函数）。返回 (assembly, full_type_name, method_name)。
fn try_parse_usage_name(name: &str) -> Option<(String, String, String)> {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_usage_name(name)
}
