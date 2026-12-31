//! Port of `Khymics.Decompiler/Semantics/PrintedGenericTypeKeys.cs`.
//!
//! script.json 一侧把类型实参写进名字的键（`Enumerator<object>`）
//! 与带 `GenericArguments` 的键之间的换算。

use khymics_core::model::{MethodKey, TypeKey};

pub struct PrintedGenericTypeKeys;

impl PrintedGenericTypeKeys {
    pub fn try_parse(printed: &TypeKey) -> Option<TypeKey> {
        // 末尾那组 <…> 才是实参。编译器状态机叫 `<AsIEnumerator>d__1<T>`，
        // 第一个 `<` 是方法名，不是泛型列表。
        let (head, argument_text) = Self::try_split_trailing_arguments(&printed.name)?;
        let mut arguments: Vec<TypeKey> = Vec::new();
        for part in Self::split_top_level(&argument_text) {
            arguments.push(Self::printed_type_key(part.trim())?);
        }
        if arguments.is_empty() {
            return None;
        }
        Some(TypeKey::with_generic_arguments(
            printed.assembly.clone(),
            printed.namespace.clone(),
            head,
            arguments,
        ))
    }

    /// 名字的末尾带着打印出来的类型实参。
    pub fn has_printed_arguments(name: &str) -> bool {
        Self::try_split_trailing_arguments(name).is_some()
    }

    /// 这个方法的作用域里有没有类型形参。
    pub fn type_parameters_in_scope(method: &MethodKey) -> bool {
        method.generic_arity > 0
            || method.is_constructed()
            || Self::has_printed_arguments(&method.name)
            || Self::is_generic_type(&method.declaring_type)
    }

    fn is_generic_type(ty: &TypeKey) -> bool {
        ty.is_constructed()
            || ty.name.contains('`')
            || ty.namespace.contains('`')
            || Self::try_parse(ty).is_some_and(|printed| !printed.arguments().is_empty())
    }

    /// 从名字末尾拆出最后一组尖括号实参。
    fn try_split_trailing_arguments(name: &str) -> Option<(String, String)> {
        if name.len() < 3 || !name.ends_with('>') {
            return None;
        }
        let bytes = name.as_bytes();
        let mut depth: i32 = 0;
        for index in (0..name.len()).rev() {
            match bytes[index] {
                b'>' => depth += 1,
                b'<' => {
                    depth -= 1;
                    if depth == 0 {
                        let head = &name[..index];
                        let arguments = &name[index + 1..name.len() - 1];
                        return (!head.is_empty() && !arguments.is_empty())
                            .then(|| (head.to_string(), arguments.to_string()));
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn split_top_level(text: &str) -> Vec<String> {
        let mut result: Vec<String> = Vec::new();
        let mut depth: i32 = 0;
        let mut start = 0;
        for (index, ch) in text.char_indices() {
            match ch {
                '<' => depth += 1,
                '>' => depth -= 1,
                ',' if depth == 0 => {
                    result.push(text[start..index].to_string());
                    start = index + 1;
                }
                _ => {}
            }
        }
        result.push(text[start..].to_string());
        result
    }

    /// C# 关键字写法和 `System.Int32` 都收成 System 基元键；别的名字按最后一个点拆命名空间。
    fn printed_type_key(printed: &str) -> Option<TypeKey> {
        if printed.is_empty() {
            return None;
        }
        // C# 关键字与 CLR 短名都指向 System 基元。
        let keyword = match printed {
            "object" | "Object" => "Object",
            "string" | "String" => "String",
            "bool" | "Boolean" => "Boolean",
            "byte" | "Byte" => "Byte",
            "sbyte" | "SByte" => "SByte",
            "char" | "Char" => "Char",
            "short" | "Int16" => "Int16",
            "ushort" | "UInt16" => "UInt16",
            "int" | "Int32" => "Int32",
            "uint" | "UInt32" => "UInt32",
            "long" | "Int64" => "Int64",
            "ulong" | "UInt64" => "UInt64",
            "float" | "Single" => "Single",
            "double" | "Double" => "Double",
            "nint" | "IntPtr" => "IntPtr",
            "nuint" | "UIntPtr" => "UIntPtr",
            _ => {
                if printed.ends_with("[]") || printed.ends_with('?') {
                    // 数组 / 可空实参：体积是指针 / 得另算，这里先不认。
                    return None;
                }
                ""
            }
        };
        if !keyword.is_empty() {
            return Some(TypeKey::new("System.Private.CoreLib", "System", keyword));
        }

        let open = printed.find('<');
        let head = open.map(|index| &printed[..index]).unwrap_or(printed);
        let dot = head.rfind('.');
        let mut key = TypeKey::new(
            "",
            dot.map(|index| &head[..index]).unwrap_or(""),
            dot.map(|index| &head[index + 1..]).unwrap_or(head),
        );
        if open.is_none() {
            return Some(key);
        }
        let name_start = dot.map(|index| index + 1).unwrap_or(0);
        key.name = std::sync::Arc::from(&printed[name_start..]);
        Self::try_parse(&key)
    }

    /// 带 GenericArguments，或名字末尾写着一组 `<…>` 实参。
    pub fn looks_generic(key: &TypeKey) -> bool {
        key.is_constructed() || Self::try_split_trailing_arguments(&key.name).is_some()
    }

    /// 打印形先拆成带实参的键；不是泛型写法就原样返回。
    pub fn normalize(key: TypeKey) -> TypeKey {
        if !key.is_constructed()
            && let Some(constructed) = Self::try_parse(&key)
        {
            return constructed;
        }
        key
    }

    pub fn strip_arity(text: &str) -> String {
        // `Regex.Replace(text, "`\d+", "")` 的等价手写扫描。
        let mut result = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '`' {
                let mut lookahead = chars.clone();
                let mut has_digit = false;
                while let Some(next) = lookahead.next() {
                    if next.is_ascii_digit() {
                        has_digit = true;
                    } else {
                        break;
                    }
                }
                if has_digit {
                    while chars.peek().is_some_and(|next| next.is_ascii_digit()) {
                        chars.next();
                    }
                    continue;
                }
            }
            result.push(ch);
        }
        result
    }
}
