//! Port of `InternalCallNames` from
//! `Khymics.Decompiler/Semantics/InternalCallNames.cs`.
//!
//! il2cpp 的 icall 名字。codegen 给每个 InternalCall 方法（源码里的
//! `[MethodImpl(MethodImplOptions.InternalCall)] extern`）生成一段包装，名字串是
//! il2cpp icall 表的键（`vm/InternalCalls.cpp` 按它查本机函数），由 codegen 照这个
//! 托管方法拼出来：类型全名（嵌套类型用 `/`）、`::`、方法名、括号里各形参类型的
//! 全名（byref 带 `&`）。这里把镜像里只读数据段上的这样一个 C 字符串对回 metadata
//! 的方法；对不上唯一一个就不认。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use khymics_core::ir::{Signedness, TypeConstraint};

use super::semantic_resolvers::{DispatchMethodInfo, IConstantMemoryReader, INamedMethodResolver};

const MAXIMUM_LENGTH: u64 = 1024;

pub struct InternalCallNames {
    memory: Arc<dyn IConstantMemoryReader + Send + Sync>,
    methods: Arc<dyn INamedMethodResolver + Send + Sync>,
    resolved: Mutex<HashMap<u64, Option<DispatchMethodInfo>>>,
}

impl InternalCallNames {
    pub fn new(
        memory: Arc<dyn IConstantMemoryReader + Send + Sync>,
        methods: Arc<dyn INamedMethodResolver + Send + Sync>,
    ) -> Self {
        Self {
            memory,
            methods,
            resolved: Mutex::new(HashMap::new()),
        }
    }

    pub fn at(&self, address: u64) -> Option<DispatchMethodInfo> {
        if let Some(cached) = self
            .resolved
            .lock()
            .expect("resolved poisoned")
            .get(&address)
        {
            return cached.clone();
        }
        let resolved = self.resolve(address);
        self.resolved
            .lock()
            .expect("resolved poisoned")
            .insert(address, resolved.clone());
        resolved
    }

    fn resolve(&self, address: u64) -> Option<DispatchMethodInfo> {
        let name = self.read_name(address)?;
        let (type_name, method, parameters) = Self::parse(&name)?;
        let mut candidates: Vec<DispatchMethodInfo> = self
            .methods
            .resolve_named_methods(&format!("metadata.method:{type_name}::{method}"))
            .into_iter()
            .filter(|candidate| candidate.parameter_count == parameters.len() as i32)
            .collect();
        if candidates.len() > 1 {
            candidates.retain(|candidate| Self::same_parameters(candidate, &parameters));
        }
        if candidates.len() == 1 {
            candidates.into_iter().next()
        } else {
            None
        }
    }

    /// 只读数据段上一个以 0 结尾、全是可打印 ASCII 的串。
    fn read_name(&self, address: u64) -> Option<String> {
        let mut text = String::new();
        for offset in 0..MAXIMUM_LENGTH {
            let data = self.memory.try_read(address + offset, 1)?;
            if data.is_empty() {
                return None;
            }
            if data[0] == 0 {
                return if !text.is_empty()
                    && self.memory.is_read_only(address, text.len() as i32 + 1)
                {
                    Some(text)
                } else {
                    None
                };
            }
            if !(0x20..=0x7E).contains(&data[0]) {
                return None;
            }
            text.push(data[0] as char);
        }
        None
    }

    /// `类型::方法(形参,…)` 拆成类型全名（嵌套的 `/` 换成 `.`，和 usage 名字同一种
    /// 写法）、方法名、各形参的类型名。
    pub(crate) fn parse(name: &str) -> Option<(String, String, Vec<String>)> {
        let open = name.find('(')?;
        if open == 0 || !name.ends_with(')') {
            return None;
        }
        let head = &name[..open];
        let separator = head.rfind("::")?;
        if separator == 0 || separator + 2 >= head.len() {
            return None;
        }
        let type_name = &head[..separator];
        let method = &head[separator + 2..];
        if !type_name
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '.' | '_' | '/' | '`' | '<' | '>'))
            || !method
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '<' | '>'))
        {
            return None;
        }

        let inside = &name[open + 1..name.len() - 1];
        let mut parameters: Vec<String> = Vec::new();
        let mut depth = 0i32;
        let mut start = 0usize;
        let bytes = inside.as_bytes();
        for index in 0..=inside.len() {
            if index == inside.len() || (bytes[index] == b',' && depth == 0) {
                let part = inside[start..index].trim();
                if part.is_empty()
                    && (index != inside.len()
                        || !parameters.is_empty()
                        || !inside.trim().is_empty())
                {
                    return None;
                }
                if !part.is_empty() {
                    parameters.push(part.to_string());
                }
                start = index + 1;
            } else if matches!(bytes[index], b'<' | b'[') {
                depth += 1;
            } else if matches!(bytes[index], b'>' | b']') {
                depth -= 1;
            }
        }

        Some((type_name.replace('/', "."), method.to_string(), parameters))
    }

    fn same_parameters(candidate: &DispatchMethodInfo, parameters: &[String]) -> bool {
        !candidate.parameter_types.is_empty()
            && candidate.parameter_types.len() == parameters.len()
            && candidate
                .parameter_types
                .iter()
                .zip(parameters)
                .all(|(declared, written)| Self::same_type(declared, written))
    }

    /// icall 名字里的一个形参类型（全名，byref 带 `&`）和 metadata 里那个形参是不是
    /// 同一个类型。说不清的算不是。
    fn same_type(declared: &TypeConstraint, written: &str) -> bool {
        if let Some(written) = written.strip_suffix('&') {
            return match declared {
                TypeConstraint::ManagedByRef {
                    ty: Some(target), ..
                } => Self::same_name(&target.name, &target.namespace, written),
                _ => false,
            };
        }
        match declared {
            TypeConstraint::ManagedByRef { .. } => false,
            TypeConstraint::ManagedReference { ty: Some(t), .. } => {
                Self::same_name(&t.name, &t.namespace, written)
            }
            TypeConstraint::ManagedValue { ty: t, .. } => {
                Self::same_name(&t.name, &t.namespace, written)
            }
            TypeConstraint::Enum { ty: t, .. } => Self::same_name(&t.name, &t.namespace, written),
            TypeConstraint::Integer {
                width: 1,
                signedness: _,
                ..
            } => written == "System.Boolean",
            TypeConstraint::Integer {
                width: 8,
                signedness: Signedness::Signed,
                ..
            } => written == "System.SByte",
            TypeConstraint::Integer { width: 8, .. } => written == "System.Byte",
            TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Signed,
                ..
            } => written == "System.Int16",
            TypeConstraint::Integer { width: 16, .. } => {
                written == "System.UInt16" || written == "System.Char"
            }
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                ..
            } => written == "System.Int32",
            TypeConstraint::Integer { width: 32, .. } => written == "System.UInt32",
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                ..
            } => written == "System.Int64" || written == "System.IntPtr",
            TypeConstraint::Integer { width: 64, .. } => {
                written == "System.UInt64" || written == "System.UIntPtr"
            }
            TypeConstraint::Float { width: 32, .. } => written == "System.Single",
            TypeConstraint::Float { width: 64, .. } => written == "System.Double",
            _ => false,
        }
    }

    fn same_name(name: &str, namespace: &str, written: &str) -> bool {
        let normalized = written.replace('/', ".");
        let full = if namespace.is_empty() {
            name.to_string()
        } else {
            format!("{namespace}.{name}")
        };
        normalized == full || (normalized.ends_with(&format!(".{name}")) && namespace.is_empty())
    }
}
