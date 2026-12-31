//! Port of `Khymics.Decompiler/Pipeline/ScriptMethodNames.cs` (144 lines).
//!
//! 转储里方法记录名的所有者统一成完整 Il2CppDumper 转储的写法
//! `命名空间.外层.内层$$方法`。只有方法表的转储（trench）里嵌套类型只写最内层的名字：
//! `ActionMethodDelegate$$.ctor`、`<timeBeforeMortarHitting>d__22$$MoveNext`、
//! `Enumerator$$MoveNext`。按 (镜像, token) 从 metadata 取声明类型的嵌套链补全。
//!
//! NOTE(port): C# 读的是 `ScriptMethodRecord.Method`（计算属性把记录名拆成
//! `MethodKey`）。Rust 规范面是 `ScriptMethodRecord::method()`
//! （`crate::benchmarking::script_method_catalog`），本文件只改写 `name`，
//! 与 C# `record with { Name = ... }` 一致；`method()` 随之在补全后的名字上重算。

use std::collections::{BTreeMap, HashSet};

use khymics_frontend::metadata::metadata_members::MetadataMemberModel;

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

/// C# `internal static class ScriptMethodNames`。
pub struct ScriptMethodNames;

impl ScriptMethodNames {
    /// 所有者正是 metadata 里嵌套声明类型的最内层名字、方法名也对得上的记录补全所有者
    /// （泛型实例的实参照抄在尾巴上）；顶层类型、已经是完整写法的、token 对不上的都不动。
    ///
    /// C# 签名：`Qualify(ImmutableArray<ScriptMethodRecord>, MetadataMemberModel)`。
    pub fn qualify(
        records: &[ScriptMethodRecord],
        model: &MetadataMemberModel,
    ) -> Vec<ScriptMethodRecord> {
        let mut methods: BTreeMap<(String, u32), i32> = BTreeMap::new();
        for image in &model.images {
            let mut ty = image.type_start;
            while ty < image.type_start + image.type_count
                && ty >= 0
                && (ty as usize) < model.types.len()
            {
                let range = model.types[ty as usize].methods;
                let mut method = range.start;
                let end = range.start + range.count;
                while method < end && method >= 0 && (method as usize) < model.methods.len() {
                    // C# `Dictionary.TryAdd`：同键只留第一个。
                    methods
                        .entry((strip_dll(&image.name), model.methods[method as usize].token))
                        .or_insert(method);
                    method += 1;
                }
                ty += 1;
            }
        }

        // C# `model.DeclaringTypes` 是预计算字典；Rust `declaring_types()` 每次重建，
        // 这里算一次全程复用（键值与 C# 字典一致）。收成 `BTreeMap` 是因为本 crate
        // 不直接依赖 `indexmap`；这里只做按下标查表，顺序无关。
        let declaring_types: BTreeMap<i32, i32> = model.declaring_types().into_iter().collect();

        records
            .iter()
            .map(|record| Self::qualified(record, model, &methods, &declaring_types))
            .collect()
    }

    fn qualified(
        record: &ScriptMethodRecord,
        model: &MetadataMemberModel,
        methods: &BTreeMap<(String, u32), i32>,
        declaring_types: &BTreeMap<i32, i32>,
    ) -> ScriptMethodRecord {
        let Some(separator) = record.name.rfind("$$") else {
            return record.clone();
        };
        if separator == 0 {
            return record.clone();
        }
        let Some(token) = record.token else {
            return record.clone();
        };
        let Some(&index) = methods.get(&(strip_dll(&record.image_name), token)) else {
            return record.clone();
        };
        let Some(method) = model.methods.get(index as usize) else {
            // C# 索引越界即抛；Rust 侧记录的 token 索引能落进表内（建表时已界检查过）。
            return record.clone();
        };

        let (owner, owner_arguments) = split_arguments(&record.name[..separator]);
        let (name, method_arguments) = split_arguments(&record.name[separator + 2..]);
        if name != method.name
            || !declaring_types.contains_key(&method.declaring_type_index)
            || model.type_at(method.declaring_type_index).is_none()
        {
            return record.clone();
        }
        let declaring = model
            .type_at(method.declaring_type_index)
            .expect("checked above");
        if owner != declaring.name && owner != simple(&declaring.name) {
            return record.clone();
        }

        let mut qualified = record.clone();
        qualified.name = format!(
            "{}{}$${}{}",
            Self::owner_name(model, declaring_types, method.declaring_type_index),
            owner_arguments,
            name,
            method_arguments,
        );
        qualified
    }

    /// Il2CppDumper 的所有者写法：外层逐层用点连起来、顶层前面是命名空间、去掉反引号元数。
    fn owner_name(
        model: &MetadataMemberModel,
        declaring_types: &BTreeMap<i32, i32>,
        ty: i32,
    ) -> String {
        let Some(mut current) = model.type_at(ty) else {
            return String::new();
        };

        let mut segments: Vec<String> = Vec::with_capacity(4);
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current_index = ty;
        while visited.insert(current_index) && segments.len() < 32 {
            if let Some(&outer) = declaring_types.get(&current_index)
                && outer != current_index
                && !visited.contains(&outer)
                && let Some(outer_def) = model.type_at(outer)
            {
                segments.push(simple(&current.name));
                current_index = outer;
                current = outer_def;
                continue;
            }

            let root = if current.namespace.is_empty() {
                simple(&current.name)
            } else {
                format!("{}.{}", current.namespace, simple(&current.name))
            };
            segments.push(root);
            segments.reverse();
            return segments.join(".");
        }

        segments.push(if current.namespace.is_empty() {
            simple(&current.name)
        } else {
            format!("{}.{}", current.namespace, simple(&current.name))
        });
        segments.reverse();
        segments.join(".")
    }
}

/// 名字尾巴上配对的那组 `<实参>` 切下来。`<Start>d__5`、`<>c` 这种尖括号是名字的一部分，
/// 切完前面什么也不剩的（`<Module>`）也是。
fn split_arguments(printed: &str) -> (String, String) {
    if !printed.ends_with('>') {
        return (printed.to_string(), String::new());
    }
    let bytes = printed.as_bytes();
    let mut depth: i32 = 0;
    let mut index = bytes.len();
    while index > 0 {
        index -= 1;
        if index == 0 {
            // C# 循环条件 `index > 0`：下标 0 不参与配平。
            break;
        }
        depth += match bytes[index] {
            b'>' => 1,
            b'<' => -1,
            _ => 0,
        };
        if depth == 0 {
            return (printed[..index].to_string(), printed[index..].to_string());
        }
    }
    (printed.to_string(), String::new())
}

fn simple(name: &str) -> String {
    match name.find('`') {
        Some(tick) => name[..tick].to_string(),
        None => name.to_string(),
    }
}

fn strip_dll(name: &str) -> String {
    let bytes = name.as_bytes();
    if bytes.len() >= 4 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".dll") {
        name[..name.len() - 4].to_string()
    } else {
        name.to_string()
    }
}
