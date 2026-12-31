//! Port of `Khymics.Decompiler/Semantics/LambdaContainerNames.cs`.

/// C# 编译器为 lambda 生成的静态容器类型与它的缓存字段的名字形状。
pub struct LambdaContainerNames;

impl LambdaContainerNames {
    /// `<>c` / `<>c__2` / `<>c`1` / `<>c__2<object>` 及洗名后的 `__c` / `__c__2`。
    /// `<>c__DisplayClass…`（闭包环境）不是容器：`c__` 后必须是数字。
    pub fn is_container_type(type_name: Option<&str>) -> bool {
        let simple = Self::simple_name(type_name);
        if simple.len() < 3 {
            return false;
        }
        if !(simple.starts_with("<>c") || simple.starts_with("__c")) {
            return false;
        }
        let bytes = simple.as_bytes();
        let mut index = 3;
        if index < simple.len() && bytes[index] == b'_' {
            if index + 2 >= simple.len()
                || bytes[index + 1] != b'_'
                || !bytes[index + 2].is_ascii_digit()
            {
                return false;
            }
            index += 2;
            while index < simple.len() && bytes[index].is_ascii_digit() {
                index += 1;
            }
        }
        // 其后只能是：结束、泛型 arity（`1）、实参表（<…>，洗名后是 _…_）。
        index == simple.len() || matches!(bytes[index], b'`' | b'<' | b'_')
    }

    /// 缓存单元：`<>9__13_0` / `__9__13_0`（方法序号_lambda 序号）。`<>9` 单例不是。
    pub fn is_cache_cell_field(field_name: Option<&str>) -> bool {
        let Some(field_name) = field_name.filter(|name| !name.is_empty()) else {
            return false;
        };
        for prefix in ["<>9__", "__9__", "_9__"] {
            if field_name.starts_with(prefix)
                && field_name.len() > prefix.len()
                && field_name.as_bytes()[prefix.len()].is_ascii_digit()
            {
                return true;
            }
        }
        false
    }

    /// 容器里的单例实例字段 `<>9`（洗名后 `__9`）：所有无状态 lambda 的委托目标。
    pub fn is_singleton_field(field_name: Option<&str>) -> bool {
        matches!(field_name, Some("<>9" | "__9" | "_9"))
    }

    /// 类型名的最后一段，只在尖括号 / 方括号之外按 `.` 与 `+` 切（泛型实参里的点号不是嵌套分隔）。
    fn simple_name(name: Option<&str>) -> String {
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            return String::new();
        };
        let bytes = name.as_bytes();
        let mut depth: i32 = 0;
        let mut cut: Option<usize> = None;
        let mut index = 0;
        while index < name.len() {
            match bytes[index] {
                b'<' if index + 1 < name.len() && bytes[index + 1] == b'>' => {
                    // 编译器名里的 `<>` 不是泛型实参表。
                    index += 1;
                }
                b'<' => depth += 1,
                b'>' => depth = std::cmp::max(0, depth - 1),
                b'.' | b'+' if depth == 0 => cut = Some(index),
                _ => {}
            }
            index += 1;
        }
        match cut {
            Some(cut) => name[cut + 1..].to_string(),
            None => name.to_string(),
        }
    }
}
