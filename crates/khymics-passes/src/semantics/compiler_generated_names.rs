//! Port of `Khymics.Decompiler/Semantics/CompilerGeneratedNames.cs`.
//!
//! C# 编译器生成名在 metadata 里带着 `<>`，il2cpp 洗成下划线之后两边对不上。
//! 比较、查找只认规范化后的形状，不绑某个游戏的类型名。
//!
//! NOTE(port): `IsCompilerGeneratedMethodName` 在 C# 里还问
//! `DisplayClassLambdaFolding.IsAsyncWrapperMethod`（F3，签名已落地、逻辑 deferred）；
//! 本文件按该签名引用，F3 补完逻辑后自动生效。

use std::cell::RefCell;
use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;

use khymics_core::model::TypeKey;

use super::display_class_lambda_folding::DisplayClassLambdaFolding;

thread_local! {
    /// `(script_name, type_name)` → `ScriptMentionsType` 结果。热路径上每次 `FindMethod`
    /// 要对同名候选逐个调用；结果只取决于两个字符串，线程内缓存避免反复格式化。
    static SCRIPT_MENTIONS_CACHE: RefCell<HashMap<(Arc<str>, Arc<str>), bool>> =
        RefCell::new(HashMap::default());
}

pub struct CompilerGeneratedNames;

impl CompilerGeneratedNames {
    /// `<>` → `__` 与逐字符把 `<` / `>` 换成 `_` 结果相同（两个字符各换一个下划线），
    /// 所以整段规范化就是等长的按字节替换，可以零分配地比较。
    pub fn normalize(name: &str) -> String {
        if name.is_empty() {
            return name.to_string();
        }
        if !name.bytes().any(|b| matches!(b, b'<' | b'>' | b'|')) {
            return name.to_string();
        }
        let mut out = String::with_capacity(name.len());
        for ch in name.chars() {
            out.push(match ch {
                '<' | '>' | '|' => '_',
                other => other,
            });
        }
        out
    }

    #[inline]
    fn normalized_bytes_equal(left: &str, right: &str) -> bool {
        let a = left.as_bytes();
        let b = right.as_bytes();
        if a.len() != b.len() {
            return false;
        }
        #[inline]
        fn mapped(byte: u8) -> u8 {
            match byte {
                b'<' | b'>' | b'|' => b'_',
                other => other,
            }
        }
        a.iter().zip(b.iter()).all(|(x, y)| mapped(*x) == mapped(*y))
    }

    pub fn same(left: &str, right: &str) -> bool {
        left == right || Self::normalized_bytes_equal(left, right)
    }

    /// 自动属性 `T Model { get; set; }` 在 metadata 里是
    /// `<Model>k__BackingField`（il2cpp 洗成 `_Model_k__BackingField`）。
    /// 按属性名查字段时两边都认；这是 C# 编译器约定，与 Unity / metadata 版本无关。
    pub fn same_field(left: &str, right: &str) -> bool {
        if Self::same(left, right) {
            return true;
        }
        let left_stem = Self::backing_field_stem(left).unwrap_or(left);
        let right_stem = Self::backing_field_stem(right).unwrap_or(right);
        left_stem == right_stem
    }

    pub fn auto_property_stem(name: &str) -> String {
        match Self::backing_field_stem(name) {
            Some(property) => property.to_string(),
            None => name.to_string(),
        }
    }

    /// 借用的属性名（`<Model>k__BackingField` → `Model`），不分配。
    fn backing_field_stem(name: &str) -> Option<&str> {
        if name.is_empty() {
            return None;
        }

        const SUFFIX: &str = ">k__BackingField";
        if name.starts_with('<')
            && name.len() > SUFFIX.len() + 1
            && name.ends_with(SUFFIX)
            && let Some(close) = name.find('>')
            && close > 1
        {
            let property = &name[1..close];
            if !property.is_empty() {
                return Some(property);
            }
            return None;
        }

        const WASHED: &str = "_k__BackingField";
        if name.starts_with('_') && name.len() > WASHED.len() + 1 && name.ends_with(WASHED) {
            let property = &name[1..name.len() - WASHED.len()];
            if !property.is_empty() {
                return Some(property);
            }
            return None;
        }

        None
    }

    pub fn try_strip_backing_field(name: &str) -> Option<String> {
        Self::backing_field_stem(name).map(|property| property.to_string())
    }

    /// 嵌套类型在 metadata 里是 `Outer+Inner`，方法声明类型经常只有
    /// `Inner`。比字段时只认最后一段，避免整棵嵌套类型的 load/store 对不上。
    /// 共享泛型实例名（`ObjectPool<object>` / `ObjectPool_object_`）
    /// 与 metadata 定义名（`ObjectPool\`1`）是同一类型，不能当成两个宿主。
    pub fn same_type_name(left: &str, right: &str) -> bool {
        if Self::same(left, right)
            || Self::same(
                &Self::nested_simple_name(left),
                &Self::nested_simple_name(right),
            )
        {
            return true;
        }

        let left_definition = Self::generic_definition_name(&Self::nested_simple_name(left));
        let right_definition = Self::generic_definition_name(&Self::nested_simple_name(right));
        Self::same(&left_definition, &right_definition)
            && Self::has_generic_arity(&left_definition)
            && Self::has_generic_arity(&right_definition)
    }

    /// 比名字可以放宽嵌套类型的几种拼法（名字前面可能是外层的全名、短名或什么都没有），但前缀互不相干时就是两个类型：
    /// `System.Object` 不是 `UnityEngine.Object`（只比短名时，任何普通类都「能当 UnityEngine.Object 用」）。
    fn qualifiers_compatible(left: &str, right: &str) -> bool {
        let first = Self::qualifier(left);
        let second = Self::qualifier(right);
        first.is_empty()
            || second.is_empty()
            || first == second
            || first.ends_with(&format!(".{second}"))
            || second.ends_with(&format!(".{first}"))
    }

    /// 最后一段简单名之前的部分（尖括号里的点不算）。
    fn qualifier(name: &str) -> String {
        let mut depth = 0i32;
        for index in (0..name.len()).rev() {
            match name.as_bytes()[index] {
                b'>' => depth += 1,
                b'<' => depth -= 1,
                b'.' if depth == 0 => return name[..index].to_string(),
                _ => {}
            }
        }
        String::new()
    }

    pub fn same_type_name_allowing_stripped_arity(left: &str, right: &str) -> bool {
        if !Self::qualifiers_compatible(left, right) {
            return false;
        }

        if Self::same_type_name(left, right) {
            return true;
        }

        let left_definition = Self::generic_definition_name(&Self::nested_simple_name(left));
        let right_definition = Self::generic_definition_name(&Self::nested_simple_name(right));
        if Self::same(&left_definition, &right_definition) {
            return true;
        }

        let left_stem = Self::strip_generic_arity(&left_definition);
        let right_stem = Self::strip_generic_arity(&right_definition);
        !left_stem.is_empty()
            && Self::same(&left_stem, &right_stem)
            && Self::has_generic_arity(&left_definition)
                != Self::has_generic_arity(&right_definition)
    }

    /// script.json 把 `Outer.Nested$$Method` 会把外层路径塞进
    /// `TypeKey.Namespace`。只对嵌套编译器类型这样拆；
    /// 普通类型的 Namespace 是真命名空间。
    pub fn script_enclosing_type(owner: &TypeKey) -> Option<TypeKey> {
        if owner.namespace.is_empty() || !Self::looks_like_compiler_generated_type(&owner.name) {
            return None;
        }

        let ns = &owner.namespace;
        match ns.rfind('.') {
            Some(dot) => Some(TypeKey::new(
                owner.assembly.clone(),
                &ns[..dot],
                &ns[dot + 1..],
            )),
            None => Some(TypeKey::new(owner.assembly.clone(), "", ns.as_ref())),
        }
    }

    pub fn looks_like_compiler_generated_type(name: &str) -> bool {
        let simple = Self::nested_simple_name(name);
        !simple.is_empty()
            && (simple.starts_with('<')
                || simple.starts_with("__c")
                || simple.contains("<>c")
                || simple.contains("DisplayClass")
                || simple.contains("d__"))
    }

    /// 把 script.json / 共享实例名收成 metadata 的泛型定义名。
    /// `ObjectPool<object>`、`ObjectPool_object_`、`ObjectPool\`1`
    /// 都是 `ObjectPool\`1`。没有实参或 arity 的普通类型原样返回，避免
    /// `Foo` 和 `Foo\`1` 被收成同一个。
    pub fn generic_definition_name(name: &str) -> String {
        if name.is_empty() {
            return name.to_string();
        }

        let open = Self::index_of_generic_argument_list(name);
        if open > 0 && name.ends_with('>') {
            let arity = Self::count_generic_arguments(&name[open as usize..]);
            return if arity > 0 {
                format!("{}`{arity}", &name[..open as usize])
            } else {
                name[..open as usize].to_string()
            };
        }

        if let Some(tick) = name.rfind('`')
            && tick > 0
            && tick < name.len() - 1
            && Self::is_arity_suffix(&name[tick + 1..])
        {
            return name.to_string();
        }

        if name.ends_with("_object_") && name.len() > 8 {
            return format!("{}`1", &name[..name.len() - 8]);
        }

        if name.ends_with("_object") && name.len() > 7 {
            return format!("{}`1", &name[..name.len() - 7]);
        }

        const SHARED: &str = "_Il2CppFullySharedGenericType_";
        if name.ends_with(SHARED) && name.len() > SHARED.len() {
            return format!("{}`1", &name[..name.len() - SHARED.len()]);
        }

        name.to_string()
    }

    /// 跳过编译器生成的 `<>`，落到真正的泛型实参列表。
    /// `<>c__2<object>` 的实参从第二个 `<` 开始。
    fn index_of_generic_argument_list(name: &str) -> i32 {
        let bytes = name.as_bytes();
        let mut index = 0usize;
        while index < bytes.len() {
            if bytes[index] != b'<' {
                index += 1;
                continue;
            }

            if index + 1 < bytes.len() && bytes[index + 1] == b'>' {
                index += 1;
                continue;
            }

            // `<AsIEnumerator>d__1<T>`：第一组是编译器方法名，后面还有
            // `d__1<T>`。真正的实参是最后那组；`<` 在 0 时更不能当 arity。
            let close = Self::matching_close(name, index);
            if close > index as i32
                && (close as usize) + 1 < bytes.len()
                && bytes[(close as usize) + 1..].contains(&b'<')
            {
                index = close as usize;
                continue;
            }

            return index as i32;
        }

        -1
    }

    fn matching_close(name: &str, open: usize) -> i32 {
        let mut depth = 0i32;
        for (index, character) in name.bytes().enumerate().skip(open) {
            match character {
                b'<' => depth += 1,
                b'>' => {
                    depth -= 1;
                    if depth == 0 {
                        return index as i32;
                    }
                }
                _ => {}
            }
        }

        -1
    }

    fn has_generic_arity(name: &str) -> bool {
        match name.rfind('`') {
            Some(tick) => {
                tick > 0 && tick < name.len() - 1 && Self::is_arity_suffix(&name[tick + 1..])
            }
            None => false,
        }
    }

    fn strip_generic_arity(name: &str) -> String {
        match name.rfind('`') {
            Some(tick)
                if tick > 0
                    && tick < name.len() - 1
                    && Self::is_arity_suffix(&name[tick + 1..]) =>
            {
                name[..tick].to_string()
            }
            _ => name.to_string(),
        }
    }

    fn is_arity_suffix(text: &str) -> bool {
        !text.is_empty() && text.bytes().all(|character| character.is_ascii_digit())
    }

    /// `<T, Dictionary<int, string>>` 这种实参列表的 arity。
    /// 只数最外层逗号，嵌套泛型不算新参数。
    fn count_generic_arguments(brackets: &str) -> i32 {
        if brackets.len() < 2 || !brackets.starts_with('<') || !brackets.ends_with('>') {
            return 0;
        }

        let inner = &brackets[1..brackets.len() - 1];
        if inner.is_empty() {
            return 0;
        }

        let mut arity = 1;
        let mut depth = 0i32;
        for character in inner.bytes() {
            match character {
                b'<' => depth += 1,
                b'>' => depth -= 1,
                b',' if depth == 0 => arity += 1,
                _ => {}
            }
        }

        arity
    }

    pub fn contains_normalized(haystack: &str, needle: &str) -> bool {
        if haystack.contains(needle) {
            return true;
        }
        let has_special = |text: &str| text.bytes().any(|b| matches!(b, b'<' | b'>' | b'|'));
        if !has_special(haystack) && !has_special(needle) {
            return false;
        }
        Self::normalize(haystack).contains(&Self::normalize(needle))
    }

    /// 嵌套类型在 usage 里是 `Outer+<Foo>d__1`，script.json 是
    /// `Outer.<Foo>d__1$$MoveNext`。比较时只用最后一段。
    pub fn nested_simple_name(name: &str) -> String {
        if name.is_empty() {
            return name.to_string();
        }

        let plus = name.rfind('+');
        let dot = name.rfind('.');
        let cut = match (plus, dot) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        match cut {
            Some(index) => name[index + 1..].to_string(),
            None => name.to_string(),
        }
    }

    /// 共享键版本（键已经是 `Arc<str>`，命中时不分配）。语义同 [`Self::script_mentions_type`]。
    pub fn script_mentions_type_shared(script_name: &Arc<str>, type_name: &Arc<str>) -> bool {
        let key = (script_name.clone(), type_name.clone());
        if let Some(cached) = SCRIPT_MENTIONS_CACHE.with(|cache| cache.borrow().get(&key).copied()) {
            return cached;
        }
        let value = Self::script_mentions_type(script_name, type_name);
        SCRIPT_MENTIONS_CACHE.with(|cache| {
            let mut map = cache.borrow_mut();
            if map.len() >= 65536 {
                map.clear();
            }
            map.insert(key, value);
        });
        value
    }

    /// script.json 的 `Type.Nested$$Method` 是否就是这个编译器类型上的方法。
    pub fn script_mentions_type(script_name: &str, type_name: &str) -> bool {
        if script_name.is_empty() || type_name.is_empty() {
            return false;
        }

        for marker in Self::type_markers(type_name) {
            if Self::contains_normalized(script_name, &format!(".{marker}$$"))
                || Self::contains_normalized(script_name, &format!("+{marker}$$"))
                || Self::contains_normalized(script_name, &format!(":{marker}$$"))
                || script_name.contains(&format!(".{marker}<"))
                || script_name.contains(&format!("+{marker}<"))
                || script_name.starts_with(&format!("{marker}."))
                || script_name.starts_with(&format!("{marker}+"))
                // 只有方法表的转储里嵌套类型不带外层名：`<ReturnSelf>d__2<object>$$MoveNext`。
                || script_name.starts_with(&format!("{marker}<"))
                || Self::normalize(script_name).starts_with(&format!("{}.", Self::normalize(&marker)))
                || Self::starts_with_type_marker(script_name, &marker)
            {
                return true;
            }
        }

        false
    }

    /// 外层方法声明类型对 script.json 闭包名。
    /// `ListPool<UIVertex>` 的嵌套编译器类型写成
    /// `ListPool.<>c<UIVertex>$$b__3_0`，不是
    /// `ListPool<UIVertex>.<>c`。整段 enclosing 当子串会漏；
    /// 有实参时每个实参都要出现，避免收进 FullySharedGeneric 那份。
    pub fn script_mentions_enclosing(script_name: &str, enclosing: &str) -> bool {
        if script_name.is_empty() || enclosing.is_empty() {
            return false;
        }

        if Self::contains_normalized(script_name, enclosing)
            || Self::script_mentions_type(script_name, enclosing)
        {
            return Self::mentions_generic_arguments(script_name, enclosing);
        }

        let outer = Self::outer_generic_name(enclosing);
        !outer.is_empty()
            && (Self::script_mentions_type(script_name, &outer)
                || Self::starts_with_type_prefix(script_name, &outer))
            && Self::mentions_generic_arguments(script_name, enclosing)
    }

    fn outer_generic_name(enclosing: &str) -> String {
        let open = Self::index_of_generic_argument_list(enclosing);
        let outer = if open > 0 {
            &enclosing[..open as usize]
        } else {
            // `GenericDefinitionName` returns String; keep owned below.
            return match enclosing.rfind('`') {
                Some(tick) if tick > 0 => enclosing[..tick].to_string(),
                _ => Self::generic_definition_name(enclosing),
            };
        };
        match outer.rfind('`') {
            Some(tick) if tick > 0 => outer[..tick].to_string(),
            _ => outer.to_string(),
        }
    }

    fn starts_with_type_prefix(script_name: &str, outer: &str) -> bool {
        script_name.starts_with(&format!("{outer}."))
            || script_name.starts_with(&format!("{outer}+"))
            || script_name.contains(&format!(".{outer}."))
            || script_name.contains(&format!(".{outer}+"))
            || Self::normalize(script_name).starts_with(&format!("{}.", Self::normalize(outer)))
            || Self::normalize(script_name).contains(&format!(".{}.", Self::normalize(outer)))
    }

    fn mentions_generic_arguments(script_name: &str, enclosing: &str) -> bool {
        let open = Self::index_of_generic_argument_list(enclosing);
        if open < 0 || !enclosing.ends_with('>') {
            return true;
        }

        for argument in Self::top_level_generic_arguments(&enclosing[open as usize..]) {
            let simple = Self::nested_simple_name(argument.trim());
            if simple.is_empty() || !Self::contains_normalized(script_name, &simple) {
                return false;
            }
        }

        true
    }

    fn top_level_generic_arguments(brackets: &str) -> Vec<String> {
        let mut result: Vec<String> = Vec::new();
        if brackets.len() < 2 || !brackets.starts_with('<') || !brackets.ends_with('>') {
            return result;
        }

        let inner = &brackets[1..brackets.len() - 1];
        let mut depth = 0i32;
        let mut start = 0usize;
        for (index, character) in inner.bytes().enumerate() {
            match character {
                b'<' => depth += 1,
                b'>' => depth -= 1,
                b',' if depth == 0 => {
                    result.push(inner[start..index].to_string());
                    start = index + 1;
                }
                _ => {}
            }
        }

        result.push(inner[start..].to_string());
        result
    }

    /// 根类型在 script.json 里是 `CellObject$$<Foo>b__9_0`，前面没有
    /// `.` / `+`。只认「整段名字以 `Type$$` 开头」，避免
    /// `Npc$$` 误配 `PrisonerNpc$$`。
    fn starts_with_type_marker(script_name: &str, marker: &str) -> bool {
        let prefix = format!("{marker}$$");
        script_name.starts_with(&prefix)
            || Self::normalize(script_name).starts_with(&Self::normalize(&prefix))
    }

    fn type_markers(type_name: &str) -> Vec<String> {
        let simple = Self::nested_simple_name(type_name);
        Self::arity_variants(&simple)
    }

    /// metadata 里是 `<>c__2\`1`，script.json 是
    /// `TagHolder.<>c__2<object>$$b__2_0`。比较时剥掉 arity 后缀，
    /// 才能对上泛型显示类上的无捕获 lambda。
    fn arity_variants(name: &str) -> Vec<String> {
        let mut result = vec![name.to_string()];
        if let Some(tick) = name.find('`')
            && tick > 0
        {
            result.push(name[..tick].to_string());
        }

        let normalized = Self::normalize(name);
        if normalized != name {
            result.push(normalized.clone());
        }

        if let Some(tick) = normalized.find('`') {
            if tick > 0 {
                result.push(normalized[..tick].to_string());
            }
        }

        result
    }

    /// `<.ctor>b__33_0` 与 dump 里的 `$$b__33_0` 对上的那一段。
    pub fn closure_ordinal(method_name: &str) -> String {
        match method_name.find("b__") {
            Some(index) => method_name[index..].to_string(),
            None => method_name.to_string(),
        }
    }

    /// 编译器生成的闭包方法：`<Foo>b__1_0`，il2cpp 洗成
    /// `_Foo_b__1_0`。源码里没有这个成员。
    pub fn is_closure_method_name(name: Option<&str>) -> bool {
        let Some(name) = name else {
            return false;
        };
        if name.is_empty() {
            return false;
        }

        let simple = Self::nested_simple_name(name);
        let Some(index) = simple.find("b__") else {
            return false;
        };
        let _ = index;
        simple.starts_with('<') || simple.starts_with('_') || simple.contains('>')
    }

    /// 局部函数 `<M>g__Name|k_0`，il2cpp 洗成 `_M_g__Name_k_0`。源码里没有这个成员。
    pub fn is_local_function_method_name(name: Option<&str>) -> bool {
        let Some(name) = name else {
            return false;
        };
        if name.is_empty() {
            return false;
        }

        let simple = Self::nested_simple_name(name);
        let Some(index) = simple.find("g__") else {
            return false;
        };
        index > 0
            && (simple.starts_with('<') || simple.starts_with('_'))
            && (simple.contains('|')
                || simple.contains('>')
                || matches!(simple.as_bytes()[index - 1], b'_' | b'>'))
    }

    /// 编译器为 lambda / 局部函数 / async 包装 / 迭代器 finally 生成的方法：源码里没有，折叠成功就不该出现，
    /// 没折成功而代码还在引用时才保留。
    pub fn is_compiler_generated_method_name(name: Option<&str>) -> bool {
        Self::is_closure_method_name(name)
            || Self::is_local_function_method_name(name)
            // NOTE(port): F3 `DisplayClassLambdaFolding.is_async_wrapper_method`（deferred 逻辑）。
            || DisplayClassLambdaFolding::is_async_wrapper_method(name)
            || Self::is_iterator_finally_method(name)
    }

    /// 嵌套显示类指向外层的字段：`<>8__locals1`，il2cpp 洗完是
    /// `CS___8__locals1` / `__8__locals1`。任意游戏的编译器都用这个名字。
    pub fn is_hoisted_enclosing_locals(name: Option<&str>) -> bool {
        matches!(name, Some(name) if !name.is_empty() && Self::contains_normalized(name, "8__locals"))
    }

    pub fn is_state_machine_field(name: Option<&str>) -> bool {
        let Some(name) = name else {
            return false;
        };
        if name.is_empty() {
            return false;
        }

        let simple = match name.rfind('.') {
            Some(dot) => &name[dot + 1..],
            None => name,
        };
        simple.contains("1__state")
            || simple.contains("4__this")
            || simple.contains("t__builder")
            || simple.contains("u__")
            || simple.contains("t__stack")
            || simple.contains("v__promiseOfValueOrEnd")
            || simple.contains("w__disposeMode")
            || simple.contains("l__initialThreadId")
            || simple.contains("x__combinedTokens")
    }

    /// 编译器给跨 yield / await 的 foreach 枚举器、using 资源生成的 `<>7__wrapN`：它是一个没有用户名的局部，
    /// 不是状态机协议——写它的是用户代码（取枚举器、赋资源），不能当簿记删掉，读它的也要落到同一个局部上。
    pub fn is_wrap_field(name: Option<&str>) -> bool {
        matches!(name, Some(name) if !name.is_empty() && Self::contains_normalized(name, "7__wrap"))
    }

    /// 编译器给 foreach / using 生成的 `<>m__Finally1`，il2cpp 洗完是
    /// `__m__Finally1`。源码里没有这个方法。
    pub fn is_iterator_finally_method(name: Option<&str>) -> bool {
        let Some(name) = name else {
            return false;
        };
        if name.is_empty() {
            return false;
        }

        let simple = Self::nested_simple_name(name);
        let Some(mark) = simple.find("m__Finally") else {
            return false;
        };

        for index in mark + "m__Finally".len()..simple.len() {
            if !simple.as_bytes()[index].is_ascii_digit() {
                return false;
            }
        }

        mark == 0 || matches!(simple.as_bytes()[mark - 1], b'_' | b'>' | b'<')
    }

    /// 状态机 / 显示类字段对应的用户名：形参原名，或 `<gameObject>5__2`
    /// / `_gameObject_5__2` 里那一段。协议字段没有用户名。
    pub fn user_capture_name(field_name: Option<&str>) -> Option<String> {
        let field_name = field_name?;
        if field_name.is_empty()
            || Self::is_state_machine_field(Some(field_name))
            || Self::is_hoisted_enclosing_locals(Some(field_name))
            || Self::contains_normalized(field_name, "2__current")
            || Self::contains_normalized(field_name, "7__wrap")
        {
            return None;
        }

        let simple = Self::nested_simple_name(field_name);
        // 迭代器参数副本字段：`<>3__<paramName>`（或规范化后的 `__3__<paramName>`），精确剥掉前缀并保留参数名自带的前导下划线（如 `_Time`、`_From`）。
        if let Some(param_name) = simple.strip_prefix("<>3__") {
            return if param_name.is_empty() {
                None
            } else {
                Some(param_name.to_string())
            };
        }

        if let Some(param_name) = simple.strip_prefix("__3__") {
            return if param_name.is_empty() {
                None
            } else {
                Some(param_name.to_string())
            };
        }

        // 状态机抬升局部字段：`<name>5__N`（原样）或 `_name_5__N`（il2cpp 规范化后），只剥外层一对尖括号/下划线，绝不 Trim('_') 误删用户变量自带的前导下划线！
        if simple.starts_with('<')
            && let Some(raw5) = simple.find(">5__")
            && raw5 > 1
        {
            let hoisted = &simple[1..raw5];
            return if hoisted.is_empty() {
                None
            } else {
                Some(hoisted.to_string())
            };
        }

        let normalized = Self::normalize(&simple);
        if normalized.starts_with('_')
            && let Some(mark) = normalized.find("_5__")
            && mark > 1
        {
            let hoisted = &normalized[1..mark];
            return if hoisted.is_empty() {
                None
            } else {
                Some(hoisted.to_string())
            };
        }

        if let Some(mark) = normalized.find("5__")
            && mark > 0
        {
            let core = normalized[..mark].trim_matches('_');
            return if core.is_empty() {
                None
            } else {
                Some(core.to_string())
            };
        }

        // 普通捕获字段（例如 `_Time`、`_AnimDuration`、`delay`）保持原名，绝不 Trim('_')。
        if simple.is_empty() {
            None
        } else {
            Some(simple)
        }
    }
}

/// Precomputed needles for the fuzzy closure-name match in
/// `ClosureMethodResolver::resolve_closure`. The scan runs over the whole script
/// method catalog, so every needle is built once per lookup instead of once per
/// record; `matches` performs only substring/prefix tests on the raw and
/// pre-normalized script name.
pub struct ClosureNameMatcher {
    type_markers: Vec<TypeMarkerNeedles>,
    enclosing: Option<EnclosingNeedles>,
    method_marker: String,
    normalized_method_marker: String,
    ordinal_marker: Option<String>,
    normalized_ordinal: Option<String>,
}

struct TypeMarkerNeedles {
    dot_dollar: String,
    plus_dollar: String,
    colon_dollar: String,
    dot_lt: String,
    plus_lt: String,
    dot: String,
    plus: String,
    lt: String,
    dollar: String,
    norm_dot_dollar: String,
    norm_plus_dollar: String,
    norm_colon_dollar: String,
    norm_dot: String,
    norm_dollar: String,
}

impl TypeMarkerNeedles {
    fn new(marker: &str) -> Self {
        let normalized = CompilerGeneratedNames::normalize(marker);
        Self {
            dot_dollar: format!(".{marker}$$"),
            plus_dollar: format!("+{marker}$$"),
            colon_dollar: format!(":{marker}$$"),
            dot_lt: format!(".{marker}<"),
            plus_lt: format!("+{marker}<"),
            dot: format!("{marker}."),
            plus: format!("{marker}+"),
            lt: format!("{marker}<"),
            dollar: format!("{marker}$$"),
            norm_dot_dollar: format!(".{normalized}$$"),
            norm_plus_dollar: format!("+{normalized}$$"),
            norm_colon_dollar: format!(":{normalized}$$"),
            norm_dot: format!("{normalized}."),
            norm_dollar: format!("{normalized}$$"),
        }
    }

    fn matches(&self, script_name: &str, normalized: &str) -> bool {
        script_name.contains(&self.dot_dollar)
            || normalized.contains(&self.norm_dot_dollar)
            || script_name.contains(&self.plus_dollar)
            || normalized.contains(&self.norm_plus_dollar)
            || script_name.contains(&self.colon_dollar)
            || normalized.contains(&self.norm_colon_dollar)
            || script_name.contains(&self.dot_lt)
            || script_name.contains(&self.plus_lt)
            || script_name.starts_with(&self.dot)
            || script_name.starts_with(&self.plus)
            || script_name.starts_with(&self.lt)
            || normalized.starts_with(&self.norm_dot)
            || script_name.starts_with(&self.dollar)
            || normalized.starts_with(&self.norm_dollar)
    }
}

struct PrefixNeedles {
    dot: String,
    plus: String,
    inner_dot: String,
    inner_plus: String,
    norm_dot: String,
    norm_inner_dot: String,
}

impl PrefixNeedles {
    fn new(outer: &str) -> Self {
        let normalized = CompilerGeneratedNames::normalize(outer);
        Self {
            dot: format!("{outer}."),
            plus: format!("{outer}+"),
            inner_dot: format!(".{outer}."),
            inner_plus: format!(".{outer}+"),
            norm_dot: format!("{normalized}."),
            norm_inner_dot: format!(".{normalized}."),
        }
    }

    fn matches(&self, script_name: &str, normalized: &str) -> bool {
        script_name.starts_with(&self.dot)
            || script_name.starts_with(&self.plus)
            || script_name.contains(&self.inner_dot)
            || script_name.contains(&self.inner_plus)
            || normalized.starts_with(&self.norm_dot)
            || normalized.contains(&self.norm_inner_dot)
    }
}

struct OuterNeedles {
    type_markers: Vec<TypeMarkerNeedles>,
    prefix: PrefixNeedles,
}

struct EnclosingNeedles {
    raw: String,
    norm: String,
    type_markers: Vec<TypeMarkerNeedles>,
    generic_arguments: Option<Vec<(String, String)>>,
    outer: Option<OuterNeedles>,
}

impl EnclosingNeedles {
    fn new(enclosing: &str) -> Self {
        let type_markers = CompilerGeneratedNames::type_markers(enclosing)
            .iter()
            .map(|marker| TypeMarkerNeedles::new(marker))
            .collect();
        let open = CompilerGeneratedNames::index_of_generic_argument_list(enclosing);
        let generic_arguments = if open < 0 || !enclosing.ends_with('>') {
            None
        } else {
            Some(
                CompilerGeneratedNames::top_level_generic_arguments(&enclosing[open as usize..])
                    .into_iter()
                    .map(|argument| {
                        let simple = CompilerGeneratedNames::nested_simple_name(argument.trim());
                        let normalized = CompilerGeneratedNames::normalize(&simple);
                        (simple, normalized)
                    })
                    .collect(),
            )
        };
        let outer_name = CompilerGeneratedNames::outer_generic_name(enclosing);
        let outer = if outer_name.is_empty() {
            None
        } else {
            Some(OuterNeedles {
                type_markers: CompilerGeneratedNames::type_markers(&outer_name)
                    .iter()
                    .map(|marker| TypeMarkerNeedles::new(marker))
                    .collect(),
                prefix: PrefixNeedles::new(&outer_name),
            })
        };
        Self {
            raw: enclosing.to_string(),
            norm: CompilerGeneratedNames::normalize(enclosing),
            type_markers,
            generic_arguments,
            outer,
        }
    }

    fn mentions_type(&self, script_name: &str, normalized: &str) -> bool {
        self.type_markers
            .iter()
            .any(|marker| marker.matches(script_name, normalized))
    }

    fn mentions_generic_arguments(&self, script_name: &str, normalized: &str) -> bool {
        let Some(arguments) = &self.generic_arguments else {
            return true;
        };
        arguments.iter().all(|(simple, norm_simple)| {
            !simple.is_empty() && (script_name.contains(simple) || normalized.contains(norm_simple))
        })
    }

    fn matches(&self, script_name: &str, normalized: &str) -> bool {
        if script_name.contains(&self.raw)
            || normalized.contains(&self.norm)
            || self.mentions_type(script_name, normalized)
        {
            return self.mentions_generic_arguments(script_name, normalized);
        }
        let Some(outer) = &self.outer else {
            return false;
        };
        (outer
            .type_markers
            .iter()
            .any(|marker| marker.matches(script_name, normalized))
            || outer.prefix.matches(script_name, normalized))
            && self.mentions_generic_arguments(script_name, normalized)
    }
}

impl ClosureNameMatcher {
    pub fn new(
        type_name: &str,
        method_name: &str,
        ordinal: &str,
        enclosing: Option<&str>,
    ) -> Self {
        let type_markers = if type_name.is_empty() {
            Vec::new()
        } else {
            CompilerGeneratedNames::type_markers(type_name)
                .iter()
                .map(|marker| TypeMarkerNeedles::new(marker))
                .collect()
        };
        let enclosing = enclosing
            .filter(|name| !name.is_empty())
            .map(EnclosingNeedles::new);
        let method_marker = format!("$${method_name}");
        let normalized_method_marker = format!("$${}", CompilerGeneratedNames::normalize(method_name));
        let ordinal_marker = (!ordinal.is_empty()).then(|| format!("$${ordinal}"));
        let normalized_ordinal =
            (!ordinal.is_empty()).then(|| CompilerGeneratedNames::normalize(ordinal));
        Self {
            type_markers,
            enclosing,
            method_marker,
            normalized_method_marker,
            ordinal_marker,
            normalized_ordinal,
        }
    }

    pub fn matches(&self, script_name: &str, normalized: &str) -> bool {
        if script_name.is_empty() {
            return false;
        }
        if !self
            .type_markers
            .iter()
            .any(|marker| marker.matches(script_name, normalized))
        {
            return false;
        }
        if let Some(enclosing) = &self.enclosing
            && !enclosing.matches(script_name, normalized)
        {
            return false;
        }
        if script_name.ends_with(&self.method_marker)
            || normalized.ends_with(&self.normalized_method_marker)
        {
            return true;
        }
        match (&self.ordinal_marker, &self.normalized_ordinal) {
            (Some(marker), Some(norm)) => script_name.contains(marker) || normalized.contains(norm),
            _ => false,
        }
    }
}
