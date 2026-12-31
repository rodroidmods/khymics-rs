//! Port of `Khymics.Decompiler/Benchmarking/SourceRecallOracle.cs` (299 lines).
//!
//! C# 用 Roslyn（`Microsoft.CodeAnalysis.CSharp`）把参考源码与反编译产物解析成语法树，再抽
//! `SourceSkeleton`（形参类型序、调用名集合、字符串字面量集合、控制流节点计数）做配对与
//! 召回统计。本移植改用 tree-sitter-c-sharp 真实语法树（`tree_sitter::Parser` +
//! `tree_sitter_c_sharp::LANGUAGE`），按 C# `DescendantNodes`/`DescendantTokens` 口径遍历：
//! - 调用名：`invocation_expression` 的 `function` 字段，分支与 C# `CallName` 一致
//!   （identifier/generic_name/member_access/member_binding；`?.Name(` 经
//!   conditional_access_expression 内的 member_binding 取名）；
//!   `Il2CppIntrinsics.<名>(`（成员访问的表达式恰为该 identifier）排除，
//!   `Read/Write/Part/WithPart/AddressOf` 过滤；对象创建 `new T(` 是
//!   `object_creation_expression` 而非 invocation，自然不计。
//! - 字符串：`string_literal`/`verbatim_string_literal`/`raw_string_literal` 节点解码后的
//!   值（`ValueText`），长度 ≥ 2 才计入，与 C# `StringLiteralToken` 口径一致。插值字符串
//!   本身在 Roslyn 里没有 `StringLiteralToken`（仅 InterpolatedStringText），故字面片段
//!   不计；但遍历会深入 `interpolation` 空洞，空洞内的调用/嵌套普通字符串照常计入
//!   （旧词法扫描器跳过空洞的偏差由此关闭）。
//! - 控制流：按节点 kind 计数，与 C# 语法节点一一对应——`while_statement` 与
//!   `do_statement` 合并为 `while`（恰如 C# 的 `While or Do`）；`switch_expression`、
//!   `throw_expression`、声明式 `using`（`local_declaration_statement`）不再像旧关键字
//!   扫描那样高估，与 C# 只数 `SwitchStatementSyntax`/`ThrowStatementSyntax`/
//!   `UsingStatementSyntax` 一致。
//! - 方法定位：真实 `method_declaration`/`constructor_declaration` 节点（属性访问器、
//!   调用、对象创建不再靠深度启发式排除），owner 取最近祖先类型声明的 name 字段，
//!   构造器按 C# 规则改名（static → `.cctor` 优先，其次同名 → `.ctor`，否则原名）；
//!   析构/运算符声明不进入参考表（C# switch 落 `null`），但仍是「首个
//!   `BaseMethodDeclarationSyntax`」候选（形参个数/类型抽取口径）。形参类型取
//!   `parameter_list` 中各参数的 type 字段文本，空白折叠为单个空格后 trim 比较
//!   （C# `Type.ToString()` 保留原始空白）；`SimpleTypeToken` 只用点后尾段，
//!   两边同口径归一化后等价。
//!
//! 剩余近似（NOTE(port)）：
//! - tree-sitter 把递归模式里的名字调用别名为 `invocation_expression`，Roslyn 里
//!   的模式不是 InvocationExpression，故模式中的 `Name(...)` 可能被误计为调用
//!   （模式内调用极罕见，两边同口径）。
//! - 原始字符串的缩进剥离按 Roslyn 规则近似实现（仅处理收尾引号定缩进的常见形态）。
//! - 解析回退：parser 返回 `None`、或根为 `ERROR` 且无方法时整段按空骨架计
//!   （与旧实现对不可解析输入的空表行为一致）；根非 ERROR 但局部有错误时仍遍历
//!   已恢复的节点。裸方法片段（旧扫描器在类型深度外找不到方法、形参恒为空）额外
//!   做一次「包裹进虚拟类型」的重解析兜底取形参/骨架。
//!
//! 其余全部逐行对齐：配对键 `(OwnerName(DeclaringType.Name 去掉 \` 后缀), Method.Name)`、
//! `SelectOverload` 的唯一性/同元数/重叠分数三级选择、`Measure` 与
//! `CompareSemanticFidelity` 的算术（空分母在 Measure 里为 0、在 Compare 里为 1.0）、
//! `Il2CppIntrinsics.` 子串检测。

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use khymics_core::model::MethodKey;
use tree_sitter::Node as TsNode;

use crate::verification::verification_models::SourceRecallMetrics;

/// C# `public sealed record EmittedMethodArtifact(MethodKey Method, string Source)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedMethodArtifact {
    pub method: MethodKey,
    pub source: String,
}

impl EmittedMethodArtifact {
    pub fn new(method: MethodKey, source: impl Into<String>) -> Self {
        Self {
            method,
            source: source.into(),
        }
    }
}

/// C# `public sealed record SemanticFidelityReport(int MatchedParameterCount,
/// double CallRecall, double StringRecall,
/// IReadOnlyDictionary<string, int> ControlGaps, bool HasUnfoldedIntrinsics)`。
/// 注释：单方法语义保真度比对报告（区分重载签名、控制流结构、调用集合与字面量集合）。
#[derive(Clone, Debug, PartialEq)]
pub struct SemanticFidelityReport {
    pub matched_parameter_count: i32,
    pub call_recall: f64,
    pub string_recall: f64,
    pub control_gaps: BTreeMap<String, i32>,
    pub has_unfolded_intrinsics: bool,
}

impl SemanticFidelityReport {
    pub fn new(
        matched_parameter_count: i32,
        call_recall: f64,
        string_recall: f64,
        control_gaps: BTreeMap<String, i32>,
        has_unfolded_intrinsics: bool,
    ) -> Self {
        Self {
            matched_parameter_count,
            call_recall,
            string_recall,
            control_gaps,
            has_unfolded_intrinsics,
        }
    }
}

const CONTROL_NAMES: [&str; 8] = [
    "if", "for", "foreach", "while", "switch", "return", "throw", "try",
];

const EXTENDED_CONTROL_NAMES: [&str; 14] = [
    "if", "for", "foreach", "while", "switch", "return", "throw", "try", "catch", "finally",
    "lock", "using", "await", "yield",
];

const IGNORED_CALLS: [&str; 5] = ["Read", "Write", "Part", "WithPart", "AddressOf"];

/// tree-sitter 中可作 owner 的类型声明（Roslyn `TypeDeclarationSyntax` 四子类；
/// enum/delegate 不是 TypeDeclaration，方法也不可能出现在其中）。
const TYPE_DECLARATION_KINDS: [&str; 4] = [
    "class_declaration",
    "struct_declaration",
    "interface_declaration",
    "record_declaration",
];

/// Roslyn `BaseMethodDeclarationSyntax` 的全部 tree-sitter 节点 kind。
const BASE_METHOD_KINDS: [&str; 5] = [
    "method_declaration",
    "constructor_declaration",
    "destructor_declaration",
    "operator_declaration",
    "conversion_operator_declaration",
];

/// C# `public static class SourceRecallOracle`。
pub struct SourceRecallOracle;

impl SourceRecallOracle {
    /// C# `Measure(string game, string referenceRoot, IEnumerable<EmittedMethodArtifact> emitted)`。
    ///
    /// NOTE(port): C# 的 `ArgumentException.ThrowIfNullOrWhiteSpace` /
    /// `ArgumentNullException.ThrowIfNull` 在 Rust 侧为 `Err` 返回，空白检查与 C#
    /// `IsNullOrWhiteSpace` 同口径（空串或全 Unicode 空白）。
    pub fn measure(
        game: &str,
        reference_root: &Path,
        emitted: &[EmittedMethodArtifact],
    ) -> Result<SourceRecallMetrics, String> {
        if game.trim().is_empty() {
            return Err("game 不能为空或全为空白。".to_string());
        }
        if reference_root.as_os_str().is_empty()
            || reference_root
                .to_string_lossy()
                .chars()
                .all(char::is_whitespace)
        {
            return Err("referenceRoot 不能为空或全为空白。".to_string());
        }
        let reference = read_reference(reference_root)?;

        let mut paired: i32 = 0;
        let mut source_calls: i32 = 0;
        let mut missing_calls: i32 = 0;
        let mut source_strings: i32 = 0;
        let mut missing_strings: i32 = 0;
        let mut control_gaps: BTreeMap<String, i32> = CONTROL_NAMES
            .iter()
            .map(|name| (name.to_string(), 0))
            .collect();

        // emitted.OrderBy(item => item.Method.ToString(), StringComparer.Ordinal)
        let mut ordered: Vec<&EmittedMethodArtifact> = emitted.iter().collect();
        ordered.sort_by(|a, b| a.method.to_string().cmp(&b.method.to_string()));

        for artifact in ordered {
            let key = (
                owner_name(&artifact.method.declaring_type.name),
                artifact.method.name.to_string(),
            );
            let Some(overloads) = reference.get(&key) else {
                continue;
            };
            if overloads.is_empty() {
                continue;
            }

            let analyzed = analyze_source(&artifact.source);
            let actual = &analyzed.skeleton;
            let Some(expected) = select_overload(overloads, &analyzed.first_parameter_types) else {
                continue;
            };

            paired += 1;
            source_calls += expected.calls.len() as i32;
            missing_calls += expected
                .calls
                .iter()
                .filter(|call| !actual.calls.contains(*call))
                .count() as i32;
            source_strings += expected.strings.len() as i32;
            missing_strings += expected
                .strings
                .iter()
                .filter(|value| !actual.strings.contains(*value))
                .count() as i32;
            for control in CONTROL_NAMES {
                let gap = expected.control_of(control) - actual.control_of(control);
                *control_gaps.get_mut(control).expect("全键已初始化") += gap.max(0);
            }
        }

        Ok(SourceRecallMetrics::new(
            game,
            paired,
            source_calls,
            missing_calls,
            if source_calls == 0 {
                0.0
            } else {
                1.0 - missing_calls as f64 / source_calls as f64
            },
            if source_strings == 0 {
                0.0
            } else {
                1.0 - missing_strings as f64 / source_strings as f64
            },
            control_gaps,
            source_strings,
            missing_strings,
        ))
    }

    /// C# `CompareSemanticFidelity(string referenceSource, string decompiledSource)`：
    /// 对单段参考源码与反编译源码做细粒度语义保真度对比。
    pub fn compare_semantic_fidelity(
        reference_source: &str,
        decompiled_source: &str,
    ) -> SemanticFidelityReport {
        let expected_source = analyze_source(reference_source);
        let actual_source = analyze_source(decompiled_source);
        let expected = &expected_source.skeleton;
        let actual = &actual_source.skeleton;
        let ref_params = expected_source.first_parameter_types.len() as i32;
        let dec_params = actual_source.first_parameter_types.len() as i32;
        let call_recall = if expected.calls.is_empty() {
            1.0
        } else {
            expected
                .calls
                .iter()
                .filter(|c| actual.calls.contains(*c))
                .count() as f64
                / expected.calls.len() as f64
        };
        let string_recall = if expected.strings.is_empty() {
            1.0
        } else {
            expected
                .strings
                .iter()
                .filter(|s| actual.strings.contains(*s))
                .count() as f64
                / expected.strings.len() as f64
        };
        let gaps: BTreeMap<String, i32> = EXTENDED_CONTROL_NAMES
            .iter()
            .map(|name| {
                (
                    name.to_string(),
                    (expected.control_of(name) - actual.control_of(name)).max(0),
                )
            })
            .collect();
        let has_intrinsics = decompiled_source.contains("Il2CppIntrinsics.");
        SemanticFidelityReport::new(
            if ref_params == dec_params {
                dec_params
            } else {
                -1
            },
            call_recall,
            string_recall,
            gaps,
            has_intrinsics,
        )
    }
}

/// C# `private sealed record SourceSkeleton(...)` 的 Rust 形状。
#[derive(Clone, Debug, Default)]
struct SourceSkeleton {
    parameter_types: Vec<String>,
    calls: BTreeSet<String>,
    strings: BTreeSet<String>,
    control: BTreeMap<String, i32>,
}

impl SourceSkeleton {
    fn control_of(&self, name: &str) -> i32 {
        self.control.get(name).copied().unwrap_or(0)
    }
}

/// 单段源码的分析结果：整段骨架（C# `Skeleton(root)`）+ 首个基方法声明的形参类型
/// （C# `ExtractEmittedParameterTypes` / 比对中的参数个数来源）。
struct AnalyzedSource {
    skeleton: SourceSkeleton,
    first_parameter_types: Vec<String>,
}

fn read_reference(root: &Path) -> Result<BTreeMap<(String, String), Vec<SourceSkeleton>>, String> {
    let mut result: BTreeMap<(String, String), Vec<SourceSkeleton>> = BTreeMap::new();
    let mut paths: Vec<PathBuf> = Vec::new();
    collect_cs_files(root, &mut paths)?;
    // Directory.EnumerateFiles(...).Order(StringComparer.Ordinal)：按完整路径 Ordinal。
    paths.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));

    for path in paths {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("读取参考源码 {} 失败：{e}", path.display()))?;
        let Some(tree) = parse_csharp(&text) else {
            continue;
        };
        let root_node = tree.root_node();
        // 解析失败（根 ERROR）时无方法节点可收，行为与空表一致。
        if root_node.kind() == "ERROR" {
            continue;
        }
        let mut methods: Vec<(String, String, SourceSkeleton)> = Vec::new();
        let mut ancestors: Vec<TsNode<'_>> = Vec::new();
        collect_reference_methods(root_node, &text, &mut ancestors, &mut methods);
        for (owner, name, skel) in methods {
            result.entry((owner, name)).or_default().push(skel);
        }
    }
    Ok(result)
}

fn collect_cs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("枚举参考源码目录 {} 失败：{e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_dir() {
            collect_cs_files(&path, out)?;
        } else if path.extension().is_some_and(|ext| ext == "cs") {
            out.push(path);
        }
    }
    Ok(())
}

fn select_overload<'a>(
    overloads: &'a [SourceSkeleton],
    actual_parameter_types: &[String],
) -> Option<&'a SourceSkeleton> {
    if overloads.len() == 1 {
        return overloads.first();
    }
    let arity_matches: Vec<&SourceSkeleton> = overloads
        .iter()
        .filter(|item| item.parameter_types.len() == actual_parameter_types.len())
        .collect();
    if arity_matches.len() == 1 {
        return arity_matches.first().copied();
    }
    let pool: Vec<&SourceSkeleton> = if arity_matches.is_empty() {
        overloads.iter().collect()
    } else {
        arity_matches
    };
    // OrderByDescending(ParameterTypeOverlap).FirstOrDefault()：稳定排序下取第一个最大值，
    // 同分时保持候选原序（C# OrderByDescending 是稳定排序）。
    let best = pool
        .iter()
        .map(|c| parameter_type_overlap(&c.parameter_types, actual_parameter_types))
        .max()
        .unwrap_or(0);
    pool.into_iter()
        .find(|c| parameter_type_overlap(&c.parameter_types, actual_parameter_types) == best)
}

fn parameter_type_overlap(expected: &[String], actual: &[String]) -> i32 {
    let count = expected.len().min(actual.len());
    let mut score = 0;
    for i in 0..count {
        if simple_type_token(&expected[i]).eq_ignore_ascii_case(&simple_type_token(&actual[i])) {
            score += 1;
        }
    }
    score
}

fn simple_type_token(text: &str) -> &str {
    let trimmed = text.trim();
    match trimmed.rfind('.') {
        Some(dot) => &trimmed[dot + 1..],
        None => trimmed,
    }
}

/// C# `OwnerName`：`name[..tick]`（首个反引号处截断），无反引号原样。
fn owner_name(name: &str) -> String {
    match name.find('`') {
        Some(tick) => name[..tick].to_string(),
        None => name.to_string(),
    }
}

// ---------------------------------------------------------------------------
// tree-sitter 解析与遍历（Roslyn 替代面，见模块头）。
// ---------------------------------------------------------------------------

fn parse_csharp(source: &str) -> Option<tree_sitter::Tree> {
    let mut parser = tree_sitter::Parser::new();
    let language: tree_sitter::Language = tree_sitter_c_sharp::LANGUAGE.into();
    parser.set_language(&language).ok()?;
    parser.parse(source, None)
}

fn text_of<'source>(node: TsNode<'_>, source: &'source str) -> &'source str {
    node.utf8_text(source.as_bytes()).unwrap_or("")
}

fn children_of(node: TsNode<'_>) -> Vec<TsNode<'_>> {
    let mut cursor = node.walk();
    node.children(&mut cursor).collect()
}

/// 分析单段源码（C# `ParseRoot` + `Skeleton(root)` + 首基方法形参）。
/// 回退规则见模块头：`None`/根 `ERROR` 且包裹重解析也无方法时为空骨架；
/// 局部错误但根非 ERROR 时仍遍历已恢复节点。
fn analyze_source(source: &str) -> AnalyzedSource {
    let empty = AnalyzedSource {
        skeleton: SourceSkeleton::default(),
        first_parameter_types: Vec::new(),
    };
    let Some(tree) = parse_csharp(source) else {
        return empty;
    };
    let root = tree.root_node();
    if root.kind() == "ERROR" {
        return wrapped_analysis(source).unwrap_or(empty);
    }
    if let Some(first) = first_parameter_types(root, source) {
        return AnalyzedSource {
            skeleton: skeleton_of(root, source, Vec::new()),
            first_parameter_types: first,
        };
    }
    // 无基方法声明但语法有错误（典型为裸方法片段被 ERROR 恢复吞掉声明节点）：
    // 包裹进虚拟类型重解析，仍找不到时按原样骨架＋空形参。
    if root.has_error() {
        if let Some(wrapped) = wrapped_analysis(source) {
            return wrapped;
        }
    }
    AnalyzedSource {
        skeleton: skeleton_of(root, source, Vec::new()),
        first_parameter_types: Vec::new(),
    }
}

/// 把裸片段（如单个方法声明）包进虚拟类型重解析（Roslyn 在 compilation-unit
/// 层会保留 BaseMethodDeclaration 节点，tree-sitter 则报 ERROR）。找不到
/// 基方法声明时返回 None，外层按各自回退规则处理。
fn wrapped_analysis(source: &str) -> Option<AnalyzedSource> {
    let wrapped = format!("class __KhymicsSourceRecallWrapper {{\n{source}\n}}");
    let tree = parse_csharp(&wrapped)?;
    let root = tree.root_node();
    let first = first_parameter_types(root, &wrapped)?;
    Some(AnalyzedSource {
        skeleton: skeleton_of(root, &wrapped, Vec::new()),
        first_parameter_types: first,
    })
}

/// C# `Skeleton(node)`：形参类型（由调用方传入，node 为方法声明时）、调用集合、
/// 字符串集合、控制计数。遍历含 node 自身（根永不是 invocation/字符串/控制节点，
/// 与 C# `DescendantNodes` 排除自身等价）。
fn skeleton_of(node: TsNode<'_>, source: &str, parameter_types: Vec<String>) -> SourceSkeleton {
    let mut calls: BTreeSet<String> = BTreeSet::new();
    let mut strings: BTreeSet<String> = BTreeSet::new();
    let mut control: BTreeMap<String, i32> = EXTENDED_CONTROL_NAMES
        .iter()
        .map(|name| (name.to_string(), 0))
        .collect();
    collect_skeleton(node, source, &mut calls, &mut strings, &mut control);
    SourceSkeleton {
        parameter_types,
        calls,
        strings,
        control,
    }
}

fn collect_skeleton(
    node: TsNode<'_>,
    source: &str,
    calls: &mut BTreeSet<String>,
    strings: &mut BTreeSet<String>,
    control: &mut BTreeMap<String, i32>,
) {
    // 控制计数（C# Skeleton 的节点类型一一对应；while 合并 do-while）。
    let control_key = match node.kind() {
        "if_statement" => Some("if"),
        "for_statement" => Some("for"),
        "foreach_statement" => Some("foreach"),
        "while_statement" | "do_statement" => Some("while"),
        "switch_statement" => Some("switch"),
        "return_statement" => Some("return"),
        "throw_statement" => Some("throw"),
        "try_statement" => Some("try"),
        "catch_clause" => Some("catch"),
        "finally_clause" => Some("finally"),
        "lock_statement" => Some("lock"),
        "using_statement" => Some("using"),
        "await_expression" => Some("await"),
        "yield_statement" => Some("yield"),
        _ => None,
    };
    if let Some(key) = control_key {
        *control.get_mut(key).expect("全键已初始化") += 1;
    }

    match node.kind() {
        "invocation_expression" => {
            if let Some(name) = call_name(node, source) {
                if !IGNORED_CALLS.contains(&name.as_str()) {
                    calls.insert(name);
                }
            }
        }
        "string_literal" | "verbatim_string_literal" | "raw_string_literal" => {
            let value = decode_string_literal(node, source);
            if value.chars().count() >= 2 {
                strings.insert(value);
            }
        }
        _ => {}
    }

    // 无条件深入：interpolated_string_expression 的 interpolation 空洞、lambda 体、
    // 局部函数体等内部的调用/字符串/控制节点都计入外层骨架，与 C# DescendantNodes 一致。
    for child in children_of(node) {
        collect_skeleton(child, source, calls, strings, control);
    }
}

/// C# `CallName(InvocationExpressionSyntax)` 的分支顺序。
fn call_name(invocation: TsNode<'_>, source: &str) -> Option<String> {
    let function = invocation.child_by_field_name("function")?;
    match function.kind() {
        "identifier" => Some(decode_identifier(text_of(function, source))),
        "generic_name" => simple_name_text(function, source),
        "member_access_expression" => {
            // Il2CppIntrinsics 直连成员才排除（表达式恰为该 identifier 时）；
            // 更深的链（如 Il2CppIntrinsics.Foo.Bar()）按 C# 分支顺序取末名。
            if let Some(expr) = function.child_by_field_name("expression") {
                if expr.kind() == "identifier"
                    && decode_identifier(text_of(expr, source)) == "Il2CppIntrinsics"
                {
                    return None;
                }
            }
            let name = function.child_by_field_name("name")?;
            simple_name_text(name, source)
        }
        "member_binding_expression" => {
            let name = function.child_by_field_name("name")?;
            simple_name_text(name, source)
        }
        // tree-sitter 把 `a?.B()` 拍成 invocation(function=conditional_access(
        // member_binding(.B)))，与 Roslyn 的嵌套 ConditionalAccess/Invocation
        // 结构等价取值：取 member_binding 的名字。
        "conditional_access_expression" => {
            for child in children_of(function) {
                if child.kind() == "member_binding_expression" {
                    let name = child.child_by_field_name("name")?;
                    return simple_name_text(name, source);
                }
            }
            None
        }
        _ => None,
    }
}

/// SimpleNameSyntax（identifier / generic_name）的 `Identifier.ValueText`。
fn simple_name_text(node: TsNode<'_>, source: &str) -> Option<String> {
    match node.kind() {
        "identifier" => Some(decode_identifier(text_of(node, source))),
        "generic_name" => {
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                if child.kind() == "identifier" {
                    return Some(decode_identifier(text_of(child, source)));
                }
            }
            None
        }
        _ => None,
    }
}

/// 收集参考方法（C# `ReadReference`）：文档序遍历全部方法/构造器声明，
/// owner 为最近祖先类型声明的 identifier；析构/运算符/转换运算符的 name
/// 在 C# switch 中落 `null`，不进入参考表。
fn collect_reference_methods<'a>(
    node: TsNode<'a>,
    source: &str,
    ancestors: &mut Vec<TsNode<'a>>,
    out: &mut Vec<(String, String, SourceSkeleton)>,
) {
    if matches!(
        node.kind(),
        "method_declaration" | "constructor_declaration"
    ) {
        let owner = ancestors
            .iter()
            .rev()
            .find(|ancestor| TYPE_DECLARATION_KINDS.contains(&ancestor.kind()))
            .and_then(|type_node| type_node.child_by_field_name("name"))
            .and_then(|name_node| simple_name_text(name_node, source));
        let name = reference_method_name(node, source, owner.as_deref());
        if let (Some(owner), Some(name)) = (owner, name) {
            let parameter_types = parameter_types_of(node, source);
            let skel = skeleton_of(node, source, parameter_types);
            out.push((owner, name, skel));
        }
    }
    ancestors.push(node);
    for child in children_of(node) {
        collect_reference_methods(child, source, ancestors, out);
    }
    ancestors.pop();
}

/// C# ReadReference 中 method/constructor 的 name 映射（含 .ctor/.cctor 改名）：
/// 构造器先看 static 修饰（`.cctor`），再看标识符是否与 owner 相同（`.ctor`）。
fn reference_method_name(node: TsNode<'_>, source: &str, owner: Option<&str>) -> Option<String> {
    let identifier = node
        .child_by_field_name("name")
        .and_then(|name_node| simple_name_text(name_node, source));
    if node.kind() == "constructor_declaration" {
        if has_static_modifier(node, source) {
            return Some(".cctor".to_string());
        }
        return match identifier {
            Some(id) if owner == Some(id.as_str()) => Some(".ctor".to_string()),
            other => other,
        };
    }
    identifier
}

fn has_static_modifier(node: TsNode<'_>, source: &str) -> bool {
    children_of(node)
        .into_iter()
        .any(|child| child.kind() == "modifier" && text_of(child, source).trim() == "static")
}

/// 全段第一个 `BaseMethodDeclarationSyntax` 的形参类型（C# `ExtractEmittedParameterTypes`
/// 与比对的参数计数取同一声明）。无声明时 None，由调用方决定回退。
fn first_parameter_types(root: TsNode<'_>, source: &str) -> Option<Vec<String>> {
    if BASE_METHOD_KINDS.contains(&root.kind()) {
        return Some(parameter_types_of(root, source));
    }
    for child in children_of(root) {
        if let Some(params) = first_parameter_types(child, source) {
            return Some(params);
        }
    }
    None
}

/// 形参类型文本：`parameter_list` 按顶层逗号分段，每段取 type 字段文本并
/// 折叠空白（C# `p.Type?.ToString() ?? string.Empty`）。
fn parameter_types_of(method: TsNode<'_>, source: &str) -> Vec<String> {
    let Some(list) = method.child_by_field_name("parameters") else {
        return Vec::new();
    };
    let children = children_of(list);
    if !children.iter().any(|child| child.is_named()) {
        return Vec::new();
    }
    let fields = field_names(list);

    // 按直接子级逗号分段（类型内部的逗号嵌套在子节点里，不在此列）；
    // `params` 参数在 grammar 里是隐藏节点拍平进 parameter_list 的子级。
    let mut segments: Vec<Vec<(Option<String>, TsNode<'_>)>> = vec![Vec::new()];
    for (idx, child) in children.into_iter().enumerate() {
        if child.kind() == "," && !child.is_named() {
            segments.push(Vec::new());
            continue;
        }
        let field = fields.get(idx).cloned().flatten();
        segments.last_mut().expect("首段已建").push((field, child));
    }

    let mut out = Vec::new();
    for segment in segments {
        if !segment.iter().any(|(_, node)| node.is_named()) {
            continue;
        }
        out.push(segment_type_text(&segment, source));
    }
    out
}

/// 与 `children_of` 对齐的各子级字段名（供分段取 type/name 字段）。
fn field_names(node: TsNode<'_>) -> Vec<Option<String>> {
    let mut out = Vec::new();
    let mut cursor = node.walk();
    if cursor.goto_first_child() {
        loop {
            out.push(cursor.field_name().map(str::to_string));
            if !cursor.goto_next_sibling() {
                break;
            }
        }
    }
    out
}

fn segment_type_text(segment: &[(Option<String>, TsNode<'_>)], source: &str) -> String {
    // 常规参数节点：直接取其 type 字段。
    for (_, node) in segment {
        if node.kind() == "parameter" {
            if let Some(type_node) = node.child_by_field_name("type") {
                return normalize_type_whitespace(text_of(type_node, source));
            }
        }
    }
    // 拍平的 params 参数等：取字段为 type 的子级。
    for (field, node) in segment {
        if field.as_deref() == Some("type") {
            return normalize_type_whitespace(text_of(*node, source));
        }
    }
    // 兜底：展开参数节点子级，截掉默认值（顶层 '=' 之后）与尾随参数名，
    // 去掉 attribute_list/modifier 后连接剩余节点文本（与旧扫描器同口径）。
    let mut items: Vec<TsNode<'_>> = Vec::new();
    for (_, node) in segment {
        if node.kind() == "parameter" {
            items.extend(children_of(*node));
        } else {
            items.push(*node);
        }
    }
    let cut = items
        .iter()
        .position(|node| !node.is_named() && text_of(*node, source) == "=")
        .unwrap_or(items.len());
    items.truncate(cut);
    let mut kept: Vec<TsNode<'_>> = items
        .into_iter()
        .filter(|node| node.is_named() && !matches!(node.kind(), "attribute_list" | "modifier"))
        .collect();
    if kept.len() >= 2 && kept.last().is_some_and(|node| node.kind() == "identifier") {
        kept.pop();
    } else if kept.len() == 1 && kept[0].kind() == "identifier" {
        // 只剩参数名而未取到 type 字段时按 C# `p.Type ?? ""` 计空。
        return String::new();
    }
    let joined: Vec<&str> = kept.iter().map(|node| text_of(*node, source)).collect();
    normalize_type_whitespace(&joined.join(" "))
}

/// 空白折叠：连续空白 runs 压为单个空格并 trim（见模块头 SimpleTypeToken 口径）。
fn normalize_type_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

// ---------------------------------------------------------------------------
// 字符串字面量解码（对齐 Roslyn token ValueText）。
// ---------------------------------------------------------------------------

fn decode_string_literal(node: TsNode<'_>, source: &str) -> String {
    match node.kind() {
        "verbatim_string_literal" => {
            let text = text_of(node, source);
            decode_verbatim_text(text)
        }
        "raw_string_literal" => decode_raw_string_literal(node, source),
        _ => {
            // string_literal：有子节点时逐 content/escape 解码；叶节点（旧 grammar）走整段解码。
            if node.named_child_count() > 0 {
                let mut out = String::new();
                let mut cursor = node.walk();
                for child in node.named_children(&mut cursor) {
                    match child.kind() {
                        "string_literal_content" => out.push_str(text_of(child, source)),
                        "escape_sequence" => out.push_str(&decode_escapes(text_of(child, source))),
                        _ => {}
                    }
                }
                out
            } else {
                decode_regular_text(text_of(node, source))
            }
        }
    }
}

fn decode_regular_text(text: &str) -> String {
    let (Some(start), Some(end)) = (text.find('"'), text.rfind('"')) else {
        return String::new();
    };
    if end <= start {
        return String::new();
    }
    decode_escapes(&text[start + 1..end])
}

fn decode_verbatim_text(text: &str) -> String {
    let (Some(start), Some(end)) = (text.find('"'), text.rfind('"')) else {
        return String::new();
    };
    if end <= start {
        return String::new();
    }
    text[start + 1..end].replace("\"\"", "\"")
}

fn decode_raw_string_literal(node: TsNode<'_>, source: &str) -> String {
    // raw_string_content 子节点即引号之间的内容；否则从整段文本剥引号围栏。
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if child.kind() == "raw_string_content" {
            return dedent_raw_string(text_of(child, source));
        }
    }
    let mut text = text_of(node, source);
    if let Some(stripped) = text.strip_suffix("u8").or_else(|| text.strip_suffix("U8")) {
        text = stripped;
    }
    let quotes = text.chars().take_while(|c| *c == '"').count();
    if quotes == 0 || text.chars().count() < quotes * 2 {
        return String::new();
    }
    let body: String = text
        .chars()
        .skip(quotes)
        .take(text.chars().count() - quotes * 2)
        .collect();
    dedent_raw_string(&body)
}

/// Roslyn 原始字符串缩进剥离（近似）：拆开开引号后的首换行，末行空白
/// （收尾引号的缩进）作为各行统一前缀去除。单行内容原样返回。
fn dedent_raw_string(body: &str) -> String {
    let body = body
        .strip_prefix("\r\n")
        .or_else(|| body.strip_prefix('\n'))
        .unwrap_or(body);
    if !body.contains('\n') {
        return body.to_string();
    }
    let mut lines: Vec<&str> = body.split('\n').collect();
    let last_is_indent = lines.last().is_some_and(|line| {
        line.trim_matches(' ')
            .trim_matches('\t')
            .trim_matches('\r')
            .is_empty()
    });
    if last_is_indent && lines.len() >= 2 {
        let indent = lines.pop().expect("至少两行").trim_end_matches('\r');
        // 末段是收尾引号的缩进：其前的换行属于内容，拼接后补回。
        let mut out = lines
            .iter()
            .map(|line| {
                let line = line.strip_suffix('\r').unwrap_or(line);
                line.strip_prefix(indent).unwrap_or(line)
            })
            .collect::<Vec<_>>()
            .join("\n");
        out.push('\n');
        out
    } else {
        lines
            .iter()
            .map(|line| line.strip_suffix('\r').unwrap_or(line))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// 解码 C# 转义序列（与旧 `scan_string` 同口径，含 `\x` 变长、`U`/`u` 定长）。
fn decode_escapes(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            let e = chars[i + 1];
            match e {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                '0' => out.push('\0'),
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                '\'' => out.push('\''),
                'a' => out.push('\x07'),
                'b' => out.push('\x08'),
                'f' => out.push('\x0c'),
                'v' => out.push('\x0b'),
                'u' if i + 5 < chars.len() => {
                    let hex: String = chars[i + 2..i + 6].iter().collect();
                    match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                        Some(ch) => out.push(ch),
                        None => out.push('?'),
                    }
                    i += 6;
                    continue;
                }
                'U' if i + 9 < chars.len() => {
                    let hex: String = chars[i + 2..i + 10].iter().collect();
                    match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                        Some(ch) => out.push(ch),
                        None => out.push('?'),
                    }
                    i += 10;
                    continue;
                }
                'x' => {
                    let mut j = i + 2;
                    let mut hex = String::new();
                    while j < chars.len() && hex.len() < 4 && chars[j].is_ascii_hexdigit() {
                        hex.push(chars[j]);
                        j += 1;
                    }
                    match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                        Some(ch) => out.push(ch),
                        None => out.push('?'),
                    }
                    i = j;
                    continue;
                }
                other => out.push(other),
            }
            i += 2;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// 标识符 ValueText：去掉 @ 转义前缀，解码 `\uXXXX`/`\UXXXXXXXX` 字符转义。
fn decode_identifier(text: &str) -> String {
    let text = text.strip_prefix('@').unwrap_or(text);
    if !text.contains('\\') {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() && chars[i + 1] == 'u' && i + 5 < chars.len() {
            let hex: String = chars[i + 2..i + 6].iter().collect();
            match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                Some(ch) => out.push(ch),
                None => out.push('?'),
            }
            i += 6;
        } else if chars[i] == '\\'
            && i + 1 < chars.len()
            && chars[i + 1] == 'U'
            && i + 9 < chars.len()
        {
            let hex: String = chars[i + 2..i + 10].iter().collect();
            match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                Some(ch) => out.push(ch),
                None => out.push('?'),
            }
            i += 10;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}
