//! Port of `Khymics.Decompiler/Structuring/StructuredEffects.cs` (279 lines):
//! 结构化前后有副作用的语句是否还在：写了哪个字段、写数组元素、哪种 store、
//! throw、调了哪个方法——按「种类 → 次数」记多重集签名。一种非纯副作用整份消失
//! 就说明有一段可达副作用代码被误删；严格模式下仅对真正的语法糖调用（声明类型
//! 核实过的 Monitor / PrivateImplementationDetails，以及真正产生
//! foreach/using/finally 语法糖的趟里的枚举/释放调用）放行，绝不把任意用户同名
//! `MoveNext`/`Dispose` 当语法糖放掉。
//!
//! NOTE(port): C# 重载 `Of(statement)` / `Of(method)` 与 `Lost(set,set)` /
//! `Lost(dict,dict)` 在 Rust 分别落为 `of` / `of_method` 与 `lost` / `lost_counts`；
//! C# 可选参 `allowSugar = true` 在 Rust 落为显式 `allow_sugar: bool` 形参。
//! `Trace` 在 Rust 落为 `trace()`（进程级 `OnceLock`，与 C# 静态初始化一次等价）。

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::OnceLock;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind,
};

use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;

/// C# `StructuredEffects`（internal static）。
pub struct StructuredEffects;

const ENUMERATOR_OR_DISPOSABLE_CALLS: [&str; 4] =
    ["GetEnumerator", "MoveNext", "get_Current", "Dispose"];

const MONITOR_CALLS: [&str; 3] = ["Enter", "Exit", "ReliableEnter"];

impl StructuredEffects {
    /// C# `Trace`（`IL2CPP_TRACE_EFFECTS=1`；进程级只读一次）。
    pub fn trace() -> bool {
        static TRACE: OnceLock<bool> = OnceLock::new();
        *TRACE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_EFFECTS") == Some("1"))
    }

    pub fn of(statement: &StructuredStatement, allow_sugar: bool) -> HashSet<String> {
        Self::counts_of(statement, allow_sugar)
            .keys()
            .cloned()
            .collect::<HashSet<String>>()
    }

    pub fn of_method(method: &SemanticMethod, allow_sugar: bool) -> HashSet<String> {
        Self::counts_of_method(method, allow_sugar)
            .keys()
            .cloned()
            .collect::<HashSet<String>>()
    }

    /// C# `CountsOf(statement, allowSugar)`：按签名统计每个副作用出现的次数
    /// （多重集），可识别重复求值与部分删除。
    pub fn counts_of(statement: &StructuredStatement, allow_sugar: bool) -> IndexMap<String, i32> {
        let mut effects: IndexMap<String, i32> = IndexMap::new();
        let mut scratch = String::new();
        Self::collect(statement, &mut effects, allow_sugar, &mut scratch);
        effects
    }

    pub fn counts_of_method(method: &SemanticMethod, allow_sugar: bool) -> IndexMap<String, i32> {
        let mut effects: IndexMap<String, i32> = IndexMap::new();
        let mut scratch = String::new();
        for block in method.blocks.iter() {
            for statement in block.statements.iter() {
                Self::add(statement, &mut effects, allow_sugar, &mut scratch);
            }
        }

        effects
    }

    /// C# `Lost(HashSet, HashSet)`：`before` 里有、`after` 里一份都没有的签名。
    pub fn lost(before: &HashSet<String>, after: &HashSet<String>) -> Vec<String> {
        let mut lost: Vec<String> = before
            .iter()
            .filter(|effect| !after.contains(*effect))
            .cloned()
            .collect();
        lost.sort();
        lost
    }

    /// C# `Lost(Dictionary, Dictionary)`：`before` 里次数大于 0、`after` 里归零的签名。
    pub fn lost_counts(
        before: &IndexMap<String, i32>,
        after: &IndexMap<String, i32>,
    ) -> Vec<String> {
        let mut lost: Vec<String> = before
            .iter()
            .filter(|(key, value)| **value > 0 && after.get(*key).copied().unwrap_or(0) == 0)
            .map(|(key, _)| key.clone())
            .collect();
        lost.sort();
        lost
    }

    /// C# `Duplicated`：`after` 中出现次数严格多于 `before` 的副作用签名。
    pub fn duplicated(
        before: &IndexMap<String, i32>,
        after: &IndexMap<String, i32>,
    ) -> Vec<(String, i32, i32)> {
        let mut duplicated: Vec<(String, i32, i32)> = after
            .iter()
            .filter_map(|(key, value)| {
                let previous = before.get(key)?;
                (*previous > 0 && *value > *previous).then(|| (key.clone(), *previous, *value))
            })
            .collect();
        duplicated.sort_by(|left, right| left.0.cmp(&right.0));
        duplicated
    }

    fn increment(effects: &mut IndexMap<String, i32>, key: &str) {
        if let Some(count) = effects.get_mut(key) {
            *count += 1;
        } else {
            effects.insert(key.to_string(), 1);
        }
    }

    fn collect(
        statement: &StructuredStatement,
        effects: &mut IndexMap<String, i32>,
        allow_sugar: bool,
        scratch: &mut String,
    ) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                Self::add(statement, effects, allow_sugar, scratch);
            }
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::collect(item, effects, allow_sugar, scratch);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::calls(condition, effects, allow_sugar, scratch);
                Self::collect(then, effects, allow_sugar, scratch);
                if let Some(otherwise) = otherwise {
                    Self::collect(otherwise, effects, allow_sugar, scratch);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::calls(condition, effects, allow_sugar, scratch);
                Self::collect(body, effects, allow_sugar, scratch);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect(body, effects, allow_sugar, scratch);
                Self::calls(condition, effects, allow_sugar, scratch);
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
                Self::add(initializer, effects, allow_sugar, scratch);
                for extra_init in extra_initializers.iter() {
                    Self::add(extra_init, effects, allow_sugar, scratch);
                }

                Self::calls(condition, effects, allow_sugar, scratch);
                Self::add(iterator, effects, allow_sugar, scratch);
                for extra_iter in extra_iterators.iter() {
                    Self::add(extra_iter, effects, allow_sugar, scratch);
                }

                Self::collect(body, effects, allow_sugar, scratch);
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                Self::calls(collection, effects, allow_sugar, scratch);
                Self::collect(body, effects, allow_sugar, scratch);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                Self::calls(initializer, effects, allow_sugar, scratch);
                Self::collect(body, effects, allow_sugar, scratch);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::calls(selector, effects, allow_sugar, scratch);
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        continue;
                    };
                    Self::collect(body, effects, allow_sugar, scratch);
                }

                Self::collect(default, effects, allow_sugar, scratch);
            }
            StructuredStatement::Try { body, .. } => {
                Self::collect(body, effects, allow_sugar, scratch);
                for clause in statement.try_all_catches().iter() {
                    if let Some(filter) = &clause.filter {
                        Self::calls(filter, effects, allow_sugar, scratch);
                    }

                    Self::collect(&clause.body, effects, allow_sugar, scratch);
                }

                if let Some(finally_block) = statement.try_effective_finally() {
                    Self::collect(&finally_block, effects, allow_sugar, scratch);
                }
            }
            _ => {}
        }
    }

    fn add(
        statement: &SemanticStatement,
        effects: &mut IndexMap<String, i32>,
        allow_sugar: bool,
        scratch: &mut String,
    ) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => match &target.kind {
                SemanticExpressionKind::Field { key, .. } => {
                    scratch.clear();
                    let _ = write!(
                        scratch,
                        "W:{}.{}",
                        key.declaring_type.name, key.name
                    );
                    Self::increment(effects, scratch);
                }
                SemanticExpressionKind::ArrayElement { .. } => {
                    Self::increment(effects, "A");
                    if let Some(array_const) = SemanticConstants::try_int64(value) {
                        scratch.clear();
                        let _ = write!(scratch, "A={array_const}");
                        Self::increment(effects, scratch);
                    }
                }
                SemanticExpressionKind::Dereference { .. } => {
                    Self::increment(effects, "D");
                    if let Some(deref_const) = SemanticConstants::try_int64(value) {
                        scratch.clear();
                        let _ = write!(scratch, "D={deref_const}");
                        Self::increment(effects, scratch);
                    }
                }
                _ => {}
            },
            SemanticStatementKind::StoreIntrinsic { name, .. } => {
                scratch.clear();
                let _ = write!(scratch, "S:{name}");
                Self::increment(effects, scratch);
            }
            SemanticStatementKind::MemoryFence { .. } => {
                Self::increment(effects, "FENCE");
            }
            SemanticStatementKind::Throw { .. } => {
                Self::increment(effects, "T");
            }
            _ => {}
        }

        SemanticExpressionWalk::for_each_evaluated_statement(statement, &mut |node| {
            Self::effect_of_node(node, effects, allow_sugar, scratch);
        });
    }

    fn effect_of_node(
        node: &SemanticExpression,
        effects: &mut IndexMap<String, i32>,
        allow_sugar: bool,
        scratch: &mut String,
    ) {
        match &node.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                ..
            } => {
                if KnownPureCalls::is_pure(node) {
                    return;
                }

                let name: &str = method
                    .as_ref()
                    .map(|method| method.name.as_ref())
                    .unwrap_or_else(|| display_name.as_ref());
                if !Self::is_sugar_call(node, name, allow_sugar) {
                    let owner: Option<&str> = method
                        .as_ref()
                        .map(|method| method.declaring_type.name.as_ref());
                    scratch.clear();
                    match owner {
                        Some(owner) if !owner.is_empty() => {
                            let _ = write!(scratch, "C:{owner}.{name}");
                        }
                        _ => {
                            let _ = write!(scratch, "C:{name}");
                        }
                    }
                    Self::increment(effects, scratch);
                }
            }
            SemanticExpressionKind::NewObject { object_type, .. }
                if !KnownPureCalls::is_pure_new_object(node) =>
            {
                scratch.clear();
                let _ = write!(scratch, "NEW:{}", object_type.name);
                Self::increment(effects, scratch);
            }
            SemanticExpressionKind::NewArray { elements, .. } if !elements.is_empty() => {
                Self::increment(effects, "A");
                for element in elements.iter() {
                    if let Some(element_const) = SemanticConstants::try_int64(element) {
                        scratch.clear();
                        let _ = write!(scratch, "A={element_const}");
                        Self::increment(effects, scratch);
                    }
                }
            }
            SemanticExpressionKind::Unary { operator, .. }
                if matches!(
                    &**operator,
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ) =>
            {
                Self::increment(effects, "MUT");
            }
            _ => {}
        }
    }

    fn calls(
        expression: &SemanticExpression,
        effects: &mut IndexMap<String, i32>,
        allow_sugar: bool,
        scratch: &mut String,
    ) {
        SemanticExpressionWalk::for_each_evaluated_ref(expression, &mut |node| {
            Self::effect_of_node(node, effects, allow_sugar, scratch);
        });
    }

    fn is_sugar_call(call: &SemanticExpression, name: &str, allow_sugar: bool) -> bool {
        if !allow_sugar {
            return false;
        }

        let SemanticExpressionKind::Call { method, .. } = &call.kind else {
            return false;
        };

        if MONITOR_CALLS.contains(&name) {
            return method.as_ref().is_some_and(|method| {
                &*method.declaring_type.namespace == "System.Threading"
                    && &*method.declaring_type.name == "Monitor"
            });
        }

        if name == "ComputeStringHash" {
            return method.as_ref().is_some_and(|method| {
                method
                    .declaring_type
                    .name
                    .contains("PrivateImplementationDetails")
            });
        }

        if ENUMERATOR_OR_DISPOSABLE_CALLS.contains(&name) {
            // 严格核实声明类型，防止任意用户方法 MoveNext()/Dispose() 被误豁免。
            let Some(method) = method else {
                return false;
            };
            let declaring = &method.declaring_type;

            if declaring.name.contains("Enumerator")
                || matches!(
                    &*declaring.name,
                    "IDisposable"
                        | "IEnumerator"
                        | "IEnumerator`1"
                        | "IEnumerable"
                        | "IEnumerable`1"
                        | "IAsyncDisposable"
                        | "IAsyncEnumerator`1"
                        | "IAsyncEnumerable`1"
                )
                || declaring.namespace.starts_with("System.Collections")
                || declaring.name.contains("d__")
            {
                return true;
            }

            return matches!(name, "GetEnumerator" | "Dispose")
                && (declaring.namespace.starts_with("System")
                    || declaring.namespace.starts_with("Unity"));
        }

        false
    }
}
