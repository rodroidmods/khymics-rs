//! Port of `Khymics.Decompiler/Semantics/DisplayClassLambdaFolding.cs` (central file).
//!
//! 已落地：`LocalFunctionName`、`ForwardThisCopies`、`DropUnreadDisplayObjects`、
//! 各名称谓词、`ApplyCore`（96–122）、`TryBuildLocalFunction`（764–892）、
//! `Apply`（31–55）、`ApplyOnce`（124–148）+ `FoldScalarized` 包装（210–258）、
//! `CoalesceDisplayAliases`（4275–4554）、`WritesCaptureOfUnscalarized`（161–185）、
//! `TryBuildLambda`（2153–2216）及其直线/块图代换链。
//! `FoldScalarizedCore`（291–391）及其下游 `ResidualDisplayLocals`（394–423）、
//! `HoistNestedLocalFunctions`（430–465，含 `ExtractLocalFunctions`）、
//! `FoldLocalFunctions`（597–688）、`MaterializeCapturedValues`（4567–4764）、
//! `SpliceClosureMethodTails`（973–1670 区段）、`WithIdenticalClosureMethods`（1140–1176）、
//! `HoistedEnclosingLocals`（2729–2866）、`EnclosingNamedValues`（4109–4198）、
//! `AugmentConstructorCaptures`（4827–4893）、`StripDisplayClass`（4895–5018）、
//! `NoteReachingAssign`/`ReachingAssignments`（1671–1700）与 `TryRewriteStatement`/
//! `TryRewriteExpression`/`TryLambda`/`TryDelegateCallLambda`/
//! `TryDelegateIntrinsicLambda`（1702–2147）及缓存单例目标恢复助手（2386–2641）均已落地。

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticLocalRenumbering, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::compiler_generated_names::CompilerGeneratedNames;
use super::delegate_types::DelegateTypes;
use super::display_class_lambda_folding_struct_closures::StructClosure;
use super::lambda_cache_cell_folding::LambdaCacheCellFolding;
use super::lambda_container_names::LambdaContainerNames;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dump::SemanticDump;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IClosureMethodResolver;
use super::semantic_substitution::SemanticSubstitution;

thread_local! {
    /// C# `s_enclosingIsDisplayClass`（29）：`AsyncLocal<bool>`。
    /// NOTE(port): Rust 无 AsyncLocal，以 thread_local RefCell 等价镜像（同步管线内语义相同）。
    static ENCLOSING_IS_DISPLAY_CLASS: RefCell<bool> = RefCell::new(false);
    /// C# `s_scalarized`（151）：`AsyncLocal<IReadOnlySet<int>?>`。
    static SCALARIZED: RefCell<Option<HashSet<i32>>> = RefCell::new(None);
    /// C# `s_rewrittenCaptures`（154）：`AsyncLocal<HashSet<(int, string)>?>`。
    static REWRITTEN_CAPTURES: RefCell<Option<HashSet<(i32, String)>>> = RefCell::new(None);
    /// C# `s_unscalarizedMutatedDisplays`（260）：`AsyncLocal<HashSet<int>?>`。
    static UNSCALARIZED_MUTATED_DISPLAYS: RefCell<Option<HashSet<i32>>> = RefCell::new(None);
}

#[derive(Clone, Debug)]
pub struct DisplayClassLambdaFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 闭包显示类折叠回 lambda（central partial）。
pub struct DisplayClassLambdaFolding;

impl DisplayClassLambdaFolding {
    pub fn apply(
        method: SemanticMethod,
        closures: Option<&dyn IClosureMethodResolver>,
    ) -> DisplayClassLambdaFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::CLOSURE) {
            return DisplayClassLambdaFoldingResult {
                method,
                folded: 0,
            };
        }
        // C# `Apply`（31–55）：closures 为 null 直接返回。
        let Some(closures) = closures else {
            return DisplayClassLambdaFoldingResult { method, folded: 0 };
        };
        let outer_flag = Self::enclosing_is_display_class();
        // 显示类自己的方法，或嵌在显示类里的状态机（局部函数是 iterator / async 时
        // MoveNext 的 this.<>4__this 就是显示类）。
        let declaring_name = method.method.declaring_type.name.clone();
        Self::set_enclosing_is_display_class(
            Self::is_display_class_name(Some(&declaring_name))
                || CompilerGeneratedNames::normalize(&declaring_name).contains("c__DisplayClass"),
        );
        let result = Self::apply_struct_closures_of_state_machine(&method, closures)
            .unwrap_or_else(|| Self::apply_core(method, closures));
        let result = if Self::enclosing_is_display_class() {
            DisplayClassLambdaFoldingResult {
                method: Self::forward_this_copies(result.method),
                folded: result.folded,
            }
        } else {
            result
        };
        Self::set_enclosing_is_display_class(outer_flag);
        result
    }

    fn enclosing_is_display_class() -> bool {
        ENCLOSING_IS_DISPLAY_CLASS.with(|cell| *cell.borrow())
    }

    fn set_enclosing_is_display_class(value: bool) {
        ENCLOSING_IS_DISPLAY_CLASS.with(|cell| *cell.borrow_mut() = value);
    }

    fn scalarized_set() -> Option<HashSet<i32>> {
        SCALARIZED.with(|cell| cell.borrow().clone())
    }

    fn set_scalarized(value: Option<HashSet<i32>>) {
        SCALARIZED.with(|cell| *cell.borrow_mut() = value);
    }

    fn rewritten_captures() -> Option<HashSet<(i32, String)>> {
        REWRITTEN_CAPTURES.with(|cell| cell.borrow().clone())
    }

    fn set_rewritten_captures(value: Option<HashSet<(i32, String)>>) {
        REWRITTEN_CAPTURES.with(|cell| *cell.borrow_mut() = value);
    }

    fn add_rewritten_capture(display: i32, field: String) {
        REWRITTEN_CAPTURES.with(|cell| {
            if let Some(set) = cell.borrow_mut().as_mut() {
                set.insert((display, field));
            }
        });
    }

    fn unscalarized_mutated_displays() -> Option<HashSet<i32>> {
        UNSCALARIZED_MUTATED_DISPLAYS.with(|cell| cell.borrow().clone())
    }

    fn set_unscalarized_mutated_displays(value: Option<HashSet<i32>>) {
        UNSCALARIZED_MUTATED_DISPLAYS.with(|cell| *cell.borrow_mut() = value);
    }

    /// C# `LocalFunctionName`（691–750）：`<Outer>g__Name|k_0` → `Name`；
    /// 没有 `|` 时剥 Roslyn 的 `_<digits>[_<digits>]` 后缀。
    pub fn local_function_name(method_name: Option<&str>) -> Option<String> {
        let method_name = method_name.filter(|s| !s.is_empty())?;
        let marker = method_name.find("g__")?;
        let rest = &method_name[marker + 3..];
        let name = match rest.find('|') {
            Some(pipe) => &rest[..pipe],
            None => {
                // `StripRoslynLocalFunctionSuffix`
                let mut end = rest.len();
                if Self::try_strip_trailing_underscore_digits(rest, &mut end) {
                    Self::try_strip_trailing_underscore_digits(rest, &mut end);
                }
                &rest[..end]
            }
        };
        let first = name.chars().next()?;
        (first.is_alphabetic() || first == '_').then(|| name.to_string())
    }

    fn try_strip_trailing_underscore_digits(s: &str, end: &mut usize) -> bool {
        let bytes = s.as_bytes();
        let mut i = *end;
        while i > 0 && bytes[i - 1].is_ascii_digit() {
            i -= 1;
        }
        if i < *end && i > 0 && bytes[i - 1] == b'_' {
            *end = i - 1;
            return true;
        }
        false
    }

    pub fn is_display_class_name(name: Option<&str>) -> bool {
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            return false;
        };
        let simple = CompilerGeneratedNames::nested_simple_name(&Self::simple_name(name));
        simple.contains("<>c__DisplayClass")
            || simple.contains("__c__DisplayClass")
            || LambdaContainerNames::is_container_type(Some(name))
    }

    /// async / yield 状态机名：`<Initialize>d__22` 或 `<<Foo>g__Bar|9_0>d`。
    pub fn is_state_machine_name(name: Option<&str>) -> bool {
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            return false;
        };
        let simple = CompilerGeneratedNames::nested_simple_name(&Self::simple_name(name));
        Self::is_numbered_state_machine_name(&simple)
            || Self::is_local_function_state_machine_name(&simple)
    }

    fn is_numbered_state_machine_name(simple: &str) -> bool {
        let Some(mark) = simple.find("d__") else {
            return false;
        };
        if mark == 0 || mark + 3 >= simple.len() {
            return false;
        }
        let mut index = mark + 3;
        let bytes = simple.as_bytes();
        if !bytes[index].is_ascii_digit() {
            return false;
        }
        while index < simple.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index < simple.len() && !Self::is_trailing_generic_list(&simple[index..]) {
            return false;
        }
        simple.starts_with('<') || simple.starts_with('_') || simple.contains(">d__")
    }

    fn is_trailing_generic_list(rest: &str) -> bool {
        let bytes = rest.as_bytes();
        if rest.len() >= 2 && bytes[0] == b'`' {
            return bytes[1..].iter().all(|b| b.is_ascii_digit());
        }
        if rest.len() >= 3 && bytes[0] == b'<' && bytes[rest.len() - 1] == b'>' {
            return true;
        }
        rest.len() >= 2 && bytes[0] == b'_' && bytes[rest.len() - 1] == b'_'
    }

    /// async 局部函数状态机：含 `g__`/`b__` 且以 `>d` / `_d` 结尾。
    fn is_local_function_state_machine_name(simple: &str) -> bool {
        if simple.len() < 4 || !(simple.starts_with('<') || simple.starts_with('_')) {
            return false;
        }
        if !simple.contains("g__") && !simple.contains("b__") {
            return false;
        }
        simple.ends_with(">d") || simple.ends_with("_d")
    }

    /// async 的 `base.Foo()` 包装：`__n__0` 形态。
    pub fn is_async_wrapper_method(name: Option<&str>) -> bool {
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            return false;
        };
        let simple = Self::simple_name(name);
        let Some(mark) = simple.rfind("n__") else {
            return false;
        };
        if mark + 3 >= simple.len() {
            return false;
        }
        if !simple[mark + 3..].bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        simple.starts_with('_') || simple.starts_with('<') || simple.contains('>')
    }

    fn simple_name(name: &str) -> String {
        match name.rfind('.') {
            Some(mark) => name[mark + 1..].to_string(),
            None => name.to_string(),
        }
    }

    /// C# `IsDisplayClassInstanceName`（2343）。
    pub fn is_display_class_instance_name(name: Option<&str>) -> bool {
        Self::is_display_class_name(name)
            && name.is_some_and(|name| {
                name.contains("DisplayClass")
                    || CompilerGeneratedNames::normalize(name).contains("c__DisplayClass")
            })
    }

    /// C# `IsDisplayClassInstanceType`（2349）。
    pub fn is_display_class_instance_type(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if Self::is_display_class_instance_name(Some(&key.name)))
    }

    /// C# `ForwardThisCopies`（61–93）：把 `x = this.CS$<>8__locals…` 链的
    /// 拷贝删掉、读取处直接换回链本身。
    pub fn forward_this_copies(method: SemanticMethod) -> SemanticMethod {
        fn is_chain(expression: &SemanticExpression) -> bool {
            match &expression.kind {
                SemanticExpressionKind::Parameter { index, .. } if *index == -1 => {
                    DisplayClassLambdaFolding::is_display_class_instance_type(&expression.ty)
                }
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } => {
                    CompilerGeneratedNames::is_hoisted_enclosing_locals(Some(&key.name))
                        && is_chain(receiver)
                }
                _ => false,
            }
        }

        let copies: IndexMap<i32, Arc<SemanticExpression>> = SemanticDefinitions::collect(&method)
            .into_iter()
            .filter(|(_, value)| is_chain(value))
            .collect();
        if copies.is_empty() {
            return method;
        }

        let mut rebuilt = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        rebuilt.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| {
                    !matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if copies.contains_key(id)))
                })
                .map(|statement| {
                    SemanticExpressionMap::map_statement(statement, &|expression: Arc<SemanticExpression>| {
                        match &expression.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                copies.get(id).cloned().unwrap_or(expression)
                            }
                            SemanticExpressionKind::Lambda {
                                delegate_type,
                                parameters,
                                body,
                                graph: Some(graph),
                                type_parameters,
                                structured_body,
                            } => {
                                // C# `lambda with { Graph = ForwardThisCopies(graph) }`：
                                // map 会先把 graph 子图重写一遍，这里按原文再递归一层。
                                let forwarded = Self::forward_this_copies((**graph).clone());
                                Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Lambda {
                                        delegate_type: delegate_type.clone(),
                                        parameters: parameters.clone(),
                                        body: body.clone(),
                                        graph: Some(Arc::new(forwarded)),
                                        type_parameters: type_parameters.clone(),
                                        structured_body: structured_body.clone(),
                                    },
                                    ty: expression.ty.clone(),
                                    evidence: expression.evidence.clone(),
                                })
                            }
                            _ => expression,
                        }
                    })
                })
                .collect();
            rebuilt.add_block(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }
        rebuilt
    }

    /// C# `DropUnreadDisplayObjects`（5042–5108）：删无人读的
    /// `d = new <>c__DisplayClass()` 及其字段写入与空构造调用。
    pub fn drop_unread_display_objects(method: SemanticMethod) -> SemanticMethod {
        fn is_empty_display_ctor(statement: &SemanticStatement, ids: &HashSet<i32>) -> bool {
            if let SemanticStatementKind::Expression { value } = &statement.kind
                && let SemanticExpressionKind::Call {
                    method: Some(key),
                    receiver: Some(receiver),
                    arguments,
                    ..
                } = &value.kind
                && key.name.as_ref() == ".ctor"
                && arguments.is_empty()
                && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            {
                return ids.contains(id);
            }
            false
        }

        let mut candidates: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    ..
                } = &value.kind
                && arguments.is_empty()
                && object_type.name.contains("DisplayClass")
            {
                candidates.insert(*id);
            }
        }
        if candidates.is_empty() {
            return method;
        }

        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            // 本语句实际读取的表达式（C# 的 reads switch）。
            let reads: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains(id))
                        && matches!(value.kind, SemanticExpressionKind::NewObject { .. }) =>
                {
                    Vec::new()
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Field { receiver: Some(holder), .. }
                        if matches!(&holder.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains(id))) =>
                {
                    if SemanticSubstitution::cannot_throw(value) {
                        vec![value.clone()]
                    } else {
                        match &target.kind {
                            SemanticExpressionKind::Field {
                                receiver: Some(holder),
                                ..
                            } => {
                                vec![value.clone(), holder.clone()]
                            }
                            _ => vec![value.clone()],
                        }
                    }
                }
                _ if is_empty_display_ctor(statement, &candidates) => Vec::new(),
                _ => SemanticExpressionWalk::roots(statement),
            };
            for read in &reads {
                for node in SemanticExpressionWalk::all(Some(read)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        candidates.remove(id);
                    }
                }
            }
        }

        if candidates.is_empty() {
            return method;
        }

        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .filter(|statement| match &statement.kind {
                        SemanticStatementKind::Assign { target, value }
                            if matches!(
                                &target.kind,
                                SemanticExpressionKind::Local { id, .. } if candidates.contains(id)
                            ) && matches!(value.kind, SemanticExpressionKind::NewObject { .. }) =>
                        {
                            false
                        }
                        SemanticStatementKind::Assign { target, .. }
                            if matches!(&target.kind, SemanticExpressionKind::Field { receiver: Some(holder), .. }
                                if matches!(&holder.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains(id))) =>
                        {
                            false
                        }
                        _ => !is_empty_display_ctor(statement, &candidates),
                    })
                    .cloned()
                    .collect();
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        AccessPathFolding::with_blocks(&method, blocks)
    }

    /// C# `ApplyCore`（96–122）：标量替换是事务——折完若某个被替换的显示类局部仍被引用
    /// （某个委托构造没折成 lambda），说明这个显示类不能整体消掉，把它排除后从头再做，
    /// 直到不再有残留（至多 16 趟，支持任意多层嵌套显示类的事务回滚收敛）。
    pub(crate) fn apply_core(
        method: SemanticMethod,
        closures: &dyn IClosureMethodResolver,
    ) -> DisplayClassLambdaFoldingResult {
        // 缓存单元先整体替换：读缓存变成委托创建 `new D(target, b__N)`（实例单元的 target
        // 就是显示类局部），下面的折叠按读点各自把它折成 lambda，显示类的缓存字段不再
        // 成为「逃逸」。先按分配点 def-use web 拆分复用同一寄存器的多个不交显示类生命周期
        // （如 ViewTotalKK 的 x22#13450 先后分配 DisplayClass14_1 与 DisplayClass14_2），
        // 避免 ScanDisplayUses / FieldWrites 把它们混作一谈。
        let method =
            Self::split_display_class_webs(LambdaCacheCellFolding::apply(method, true).method);
        let mut excluded: HashSet<i32> = HashSet::new();
        for _attempt in 0..16 {
            let (result, leaked) = Self::apply_once(method.clone(), closures, &excluded, true);
            if leaked.is_empty() {
                return result;
            }
            let leaked_list: Vec<String> = leaked.iter().map(|id| id.to_string()).collect();
            Self::trace_closure(&format!(
                "显示类 {} 标量替换后仍有引用，排除后重做",
                leaked_list.join(",")
            ));
            excluded.extend(leaked);
        }
        Self::apply_once(method, closures, &excluded, false).0
    }

    /// C# `ApplyOnce`（124–148）。`scalarize_inner` 的三元组即 C#
    /// `ScalarizationResult{Method, Captures, Locals}`（stub 记录类型未带后两项）。
    pub(crate) fn apply_once(
        method: SemanticMethod,
        closures: &dyn IClosureMethodResolver,
        excluded: &HashSet<i32>,
        scalarize: bool,
    ) -> (DisplayClassLambdaFoldingResult, HashSet<i32>) {
        let method = Self::coalesce_display_aliases(Self::drop_base_constructor_calls(method));
        let untouched = method.clone();
        let (scalar_method, captures, locals) = if scalarize {
            Self::scalarize_inner(method, Some(closures), excluded)
        } else {
            // C# `new ScalarizationResult(method, [], [])`。
            (method, IndexMap::new(), HashSet::new())
        };
        let outer_scalarized = Self::scalarized_set();
        let outer_rewritten = Self::rewritten_captures();
        Self::set_scalarized(Some(locals.clone()));
        Self::set_rewritten_captures(Some(HashSet::new()));
        let result = Self::fold_scalarized((scalar_method, captures, locals), untouched, closures);
        Self::set_scalarized(outer_scalarized);
        Self::set_rewritten_captures(outer_rewritten);
        result
    }

    /// C# `FoldScalarized`（210–258）包装：备齐捕获表后转 `FoldScalarizedCore`。
    /// `scalar` 三元组同 `apply_once`（Method, Captures, Locals）。
    fn fold_scalarized(
        scalar: (
            SemanticMethod,
            IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
            HashSet<i32>,
        ),
        untouched: SemanticMethod,
        closures: &dyn IClosureMethodResolver,
    ) -> (DisplayClassLambdaFoldingResult, HashSet<i32>) {
        let (scalar_method, scalar_captures, scalar_locals) = scalar;
        let mut method = Self::materialize_captured_values(scalar_method);
        method = Self::splice_closure_method_tails(method);
        let assignments =
            Self::with_identical_closure_methods(&method, Self::single_assignments(&method));
        let enclosing_locals = Self::hoisted_enclosing_locals(&method);
        let enclosing_values = Self::enclosing_named_values(&method, &scalar_captures);
        let outer_locals = Self::locals_outside_lambdas(&method);
        let mut captures = Self::field_writes(&method);
        // 标量替换过的显示类：捕获表就是「字段 → 局部 / 转发值」，外层已经没有这些显示类的字段读写。
        for (id, fields) in &scalar_captures {
            captures.insert(*id, fields.clone());
        }
        Self::augment_constructor_captures(&method, closures, &mut captures);
        // 若某未标量替换的显示类上有任意一个闭包会写捕获字段，则该显示类在标量替换
        // 完成前，其所有闭包都不得提前按值代换折叠（见 C# 244–246 注释）。
        let unscalarized_mutated =
            Self::collect_unscalarized_mutated_displays(&method, closures, &assignments);
        let outer_mutated = Self::unscalarized_mutated_displays();
        Self::set_unscalarized_mutated_displays(Some(unscalarized_mutated));
        let result = Self::fold_scalarized_core(
            &scalar_locals,
            untouched,
            &method,
            closures,
            &assignments,
            &enclosing_locals,
            &enclosing_values,
            &outer_locals,
            &captures,
        );
        Self::set_unscalarized_mutated_displays(outer_mutated);
        result
    }

    /// C# `FoldScalarizedCore`（291–391）：逐块用到达定义改写委托构造，折局部函数，
    /// 没折出东西时若显示类只剩分配则剥掉、否则连同标量替换一起回滚并上报 leaked。
    #[allow(clippy::too_many_arguments)]
    fn fold_scalarized_core(
        scalar_locals: &HashSet<i32>,
        untouched: SemanticMethod,
        method: &SemanticMethod,
        closures: &dyn IClosureMethodResolver,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        outer_locals: &HashSet<i32>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> (DisplayClassLambdaFoldingResult, HashSet<i32>) {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded: i32 = 0;
        let mut display_locals: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            // 同一 SSA 局部在不同块里各赋一次 metadata.method。全局单赋值表
            // 会丢掉它，委托构造就只看见 load.unknown。本块里先写后读的那次
            // 定义才是这次 b__。
            // 与 `reaching_assignments(assignments, &reaching)` 同内容：按块建一次表、
            // 随到达定义增量覆盖，不逐句克隆整张表；本块没有局部赋值时直接用原表。
            let mut scoped: Option<IndexMap<i32, Arc<SemanticExpression>>> = None;
            let mut statements: Option<Vec<SemanticStatement>> = None;
            let mut changed = false;
            for index in 0..block.statements.len() {
                let original = &block.statements[index];
                let scoped_ref: &IndexMap<i32, Arc<SemanticExpression>> =
                    scoped.as_ref().unwrap_or(assignments);
                let Some((next, display_id)) = Self::try_rewrite_statement(
                    original,
                    &method.method.declaring_type,
                    scoped_ref,
                    enclosing_locals,
                    enclosing_values,
                    captures,
                    closures,
                    outer_locals,
                ) else {
                    if let Some(out) = statements.as_mut() {
                        out.push(original.clone());
                    }
                    Self::note_scoped_assign_lazy(original, &mut scoped, assignments);
                    continue;
                };

                Self::note_scoped_assign_lazy(&next, &mut scoped, assignments);
                let out = statements.get_or_insert_with(|| {
                    let mut prefix = Vec::with_capacity(block.statements.len());
                    prefix.extend(block.statements[..index].iter().cloned());
                    prefix
                });
                out.push(next);
                if display_id >= 0 {
                    display_locals.insert(display_id);
                    Self::add_nested_display_locals(display_id, captures, &mut display_locals);
                }

                changed = true;
                folded += 1;
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements.unwrap_or_default(),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let with_lambdas = if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let (local_functions_method, local_folded) = Self::fold_local_functions(
            with_lambdas,
            assignments,
            enclosing_locals,
            enclosing_values,
            captures,
            closures,
            &mut display_locals,
        );
        folded += local_folded;
        if folded == 0 {
            // 委托早一趟就折成了 lambda（那时显示类还不满足替换条件，比如还有没折回字段的宽读）：
            // 现在没有新 lambda，但实例已经没有别的用处，分配和字段写照样去掉。
            if !scalar_locals.is_empty() {
                let stripped_only =
                    Self::strip_display_class(method.clone(), scalar_locals, captures);
                if Self::residual_display_locals(&stripped_only, scalar_locals).is_empty() {
                    let count = scalar_locals.len() as i32;
                    return (
                        DisplayClassLambdaFoldingResult {
                            method: stripped_only,
                            folded: count,
                        },
                        HashSet::new(),
                    );
                }
            }

            // 没折出东西：标量替换的改写也不留（外层字段读写已换成局部，但没有 lambda 消费它们）。
            let result_method = if scalar_locals.is_empty() {
                method.clone()
            } else {
                untouched
            };
            return (
                DisplayClassLambdaFoldingResult {
                    method: result_method,
                    folded: 0,
                },
                scalar_locals.clone(),
            );
        }

        let current = Self::hoist_nested_local_functions(local_functions_method);
        for statement in current
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && Self::is_display_class_allocation(value)
            {
                display_locals.insert(*id);
            }
        }

        let stripped = Self::strip_display_class(current, &display_locals, captures);
        let leaked = Self::residual_display_locals(&stripped, scalar_locals);
        (
            DisplayClassLambdaFoldingResult {
                method: stripped,
                folded,
            },
            leaked,
        )
    }

    /// C# `MaterializeCapturedValues`（4567–4688）：捕获值先落成外层局部。
    fn materialize_captured_values(method: SemanticMethod) -> SemanticMethod {
        let mut display_locals: HashSet<i32> = HashSet::new();
        let mut definitions: IndexMap<i32, i32> = IndexMap::new();
        let mut field_writes: IndexMap<(i32, String), i32> = IndexMap::new();
        // C# `sharedLocals`：键在表里且值为 null 表示「写过不止一种 Local 或非 Local」。
        let mut shared_locals: IndexMap<(i32, String), Option<i32>> = IndexMap::new();
        let mut paired_definitions: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            let statements = &block.statements;
            for index in 1..statements.len() {
                let SemanticStatementKind::Assign { target, value } = &statements[index].kind
                else {
                    continue;
                };
                let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } = &target.kind
                else {
                    continue;
                };
                if !matches!(&receiver.kind, SemanticExpressionKind::Local { .. }) {
                    continue;
                }
                let SemanticExpressionKind::Local { id: stored_id, .. } = &value.kind else {
                    continue;
                };
                let SemanticStatementKind::Assign {
                    target: previous_target,
                    ..
                } = &statements[index - 1].kind
                else {
                    continue;
                };
                if let SemanticExpressionKind::Local { id: defined_id, .. } = &previous_target.kind
                    && defined_id == stored_id
                {
                    *paired_definitions.entry(*stored_id).or_insert(0) += 1;
                }
            }
        }

        let mut next_id: i32 = 0;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *definitions.entry(*id).or_insert(0) += 1;
                if Self::is_display_class_allocation(value) {
                    display_locals.insert(*id);
                }
            } else if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &target.kind
                && let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind
            {
                let field_name = key.name.to_string();
                *field_writes
                    .entry((*owner_id, field_name.clone()))
                    .or_insert(0) += 1;
                let shared = match &value.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(Some(*id)),
                    _ => Some(None),
                };
                let shared_value = shared.unwrap_or(None);
                match shared_locals.get(&(*owner_id, field_name.clone())) {
                    Some(&seen) if seen != shared_value => {
                        shared_locals.insert((*owner_id, field_name), None);
                    }
                    _ => {
                        shared_locals.insert((*owner_id, field_name), shared_value);
                    }
                }
            }

            SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && *id < 1_000_000
                {
                    next_id = next_id.max(*id + 1);
                }
            });
        }

        if display_locals.is_empty() {
            return method;
        }

        let mut slots: IndexMap<(i32, String), SemanticExpression> = IndexMap::new();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> =
                Vec::with_capacity(block.statements.len() + 2);
            let mut changed = false;
            for statement in block.statements.iter() {
                // `CanDig(out display.hit)`：被捕获的局部经 out / ref 实参写入。换成局部 `hit`，
                // 并在调用后补一句 `display.hit = hit`，让捕获表看得见这次写。
                if let Some((replaced, write_back)) = Self::try_materialize_by_ref_capture(
                    statement,
                    &display_locals,
                    &mut slots,
                    &mut next_id,
                ) {
                    statements.push(replaced);
                    statements.push(write_back);
                    changed = true;
                    continue;
                }

                let SemanticStatementKind::Assign {
                    target,
                    value: written,
                } = &statement.kind
                else {
                    statements.push(statement.clone());
                    continue;
                };
                let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &target.kind
                else {
                    statements.push(statement.clone());
                    continue;
                };
                let SemanticExpressionKind::Local { id: display_id, .. } = &receiver.kind else {
                    statements.push(statement.clone());
                    continue;
                };
                let name = key.name.to_string();
                let dedicated_paired = shared_locals
                    .get(&(*display_id, name.clone()))
                    .copied()
                    .flatten()
                    .is_some_and(|dedicated| {
                        paired_definitions.get(&dedicated).copied().unwrap_or(0)
                            == definitions.get(&dedicated).copied().unwrap_or(0)
                    });
                if !display_locals.contains(display_id)
                    || (Self::is_stable_capture(written, &definitions)
                        && field_writes
                            .get(&(*display_id, name.clone()))
                            .copied()
                            .unwrap_or(0)
                            <= 1)
                    || dedicated_paired
                {
                    statements.push(statement.clone());
                    continue;
                }

                let slot = Self::materialize_slot(
                    &mut slots,
                    &mut next_id,
                    *display_id,
                    &name,
                    &**target,
                    &**written,
                );
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(slot.clone()),
                        value: written.clone(),
                    },
                    evidence: statement.evidence.clone(),
                });
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(slot),
                    },
                    evidence: statement.evidence.clone(),
                });
                changed = true;
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `MaterializeCapturedValues` 里的槽位局部构造（`new SemanticExpression.Local(nextId++, …)`）。
    fn materialize_slot(
        slots: &mut IndexMap<(i32, String), SemanticExpression>,
        next_id: &mut i32,
        display_id: i32,
        name: &str,
        field: &SemanticExpression,
        written: &SemanticExpression,
    ) -> SemanticExpression {
        if let Some(slot) = slots.get(&(display_id, name.to_string())) {
            return slot.clone();
        }
        let ty = if matches!(field.ty, TypeConstraint::Unknown { .. }) {
            written.ty.clone()
        } else {
            field.ty.clone()
        };
        let slot = SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: *next_id,
                preferred_name: Some(Arc::from(
                    CompilerGeneratedNames::user_capture_name(Some(name))
                        .unwrap_or_else(|| name.to_string()),
                )),
                ssa_identity: 0,
            },
            ty,
            evidence: written.evidence.clone(),
        };
        *next_id += 1;
        slots.insert((display_id, name.to_string()), slot.clone());
        slot
    }

    /// C# `TryMaterializeByRefCapture`（4690–4750）。
    fn try_materialize_by_ref_capture(
        statement: &SemanticStatement,
        display_locals: &HashSet<i32>,
        slots: &mut IndexMap<(i32, String), SemanticExpression>,
        next_id: &mut i32,
    ) -> Option<(SemanticStatement, SemanticStatement)> {
        let call: &SemanticExpression = match &statement.kind {
            SemanticStatementKind::Expression { value } => value,
            SemanticStatementKind::Assign { value, .. } => value,
            _ => return None,
        };
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
        } = &call.kind
        else {
            return None;
        };
        if parameter_types.is_empty() || arguments.is_empty() {
            return None;
        }

        let count = arguments.len().min(parameter_types.len());
        for index in 0..count {
            if !matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. }) {
                continue;
            }
            let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver_expr),
                is_static: false,
            } = &arguments[index].kind
            else {
                continue;
            };
            let SemanticExpressionKind::Local { id: display_id, .. } = &receiver_expr.kind else {
                continue;
            };
            if !display_locals.contains(display_id) {
                continue;
            }
            let name = key.name.to_string();
            let field = arguments[index].clone();
            let slot = Self::materialize_slot(slots, next_id, *display_id, &name, &field, &field);
            let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
            new_arguments[index] = slot.clone();
            let rewritten_call = SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.clone(),
                    arguments: Arc::from(new_arguments),
                    dispatch: *dispatch,
                    parameter_types: parameter_types.clone(),
                    structure_return: structure_return.clone(),
                    inlined_accessor: *inlined_accessor,
                    inlined_field: inlined_field.clone(),
                    hidden_method_info: hidden_method_info.clone(),
                    runtime_method_stack_offset: *runtime_method_stack_offset,
                    generic_arguments_proven: *generic_arguments_proven,
                    instance_value_return: instance_value_return.clone(),
                    usage_instance: usage_instance.clone(),
                    receiver_read: *receiver_read,
                    limited_argument: *limited_argument,
                    is_fully_shared_callee: *is_fully_shared_callee,
                    shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                },
                ty: call.ty.clone(),
                evidence: call.evidence.clone(),
            };
            let replaced = SemanticStatement {
                kind: match &statement.kind {
                    SemanticStatementKind::Expression { .. } => SemanticStatementKind::Expression {
                        value: Arc::new(rewritten_call),
                    },
                    SemanticStatementKind::Assign { target, .. } => SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(rewritten_call),
                    },
                    _ => statement.kind.clone(),
                },
                evidence: statement.evidence.clone(),
            };
            let write_back = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(field),
                    value: Arc::new(slot),
                },
                evidence: statement.evidence.clone(),
            };
            return Some((replaced, write_back));
        }

        None
    }

    /// C# `IsStableCapture`（4752–4760）。
    fn is_stable_capture(value: &SemanticExpression, definitions: &IndexMap<i32, i32>) -> bool {
        match &value.kind {
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Constant { .. } => {
                true
            }
            SemanticExpressionKind::Local { id, .. } => {
                definitions.get(id).copied().unwrap_or(0) <= 1
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                matches!(name.as_ref(), "Uninitialized" | "default")
            }
            _ => false,
        }
    }

    /// C# `SpliceClosureMethodTails`（973–1135）：汇合尾按前驱复制、方法指针换成那条路的 b__。
    fn splice_closure_method_tails(method: SemanticMethod) -> SemanticMethod {
        // 跳转表的目标不在语句后继里。拆尾后再丢掉原块，会把表里仍指向它的路径拆没。
        if method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. }))
        {
            return method;
        }

        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut handlers: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for handler in block.exception_successors.iter() {
                handlers.insert(*handler);
            }
            for successor in SemanticReachability::statement_successors(block) {
                let list = predecessors.entry(successor).or_default();
                if !list.contains(&block.id) {
                    list.push(block.id);
                }
            }
        }

        let closure_locals = Self::closure_method_locals(&method);
        if closure_locals.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut consumed: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            // 委托构造和 OnComplete 经常被拆成「构造; goto; 调用; return」，
            // 中间还夹着只做直落的块。整条链只有这一个入口、最后 return，才按前驱复制。
            // 整条尾巴（至多 16 句）按前驱复制，前驱多了膨胀得快，只给 8 个以内；开头那几句（至多 4 句）各路本来就各建
            // 一个委托（LeanTween.followDamp 的 switch 十个 case 各一个 lambda），复制回去就是源码的形状，只防失控。
            let Some(incoming) = predecessors.get(&block.id) else {
                continue;
            };
            if consumed.contains(&block.id) || incoming.len() < 2 || incoming.len() > 64 {
                continue;
            }
            let incoming: Vec<i32> = incoming.clone();

            let collected = if incoming.len() > 8 {
                None
            } else {
                Self::try_collect_closure_tail(
                    block,
                    &blocks,
                    &predecessors,
                    &handlers,
                    &closure_locals,
                )
            };
            let Some((chain, used)) = collected else {
                if Self::try_splice_closure_method_head(
                    block,
                    &incoming,
                    &blocks,
                    &predecessors,
                    &handlers,
                    &closure_locals,
                    &mut rewritten,
                ) {
                    Self::trace_closure(&format!("汇合块 B{} 开头的委托构造挪回各前驱", block.id));
                }
                continue;
            };

            let mut resolved: IndexMap<i32, IndexMap<i32, SemanticExpression>> = IndexMap::new();
            let mut failed = false;
            for predecessor_id in &incoming {
                let Some(predecessor) = blocks.get(predecessor_id) else {
                    failed = true;
                    break;
                };
                if !Self::ends_with_only_branch(predecessor, block.id) {
                    failed = true;
                    break;
                }

                let mut defs: IndexMap<i32, SemanticExpression> = IndexMap::new();
                for local_id in &used {
                    let mut visited: HashSet<i32> = HashSet::new();
                    let Some(method_pointer) = Self::try_reaching_closure_method(
                        predecessor,
                        *local_id,
                        &blocks,
                        &predecessors,
                        &handlers,
                        &mut visited,
                    ) else {
                        failed = true;
                        break;
                    };
                    defs.insert(*local_id, method_pointer);
                }

                if failed {
                    break;
                }
                resolved.insert(*predecessor_id, defs);
            }

            if failed
                || resolved.len() != incoming.len()
                || !Self::closure_methods_differ(&resolved, &used)
            {
                continue;
            }

            let chain_ids: HashSet<i32> = chain.iter().copied().collect();
            for (predecessor_id, defs) in &resolved {
                let predecessor = rewritten
                    .get(predecessor_id)
                    .cloned()
                    .unwrap_or_else(|| (*blocks[predecessor_id]).clone());
                let mut statements: Vec<SemanticStatement> = predecessor.statements.to_vec();
                if !statements.is_empty() {
                    statements.pop();
                }
                for local_id in &used {
                    if Self::last_assign_is_unused(&statements, *local_id) {
                        Self::remove_last_assign(&mut statements, *local_id);
                    }
                }

                for part_id in &chain {
                    let part = blocks[part_id];
                    for statement in part.statements.iter() {
                        if let SemanticStatementKind::Branch { target_block } = &statement.kind
                            && chain_ids.contains(target_block)
                        {
                            continue;
                        }
                        statements.push(Self::substitute_locals(statement, defs));
                    }
                }

                rewritten.insert(
                    predecessor.id,
                    SemanticBlock::with_exception_successors(
                        predecessor.id,
                        statements,
                        predecessor.exception_successors.clone(),
                    ),
                );
            }

            for part_id in &chain {
                consumed.insert(*part_id);
            }

            Self::trace_closure(&format!("拆开闭包方法汇合尾 B{}", block.id));
        }

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `ClosureMethodLocals`（1178–1206）。
    fn closure_method_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if !Self::is_closure_method_value(value) {
                rejected.insert(*id);
                continue;
            }
            *counts.entry(*id).or_insert(0) += 1;
        }

        counts
            .into_iter()
            .filter(|(id, count)| *count >= 2 && !rejected.contains(id))
            .map(|(id, _)| id)
            .collect()
    }

    /// C# `IsClosureMethodValue`（1208–1211）。
    fn is_closure_method_value(value: &SemanticExpression) -> bool {
        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.method:") && Self::is_closure_method_usage(name))
    }

    /// C# `SameClosureMethod`（1213–1216）。
    fn same_closure_method(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: left_name, ..
        } = &left.kind
        else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: right_name, ..
        } = &right.kind
        else {
            return false;
        };
        left_name.as_ref() == right_name.as_ref()
    }

    /// C# `IsClosureMethodUsage`（3038–3039）。
    fn is_closure_method_usage(usage: &str) -> bool {
        usage.contains("b__")
    }

    /// C# `ClosureLocalsUsed`（1218–1235），按语句版。
    fn closure_locals_used_in_statement(
        statement: &SemanticStatement,
        closure_locals: &HashSet<i32>,
    ) -> HashSet<i32> {
        SemanticExpressionWalk::all_statement(statement)
            .into_iter()
            .filter_map(|expression| match &expression.kind {
                SemanticExpressionKind::Local { id, .. } if closure_locals.contains(id) => {
                    Some(*id)
                }
                _ => None,
            })
            .collect()
    }

    /// C# `AssignsAny`（1237–1240）。
    fn assigns_any(block: &SemanticBlock, locals: &HashSet<i32>) -> bool {
        block.statements.iter().any(|statement| {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if locals.contains(id)))
        })
    }

    /// C# `TryCollectClosureTail`（1242–1310）。返回（链块 id 序列, 用到的闭包方法局部）。
    fn try_collect_closure_tail(
        start: &SemanticBlock,
        blocks: &IndexMap<i32, &SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        handlers: &HashSet<i32>,
        closure_locals: &HashSet<i32>,
    ) -> Option<(Vec<i32>, HashSet<i32>)> {
        let mut chain: Vec<i32> = Vec::new();
        let mut used: HashSet<i32> = HashSet::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut count: i32 = 0;
        let mut current: &SemanticBlock = start;
        loop {
            if !seen.insert(current.id)
                || handlers.contains(&current.id)
                || !current.exception_successors.is_empty()
                || current.statements.is_empty()
            {
                return None;
            }

            let last_index = current.statements.len() - 1;
            for statement in current.statements.iter().take(last_index) {
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                        | SemanticStatementKind::IndirectBranch { .. }
                ) {
                    return None;
                }
            }

            if matches!(
                current.statements[last_index].kind,
                SemanticStatementKind::ConditionalBranch { .. }
                    | SemanticStatementKind::IndirectBranch { .. }
            ) {
                return None;
            }

            count += current.statements.len() as i32;
            if count > 16 {
                return None;
            }

            chain.push(current.id);
            for statement in current.statements.iter() {
                used.extend(Self::closure_locals_used_in_statement(
                    statement,
                    closure_locals,
                ));
            }
            if matches!(
                current.statements[last_index].kind,
                SemanticStatementKind::Return { .. }
            ) {
                let captured = &used;
                let chain_blocks: Vec<&SemanticBlock> = chain
                    .iter()
                    .filter_map(|id| blocks.get(id).copied())
                    .collect();
                return (!captured.is_empty()
                    && !chain_blocks
                        .iter()
                        .any(|part| Self::assigns_any(part, captured)))
                .then(|| (chain, used));
            }

            let SemanticStatementKind::Branch { target_block } =
                &current.statements[last_index].kind
            else {
                return None;
            };
            let mut successors = SemanticReachability::statement_successors(current);
            successors.sort_unstable();
            successors.dedup();
            if successors.len() != 1 {
                return None;
            }
            let next = blocks.get(target_block)?;
            let next_predecessors = predecessors.get(&next.id)?;
            if next_predecessors.len() != 1 || next_predecessors[0] != current.id {
                return None;
            }

            current = *next;
        }
    }

    /// C# `TrySpliceClosureMethodHead`（1318–1480）。
    #[allow(clippy::too_many_arguments)]
    fn try_splice_closure_method_head(
        block: &SemanticBlock,
        incoming: &[i32],
        blocks: &IndexMap<i32, &SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        handlers: &HashSet<i32>,
        closure_locals: &HashSet<i32>,
        rewritten: &mut IndexMap<i32, SemanticBlock>,
    ) -> bool {
        if handlers.contains(&block.id) || rewritten.contains_key(&block.id) {
            return false;
        }

        // 汇合块常被拆成几段直落（`name = Concat(…); goto K` / `K: d = new Func(φ 目标, φ 方法)`）：只有这一个入口的后继接着看，当成一段。
        let mut chain: Vec<i32> = vec![block.id];
        loop {
            let last_block = blocks[&chain[chain.len() - 1]];
            let Some(next) = (match last_block.statements.last().map(|s| &s.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => Some(*target_block),
                _ => None,
            }) else {
                break;
            };
            if chain.len() >= 4
                || handlers.contains(&next)
                || predecessors
                    .get(&next)
                    .map_or(true, |preds| preds.len() != 1)
                || !blocks.contains_key(&next)
                || rewritten.contains_key(&next)
                || chain.contains(&next)
            {
                break;
            }
            chain.push(next);
        }

        let flat: Vec<SemanticStatement> = chain
            .iter()
            .flat_map(|id| blocks[id].statements.iter())
            .filter(|statement| !matches!(statement.kind, SemanticStatementKind::Branch { .. }))
            .cloned()
            .collect();

        // 开头这几句：只有赋值 / 表达式，不含 lambda，不改写 φ 方法指针，最多 4 句，最后一句用到它。
        let mut head: i32 = -1;
        let mut used: HashSet<i32> = HashSet::new();
        for index in 0..flat.len().min(4) {
            let statement = &flat[index];
            let assigns_closure_local = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if closure_locals.contains(id)));
            if !matches!(
                statement.kind,
                SemanticStatementKind::Assign { .. } | SemanticStatementKind::Expression { .. }
            ) || SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|item| matches!(item.kind, SemanticExpressionKind::Lambda { .. }))
                || assigns_closure_local
            {
                return false;
            }

            used = Self::closure_locals_used_in_statement(statement, closure_locals);
            if !used.is_empty() {
                head = index as i32;
                break;
            }
        }

        if head < 0 {
            return false;
        }

        let mut resolved: IndexMap<i32, IndexMap<i32, SemanticExpression>> = IndexMap::new();
        for predecessor_id in incoming {
            let Some(predecessor) = blocks.get(predecessor_id) else {
                return false;
            };
            if rewritten.contains_key(predecessor_id)
                || !Self::ends_with_only_branch(predecessor, block.id)
            {
                return false;
            }

            let mut defs: IndexMap<i32, SemanticExpression> = IndexMap::new();
            for local_id in &used {
                let mut visited: HashSet<i32> = HashSet::new();
                let Some(method_pointer) = Self::try_reaching_closure_method(
                    predecessor,
                    *local_id,
                    blocks,
                    predecessors,
                    handlers,
                    &mut visited,
                ) else {
                    return false;
                };
                defs.insert(*local_id, method_pointer);
            }

            resolved.insert(*predecessor_id, defs);
        }

        if !Self::closure_methods_differ(&resolved, &used) {
            return false;
        }

        let moved: Vec<SemanticStatement> =
            flat.iter().take((head + 1) as usize).cloned().collect();
        // 委托的 target 往往也是 φ：前驱是 φ 拷贝块 `x20 = 显示类_k; goto 汇合`。前驱里最后一次给它的是另一个局部的拷贝、
        // 之后那个局部没再变时，挪过去的句子直接用那个局部（显示类的分配局部），捕获才查得到它的字段写。
        let read: HashSet<i32> = moved
            .iter()
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|expression| match &expression.kind {
                SemanticExpressionKind::Local { id, .. } if !used.contains(id) => Some(*id),
                _ => None,
            })
            .collect();
        for (predecessor_id, defs) in resolved.iter_mut() {
            let statements = &blocks[predecessor_id].statements;
            for id in &read {
                if statements.len() < 2 {
                    continue;
                }
                for index in (0..statements.len() - 1).rev() {
                    let SemanticStatementKind::Assign { target, value } = &statements[index].kind
                    else {
                        continue;
                    };
                    let SemanticExpressionKind::Local { id: assigned, .. } = &target.kind else {
                        continue;
                    };
                    if assigned != id {
                        continue;
                    }

                    if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
                        && !statements[index + 1..].iter().any(|later| {
                            matches!(&later.kind, SemanticStatementKind::Assign { target, .. }
                                if matches!(&target.kind, SemanticExpressionKind::Local { id: written, .. } if written == source_id))
                        })
                    {
                        defs.insert(*id, (**value).clone());
                    }

                    break;
                }
            }
        }
        for (predecessor_id, defs) in &resolved {
            let predecessor = blocks[predecessor_id];
            let mut statements: Vec<SemanticStatement> =
                predecessor.statements[..predecessor.statements.len().saturating_sub(1)].to_vec();
            statements.extend(
                moved
                    .iter()
                    .map(|statement| Self::substitute_locals(statement, defs)),
            );
            if let Some(last) = predecessor.statements.last() {
                statements.push(last.clone());
            }
            rewritten.insert(
                predecessor.id,
                SemanticBlock::with_exception_successors(
                    predecessor.id,
                    statements,
                    predecessor.exception_successors.clone(),
                ),
            );
        }

        let mut remaining = head + 1;
        for part_id in &chain {
            let part = blocks[part_id];
            let non_branch = part
                .statements
                .iter()
                .filter(|statement| !matches!(statement.kind, SemanticStatementKind::Branch { .. }))
                .count() as i32;
            let taken = remaining.min(non_branch).max(0) as usize;
            let mut statements: Vec<SemanticStatement> = part.statements.to_vec();
            if taken > 0 {
                statements.drain(..taken.min(statements.len()));
            }
            rewritten.insert(
                part.id,
                SemanticBlock::with_exception_successors(
                    part.id,
                    statements,
                    part.exception_successors.clone(),
                ),
            );
            remaining -= taken as i32;
        }

        // 代换之后没人再读的 φ 拷贝（`x20 = 显示类_k`）删掉：留着它，标量替换会把显示类当成「被当成值使用」而放弃。
        for id in &read {
            let still_read = blocks.keys().any(|block_id| {
                let current = rewritten.get(block_id).unwrap_or(blocks[block_id]);
                current
                    .statements
                    .iter()
                    .any(|statement| match &statement.kind {
                        SemanticStatementKind::Assign { value, .. } => {
                            Self::references_local_expr(value, *id)
                        }
                        _ => Self::references_local_statement(statement, *id),
                    })
            });
            if still_read {
                continue;
            }

            for predecessor_id in resolved.keys() {
                let predecessor = rewritten[predecessor_id].clone();
                let statements: Vec<SemanticStatement> = predecessor
                    .statements
                    .iter()
                    .filter(|statement| {
                        !matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                            if matches!(&target.kind, SemanticExpressionKind::Local { id: assigned, .. } if assigned == id))
                    })
                    .cloned()
                    .collect();
                rewritten.insert(
                    predecessor.id,
                    SemanticBlock::with_exception_successors(
                        predecessor.id,
                        statements,
                        predecessor.exception_successors.clone(),
                    ),
                );
            }
        }

        true
    }

    /// C# `EndsWithOnlyBranch`（1482–1492）。
    fn ends_with_only_branch(block: &SemanticBlock, target: i32) -> bool {
        if block.statements.is_empty() {
            return false;
        }
        match block.statements.last().map(|s| &s.kind) {
            Some(SemanticStatementKind::Branch { target_block }) if *target_block == target => {}
            _ => return false,
        }

        let mut successors = SemanticReachability::statement_successors(block);
        successors.sort_unstable();
        successors.dedup();
        successors.len() == 1
    }

    /// C# `TryReachingClosureMethod`（1494–1552）。
    fn try_reaching_closure_method(
        block: &SemanticBlock,
        local_id: i32,
        blocks: &IndexMap<i32, &SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        handlers: &HashSet<i32>,
        visited: &mut HashSet<i32>,
    ) -> Option<SemanticExpression> {
        if !visited.insert(block.id) || handlers.contains(&block.id) {
            return None;
        }

        let mut wanted = local_id;
        for statement in block.statements.iter().rev() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if *id != wanted {
                continue;
            }

            if Self::is_closure_method_value(value) {
                return Some((**value).clone());
            }

            if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind {
                wanted = *source_id;
                continue;
            }

            return None;
        }

        if let Some(incoming) = predecessors.get(&block.id)
            && incoming.len() == 1
            && let Some(previous) = blocks.get(&incoming[0])
        {
            return Self::try_reaching_closure_method(
                previous,
                wanted,
                blocks,
                predecessors,
                handlers,
                visited,
            );
        }

        None
    }

    /// C# `ClosureMethodsDiffer`（1554–1582）。
    fn closure_methods_differ(
        resolved: &IndexMap<i32, IndexMap<i32, SemanticExpression>>,
        used: &HashSet<i32>,
    ) -> bool {
        for local_id in used {
            let mut name: Option<String> = None;
            for defs in resolved.values() {
                let Some(definition) = defs.get(local_id) else {
                    return false;
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name: intrinsic_name,
                    ..
                } = &definition.kind
                else {
                    return false;
                };

                if name.is_none() {
                    name = Some(intrinsic_name.to_string());
                    continue;
                }

                if name.as_deref() != Some(intrinsic_name.as_ref()) {
                    return true;
                }
            }
        }

        false
    }

    /// C# `LastAssignIsUnused`（1584–1616）。
    fn last_assign_is_unused(statements: &[SemanticStatement], local_id: i32) -> bool {
        let mut seen_assign = false;
        for statement in statements.iter().rev() {
            if !seen_assign
                && let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                seen_assign = true;
                if Self::references_local_expr(value, local_id) {
                    return false;
                }

                continue;
            }

            if Self::references_local_statement(statement, local_id) {
                return false;
            }
        }

        seen_assign
    }

    /// C# `RemoveLastAssign`（1618–1631）。
    fn remove_last_assign(statements: &mut Vec<SemanticStatement>, local_id: i32) {
        for index in (0..statements.len()).rev() {
            if matches!(&statements[index].kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
            {
                statements.remove(index);
                return;
            }
        }
    }

    /// C# `SubstituteLocals`（1633–1639）。
    fn substitute_locals(
        statement: &SemanticStatement,
        defs: &IndexMap<i32, SemanticExpression>,
    ) -> SemanticStatement {
        SemanticExpressionMap::map_statement(statement, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(method) = defs.get(id)
            {
                return Arc::new(method.clone());
            }
            expression
        })
    }

    /// C# `ReferencesLocal(SemanticExpression, …)`（1641–1654）。
    fn references_local_expr(expression: &SemanticExpression, local_id: i32) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|current| {
                matches!(&current.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            })
    }

    /// C# `ReferencesLocal(SemanticStatement, …)`（1656–1669）。
    fn references_local_statement(statement: &SemanticStatement, local_id: i32) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|current| {
                matches!(&current.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            })
    }

    /// C# `WithIdenticalClosureMethods`（1140–1176）：局部的每一次赋值都是同一个 `b__` 时并进单赋值表。
    fn with_identical_closure_methods(
        method: &SemanticMethod,
        mut assignments: IndexMap<i32, Arc<SemanticExpression>>,
    ) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };

            if !Self::is_closure_method_value(value)
                || values
                    .get(id)
                    .is_some_and(|existing| !Self::same_closure_method(existing, value))
            {
                rejected.insert(*id);
                continue;
            }

            values.insert(*id, value.clone());
        }

        for (id, value) in values {
            if !rejected.contains(&id) {
                assignments.insert(id, value);
            }
        }

        assignments
    }

    /// C# `HoistedEnclosingLocals`（2729–2782）。
    fn hoisted_enclosing_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut writes: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            writes.entry(*id).or_default().push(value.clone());
        }

        let mut enclosing: HashSet<i32> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (id, values) in &writes {
                if enclosing.contains(id) || values.is_empty() {
                    continue;
                }

                if !values
                    .iter()
                    .all(|value| Self::is_enclosing_source(value, &enclosing))
                {
                    continue;
                }

                enclosing.insert(*id);
                changed = true;
            }
        }

        for local in Self::field_receiver_locals(method) {
            let no_writes = writes.get(&local).map_or(true, |values| values.is_empty());
            if no_writes {
                enclosing.insert(local);
            }
        }

        enclosing
    }

    /// C# `FieldReceiverLocals`（2788–2807）。
    fn field_receiver_locals(method: &SemanticMethod) -> Vec<i32> {
        let enclosing = &method.method.declaring_type;
        let mut result = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for field in Self::fields_of_statement(statement) {
                let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &field.kind
                else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
                    continue;
                };
                if !CompilerGeneratedNames::same_type_name(
                    &key.declaring_type.name,
                    &enclosing.name,
                ) {
                    continue;
                }
                result.push(*id);
            }
        }
        result
    }

    /// C# `Fields(SemanticStatement)`（2809–2818）。
    fn fields_of_statement(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        let mut result = Vec::new();
        for root in SemanticExpressionWalk::roots(statement) {
            result.extend(Self::fields_of_expression(&root));
        }
        result
    }

    /// C# `Fields(SemanticExpression?)`（2820–2844）：只走 Field/Call/NewObject/
    /// RuntimeIntrinsic/Binary 的子节点（其余不下钻），与 C# switch 一致。
    fn fields_of_expression(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
        let mut result = Vec::new();
        if matches!(expression.kind, SemanticExpressionKind::Field { .. }) {
            result.push(Arc::new(expression.clone()));
        }

        let children: Vec<Arc<SemanticExpression>> = match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => vec![receiver.clone()],
            SemanticExpressionKind::Field { .. } => Vec::new(),
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                arguments,
                ..
            } => {
                let mut items: Vec<Arc<SemanticExpression>> = Vec::new();
                if let Some(receiver) = receiver {
                    items.push(receiver.clone());
                }
                if let Some(structure_return) = structure_return {
                    items.push(structure_return.clone());
                }
                items.extend(arguments.iter().map(|argument| Arc::new(argument.clone())));
                items
            }
            SemanticExpressionKind::NewObject { arguments, .. } => arguments
                .iter()
                .map(|argument| Arc::new(argument.clone()))
                .collect(),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
                .iter()
                .map(|argument| Arc::new(argument.clone()))
                .collect(),
            SemanticExpressionKind::Binary { left, right, .. } => {
                vec![left.clone(), right.clone()]
            }
            _ => Vec::new(),
        };
        for child in &children {
            result.extend(Self::fields_of_expression(child));
        }
        result
    }

    /// C# `IsEnclosingSource`（2860–2866）。
    fn is_enclosing_source(value: &SemanticExpression, enclosing: &HashSet<i32>) -> bool {
        match &value.kind {
            SemanticExpressionKind::Parameter { index: -1, .. } => true,
            SemanticExpressionKind::Field { key, .. } => key.name.contains("4__this"),
            SemanticExpressionKind::Local { id, .. } => enclosing.contains(id),
            _ => false,
        }
    }

    /// C# `EnclosingNamedValues`（4109–4168）。
    fn enclosing_named_values(
        method: &SemanticMethod,
        scalarized: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> IndexMap<Arc<str>, SemanticExpression> {
        let owned: HashSet<i32> = scalarized
            .values()
            .flat_map(|fields| fields.values())
            .filter_map(|value| match &value.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let mut values: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
        for parameter in method.parameters.iter() {
            let SemanticExpressionKind::Parameter { index, name } = &parameter.kind else {
                continue;
            };
            if *index < 0 || name.is_empty() {
                continue;
            }

            Self::remember_named(&mut values, name, parameter.clone());
        }

        let mut locals: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
        let mut ambiguous: HashSet<String> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local {
                id,
                preferred_name: Some(preferred),
                ..
            } = &target.kind
            else {
                continue;
            };
            if preferred.is_empty()
                || Self::is_synthetic_local_name(preferred)
                || owned.contains(id)
            {
                continue;
            }

            let mut named: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
            Self::remember_named(&mut named, preferred, (**target).clone());
            for (name, value) in named {
                if let Some(earlier) = locals.get(name.as_ref())
                    && let SemanticExpressionKind::Local { id: earlier_id, .. } = &earlier.kind
                    && earlier_id != id
                {
                    ambiguous.insert(name.to_string());
                }

                locals.entry(name).or_insert(value);
            }
        }

        for (name, value) in locals {
            if !ambiguous.contains(name.as_ref()) {
                values.entry(name).or_insert(value);
            }
        }

        values
    }

    /// C# `RememberNamed`（4170–4187）。
    fn remember_named(
        values: &mut IndexMap<Arc<str>, SemanticExpression>,
        name: &str,
        value: SemanticExpression,
    ) {
        values
            .entry(Arc::from(name))
            .or_insert_with(|| value.clone());
        let normalized = CompilerGeneratedNames::normalize(name);
        if normalized != name {
            values
                .entry(Arc::from(normalized))
                .or_insert_with(|| value.clone());
        }

        if let Some(user) = CompilerGeneratedNames::user_capture_name(Some(name))
            && user != name
        {
            values.entry(Arc::from(user)).or_insert(value);
        }
    }

    /// C# `IsSyntheticLocalName`（4189–4198）。
    fn is_synthetic_local_name(name: &str) -> bool {
        if super::identity_copy_folding::is_placeholder_name(Some(name)) {
            return true;
        }

        let generated = name.trim_end_matches(|c: char| c.is_ascii_digit());
        matches!(generated, "num" | "flag" | "text" | "array")
    }

    /// C# `AugmentConstructorCaptures`（4827–4893）。
    fn augment_constructor_captures(
        method: &SemanticMethod,
        closures: &dyn IClosureMethodResolver,
        captures: &mut IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) {
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } = &value.kind
            else {
                continue;
            };
            if !Self::is_display_class_allocation(value) || arguments.is_empty() {
                continue;
            }

            let Some(constructor) = closures.resolve_exact_method(object_type, ".ctor") else {
                continue;
            };

            let fields = captures.entry(*id).or_default();
            for ctor_statement in constructor
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
            {
                let SemanticStatementKind::Assign {
                    target: ctor_target,
                    value: ctor_value,
                } = &ctor_statement.kind
                else {
                    continue;
                };
                let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &ctor_target.kind
                else {
                    continue;
                };
                if !matches!(
                    &receiver.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) {
                    continue;
                }
                let SemanticExpressionKind::Parameter { index, .. } = &ctor_value.kind else {
                    continue;
                };
                if *index < 0 {
                    continue;
                }

                // Parameter indexes in the semantic IR exclude `this`, so an
                // allocation argument at index N is exactly ctor parameter N.
                if *index as usize >= arguments.len() {
                    continue;
                }

                let captured = arguments[*index as usize].clone();
                // An explicit outer assignment wins over constructor metadata.
                // Keep both raw and normalized names in sync with FieldWrites.
                let field_name: &str = &key.name;
                let normalized = CompilerGeneratedNames::normalize(field_name);
                if fields.contains_key(field_name) || fields.contains_key(normalized.as_str()) {
                    continue;
                }

                fields.insert(key.name.clone(), captured.clone());
                fields.insert(Arc::from(normalized), captured);
            }
        }
    }

    /// C# `ResidualDisplayLocals`（394–423）：标量替换过的显示类局部在方法里是否还有引用（分配语句本身不算）。
    fn residual_display_locals(method: &SemanticMethod, scalarized: &HashSet<i32>) -> HashSet<i32> {
        let mut found: HashSet<i32> = HashSet::new();
        if scalarized.is_empty() {
            return found;
        }

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let roots: Vec<Arc<SemanticExpression>> = if let SemanticStatementKind::Assign {
                target,
                value,
            } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if scalarized.contains(id))
                && Self::is_display_class_allocation(value)
            {
                vec![value.clone()]
            } else {
                SemanticExpressionWalk::roots(statement)
            };
            for root in &roots {
                SemanticExpressionWalk::for_each_ref(root, &mut |expression| {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && scalarized.contains(id)
                    {
                        found.insert(*id);
                        Self::trace_closure(&format!(
                            "显示类 {id} 仍被读：{}",
                            if Self::trace_closure_enabled() {
                                SemanticDump::statement(statement)
                            } else {
                                String::new()
                            }
                        ));
                    }
                });
            }
        }

        found
    }

    /// C# `HoistNestedLocalFunctions`（430–465）：把嵌套在 lambda 体里的局部函数声明抽到入口块开头。
    fn hoist_nested_local_functions(method: SemanticMethod) -> SemanticMethod {
        let hoisted: RefCell<Vec<SemanticStatement>> = RefCell::new(Vec::new());
        let seen: RefCell<HashSet<String>> = RefCell::new(HashSet::new());
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let next =
                    SemanticExpressionMap::map_statement(&statements[index], &|expression| {
                        if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
                            let mut hoisted_borrow = hoisted.borrow_mut();
                            let mut seen_borrow = seen.borrow_mut();
                            return Arc::new(Self::extract_local_functions(
                                expression.as_ref(),
                                &mut hoisted_borrow,
                                &mut seen_borrow,
                            ));
                        }
                        expression
                    });
                if !next.ptr_eq(&statements[index]) {
                    statements[index] = next;
                    changed = true;
                }
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let hoisted = hoisted.into_inner();
        if hoisted.is_empty() {
            return method;
        }

        let entry = rewritten
            .get(&method.entry_block_id)
            .cloned()
            .unwrap_or_else(|| {
                method
                    .blocks
                    .iter()
                    .find(|block| block.id == method.entry_block_id)
                    .cloned()
                    .unwrap_or_else(|| method.blocks[0].clone())
            });
        let mut entry_statements: Vec<SemanticStatement> = hoisted;
        entry_statements.extend(entry.statements.iter().cloned());
        rewritten.insert(
            method.entry_block_id,
            SemanticBlock::with_exception_successors(
                entry.id,
                entry_statements,
                entry.exception_successors.clone(),
            ),
        );
        SemanticReachability::keep_reachable(&method, &rewritten)
    }

    /// C# `ExtractLocalFunctions`（483–588）。
    fn extract_local_functions(
        lambda: &SemanticExpression,
        hoisted: &mut Vec<SemanticStatement>,
        seen: &mut HashSet<String>,
    ) -> SemanticExpression {
        let (delegate_type, parameters, body, graph, type_parameters, structured_body) =
            match &lambda.kind {
                SemanticExpressionKind::Lambda {
                    delegate_type,
                    parameters,
                    body,
                    graph,
                    type_parameters,
                    structured_body,
                } => (
                    delegate_type.clone(),
                    parameters.clone(),
                    body.clone(),
                    graph.clone(),
                    type_parameters.clone(),
                    structured_body.clone(),
                ),
                _ => return lambda.clone(),
            };

        // 内层局部函数若引用了外层 lambda / 局部函数自己的形参或局部，就不能提到最外层宿主。
        let own_parameters: HashSet<i32> = parameters
            .iter()
            .filter_map(|parameter| match &parameter.kind {
                SemanticExpressionKind::Parameter { index, .. } => Some(*index),
                _ => None,
            })
            .collect();
        let mut own_locals: HashSet<i32> = HashSet::new();
        for statement in lambda.body_statements() {
            if Self::is_local_function_declaration(statement).is_none()
                && let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                own_locals.insert(*id);
            }
        }

        // C# `CanHoist`：声明语句且体不引用外层 lambda 的形参/局部时才能抽。
        let can_hoist = |statement: &SemanticStatement| -> Option<String> {
            let name = Self::is_local_function_declaration(statement)?;
            let SemanticStatementKind::Expression { value } = &statement.kind else {
                return None;
            };
            let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
                return None;
            };
            if arguments.len() != 1
                || !matches!(arguments[0].kind, SemanticExpressionKind::Lambda { .. })
            {
                return None;
            }
            let nested = &arguments[0];
            let nested_own_parameters: HashSet<i32> = match &nested.kind {
                SemanticExpressionKind::Lambda { parameters, .. } => parameters
                    .iter()
                    .filter_map(|parameter| match &parameter.kind {
                        SemanticExpressionKind::Parameter { index, .. } => Some(*index),
                        _ => None,
                    })
                    .collect(),
                _ => return None,
            };
            for inner in nested.body_statements() {
                for node in SemanticExpressionWalk::all_statement(inner) {
                    if let SemanticExpressionKind::Parameter { index, .. } = &node.kind
                        && !nested_own_parameters.contains(index)
                        && own_parameters.contains(index)
                    {
                        return None;
                    }
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && own_locals.contains(id)
                    {
                        return None;
                    }
                }
            }
            Some(name)
        };

        if let Some(graph) = &graph {
            let mut rebuilt = SemanticMethod::new(
                graph.method.clone(),
                graph.is_static,
                graph.return_type.clone(),
                graph.parameters.clone(),
            );
            rebuilt.entry_block_id = graph.entry_block_id;
            let mut changed = false;
            for block in &graph.blocks {
                let mut kept: Vec<SemanticStatement> = Vec::new();
                for statement in block.statements.iter() {
                    if let Some(name) = can_hoist(statement) {
                        if seen.insert(name) {
                            hoisted.push(statement.clone());
                        }
                        changed = true;
                        continue;
                    }
                    kept.push(statement.clone());
                }
                rebuilt.add_block(SemanticBlock::with_exception_successors(
                    block.id,
                    kept,
                    block.exception_successors.clone(),
                ));
            }

            return if changed {
                SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type,
                        parameters,
                        body,
                        graph: Some(Arc::new(rebuilt)),
                        type_parameters,
                        structured_body: structured_body.clone(),
                    },
                    ty: lambda.ty.clone(),
                    evidence: lambda.evidence.clone(),
                }
            } else {
                lambda.clone()
            };
        }

        if body.is_empty() {
            return lambda.clone();
        }

        let mut remaining: Vec<SemanticStatement> = Vec::new();
        let mut body_changed = false;
        for statement in body.iter() {
            if let Some(name) = can_hoist(statement) {
                if seen.insert(name) {
                    hoisted.push(statement.clone());
                }
                body_changed = true;
                continue;
            }
            remaining.push(statement.clone());
        }

        if body_changed {
            SemanticExpression {
                kind: SemanticExpressionKind::Lambda {
                    delegate_type,
                    parameters,
                    body: Arc::from(remaining),
                    graph,
                    type_parameters,
                    structured_body: structured_body.clone(),
                },
                ty: lambda.ty.clone(),
                evidence: lambda.evidence.clone(),
            }
        } else {
            lambda.clone()
        }
    }

    /// C# `FoldLocalFunctions`（597–688）。
    #[allow(clippy::too_many_arguments)]
    fn fold_local_functions(
        mut method: SemanticMethod,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        closures: &dyn IClosureMethodResolver,
        display_locals: &mut HashSet<i32>,
    ) -> (SemanticMethod, i32) {
        let enclosing = method.method.declaring_type.clone();
        let declarations: RefCell<
            IndexMap<MethodKey, (String, SemanticExpression, TypeConstraint)>,
        > = RefCell::new(IndexMap::new());
        method = Self::forward_struct_closure_copies(method);
        method = Self::normalize_single_field_struct_closure_reads(method);
        let struct_closures = Self::prepare_struct_closures(
            &method,
            &enclosing,
            assignments,
            enclosing_locals,
            enclosing_values,
            captures,
            closures,
            display_locals,
            &mut *declarations.borrow_mut(),
        );
        let failed: RefCell<HashSet<MethodKey>> = RefCell::new(HashSet::new());
        let folded: RefCell<i32> = RefCell::new(0);
        let display_cell: RefCell<&mut HashSet<i32>> = RefCell::new(display_locals);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let statement = statements[index].clone();
                let next = SemanticExpressionMap::map_statement(&statement, &|expression| {
                    let SemanticExpressionKind::Call {
                        method: Some(key), ..
                    } = &expression.kind
                    else {
                        return expression;
                    };
                    let key = key.clone();
                    let Some(name) = Self::local_function_name(Some(&key.name)) else {
                        return expression;
                    };
                    if failed.borrow().contains(&key) {
                        return expression;
                    }

                    let declaration = {
                        let mut declarations_borrow = declarations.borrow_mut();
                        match declarations_borrow.get(&key).cloned() {
                            Some(declaration) => Some(declaration),
                            None => {
                                let mut display_borrow = display_cell.borrow_mut();
                                let built = Self::try_build_local_function(
                                    expression.as_ref(),
                                    &name,
                                    &enclosing,
                                    assignments,
                                    enclosing_locals,
                                    enclosing_values,
                                    captures,
                                    closures,
                                    &mut **display_borrow,
                                    None,
                                );
                                match built {
                                    Some((body, return_type)) => {
                                        let declaration = (name.clone(), body, return_type);
                                        declarations_borrow
                                            .insert(key.clone(), declaration.clone());
                                        Some(declaration)
                                    }
                                    None => None,
                                }
                            }
                        }
                    };
                    let Some((_decl_name, _body, _return_type)) = declaration else {
                        failed.borrow_mut().insert(key.clone());
                        return expression;
                    };

                    *folded.borrow_mut() += 1;
                    let rewritten_call = if let Some(struct_closure) = struct_closures.get(&key) {
                        Self::local_function_call_without_struct_argument(
                            expression.as_ref(),
                            struct_closure.parameter,
                        )
                    } else {
                        expression.as_ref().clone()
                    };
                    Arc::new(Self::local_function_call(&rewritten_call, &name))
                });
                if next != statement {
                    statements[index] = next;
                    changed = true;
                }
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if declarations.borrow().is_empty() {
            return (method, 0);
        }

        let declaration_statements: Vec<SemanticStatement> = declarations
            .borrow()
            .values()
            .map(|(name, body, return_type)| {
                let intrinsic = SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from(format!("local.function:{name}")),
                        arguments: Arc::from(vec![body.clone()]),
                        access: None,
                        is_slot_address: false,
                        access_width: 0,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                        argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: return_type.clone(),
                    evidence: body.evidence.clone(),
                };
                SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(intrinsic),
                    },
                    evidence: body.evidence.clone(),
                }
            })
            .collect();

        let entry = rewritten
            .get(&method.entry_block_id)
            .cloned()
            .unwrap_or_else(|| {
                method
                    .blocks
                    .iter()
                    .find(|block| block.id == method.entry_block_id)
                    .cloned()
                    .unwrap_or_else(|| method.blocks[0].clone())
            });
        let mut entry_statements = declaration_statements;
        entry_statements.extend(entry.statements.iter().cloned());
        rewritten.insert(
            method.entry_block_id,
            SemanticBlock::with_exception_successors(
                entry.id,
                entry_statements,
                entry.exception_successors.clone(),
            ),
        );
        let folded_count = folded.into_inner();
        let result = SemanticReachability::keep_reachable(&method, &rewritten);
        (
            if struct_closures.is_empty() {
                result
            } else {
                Self::rewrite_struct_closure_hosts(result, &struct_closures)
            },
            folded_count,
        )
    }

    /// C# `FoldLocalFunctions` 里结构体闭包调用点去掉实参位（`call.Arguments.RemoveAt` +
    /// `ParameterTypes` 同步）。
    fn local_function_call_without_struct_argument(
        call: &SemanticExpression,
        parameter: i32,
    ) -> SemanticExpression {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
        } = &call.kind
        else {
            return call.clone();
        };
        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
        if parameter >= 0 && (parameter as usize) < new_arguments.len() {
            new_arguments.remove(parameter as usize);
        }
        let new_parameter_types: Vec<TypeConstraint> = if parameter_types.is_empty()
            || parameter < 0
            || parameter as usize >= parameter_types.len()
        {
            parameter_types.to_vec()
        } else {
            let mut types: Vec<TypeConstraint> = parameter_types.to_vec();
            types.remove(parameter as usize);
            types
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: Arc::from(new_arguments),
                dispatch: *dispatch,
                parameter_types: Arc::from(new_parameter_types),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        }
    }

    /// C# `NoteReachingAssign`（1671–1682）：本块到达的定义覆盖全局单赋值表。
    fn note_scoped_assign_lazy(
        statement: &SemanticStatement,
        scoped: &mut Option<IndexMap<i32, Arc<SemanticExpression>>>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            scoped
                .get_or_insert_with(|| assignments.clone())
                .insert(*id, value.clone());
        }
    }

    /// C# `TryRewriteStatement`（1702–1747）。
    #[allow(clippy::too_many_arguments)]
    fn try_rewrite_statement(
        statement: &SemanticStatement,
        enclosing: &TypeKey,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        closures: &dyn IClosureMethodResolver,
        outer_locals: &HashSet<i32>,
    ) -> Option<(SemanticStatement, i32)> {
        let value: &Arc<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => value,
            SemanticStatementKind::Expression { value } => value,
            SemanticStatementKind::Return { value: Some(value) } => value,
            _ => return None,
        };
        let (next, display_id) = Self::try_rewrite_expression(
            value,
            enclosing,
            assignments,
            enclosing_locals,
            enclosing_values,
            captures,
            closures,
            outer_locals,
        )?;

        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => SemanticStatementKind::Assign {
                target: target.clone(),
                value: Arc::new(next),
            },
            SemanticStatementKind::Expression { .. } => SemanticStatementKind::Expression {
                value: Arc::new(next),
            },
            SemanticStatementKind::Return { .. } => SemanticStatementKind::Return {
                value: Some(Arc::new(next)),
            },
            _ => statement.kind.clone(),
        };
        Some((
            SemanticStatement {
                kind,
                evidence: statement.evidence.clone(),
            },
            display_id,
        ))
    }

    /// C# `TryRewriteExpression`（1749–1920）。
    #[allow(clippy::too_many_arguments)]
    fn try_rewrite_expression(
        expression: &SemanticExpression,
        enclosing: &TypeKey,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        closures: &dyn IClosureMethodResolver,
        outer_locals: &HashSet<i32>,
    ) -> Option<(SemanticExpression, i32)> {
        match &expression.kind {
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => {
                // 早一趟建好的 lambda：显示类那时已标量化，这一趟没有捕获表了。体里写的局部若外层也有，就是捕获变量。
                let cleaned = Self::cleanup_lambda_body(body, captures, None, Some(outer_locals));
                if cleaned.len() != body.len() || cleaned.as_slice() != &body[..] {
                    return Some((
                        SemanticExpression {
                            kind: SemanticExpressionKind::Lambda {
                                delegate_type: delegate_type.clone(),
                                parameters: parameters.clone(),
                                body: Arc::from(cleaned),
                                graph: graph.clone(),
                                type_parameters: type_parameters.clone(),
                                structured_body: structured_body.clone(),
                            },
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        },
                        -1,
                    ));
                }
                None
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let recovered = Self::recover_lost_singleton_target(arguments, assignments);
                if let Some((lambda, display_id)) = Self::try_lambda(
                    object_type,
                    &recovered,
                    &expression.ty,
                    &expression.evidence,
                    enclosing,
                    assignments,
                    enclosing_locals,
                    enclosing_values,
                    captures,
                    closures,
                ) {
                    return Some((lambda, display_id));
                }

                if recovered.as_slice() != &arguments[..] {
                    return Some((
                        SemanticExpression {
                            kind: SemanticExpressionKind::NewObject {
                                object_type: object_type.clone(),
                                arguments: Arc::from(recovered),
                                parameter_types: parameter_types.clone(),
                                members: members.clone(),
                                collection_items: collection_items.clone(),
                            },
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        },
                        -1,
                    ));
                }

                None
            }
            SemanticExpressionKind::Call { .. } => {
                if let Some((lambda, display_id)) = Self::try_delegate_call_lambda(
                    expression,
                    enclosing,
                    assignments,
                    enclosing_locals,
                    enclosing_values,
                    captures,
                    closures,
                ) {
                    return Some((lambda, display_id));
                }

                let SemanticExpressionKind::Call {
                    method,
                    display_name,
                    receiver,
                    arguments,
                    dispatch,
                    parameter_types,
                    structure_return,
                    inlined_accessor,
                    inlined_field,
                    hidden_method_info,
                    runtime_method_stack_offset,
                    generic_arguments_proven,
                    instance_value_return,
                    usage_instance,
                    receiver_read,
                    limited_argument,
                    is_fully_shared_callee,
                    shared_generic_pointer_param_mask,
                } = &expression.kind
                else {
                    return None;
                };
                let mut changed = false;
                let mut display_id: i32 = -1;
                let mut new_receiver = receiver.clone();
                if let Some(receiver_expr) = receiver
                    && let Some((next_receiver, nested_id)) = Self::try_rewrite_expression(
                        receiver_expr,
                        enclosing,
                        assignments,
                        enclosing_locals,
                        enclosing_values,
                        captures,
                        closures,
                        outer_locals,
                    )
                {
                    new_receiver = Some(Arc::new(next_receiver));
                    display_id = nested_id;
                    changed = true;
                }

                let mut new_arguments: Vec<SemanticExpression> =
                    Vec::with_capacity(arguments.len());
                for argument in arguments.iter() {
                    match Self::try_rewrite_expression(
                        argument,
                        enclosing,
                        assignments,
                        enclosing_locals,
                        enclosing_values,
                        captures,
                        closures,
                        outer_locals,
                    ) {
                        Some((rewritten, nested_id)) => {
                            new_arguments.push(rewritten);
                            display_id = nested_id;
                            changed = true;
                        }
                        None => new_arguments.push(argument.clone()),
                    }
                }

                if !changed {
                    return None;
                }

                Some((
                    SemanticExpression {
                        kind: SemanticExpressionKind::Call {
                            method: method.clone(),
                            display_name: display_name.clone(),
                            receiver: new_receiver,
                            arguments: Arc::from(new_arguments),
                            dispatch: *dispatch,
                            parameter_types: parameter_types.clone(),
                            structure_return: structure_return.clone(),
                            inlined_accessor: *inlined_accessor,
                            inlined_field: inlined_field.clone(),
                            hidden_method_info: hidden_method_info.clone(),
                            runtime_method_stack_offset: *runtime_method_stack_offset,
                            generic_arguments_proven: *generic_arguments_proven,
                            instance_value_return: instance_value_return.clone(),
                            usage_instance: usage_instance.clone(),
                            receiver_read: *receiver_read,
                            limited_argument: *limited_argument,
                            is_fully_shared_callee: *is_fully_shared_callee,
                            shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    },
                    display_id,
                ))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.unknown" | "call.indirect") => {
                if let Some((lambda, display_id)) = Self::try_delegate_intrinsic_lambda(
                    expression,
                    enclosing,
                    assignments,
                    enclosing_locals,
                    enclosing_values,
                    captures,
                    closures,
                ) {
                    return Some((lambda, display_id));
                }

                let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    access,
                    is_slot_address,
                    access_width,
                    structure_return,
                    calls_resolved_method,
                    float_registers,
                    argument_registers,
                    usage_method,
                    usage_field,
                    ..
                } = &expression.kind
                else {
                    return None;
                };
                let mut replaced = false;
                let mut display_id: i32 = -1;
                let mut new_arguments: Vec<SemanticExpression> =
                    Vec::with_capacity(arguments.len());
                for argument in arguments.iter() {
                    match Self::try_rewrite_expression(
                        argument,
                        enclosing,
                        assignments,
                        enclosing_locals,
                        enclosing_values,
                        captures,
                        closures,
                        outer_locals,
                    ) {
                        Some((rewritten, nested_id)) => {
                            new_arguments.push(rewritten);
                            display_id = nested_id;
                            replaced = true;
                        }
                        None => new_arguments.push(argument.clone()),
                    }
                }

                if !replaced {
                    return None;
                }

                Some((
                    SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: Arc::from(new_arguments),
                            access: access.clone(),
                            is_slot_address: *is_slot_address,
                            access_width: *access_width,
                            structure_return: structure_return.clone(),
                            calls_resolved_method: *calls_resolved_method,
                            float_registers: float_registers.clone(),
                            argument_registers: argument_registers.clone(),
                            usage_method: usage_method.clone(),
                            usage_field: usage_field.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    },
                    display_id,
                ))
            }
            _ => None,
        }
    }

    /// C# `TryLambda`（1922–2025）。
    #[allow(clippy::too_many_arguments)]
    fn try_lambda(
        object_type: &TypeKey,
        arguments: &[SemanticExpression],
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
        enclosing: &TypeKey,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        closures: &dyn IClosureMethodResolver,
    ) -> Option<(SemanticExpression, i32)> {
        // 局部函数当委托传（`Show(HandleBusted)`）时委托指向 g__ 方法：体照样是捕获代换后的闭包方法，写成等价的 lambda。
        if arguments.len() < 2 {
            Self::trace_closure(&format!(
                "委托实参不是闭包方法：{}",
                arguments
                    .iter()
                    .map(SemanticDump::expression)
                    .collect::<Vec<_>>()
                    .join(" | ")
            ));
            return None;
        }
        let Some(usage) = Self::try_usage_name(&arguments[1], assignments) else {
            Self::trace_closure(&format!(
                "委托实参不是闭包方法：{}",
                arguments
                    .iter()
                    .map(SemanticDump::expression)
                    .collect::<Vec<_>>()
                    .join(" | ")
            ));
            return None;
        };
        if !Self::is_closure_method_usage(&usage) && !usage.contains("g__") {
            Self::trace_closure(&format!(
                "委托实参不是闭包方法：{}",
                arguments
                    .iter()
                    .map(SemanticDump::expression)
                    .collect::<Vec<_>>()
                    .join(" | ")
            ));
            return None;
        }

        let Some(closure) = closures.resolve_closure(&usage, enclosing) else {
            Self::trace_closure(&format!(
                "闭包体解析失败 {usage} enclosing={}",
                enclosing.name
            ));
            return None;
        };

        // 局部函数当委托传：源码是方法组 `HandleSit`。写成转调它的 lambda（`() => HandleSit()`）。
        let display_hit = Self::try_display_local(&arguments[0], assignments);
        if Self::local_function_name(Some(&closure.method.name)).is_some()
            && (display_hit.is_some()
                || Self::is_enclosing_this(&arguments[0], assignments, enclosing_locals)
                || Self::is_hoisted_enclosing_this(&arguments[0], assignments))
        {
            let display_id = display_hit.unwrap_or(-1);
            let forward_offset = Self::next_lambda_parameter_base();
            let forwarded: Vec<SemanticExpression> = closure
                .parameters
                .iter()
                .filter_map(|parameter| match &parameter.kind {
                    SemanticExpressionKind::Parameter { index, name } if *index >= 0 => {
                        Some(SemanticExpression {
                            kind: SemanticExpressionKind::Parameter {
                                index: index + forward_offset,
                                name: name.clone(),
                            },
                            ty: parameter.ty.clone(),
                            evidence: evidence.clone(),
                        })
                    }
                    _ => None,
                })
                .collect();
            let call = SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(closure.method.clone()),
                    display_name: closure.method.name.clone(),
                    receiver: Some(Arc::new(arguments[0].clone())),
                    arguments: Arc::from(forwarded.clone()),
                    dispatch: CallDispatch::Direct,
                    parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                    structure_return: None,
                    inlined_accessor: InlinedAccessorKind::None,
                    inlined_field: None,
                    hidden_method_info: None,
                    runtime_method_stack_offset: None,
                    generic_arguments_proven: false,
                    instance_value_return: None,
                    usage_instance: None,
                    receiver_read: None,
                    limited_argument: None,
                    is_fully_shared_callee: false,
                    shared_generic_pointer_param_mask: 0,
                },
                ty: closure.return_type.clone(),
                evidence: evidence.clone(),
            };
            let forward = if Self::is_void_return(&closure.return_type) {
                SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(call),
                    },
                    evidence: evidence.clone(),
                }
            } else {
                SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(Arc::new(call)),
                    },
                    evidence: evidence.clone(),
                }
            };
            return Some((
                SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type: Some(object_type.clone()),
                        parameters: Arc::from(forwarded),
                        body: Arc::from(vec![forward]),
                        graph: None,
                        type_parameters: Arc::from(Vec::<Arc<str>>::new()),
                        structured_body: None,
                    },
                    ty: ty.clone(),
                    evidence: evidence.clone(),
                },
                display_id,
            ));
        }

        let mut fields: IndexMap<Arc<str>, SemanticExpression>;
        let mut this_is_enclosing = false;
        let display_id: i32;
        if let Some(found_id) = Self::try_display_local(&arguments[0], assignments) {
            if Self::writes_capture_of_unscalarized(found_id, &closure) {
                return None;
            }

            display_id = found_id;
            fields = captures.get(&display_id).cloned().unwrap_or_default();
        } else if Self::is_cached_closure_target(&arguments[0], assignments)
            || Self::is_lost_cached_singleton_target(&arguments[0], &usage, assignments)
            || Self::is_enclosing_this(&arguments[0], assignments, enclosing_locals)
            || Self::is_hoisted_enclosing_this(&arguments[0], assignments)
        {
            display_id = -1;
            fields = IndexMap::new();
            this_is_enclosing = !Self::is_cached_closure_target(&arguments[0], assignments)
                && !Self::is_lost_cached_singleton_target(&arguments[0], &usage, assignments);
        } else {
            Self::trace_closure(&format!(
                "委托目标不是显示类实例也不是外层 this：{}",
                SemanticDump::expression(&arguments[0])
            ));
            return None;
        }

        if !this_is_enclosing {
            Self::fill_missing_captures(&mut fields, enclosing_values, &closure);
        }

        Self::try_build_lambda(
            Some(object_type),
            &closure,
            &fields,
            captures,
            ty.clone(),
            evidence.clone(),
            this_is_enclosing,
        )
        .map(|lambda| (lambda, display_id))
    }

    /// C# `TryDelegateCallLambda`（2030–2089）。
    #[allow(clippy::too_many_arguments)]
    fn try_delegate_call_lambda(
        call: &SemanticExpression,
        enclosing: &TypeKey,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        closures: &dyn IClosureMethodResolver,
    ) -> Option<(SemanticExpression, i32)> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };

        if (method
            .as_ref()
            .map_or(false, |m| m.name.as_ref() == ".ctor")
            || display_name.as_ref() == ".ctor")
            && let Some(receiver_expr) = receiver
            && let Some(delegate_type) = Self::delegate_type_of(receiver_expr, assignments)
            && DelegateTypes::is_delegate(&delegate_type, None)
        {
            let recovered = Self::recover_lost_singleton_target(arguments, assignments);
            return Self::try_lambda(
                &delegate_type,
                &recovered,
                &call.ty,
                &call.evidence,
                enclosing,
                assignments,
                enclosing_locals,
                enclosing_values,
                captures,
                closures,
            );
        }

        if arguments.len() >= 2
            && let Some(usage) = Self::try_usage_name(&arguments[arguments.len() - 1], assignments)
            && Self::is_closure_method_usage(&usage)
        {
            let target_expr: &SemanticExpression = receiver
                .as_ref()
                .map(|receiver| &**receiver)
                .unwrap_or(&arguments[0]);
            if let Some(allocated) = Self::delegate_type_of(target_expr, assignments)
                && DelegateTypes::is_delegate(&allocated, None)
            {
                let recovered = Self::recover_lost_singleton_target(
                    &[
                        arguments[arguments.len() - 2].clone(),
                        arguments[arguments.len() - 1].clone(),
                    ],
                    assignments,
                );
                let pair = [recovered[0].clone(), recovered[1].clone()];
                return Self::try_lambda(
                    &allocated,
                    &pair,
                    &call.ty,
                    &call.evidence,
                    enclosing,
                    assignments,
                    enclosing_locals,
                    enclosing_values,
                    captures,
                    closures,
                );
            }
        }

        None
    }

    /// C# `TryDelegateIntrinsicLambda`（2091–2147）。
    #[allow(clippy::too_many_arguments)]
    fn try_delegate_intrinsic_lambda(
        intrinsic: &SemanticExpression,
        enclosing: &TypeKey,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        closures: &dyn IClosureMethodResolver,
    ) -> Option<(SemanticExpression, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &intrinsic.kind else {
            return None;
        };

        let mut method_index: Option<usize> = None;
        let mut found_usage: Option<String> = None;
        for index in (0..arguments.len()).rev() {
            let Some(name) = Self::try_usage_name(&arguments[index], assignments) else {
                continue;
            };
            if !Self::is_closure_method_usage(&name) {
                continue;
            }
            method_index = Some(index);
            found_usage = Some(name);
            break;
        }

        let method_index = method_index?;
        let _usage = found_usage?;
        if method_index < 1 {
            return None;
        }

        let prefix = &arguments[..method_index];
        if prefix.is_empty() {
            return None;
        }
        let delegate_type = Self::delegate_type_of(&prefix[0], assignments)?;
        let target = if prefix.len() >= 2 {
            prefix[1].clone()
        } else {
            prefix[0].clone()
        };
        let recovered = Self::recover_lost_singleton_target(
            &[target, arguments[method_index].clone()],
            assignments,
        );
        Self::try_lambda(
            &delegate_type,
            &recovered,
            &intrinsic.ty,
            &intrinsic.evidence,
            enclosing,
            assignments,
            enclosing_locals,
            enclosing_values,
            captures,
            closures,
        )
    }

    /// C# `DelegateTypeOf`（2386–2425）。
    fn delegate_type_of(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<TypeKey> {
        let mut current = expression.clone();
        for _depth in 0..6 {
            if let SemanticExpressionKind::NewObject { object_type, .. } = &current.kind {
                return Some(object_type.clone());
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = (**definition).clone();
                continue;
            }
            if let TypeConstraint::ManagedReference { ty: Some(ty), .. } = &current.ty
                && DelegateTypes::is_delegate(ty, None)
            {
                return Some(ty.clone());
            }
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
                && let Some((assembly, full_name)) =
                    super::allocation_ctor_folding::try_parse_type_usage_name(name)
            {
                return super::allocation_ctor_folding::type_key_from_full_name(
                    &assembly, &full_name,
                );
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(name.as_ref(), "call.unknown" | "object_new")
                && !arguments.is_empty()
            {
                current = arguments[0].clone();
                continue;
            }

            return match &current.ty {
                TypeConstraint::ManagedReference {
                    ty: Some(named), ..
                } => Some(named.clone()),
                _ => None,
            };
        }

        None
    }

    /// C# `IsCachedClosureTarget`（2472–2525）。
    fn is_cached_closure_target(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = expression.clone();
        for _depth in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Field { key, .. }
                    if Self::is_display_class_name(Some(&key.declaring_type.name)) =>
                {
                    return true;
                }
                SemanticExpressionKind::Local { .. }
                    if Self::is_display_class_type(&current.ty) =>
                {
                    return true;
                }
                SemanticExpressionKind::Constant { .. }
                    if Self::is_display_class_type(&current.ty) =>
                {
                    return true;
                }
                SemanticExpressionKind::NewObject { object_type, .. }
                    if Self::is_display_class_name(Some(&object_type.name)) =>
                {
                    return true;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "call.unknown" | "object_new")
                    && !arguments.is_empty() =>
                {
                    current = arguments[0].clone();
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() == 1 =>
                {
                    // 1 实参是对象本身。2 实参带位移是字段，不能剥。
                    current = arguments[0].clone();
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if super::allocation_ctor_folding::try_parse_type_usage_name(name)
                        .is_some_and(|(_assembly, full_name)| {
                            Self::is_display_class_name(Some(&full_name))
                        }) =>
                {
                    return true;
                }
                SemanticExpressionKind::Local { id, .. } => {
                    let Some(definition) = assignments.get(id) else {
                        return false;
                    };
                    current = (**definition).clone();
                    continue;
                }
                _ => return false,
            }
        }

        false
    }

    /// C# `IsLostCachedSingletonTarget`（2537–2584）。
    fn is_lost_cached_singleton_target(
        expression: &SemanticExpression,
        usage: &str,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if !Self::is_cached_singleton_method_usage(usage) {
            return false;
        }

        let mut current = expression.clone();
        for _depth in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    let Some(definition) = assignments.get(id) else {
                        // 没有到达定义：寄存器被挤掉，发射成 default(object)。
                        return true;
                    };
                    current = (**definition).clone();
                    continue;
                }
                SemanticExpressionKind::Constant { value, .. } => {
                    return matches!(value, ConstValue::Null) || value.is_zero();
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } => {
                    if matches!(name.as_ref(), "Default" | "Uninitialized") {
                        return true;
                    }
                    if matches!(name.as_ref(), "load.unknown" | "load.compound") {
                        if arguments.is_empty() {
                            return true;
                        }
                        if arguments.len() == 1 {
                            current = arguments[0].clone();
                            continue;
                        }
                    }
                    return false;
                }
                SemanticExpressionKind::Unknown { .. } => return true,
                _ => return false,
            }
        }

        false
    }

    /// C# `IsCachedSingletonMethodUsage`（2586–2590）。
    fn is_cached_singleton_method_usage(usage: &str) -> bool {
        !usage.is_empty()
            && !usage.contains("DisplayClass")
            && Self::try_parse_method_usage_type(usage)
                .is_some_and(|owner| LambdaContainerNames::is_container_type(Some(&owner.name)))
    }

    /// C# `RecoverLostSingletonTarget`（2596–2616）。
    fn recover_lost_singleton_target(
        arguments: &[SemanticExpression],
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<SemanticExpression> {
        if arguments.len() < 2 {
            return arguments.to_vec();
        }
        let Some(usage) = Self::try_usage_name(&arguments[1], assignments) else {
            return arguments.to_vec();
        };
        if !Self::is_closure_method_usage(&usage)
            || !Self::is_lost_cached_singleton_target(&arguments[0], &usage, assignments)
        {
            return arguments.to_vec();
        }
        let Some(ty) = Self::cached_singleton_type(&arguments[1], &usage) else {
            return arguments.to_vec();
        };

        let mut recovered = arguments.to_vec();
        recovered[0] = SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: FieldKey::new(ty.clone(), "<>9"),
                receiver: None,
                is_static: true,
            },
            ty: TypeConstraint::ManagedReference {
                ty: Some(ty),
                evidence: arguments[0].evidence.clone(),
            },
            evidence: arguments[0].evidence.clone(),
        };
        recovered
    }

    /// C# `CachedSingletonType`（2618–2636）。
    fn cached_singleton_type(method: &SemanticExpression, usage: &str) -> Option<TypeKey> {
        if let SemanticExpressionKind::Field { key, .. } = &method.kind
            && Self::is_cached_singleton_type_name(Some(&key.declaring_type.name))
        {
            return Some(key.declaring_type.clone());
        }

        if let SemanticExpressionKind::Call {
            method: Some(call_method),
            ..
        } = &method.kind
            && Self::is_cached_singleton_type_name(Some(&call_method.declaring_type.name))
        {
            return Some(call_method.declaring_type.clone());
        }

        Self::try_parse_method_usage_type(usage)
            .filter(|parsed| Self::is_cached_singleton_type_name(Some(&parsed.name)))
    }

    /// C# `IsCachedSingletonTypeName`（2638–2641）。
    fn is_cached_singleton_type_name(name: Option<&str>) -> bool {
        match name {
            Some(name) => {
                !name.is_empty()
                    && !name.contains("DisplayClass")
                    && LambdaContainerNames::is_container_type(Some(name))
            }
            None => false,
        }
    }

    /// C# `StripDisplayClass`（4895–4919）。
    fn strip_display_class(
        method: SemanticMethod,
        display_locals: &HashSet<i32>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> SemanticMethod {
        // 事务：显示类实例除了自己的分配与字段读写之外还有别的使用时，它还活着，不能删。
        let strippable: HashSet<i32> = display_locals
            .iter()
            .copied()
            .filter(|id| !Self::has_escaping_use(&method, *id))
            .collect();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| !Self::is_display_class_bookkeeping(statement, &strippable))
                .map(|statement| Self::replace_display_reads(statement, &strippable, captures))
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    kept,
                    block.exception_successors.clone(),
                ),
            );
        }

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// C# `HasEscapingUse`（4922–4943）。
    fn has_escaping_use(method: &SemanticMethod, display_id: i32) -> bool {
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let roots = SemanticExpressionWalk::roots(statement);
            let target_is_display = match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => matches!(&target.kind,
                    SemanticExpressionKind::Local { id, .. } if *id == display_id),
                _ => false,
            };
            for (root_index, root) in roots.iter().enumerate() {
                if root_index == 0 && target_is_display {
                    continue;
                }

                if Self::contains_escaping_use(root, display_id) {
                    return true;
                }
            }
        }

        false
    }

    /// C# `ContainsEscapingUse`（4945–4956）。
    fn contains_escaping_use(expression: &SemanticExpression, display_id: i32) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => *id == display_id,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == display_id) => {
                false
            }
            _ => SemanticExpressionWalk::children(expression)
                .iter()
                .any(|child| Self::contains_escaping_use(child, display_id)),
        }
    }

    /// C# `IsDisplayClassBookkeeping`（4958–4975）。
    fn is_display_class_bookkeeping(
        statement: &SemanticStatement,
        display_locals: &HashSet<i32>,
    ) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => display_locals.contains(id),
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. }
                    if display_locals.contains(id)),
                _ => false,
            },
            _ => false,
        }
    }

    /// C# `RootLocal`（4977–4983）。
    fn root_local(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::root_local(receiver),
            _ => None,
        }
    }

    /// C# `ReplaceDisplayReads`（4985–5018）。
    fn replace_display_reads(
        statement: &SemanticStatement,
        display_locals: &HashSet<i32>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> SemanticStatement {
        let rewrite_node = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } = &node.kind
                && let Some(root) = Self::root_local(receiver)
                && display_locals.contains(&root)
                && let Some(captured) =
                    Self::try_flatten_display_field(receiver, &key.name, captures)
            {
                return Arc::new(captured);
            }
            node
        };

        // 赋值目标如果是显示类实例的直接字段写，此处只替换右值及其他表达式，保持原语句写语义。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            let next_value = SemanticExpressionMap::map(value.clone(), &rewrite_node);
            let keep_target = matches!(&target.kind, SemanticExpressionKind::Field { receiver: Some(receiver), .. }
                if Self::root_local(receiver).is_some_and(|root| display_locals.contains(&root)));
            let next_target = if keep_target {
                target.clone()
            } else {
                SemanticExpressionMap::map(target.clone(), &rewrite_node)
            };
            if Arc::ptr_eq(&next_target, target) && Arc::ptr_eq(&next_value, value) {
                return statement.clone();
            }
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: next_target,
                    value: next_value,
                },
                evidence: statement.evidence.clone(),
            };
        }

        SemanticExpressionMap::map_statement(statement, &rewrite_node)
    }

    /// C# `CollectUnscalarizedMutatedDisplays`（262–289）。
    fn collect_unscalarized_mutated_displays(
        method: &SemanticMethod,
        closures: &dyn IClosureMethodResolver,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashSet<i32> {
        let mut result = HashSet::new();
        let enclosing = method.method.declaring_type.clone();
        let mut seen_pairs: HashSet<(i32, String)> = HashSet::new();
        let scalarized = Self::scalarized_set();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            SemanticExpressionWalk::for_each_statement(statement, &mut |expr| {
                if let SemanticExpressionKind::NewObject { arguments, .. } = &expr.kind
                    && arguments.len() >= 2
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                    && !scalarized.as_ref().is_some_and(|s| s.contains(id))
                    && !result.contains(id)
                    && Self::try_usage_name(&arguments[1], assignments).is_some_and(|usage| {
                        seen_pairs.insert((*id, usage.clone()))
                            && closures
                                .resolve_closure(&usage, &enclosing)
                                .is_some_and(|closure| {
                                    closure
                                        .blocks
                                        .iter()
                                        .flat_map(|b| b.statements.iter())
                                        .any(Self::writes_capture)
                                })
                    })
                {
                    result.insert(*id);
                }
            });
        }
        result
    }

    /// C# `FieldWrites`（4766–4825）。
    fn field_writes(
        method: &SemanticMethod,
    ) -> IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>> {
        let mut lambda_written: HashSet<(i32, String)> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            for root in SemanticExpressionWalk::roots(statement) {
                SemanticExpressionWalk::for_each_ref(&root, &mut |expression| {
                    if matches!(&expression.kind, SemanticExpressionKind::Lambda { .. }) {
                        for inner in expression.body_statements() {
                            if let SemanticStatementKind::Assign { target, .. } = &inner.kind
                                && let SemanticExpressionKind::Field {
                                    key,
                                    receiver: Some(receiver),
                                    is_static: false,
                                } = &target.kind
                                && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                            {
                                lambda_written.insert((*id, key.name.to_string()));
                            }
                        }
                    }
                });
            }
        }

        let mut writes: IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            // 只记显示类上的字段写：别的对象上的 `obj.field = v` 不是捕获。
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } = &target.kind
            else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
                continue;
            };
            if !Self::is_display_class_name(Some(&key.declaring_type.name))
                || lambda_written.contains(&(*id, key.name.to_string()))
            {
                continue;
            }
            let name = key.name.clone();
            let entry = writes.entry(*id).or_default();
            // 写过不同的值：表里只留得下最后一次（见 WritesCaptureOfUnscalarized）。
            if let Some(earlier) = entry.get(name.as_ref())
                && !SemanticDefinitions::structurally_equal(&Arc::new(earlier.clone()), value)
            {
                Self::add_rewritten_capture(*id, CompilerGeneratedNames::normalize(&name));
            }
            entry.insert(name.clone(), (**value).clone());
            let normalized = CompilerGeneratedNames::normalize(&name);
            entry.insert(Arc::from(normalized), (**value).clone());
        }
        writes
    }

    /// C# `LocalsOutsideLambdas`（3946–3976）：外层方法自己（不进 lambda 体）出现过的局部。
    fn locals_outside_lambdas(method: &SemanticMethod) -> HashSet<i32> {
        let mut result = HashSet::new();
        let mut pending: Vec<Arc<SemanticExpression>> = Vec::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            for root in SemanticExpressionWalk::roots(statement) {
                pending.push(root);
            }
            while let Some(expression) = pending.pop() {
                if matches!(&expression.kind, SemanticExpressionKind::Local { .. }) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        result.insert(*id);
                    }
                } else if matches!(&expression.kind, SemanticExpressionKind::Lambda { .. }) {
                    continue;
                }
                for child in SemanticExpressionWalk::children(&expression) {
                    pending.push(child);
                }
            }
        }
        result
    }

    /// <summary>
    /// 局部函数：源码 <c>void Name(args) {…}</c> 编成显示类（或外层类型）上的
    /// <c>&lt;M&gt;g__Name|k_0</c>，调用点是一次直接调用 <c>display.&lt;M&gt;g__Name|k_0(args)</c>。
    /// 体按 lambda 同一条路取回（捕获代换、块图），调用点改成局部函数引用，声明由调用方
    /// 放在入口块开头。体里的递归调用同样改写。结构体显示类按 ref 传的形（g__ 带
    /// <c>ref display</c> 实参）见 `PrepareStructClosures`：捕获展开、形参与实参去掉。
    /// </summary>
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_build_local_function(
        call: &SemanticExpression,
        name: &str,
        enclosing: &TypeKey,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        closures: &dyn IClosureMethodResolver,
        display_locals: &mut HashSet<i32>,
        struct_closure: Option<&StructClosure>,
    ) -> Option<(SemanticExpression, TypeConstraint)> {
        let (key, receiver) = match &call.kind {
            SemanticExpressionKind::Call {
                method: Some(key),
                receiver,
                ..
            } => (key.clone(), receiver.clone()),
            _ => return None,
        };
        let usage = Self::method_usage(&key);
        let Some(mut closure) = closures.resolve_closure(&usage, enclosing) else {
            Self::trace_closure(&format!("局部函数体解析失败 {usage}"));
            return None;
        };

        let mut fields: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
        let mut display_id: i32 = -1;
        let mut this_is_enclosing = false;
        if receiver.is_none()
            || receiver
                .as_ref()
                .is_some_and(|r| Self::is_enclosing_this(r, assignments, enclosing_locals))
            || receiver
                .as_ref()
                .is_some_and(|r| Self::is_hoisted_enclosing_this(r, assignments))
        {
            this_is_enclosing = receiver.is_some();
        } else if let Some(receiver) = &receiver
            && let Some(id) = Self::try_display_local(receiver, assignments)
        {
            if Self::writes_capture_of_unscalarized(id, &closure) {
                return None;
            }
            display_id = id;
            fields = captures.get(&display_id).cloned().unwrap_or_default();
        } else {
            Self::trace_closure(&format!(
                "局部函数接收者不是显示类实例也不是外层 this：{}",
                receiver
                    .as_ref()
                    .map(|r| SemanticDump::expression(r))
                    .unwrap_or_default()
            ));
            return None;
        }

        // 体里的递归调用 `this.<M>g__Name|k_0(…)` 与自引用委托 `new Action(this, <M>g__Name|k_0)`
        // （例如局部函数体里 `event -= OnFontChanged` 退订自己）先改成局部函数引用，
        // 否则显示类 this 留在体里会否决折叠。
        let closure_assignments = Self::single_assignments(&closure);
        let closure_method_key = closure.method.clone();
        let closure_return_type = closure.return_type.clone();
        let closure_parameters: Vec<SemanticExpression> =
            closure.parameters.iter().cloned().collect();
        closure = SemanticExpressionMap::map_method(&closure, &|expression| {
            if let SemanticExpressionKind::Call {
                method: Some(inner),
                receiver,
                ..
            } = &expression.kind
                && inner.name.as_ref() == key.name.as_ref()
                && (receiver.is_none() || receiver.as_ref().is_some_and(|r| Self::is_this(r)))
            {
                return Arc::new(Self::local_function_call(expression.as_ref(), name));
            }

            if let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } = &expression.kind
                && arguments.len() >= 2
                && DelegateTypes::is_delegate(object_type, None)
                && (matches!(
                    &arguments[0].kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) || Self::is_this(&arguments[0]))
                && let Some(self_usage) = Self::try_usage_name(&arguments[1], &closure_assignments)
                && self_usage.contains(key.name.as_ref())
            {
                let forward_offset = Self::next_lambda_parameter_base();
                let forwarded: Vec<SemanticExpression> = closure_parameters
                    .iter()
                    .filter(|parameter| {
                        matches!(&parameter.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0)
                    })
                    .map(|parameter| {
                        let (index, param_name) = match &parameter.kind {
                            SemanticExpressionKind::Parameter { index, name } => (*index, name.clone()),
                            _ => unreachable!(),
                        };
                        SemanticExpression {
                            kind: SemanticExpressionKind::Parameter {
                                index: index + forward_offset,
                                name: param_name,
                            },
                            ty: parameter.ty.clone(),
                            evidence: expression.evidence.clone(),
                        }
                    })
                    .collect();
                let raw_call = SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: Some(closure_method_key.clone()),
                        display_name: closure_method_key.name.clone(),
                        receiver: None,
                        arguments: Arc::from(forwarded.clone()),
                        dispatch: CallDispatch::Direct,
                        parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                        structure_return: None,
                        inlined_accessor: InlinedAccessorKind::None,
                        inlined_field: None,
                        hidden_method_info: None,
                        runtime_method_stack_offset: None,
                        generic_arguments_proven: false,
                        instance_value_return: None,
                        usage_instance: None,
                        receiver_read: None,
                        limited_argument: None,
                        is_fully_shared_callee: false,
                        shared_generic_pointer_param_mask: 0,
                    },
                    ty: closure_return_type.clone(),
                    evidence: expression.evidence.clone(),
                };
                let self_call = Self::local_function_call(&raw_call, name);
                // NOTE(port): C# 的 `SemanticStatement.Expression/Return` 构造带 Value 与
                // Evidence；Rust 的 `SemanticStatement` 同样是 kind + evidence。
                let forward_stmt = if Self::is_void_return(&closure_return_type) {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: Arc::new(self_call),
                        },
                        evidence: expression.evidence.clone(),
                    }
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(Arc::new(self_call)),
                        },
                        evidence: expression.evidence.clone(),
                    }
                };
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type: Some(object_type.clone()),
                        parameters: Arc::from(forwarded),
                        body: Arc::from(vec![forward_stmt]),
                        graph: None,
                        type_parameters: Arc::from(Vec::<Arc<str>>::new()),
                        structured_body: None,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }

            expression
        });
        // 委托目标就是外层 this 时，体里的 this.X 就是外层对象的字段，不是按名字配回来的捕获
        // （字段 _sp 不是外层的栈指针局部 sp）。
        if !this_is_enclosing {
            Self::fill_missing_captures(&mut fields, enclosing_values, &closure);
        }

        let Some(mut body) = Self::try_build_lambda(
            None,
            &closure,
            &fields,
            captures,
            TypeConstraint::unknown(call.evidence.clone()),
            call.evidence.clone(),
            this_is_enclosing,
        ) else {
            Self::trace_closure(&format!("局部函数体折叠失败：{}", closure.method.name));
            return None;
        };

        // 局部函数没有委托类型；返回类型来自闭包方法签名（iterator 是 IEnumerator，不是 MoveNext 的 bool）。
        let arity = key.generic_arity.max(closure.method.generic_arity);
        let type_parameters = if arity > 0 {
            Self::collect_local_function_type_parameters(&body, &closure.return_type, arity)
        } else {
            Vec::new()
        };
        body = match &body.kind {
            SemanticExpressionKind::Lambda {
                parameters,
                body: lambda_body,
                graph,
                structured_body,
                ..
            } => SemanticExpression {
                kind: SemanticExpressionKind::Lambda {
                    delegate_type: None,
                    parameters: parameters.clone(),
                    body: lambda_body.clone(),
                    graph: graph.clone(),
                    structured_body: structured_body.clone(),
                    type_parameters: Arc::from(type_parameters),
                },
                ty: body.ty.clone(),
                evidence: body.evidence.clone(),
            },
            _ => body.clone(),
        };
        let return_type = closure.return_type.clone();
        if let Some(struct_closure) = struct_closure
            && let Some(scalarized) = Self::try_scalarize_struct_parameter(&body, struct_closure)
        {
            body = scalarized;
        } else if struct_closure.is_some() {
            return None;
        }

        if display_id >= 0 {
            display_locals.insert(display_id);
            Self::add_nested_display_locals(display_id, captures, display_locals);
        }

        Some((body, return_type))
    }

    /// C# `TryBuildLambda`（2153–2216）。`object_type` 对应 C# 的 `default`
    /// TypeKey 实参（调用处传 `None`）；Rust 以 `Option<&TypeKey>` 表示。
    #[allow(clippy::too_many_arguments)]
    fn try_build_lambda(
        object_type: Option<&TypeKey>,
        closure: &SemanticMethod,
        fields: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        this_is_enclosing: bool,
    ) -> Option<SemanticExpression> {
        let parameter_offset = Self::next_lambda_parameter_base();
        let parameters: Vec<SemanticExpression> = Self::closure_parameters(closure)
            .into_iter()
            .map(|parameter| {
                let SemanticExpressionKind::Parameter { index, name } = &parameter.kind else {
                    return parameter;
                };
                SemanticExpression {
                    kind: SemanticExpressionKind::Parameter {
                        index: index + parameter_offset,
                        name: name.clone(),
                    },
                    ty: parameter.ty.clone(),
                    evidence: parameter.evidence.clone(),
                }
            })
            .collect();
        // 先挪 lambda 自己的形参再代捕获：代进来的外层形参保持原号。
        let closure = SemanticExpressionMap::map_method(closure, &|expression| {
            Arc::new(Self::reindex_parameter(
                expression.as_ref(),
                parameter_offset,
            ))
        });
        let has_exception_edges = closure
            .blocks
            .iter()
            .any(|block| !block.exception_successors.is_empty());
        let substituted = if has_exception_edges {
            None
        } else {
            Self::try_substitute_captures(&closure, fields, captures)
        };
        let Some(body) = substituted else {
            return Self::try_build_graph_lambda(
                object_type,
                &closure,
                parameters,
                fields,
                captures,
                ty,
                evidence,
                this_is_enclosing,
            );
        };
        if body.iter().any(|statement| {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { .. }))
        }) {
            return Self::try_build_graph_lambda(
                object_type,
                &closure,
                parameters,
                fields,
                captures,
                ty,
                evidence,
                this_is_enclosing,
            );
        }

        // 委托目标就是外层 this 时，体里留下的 `this.X` 指的就是外层对象，不是没代换的显示类字段。
        if Self::uses_runtime_method_info(&body)
            || (!this_is_enclosing && Self::uses_unsubstituted_display_this(&body))
        {
            Self::trace_closure(&format!(
                "直线体仍有 MethodInfo({}) / 未代换的显示类 this：{}，捕获 [{}]",
                Self::uses_runtime_method_info(&body),
                closure.method.name,
                fields
                    .keys()
                    .map(|k| k.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            if Self::trace_closure_enabled() {
                for statement in &body {
                    for expression in SemanticExpressionWalk::all_statement(statement) {
                        let hit = matches!(&expression.kind, SemanticExpressionKind::Parameter { index: -1, .. }
                            if Self::is_display_class_instance_type(&expression.ty))
                            || matches!(&expression.kind, SemanticExpressionKind::Field { key, receiver: Some(receiver), is_static: false }
                                if matches!(&receiver.kind, SemanticExpressionKind::Parameter { index: -1, .. })
                                    && Self::is_display_class_instance_name(Some(&key.declaring_type.name)));
                        if hit {
                            eprintln!(
                                "[closure]   残留：{}  于  {}",
                                SemanticDump::expression(&expression),
                                SemanticDump::statement(statement)
                            );
                            for nested in SemanticExpressionWalk::all_statement(statement) {
                                if matches!(&nested.kind, SemanticExpressionKind::Lambda { .. }) {
                                    for inner in nested.body_statements() {
                                        eprintln!(
                                            "[closure]      lambda 体：{}",
                                            SemanticDump::statement(inner)
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return None;
        }

        Some(SemanticExpression {
            kind: SemanticExpressionKind::Lambda {
                delegate_type: object_type.cloned(),
                parameters: Arc::from(parameters),
                body: Arc::from(body),
                graph: None,
                type_parameters: Arc::from(Vec::<Arc<str>>::new()),
                structured_body: None,
            },
            ty,
            evidence,
        })
    }

    /// C# `ClosureParameters`（3129–3147）。
    fn closure_parameters(closure: &SemanticMethod) -> Vec<SemanticExpression> {
        closure
            .parameters
            .iter()
            .filter(|parameter| {
                matches!(&parameter.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0)
            })
            .cloned()
            .collect()
    }

    /// C# `ReindexParameter`（3169–3172）：只挪 0..1000 的闭包自己形参，`this` 不动。
    fn reindex_parameter(expression: &SemanticExpression, offset: i32) -> SemanticExpression {
        if let SemanticExpressionKind::Parameter { index, name } = &expression.kind
            && (0..1000).contains(index)
        {
            return SemanticExpression {
                kind: SemanticExpressionKind::Parameter {
                    index: index + offset,
                    name: name.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            };
        }
        expression.clone()
    }

    /// C# `UsesRuntimeMethodInfo`（2353–2370）。
    fn uses_runtime_method_info(body: &[SemanticStatement]) -> bool {
        body.iter()
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "runtime.methodinfo")
            })
    }

    /// C# `UsesUnsubstitutedDisplayThis`（2310–2341）。
    fn uses_unsubstituted_display_this(body: &[SemanticStatement]) -> bool {
        if Self::enclosing_is_display_class() {
            return false;
        }
        for statement in body {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if matches!(
                    &expression.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) && Self::is_display_class_instance_type(&expression.ty)
                {
                    return true;
                }
                if let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &expression.kind
                    && matches!(
                        &receiver.kind,
                        SemanticExpressionKind::Parameter { index: -1, .. }
                    )
                    && Self::is_display_class_instance_name(Some(&key.declaring_type.name))
                {
                    return true;
                }
            }
        }
        false
    }

    /// C# `TryBuildGraphLambda`（2236–2303）。
    #[allow(clippy::too_many_arguments)]
    fn try_build_graph_lambda(
        object_type: Option<&TypeKey>,
        closure: &SemanticMethod,
        parameters: Vec<SemanticExpression>,
        fields: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        this_is_enclosing: bool,
    ) -> Option<SemanticExpression> {
        if closure.blocks.is_empty() {
            Self::trace_closure(&format!("块图体为空，不折：{}", closure.method.name));
            return None;
        }

        let shifted = SemanticLocalRenumbering::shift(
            closure,
            SemanticLocalRenumbering::next_disjoint_base(),
        );
        let mut graph = SemanticMethod::new(
            shifted.method.clone(),
            shifted.is_static,
            shifted.return_type.clone(),
            shifted.parameters.clone(),
        );
        graph.entry_block_id = shifted.entry_block_id;
        graph.copy_metadata_from(&shifted, true);
        let mut all: Vec<SemanticStatement> = Vec::new();
        for block in &shifted.blocks {
            let mut assigns: IndexMap<i32, SemanticExpression> = IndexMap::new();
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let replaced = Self::replace_fields_statement(statement, fields, captures);
                let flattened =
                    Self::flatten_assigned_display_fields_statement(&replaced, &assigns, captures);
                let next = Self::fold_delegate_invoke(&flattened, &assigns);
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigns.insert(*id, (**value).clone());
                }
                statements.push(next.clone());
                all.push(next);
            }
            graph.add_block(SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }

        if Self::uses_runtime_method_info(&all)
            || (!this_is_enclosing && Self::uses_unsubstituted_display_this(&all))
        {
            Self::trace_closure(&format!(
                "块图体仍有 MethodInfo / 未代换的显示类 this：{}，捕获 [{}]",
                closure.method.name,
                fields
                    .keys()
                    .map(|k| k.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            return None;
        }

        Some(SemanticExpression {
            kind: SemanticExpressionKind::Lambda {
                delegate_type: object_type.cloned(),
                parameters: Arc::from(parameters),
                body: Arc::from(Vec::<SemanticStatement>::new()),
                graph: Some(Arc::new(graph)),
                type_parameters: Arc::from(Vec::<Arc<str>>::new()),
                structured_body: None,
            },
            ty,
            evidence,
        })
    }

    /// C# `TrySubstituteCaptures`（3174–3235）。
    fn try_substitute_captures(
        closure: &SemanticMethod,
        fields: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> Option<Vec<SemanticStatement>> {
        if closure.blocks.is_empty() {
            return Some(Vec::new());
        }
        let blocks: IndexMap<i32, &SemanticBlock> = closure
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut current = closure.entry_block_id;
        let mut builder: Vec<SemanticStatement> = Vec::new();
        let mut visited: HashSet<i32> = HashSet::new();
        while visited.insert(current) {
            let Some(block) = blocks.get(&current) else {
                break;
            };
            let mut next: i32 = -1;
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Return { value: None }
                    | SemanticStatementKind::Branch { .. } => {}
                    SemanticStatementKind::Return { value: Some(_) } => {
                        builder.push(Self::replace_fields_statement(statement, fields, captures));
                        return Some(Self::cleanup_lambda_body(
                            &builder,
                            captures,
                            Some(fields),
                            None,
                        ));
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } => {
                        let Some(cond) = Self::try_boolean_return(
                            &blocks,
                            condition,
                            *true_block,
                            *false_block,
                            &statement.evidence,
                            fields,
                            captures,
                        ) else {
                            // 含真实条件分支时退回 TryBuildGraphLambda 走完整控制流结构化。
                            return None;
                        };
                        builder.push(SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: Some(Arc::new(cond)),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        return Some(Self::cleanup_lambda_body(
                            &builder,
                            captures,
                            Some(fields),
                            None,
                        ));
                    }
                    _ => {
                        builder.push(Self::replace_fields_statement(statement, fields, captures));
                    }
                }
            }
            let _ = next;
            if let Some(SemanticStatementKind::Branch { target_block }) =
                block.statements.last().map(|s| &s.kind)
            {
                next = *target_block;
            }
            if next < 0 {
                break;
            }
            current = next;
        }
        Some(Self::cleanup_lambda_body(
            &builder,
            captures,
            Some(fields),
            None,
        ))
    }

    /// C# `TryBooleanReturn`（3406–3431）。
    #[allow(clippy::too_many_arguments)]
    fn try_boolean_return(
        blocks: &IndexMap<i32, &SemanticBlock>,
        condition: &SemanticExpression,
        true_block: i32,
        false_block: i32,
        branch_evidence: &EvidenceSet,
        fields: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let replaced = Self::replace_fields_expression(condition, fields, captures);
        let when_true = Self::try_constant_return(blocks, true_block)?;
        let when_false = Self::try_constant_return(blocks, false_block)?;
        if when_true == when_false {
            return None;
        }
        if !when_true {
            return Some(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("!"),
                    operand: Arc::new(replaced.clone()),
                },
                ty: replaced.ty.clone(),
                evidence: branch_evidence.union(&replaced.evidence),
            });
        }
        Some(replaced)
    }

    /// C# `TryConstantReturn`（3433–3471）。
    fn try_constant_return(blocks: &IndexMap<i32, &SemanticBlock>, entry: i32) -> Option<bool> {
        let mut current = entry;
        let mut visited: HashSet<i32> = HashSet::new();
        while visited.insert(current) {
            let block = blocks.get(&current)?;
            match block.statements.last().map(|s| &s.kind) {
                Some(SemanticStatementKind::Return { value: Some(value) }) => {
                    let raw = match &value.kind {
                        SemanticExpressionKind::Constant { value, .. } => value,
                        _ => return None,
                    };
                    return match raw {
                        ConstValue::Bool(flag) => Some(*flag),
                        ConstValue::I8(n) => Some(*n != 0),
                        ConstValue::I16(n) => Some(*n != 0),
                        ConstValue::I32(n) => Some(*n != 0),
                        ConstValue::I64(n) => Some(*n != 0),
                        ConstValue::U8(n) => Some(*n != 0),
                        ConstValue::U16(n) => Some(*n != 0),
                        ConstValue::U32(n) => Some(*n != 0),
                        ConstValue::U64(n) => Some(*n != 0),
                        _ => None,
                    };
                }
                Some(SemanticStatementKind::Branch { target_block })
                    if block.statements[..block.statements.len().saturating_sub(1)]
                        .iter()
                        .all(|s| matches!(s.kind, SemanticStatementKind::Assign { .. })) =>
                {
                    current = *target_block;
                }
                _ => return None,
            }
        }
        None
    }

    /// C# `ReplaceFields(SemanticStatement, ...)`（3507–3529）。
    fn replace_fields_statement(
        statement: &SemanticStatement,
        fields: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> SemanticStatement {
        let replaced = |expr: &SemanticExpression| {
            Arc::new(Self::replace_fields_expression(expr, fields, captures))
        };
        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
                target: replaced(target),
                value: replaced(value),
            },
            SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
                value: replaced(value),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
                value: Some(replaced(value)),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatementKind::Throw {
                value: replaced(value),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatementKind::ConditionalBranch {
                condition: replaced(condition),
                true_block: *true_block,
                false_block: *false_block,
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Arc::from(Self::replace_all(arguments, fields, captures)),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            },
            _ => statement.kind.clone(),
        };
        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    /// C# `ReplaceFields(SemanticExpression, ...)`（3555–3629）。
    fn replace_fields_expression(
        expression: &SemanticExpression,
        fields: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
            && Self::is_this(receiver.as_ref())
            && let Some(captured) = Self::try_capture(fields, &key.name)
        {
            return captured;
        }

        let rewritten = match &expression.kind {
            SemanticExpressionKind::Call { .. } => {
                let SemanticExpressionKind::Call {
                    method,
                    display_name,
                    receiver,
                    arguments,
                    dispatch,
                    parameter_types,
                    structure_return,
                    inlined_accessor,
                    inlined_field,
                    hidden_method_info,
                    runtime_method_stack_offset,
                    generic_arguments_proven,
                    instance_value_return,
                    usage_instance,
                    receiver_read,
                    limited_argument,
                    is_fully_shared_callee,
                    shared_generic_pointer_param_mask,
                } = &expression.kind
                else {
                    unreachable!()
                };
                SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: method.clone(),
                        display_name: display_name.clone(),
                        receiver: receiver.as_ref().map(|nested| {
                            Arc::new(Self::replace_fields_expression(nested, fields, captures))
                        }),
                        arguments: Arc::from(Self::replace_all(arguments, fields, captures)),
                        dispatch: *dispatch,
                        parameter_types: parameter_types.clone(),
                        structure_return: structure_return.clone(),
                        inlined_accessor: *inlined_accessor,
                        inlined_field: inlined_field.clone(),
                        hidden_method_info: hidden_method_info.clone(),
                        runtime_method_stack_offset: *runtime_method_stack_offset,
                        generic_arguments_proven: *generic_arguments_proven,
                        instance_value_return: instance_value_return.clone(),
                        usage_instance: usage_instance.clone(),
                        receiver_read: *receiver_read,
                        limited_argument: *limited_argument,
                        is_fully_shared_callee: *is_fully_shared_callee,
                        shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver.as_ref().map(|nested| {
                        Arc::new(Self::replace_fields_expression(nested, fields, captures))
                    }),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(Self::replace_fields_expression(left, fields, captures)),
                    right: Arc::new(Self::replace_fields_expression(right, fields, captures)),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::Unary { operator, operand } => SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(Self::replace_fields_expression(operand, fields, captures)),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Arc::from(Self::replace_all(arguments, fields, captures)),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } => SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(Self::replace_all(arguments, fields, captures)),
                    access: access.clone(),
                    is_slot_address: *is_slot_address,
                    access_width: *access_width,
                    structure_return: structure_return.clone(),
                    calls_resolved_method: *calls_resolved_method,
                    float_registers: float_registers.clone(),
                    argument_registers: argument_registers.clone(),
                    usage_method: usage_method.clone(),
                    usage_field: usage_field.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::Await { expression: inner } => SemanticExpression {
                kind: SemanticExpressionKind::Await {
                    expression: Arc::new(Self::replace_fields_expression(inner, fields, captures)),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Arc::new(Self::replace_fields_expression(array, fields, captures)),
                    index: Arc::new(Self::replace_fields_expression(index, fields, captures)),
                    second: second.as_ref().map(|trailing| {
                        Arc::new(Self::replace_fields_expression(trailing, fields, captures))
                    }),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => SemanticExpression {
                kind: SemanticExpressionKind::Lambda {
                    delegate_type: delegate_type.clone(),
                    parameters: parameters.clone(),
                    body: if body.is_empty() {
                        body.clone()
                    } else {
                        Arc::from(
                            body.iter()
                                .map(|statement| {
                                    Self::replace_fields_statement(statement, fields, captures)
                                })
                                .collect::<Vec<_>>(),
                        )
                    },
                    graph: graph.as_ref().map(|graph| {
                        Arc::new(Self::replace_fields_method(graph, fields, captures))
                    }),
                    type_parameters: type_parameters.clone(),
                    structured_body: structured_body.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            _ => expression.clone(),
        };

        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(next_receiver),
            is_static: false,
        } = &rewritten.kind
            && let Some(from_display) =
                Self::try_flatten_display_field(next_receiver, &key.name, captures)
        {
            return from_display;
        }
        rewritten
    }

    /// C# `ReplaceFields(SemanticMethod, ...)`（3631–3649）。
    fn replace_fields_method(
        graph: &SemanticMethod,
        fields: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> SemanticMethod {
        let mut rebuilt = SemanticMethod::new(
            graph.method.clone(),
            graph.is_static,
            graph.return_type.clone(),
            graph.parameters.clone(),
        );
        rebuilt.entry_block_id = graph.entry_block_id;
        for block in &graph.blocks {
            rebuilt.add_block(SemanticBlock::with_exception_successors(
                block.id,
                block
                    .statements
                    .iter()
                    .map(|statement| Self::replace_fields_statement(statement, fields, captures))
                    .collect::<Vec<_>>(),
                block.exception_successors.clone(),
            ));
        }
        rebuilt
    }

    /// C# `ReplaceAll`（3651–3668）。
    fn replace_all(
        arguments: &[SemanticExpression],
        fields: &IndexMap<Arc<str>, SemanticExpression>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> Vec<SemanticExpression> {
        arguments
            .iter()
            .map(|argument| Self::replace_fields_expression(argument, fields, captures))
            .collect()
    }

    /// C# `TryFlattenDisplayField`（3702–3712）。
    fn try_flatten_display_field(
        receiver: &SemanticExpression,
        name: &str,
        all_writes: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
            return None;
        };
        let writes = all_writes.get(id)?;
        Self::try_capture(writes, name)
    }

    /// C# `CleanupLambdaBody`（3722–3758）。
    fn cleanup_lambda_body(
        body: &[SemanticStatement],
        all_writes: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        fields: Option<&IndexMap<Arc<str>, SemanticExpression>>,
        shared: Option<&HashSet<i32>>,
    ) -> Vec<SemanticStatement> {
        if body.is_empty() {
            return Vec::new();
        }
        let mut captured = Self::captured_locals(all_writes, fields);
        if let Some(shared) = shared {
            captured.extend(shared.iter().copied());
        }
        let mut assigns: IndexMap<i32, SemanticExpression> = IndexMap::new();
        let mut rewritten: Vec<SemanticStatement> = Vec::new();
        for statement in body {
            let flattened =
                Self::flatten_assigned_display_fields_statement(statement, &assigns, all_writes);
            let next = Self::fold_delegate_invoke(&flattened, &assigns);
            if let SemanticStatementKind::Assign { target, value } = &next.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigns.insert(*id, (**value).clone());
            }
            rewritten.push(next);
        }
        Self::drop_dead_lambda_assigns(&rewritten, &captured)
    }

    /// C# `CapturedLocals`（3764–3778）。
    fn captured_locals(
        all_writes: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        fields: Option<&IndexMap<Arc<str>, SemanticExpression>>,
    ) -> HashSet<i32> {
        let mut captured = HashSet::new();
        let mut values: Vec<&SemanticExpression> = Vec::new();
        for map in all_writes.values() {
            values.extend(map.values());
        }
        if let Some(fields) = fields {
            values.extend(fields.values());
        }
        for value in values {
            for local in SemanticExpressionWalk::all(Some(&Arc::new(value.clone()))) {
                if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                    captured.insert(*id);
                }
            }
        }
        captured
    }

    /// C# `FlattenAssignedDisplayFields(SemanticStatement, ...)`（3780–3812）。
    fn flatten_assigned_display_fields_statement(
        statement: &SemanticStatement,
        assigns: &IndexMap<i32, SemanticExpression>,
        all_writes: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> SemanticStatement {
        let flat = |expr: &SemanticExpression| {
            Arc::new(Self::flatten_assigned_display_fields_expression(
                expr, assigns, all_writes,
            ))
        };
        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
                target: flat(target),
                value: flat(value),
            },
            SemanticStatementKind::Expression { value } => {
                SemanticStatementKind::Expression { value: flat(value) }
            }
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
                value: Some(flat(value)),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatementKind::Throw {
                value: flat(value),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatementKind::ConditionalBranch {
                condition: flat(condition),
                true_block: *true_block,
                false_block: *false_block,
            },
            _ => statement.kind.clone(),
        };
        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    /// C# `FlattenAssignedDisplayFields(SemanticExpression, ...)`（3814–3867）。
    fn flatten_assigned_display_fields_expression(
        expression: &SemanticExpression,
        assigns: &IndexMap<i32, SemanticExpression>,
        all_writes: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> SemanticExpression {
        let rewritten = match &expression.kind {
            SemanticExpressionKind::Call { .. } => {
                let SemanticExpressionKind::Call {
                    method,
                    display_name,
                    receiver,
                    arguments,
                    dispatch,
                    parameter_types,
                    structure_return,
                    inlined_accessor,
                    inlined_field,
                    hidden_method_info,
                    runtime_method_stack_offset,
                    generic_arguments_proven,
                    instance_value_return,
                    usage_instance,
                    receiver_read,
                    limited_argument,
                    is_fully_shared_callee,
                    shared_generic_pointer_param_mask,
                } = &expression.kind
                else {
                    unreachable!()
                };
                SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: method.clone(),
                        display_name: display_name.clone(),
                        receiver: receiver.as_ref().map(|nested| {
                            Arc::new(Self::flatten_assigned_display_fields_expression(
                                nested, assigns, all_writes,
                            ))
                        }),
                        arguments: Arc::from(Self::flatten_assigned_display_fields_values(
                            arguments, assigns, all_writes,
                        )),
                        dispatch: *dispatch,
                        parameter_types: parameter_types.clone(),
                        structure_return: structure_return.clone(),
                        inlined_accessor: *inlined_accessor,
                        inlined_field: inlined_field.clone(),
                        hidden_method_info: hidden_method_info.clone(),
                        runtime_method_stack_offset: *runtime_method_stack_offset,
                        generic_arguments_proven: *generic_arguments_proven,
                        instance_value_return: instance_value_return.clone(),
                        usage_instance: usage_instance.clone(),
                        receiver_read: *receiver_read,
                        limited_argument: *limited_argument,
                        is_fully_shared_callee: *is_fully_shared_callee,
                        shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver.as_ref().map(|nested| {
                        Arc::new(Self::flatten_assigned_display_fields_expression(
                            nested, assigns, all_writes,
                        ))
                    }),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(Self::flatten_assigned_display_fields_expression(
                        left, assigns, all_writes,
                    )),
                    right: Arc::new(Self::flatten_assigned_display_fields_expression(
                        right, assigns, all_writes,
                    )),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::Unary { operator, operand } => SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(Self::flatten_assigned_display_fields_expression(
                        operand, assigns, all_writes,
                    )),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } => SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(Self::flatten_assigned_display_fields_values(
                        arguments, assigns, all_writes,
                    )),
                    access: access.clone(),
                    is_slot_address: *is_slot_address,
                    access_width: *access_width,
                    structure_return: structure_return.clone(),
                    calls_resolved_method: *calls_resolved_method,
                    float_registers: float_registers.clone(),
                    argument_registers: argument_registers.clone(),
                    usage_method: usage_method.clone(),
                    usage_field: usage_field.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            _ => expression.clone(),
        };

        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &rewritten.kind
        {
            let resolved = Self::resolve_assign(receiver.as_ref(), assigns);
            if let Some(captured) =
                Self::try_flatten_display_field(&resolved, &key.name, all_writes)
            {
                return captured;
            }
        }
        rewritten
    }

    /// C# `FlattenAssignedDisplayFields(ImmutableArray<SemanticExpression>, ...)`（3869–3886）。
    fn flatten_assigned_display_fields_values(
        arguments: &[SemanticExpression],
        assigns: &IndexMap<i32, SemanticExpression>,
        all_writes: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
    ) -> Vec<SemanticExpression> {
        arguments
            .iter()
            .map(|argument| {
                Self::flatten_assigned_display_fields_expression(argument, assigns, all_writes)
            })
            .collect()
    }

    /// C# `FoldDelegateInvoke`（3888–3899）。
    fn fold_delegate_invoke(
        statement: &SemanticStatement,
        assigns: &IndexMap<i32, SemanticExpression>,
    ) -> SemanticStatement {
        if let SemanticStatementKind::Expression { value } = &statement.kind
            && let Some(invoked) = Self::try_delegate_invoke(value.as_ref(), assigns)
        {
            return SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(invoked),
                },
                evidence: statement.evidence.clone(),
            };
        }
        statement.clone()
    }

    /// C# `TryDelegateInvoke`（3901–3927）。
    fn try_delegate_invoke(
        expression: &SemanticExpression,
        assigns: &IndexMap<i32, SemanticExpression>,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if display_name.as_ref() != "Invoke"
            && method
                .as_ref()
                .map_or(true, |m| m.name.as_ref() != "Invoke")
        {
            return None;
        }
        let current = receiver.as_ref()?;
        let resolved = Self::resolve_assign(current.as_ref(), assigns);
        if !Self::is_delegate_valued(&resolved) {
            return None;
        }
        let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            dispatch: _,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
            ..
        } = &expression.kind
        else {
            return None;
        };
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: Some(Arc::new(resolved)),
                arguments: arguments.clone(),
                dispatch: CallDispatch::Delegate,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    /// C# `IsDelegateValued`（3714–3716）。
    fn is_delegate_valued(expression: &SemanticExpression) -> bool {
        matches!(&expression.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if DelegateTypes::is_delegate(key, None))
    }

    /// C# `ResolveAssign`（3929–3943）。
    fn resolve_assign(
        expression: &SemanticExpression,
        assigns: &IndexMap<i32, SemanticExpression>,
    ) -> SemanticExpression {
        let mut current = expression.clone();
        let mut seen: HashSet<i32> = HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !seen.insert(*id) {
                break;
            }
            let Some(definition) = assigns.get(id) else {
                break;
            };
            current = definition.clone();
        }
        current
    }

    /// C# `DropDeadLambdaAssigns`（3978–4009）。
    fn drop_dead_lambda_assigns(
        body: &[SemanticStatement],
        captured: &HashSet<i32>,
    ) -> Vec<SemanticStatement> {
        let mut current: Vec<SemanticStatement> = body.to_vec();
        for _round in 0..8 {
            let mut read: HashSet<i32> = HashSet::new();
            for statement in &current {
                for expression in Self::reads_of(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        read.insert(*id);
                    }
                }
            }
            let kept: Vec<SemanticStatement> = current
                .iter()
                .filter(|statement| !Self::is_droppable_lambda_assign(statement, &read, captured))
                .cloned()
                .collect();
            if kept.len() == current.len() {
                return kept;
            }
            current = kept;
        }
        current
    }

    /// C# `IsDroppableLambdaAssign`（4011–4033）。
    fn is_droppable_lambda_assign(
        statement: &SemanticStatement,
        read: &HashSet<i32>,
        captured: &HashSet<i32>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return false;
        };
        if captured.contains(id) {
            return false;
        }
        if Self::is_display_class_type(&target.ty) || Self::is_display_class_type(&value.ty) {
            return true;
        }
        !read.contains(id) && !Self::has_lambda_side_effect(value.as_ref())
    }

    /// C# `IsDisplayClassType`（2527–2529）。
    fn is_display_class_type(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if Self::is_display_class_name(Some(&key.name)))
    }

    /// C# `HasLambdaSideEffect`（4035–4053）。
    fn has_lambda_side_effect(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|item| {
                matches!(
                    &item.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                        | SemanticExpressionKind::Lambda { .. }
                ) || matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.starts_with("call."))
            })
    }

    /// C# `ReadsOf`（4055–4096）。
    fn reads_of(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let mut result = SemanticExpressionWalk::all(Some(value));
                if !matches!(&target.kind, SemanticExpressionKind::Local { .. }) {
                    result.extend(SemanticExpressionWalk::all(Some(target)));
                }
                result
            }
            SemanticStatementKind::Expression { value } => SemanticExpressionWalk::all(Some(value)),
            SemanticStatementKind::Return { value: Some(value) } => {
                SemanticExpressionWalk::all(Some(value))
            }
            SemanticStatementKind::Throw { value, .. } => SemanticExpressionWalk::all(Some(value)),
            _ => Vec::new(),
        }
    }

    /// C# `LocalFunctionCall`（750–762）：把直接调用改成局部函数引用 `Name(args)`。
    fn local_function_call(call: &SemanticExpression, name: &str) -> SemanticExpression {
        let SemanticExpressionKind::Call {
            method,
            arguments,
            parameter_types,
            usage_instance,
            ..
        } = &call.kind
        else {
            return call.clone();
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: None,
                display_name: Arc::from(name),
                receiver: None,
                arguments: arguments.clone(),
                dispatch: CallDispatch::LocalFunction,
                parameter_types: parameter_types.clone(),
                structure_return: None,
                inlined_accessor: InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance: usage_instance
                    .clone()
                    .or_else(|| method.clone().filter(|m| m.is_constructed())),
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        }
    }

    /// C# `IsVoidReturn`（2027–2028）。
    fn is_void_return(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty, .. }
            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void")
            || matches!(ty, TypeConstraint::Unknown { .. })
    }

    /// C# `IsEnclosingThis`（2698–2723）：`this`、外层局部、或经单赋值定义追到的这两者。
    fn is_enclosing_this(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        enclosing_locals: &HashSet<i32>,
    ) -> bool {
        let mut current = expression.clone();
        for _depth in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Parameter { index: -1, .. } => return true,
                SemanticExpressionKind::Local { id, .. } if enclosing_locals.contains(id) => {
                    return true;
                }
                SemanticExpressionKind::Local { id, .. } => {
                    let Some(definition) = assignments.get(id) else {
                        return false;
                    };
                    current = (**definition).clone();
                }
                _ => return false,
            }
        }
        false
    }

    /// C# `IsHoistedEnclosingThis`（2872–2894）：状态机里的 `this.__4__this` 就是外层实例。
    fn is_hoisted_enclosing_this(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = expression.clone();
        for _depth in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Field { key, .. } if key.name.contains("4__this") => {
                    return true;
                }
                SemanticExpressionKind::Local { id, .. } => {
                    let Some(definition) = assignments.get(id) else {
                        return false;
                    };
                    current = (**definition).clone();
                }
                _ => return false,
            }
        }
        false
    }

    /// C# `TryDisplayLocal`（2427–2462）：沿单赋值定义（至多 6 跳）追到显示类的分配局部。
    fn try_display_local(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i32> {
        let mut current = expression.clone();
        for _depth in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    // C#：无定义时 definition 为 null，直接返回 false。
                    let definition = assignments.get(id)?;
                    if Self::is_display_class_allocation(definition) {
                        return Some(*id);
                    }
                    current = (**definition).clone();
                }
                SemanticExpressionKind::NewObject { object_type, .. }
                    if Self::is_display_class_name(Some(&object_type.name)) =>
                {
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    /// <summary>
    /// 闭包体给捕获变量赋值：lambda 和外层共享这个变量。字段写表里是「上一次写进去的值」，代进去 lambda 的写就落到了别处，外层读不到
    /// （<c>waiting = false</c> 丢了，<c>while (waiting)</c> 等不到头）。闭包体读外层写过不同值的字段同理，表里那个值不一定是它读到的。
    /// 这种显示类留到能整个标量替换的那一趟，还是不行就保持方法组，至少是对的。
    /// </summary>
    /// C# `WritesCaptureOfUnscalarized`（161–185）。三个 AsyncLocal 以 thread_local 镜像。
    fn writes_capture_of_unscalarized(display_id: i32, closure: &SemanticMethod) -> bool {
        if Self::scalarized_set().is_some_and(|set| set.contains(&display_id)) {
            return false;
        }

        if Self::unscalarized_mutated_displays().is_some_and(|set| set.contains(&display_id)) {
            Self::trace_closure(&format!(
                "同显示类 #{display_id} 有闭包写捕获变量且尚未标量替换，同组闭包一并延后：{}",
                closure.method.name
            ));
            return true;
        }

        let statements: Vec<&SemanticStatement> = closure
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .collect();
        let rewritten = Self::rewritten_captures();
        let mut rewritten_hit = false;
        if let Some(rewritten) = &rewritten
            && !rewritten.is_empty()
        {
            for expression in statements
                .iter()
                .flat_map(|s| SemanticExpressionWalk::all_statement(s))
            {
                if let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &expression.kind
                    && matches!(
                        &receiver.kind,
                        SemanticExpressionKind::Parameter { index: -1, .. }
                    )
                    && rewritten
                        .contains(&(display_id, CompilerGeneratedNames::normalize(&key.name)))
                {
                    rewritten_hit = true;
                    break;
                }
            }
        }
        if statements.iter().any(|s| Self::writes_capture(s)) || rewritten_hit {
            Self::trace_closure(&format!(
                "闭包体写捕获变量或读写过不同值的字段，显示类 #{display_id} 还没标量替换，先不折：{}",
                closure.method.name
            ));
            return true;
        }

        false
    }

    /// C# `WritesCapture`（187–198）。
    fn writes_capture(statement: &SemanticStatement) -> bool {
        if matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
            if matches!(&target.kind, SemanticExpressionKind::Field { .. })
                && Self::is_capture_write(target))
            || Self::by_ref_arguments(statement).iter().any(|argument| {
                matches!(&argument.kind, SemanticExpressionKind::Field { .. })
                    && Self::is_capture_write(argument)
            })
        {
            return true;
        }
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|expression| {
                matches!(expression.kind, SemanticExpressionKind::Lambda { .. })
                    && expression
                        .body_statements()
                        .iter()
                        .any(|inner| Self::writes_capture(inner))
            })
    }

    /// <summary>写到 this 上的字段或它的值类型成员；经引用类型字段写的是那个对象（经 <c>CS$&lt;&gt;8__locals</c> 的除外：那是外层的捕获）。</summary>
    fn is_capture_write(written: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &written.kind
        else {
            return false;
        };
        match &receiver.kind {
            SemanticExpressionKind::Parameter { index: -1, .. } => true,
            SemanticExpressionKind::Field {
                is_static: false, ..
            } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                Self::is_capture_write(receiver)
            }
            SemanticExpressionKind::Field {
                is_static: false,
                key,
                ..
            } if CompilerGeneratedNames::is_hoisted_enclosing_locals(Some(&key.name)) => {
                Self::is_capture_write(receiver)
            }
            _ => false,
        }
    }

    /// <summary>
    /// 内层显示类指向外层的 <c>CS$&lt;&gt;8__locals</c> 字段落到的局部：外层显示类也在这一轮展开（有它自己的捕获表）时，
    /// 那个局部就是外层的显示类局部，随外层一起删。
    /// </summary>
    fn add_nested_display_locals(
        display_id: i32,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        display_locals: &mut HashSet<i32>,
    ) {
        let Some(fields) = captures.get(&display_id) else {
            return;
        };
        for (name, value) in fields.iter() {
            let SemanticExpressionKind::Local { id, .. } = &value.kind else {
                continue;
            };
            if !CompilerGeneratedNames::is_hoisted_enclosing_locals(Some(name))
                || !captures.contains_key(id)
                || !display_locals.insert(*id)
            {
                continue;
            }
            Self::add_nested_display_locals(*id, captures, display_locals);
        }
    }

    /// C# `NextLambdaParameterBase`（3158–3162）与 `MaxLambdaParameterBuckets`（3151）：
    /// 把 lambda 形参整体挪到一段不与任何方法签名重叠、也彼此不重叠的区间（`this` 不动）。
    fn next_lambda_parameter_base() -> i32 {
        const MAX_LAMBDA_PARAMETER_BUCKETS: u32 = 20_000_000;
        static SERIAL: AtomicU32 = AtomicU32::new(0);
        // C# `Interlocked.Increment` 返回递增后的值（首呼为 1）。
        let raw = SERIAL.fetch_add(1, Ordering::SeqCst) + 1;
        1_000 + ((raw % MAX_LAMBDA_PARAMETER_BUCKETS) as i32 + 1) * 100
    }

    /// <summary>收集泛型局部函数签名/体里用到的开放类型形参名（如 <c>T</c>），不足 <paramref name="arity"/> 时补齐默认名。</summary>
    fn collect_local_function_type_parameters(
        body: &SemanticExpression,
        return_type: &TypeConstraint,
        arity: i32,
    ) -> Vec<Arc<str>> {
        fn scan_key(key: &TypeKey, names: &mut Vec<String>) {
            if key.assembly.is_empty()
                && key.namespace.is_empty()
                && key.generic_arguments.is_empty()
                && !key.name.is_empty()
                && !key.name.contains('.')
                && key.name.as_ref() != "__Il2CppFullySharedGenericType"
                && !names.iter().any(|seen| seen.as_str() == key.name.as_ref())
            {
                names.push(key.name.to_string());
            }
            for argument in key.generic_arguments.iter() {
                scan_key(argument, names);
            }
        }

        fn scan_constraint(ty: &TypeConstraint, names: &mut Vec<String>) {
            match ty {
                TypeConstraint::ManagedReference { ty: Some(r), .. } => scan_key(r, names),
                TypeConstraint::ManagedValue { ty, .. } => scan_key(ty, names),
                TypeConstraint::ManagedByRef { ty: Some(b), .. } => scan_key(b, names),
                _ => {}
            }
        }

        let mut names: Vec<String> = Vec::new();
        if let SemanticExpressionKind::Lambda { parameters, .. } = &body.kind {
            for param in parameters.iter() {
                scan_constraint(&param.ty, &mut names);
            }
        }
        scan_constraint(return_type, &mut names);
        for statement in body.body_statements() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                scan_constraint(&expression.ty, &mut names);
                if let SemanticExpressionKind::Call {
                    method: Some(method),
                    ..
                } = &expression.kind
                {
                    for argument in method.generic_arguments.iter() {
                        scan_key(argument, &mut names);
                    }
                }
            }
        }

        while (names.len() as i32) < arity {
            let candidate = if names.is_empty() && arity == 1 {
                "T".to_string()
            } else {
                format!("T{}", names.len() + 1)
            };
            if !names.contains(&candidate) {
                names.push(candidate);
            } else {
                names.push(format!("TArg{}", names.len() + 1));
            }
        }

        names
            .into_iter()
            .take(arity.max(0) as usize)
            .map(Arc::from)
            .collect()
    }

    /// C# `FillMissingCaptures`（4200–4229）。
    fn fill_missing_captures(
        fields: &mut IndexMap<Arc<str>, SemanticExpression>,
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        closure: &SemanticMethod,
    ) {
        if enclosing_values.is_empty() {
            return;
        }
        for name in Self::this_field_names(closure) {
            if Self::try_capture(fields, &name).is_some() {
                continue;
            }
            let Some(captured) = Self::try_enclosing_value(enclosing_values, &name) else {
                continue;
            };
            fields.insert(Arc::from(name.clone()), captured.clone());
            let normalized = CompilerGeneratedNames::normalize(&name);
            if normalized != name {
                fields.insert(Arc::from(normalized), captured);
            }
        }
    }

    /// C# `TryEnclosingValue`（4231–4249）。
    fn try_enclosing_value(
        enclosing_values: &IndexMap<Arc<str>, SemanticExpression>,
        field_name: &str,
    ) -> Option<SemanticExpression> {
        if let Some(value) = enclosing_values.get(field_name) {
            return Some(value.clone());
        }
        let normalized = CompilerGeneratedNames::normalize(field_name);
        if let Some(value) = enclosing_values.get(normalized.as_str()) {
            return Some(value.clone());
        }
        let user = CompilerGeneratedNames::user_capture_name(Some(field_name))?;
        enclosing_values.get(user.as_str()).cloned()
    }

    /// C# `CoalesceDisplayAliases`（4275–4290）：经字段转手的别名并回之后，下一跳才露出来；跳数不超过显示类嵌套层数。
    fn coalesce_display_aliases(method: SemanticMethod) -> SemanticMethod {
        let mut method = method;
        for _round in 0..8 {
            // C# `ReferenceEquals(next, method)`：`None` 即本轮没有改动（块序列与原来相同）。
            let Some(next) = Self::coalesce_display_aliases_once(&method) else {
                break;
            };
            method = next;
        }
        method
    }

    /// C# `CoalesceDisplayAliasesOnce`（4292–4380）。没有改动时返回 `None`，不克隆整份方法。
    fn coalesce_display_aliases_once(method: &SemanticMethod) -> Option<SemanticMethod> {
        let mut allocations: HashSet<i32> = HashSet::new();
        let mut assignments: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if Self::is_display_class_allocation(value) {
                allocations.insert(*id);
            }
            assignments.entry(*id).or_default().push(value.clone());
        }
        if allocations.is_empty() {
            return None;
        }

        let mut aliases: IndexMap<i32, SemanticExpression> = IndexMap::new();
        for (id, values) in &assignments {
            if allocations.contains(id) {
                continue;
            }
            // 同一个分配局部抄进来几次都是同一个别名。
            let sources: Vec<&Arc<SemanticExpression>> = values
                .iter()
                .filter(|value| {
                    matches!(&value.kind, SemanticExpressionKind::Local { id: source_id, .. }
                        if allocations.contains(source_id))
                })
                .collect();
            let mut distinct: Vec<i32> = Vec::new();
            for source in &sources {
                if let SemanticExpressionKind::Local { id: source_id, .. } = &source.kind
                    && !distinct.contains(source_id)
                {
                    distinct.push(*source_id);
                }
            }
            let zero_count = values
                .iter()
                .filter(|value| SemanticConstants::try_int64(value) == Some(0))
                .count();
            if distinct.len() != 1 || values.len() != sources.len() + zero_count {
                continue;
            }
            aliases.insert(*id, (**sources[0]).clone());
        }

        for (id, source) in Self::field_hop_aliases(method, &allocations, &assignments) {
            aliases.entry(id).or_insert(source);
        }

        if aliases.is_empty() {
            return None;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && aliases.contains_key(id)
                {
                    changed = true;
                    continue;
                }
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && let Some(source) = aliases.get(id)
                    {
                        return Arc::new(SemanticExpression {
                            kind: source.kind.clone(),
                            ty: source.ty.clone(),
                            evidence: expression.evidence.clone(),
                        });
                    }
                    expression
                });
                changed |= next != *statement;
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            None
        } else {
            Some(SemanticReachability::keep_reachable(method, &rewritten))
        }
    }

    /// C# `FieldHopAliases`（4388–4462）。
    fn field_hop_aliases(
        method: &SemanticMethod,
        allocations: &HashSet<i32>,
        assignments: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    ) -> IndexMap<i32, SemanticExpression> {
        let mut aliases: IndexMap<i32, SemanticExpression> = IndexMap::new();
        let mut writes: IndexMap<(i32, String), Vec<(i32, i32, Arc<SemanticExpression>)>> =
            IndexMap::new();
        let mut reads: Vec<(i32, i32, i32, i32, String)> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                // `d1.F = d0`（owner 是显示类分配局部）
                if let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &target.kind
                    && let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind
                    && allocations.contains(owner_id)
                {
                    writes
                        .entry((*owner_id, key.name.to_string()))
                        .or_default()
                        .push((block.id, index as i32, value.clone()));
                    continue;
                }
                // `x = d1.F`
                if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        is_static: false,
                    } = &value.kind
                    && let SemanticExpressionKind::Local { id: source_id, .. } = &receiver.kind
                    && allocations.contains(source_id)
                    && !allocations.contains(target_id)
                {
                    reads.push((
                        *target_id,
                        block.id,
                        index as i32,
                        *source_id,
                        key.name.to_string(),
                    ));
                }
            }
        }

        let mut predecessors: Option<(IndexMap<i32, Vec<i32>>, IndexMap<i32, Vec<i32>>)> = None;
        for (local, block_id, index, owner, field) in &reads {
            let nonzero = assignments
                .get(local)
                .map(|values| {
                    values
                        .iter()
                        .filter(|value| SemanticConstants::try_int64(value) != Some(0))
                        .count()
                })
                .unwrap_or(0);
            if nonzero != 1 {
                continue;
            }
            let Some(stored) = writes.get(&(*owner, field.clone())) else {
                continue;
            };
            if stored.len() != 1 {
                continue;
            }
            let SemanticExpressionKind::Local { id: alias_id, .. } = &stored[0].2.kind else {
                continue;
            };
            if !allocations.contains(alias_id) || *alias_id == *owner {
                continue;
            }
            if predecessors.is_none() {
                predecessors = Some(Self::predecessors(method));
            }
            let (normal, exceptional) = predecessors.as_ref().unwrap();
            if Self::written_on_every_path(
                method,
                normal,
                exceptional,
                (stored[0].0, stored[0].1),
                (*block_id, *index),
                *owner,
                *alias_id,
            ) {
                aliases.insert(*local, (*stored[0].2).clone());
            }
        }
        aliases
    }

    /// C# `Predecessors`（4464–4483）。
    fn predecessors(method: &SemanticMethod) -> (IndexMap<i32, Vec<i32>>, IndexMap<i32, Vec<i32>>) {
        let mut normal: IndexMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        let mut exceptional: IndexMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for block in &method.blocks {
            for successor in SemanticReachability::statement_successors(block) {
                if let Some(preds) = normal.get_mut(&successor) {
                    preds.push(block.id);
                }
            }
            for successor in block.exception_successors.iter() {
                if let Some(preds) = exceptional.get_mut(successor) {
                    preds.push(block.id);
                }
            }
        }
        (normal, exceptional)
    }

    /// C# `WrittenOnEveryPath`（4490–4554）。
    #[allow(clippy::too_many_arguments)]
    fn written_on_every_path(
        method: &SemanticMethod,
        normal: &IndexMap<i32, Vec<i32>>,
        exceptional: &IndexMap<i32, Vec<i32>>,
        write: (i32, i32),
        read: (i32, i32),
        owner: i32,
        alias: i32,
    ) -> bool {
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let kills = |statement: &SemanticStatement| -> bool {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. }
                    if *id == owner || *id == alias))
        };
        let run =
            |id: i32, holds: bool, end: i32, blocks: &IndexMap<i32, &SemanticBlock>| -> bool {
                let Some(block) = blocks.get(&id) else {
                    return holds;
                };
                let mut holds = holds;
                let mut index = 0i32;
                while index < end && index >= 0 && (index as usize) < block.statements.len() {
                    if id == write.0 && index == write.1 {
                        holds = true;
                    } else if kills(&block.statements[index as usize]) {
                        holds = false;
                    }
                    index += 1;
                }
                holds
            };

        let mut entry: IndexMap<i32, bool> = IndexMap::new();
        for block in &method.blocks {
            let pred_count = normal.get(&block.id).map_or(0, |v| v.len())
                + exceptional.get(&block.id).map_or(0, |v| v.len());
            entry.insert(
                block.id,
                block.id != method.entry_block_id && pred_count > 0,
            );
        }

        let mut changed = true;
        while changed {
            changed = false;
            for block in &method.blocks {
                if !entry.get(&block.id).copied().unwrap_or(false) {
                    continue;
                }
                let normal_holds = normal
                    .get(&block.id)
                    .map(|preds| {
                        preds.iter().all(|predecessor| {
                            let pred_entry = entry.get(predecessor).copied().unwrap_or(false);
                            if pred_entry || *predecessor == write.0 {
                                run(*predecessor, pred_entry, i32::MAX, &blocks)
                            } else {
                                false
                            }
                        })
                    })
                    .unwrap_or(true);
                let exceptional_holds = exceptional
                    .get(&block.id)
                    .map(|preds| {
                        preds.iter().all(|predecessor| {
                            entry.get(predecessor).copied().unwrap_or(false)
                                && blocks
                                    .get(predecessor)
                                    .is_some_and(|b| !b.statements.iter().any(|s| kills(s)))
                        })
                    })
                    .unwrap_or(true);
                if !(normal_holds && exceptional_holds) {
                    entry.insert(block.id, false);
                    changed = true;
                }
            }
        }

        run(
            read.0,
            entry.get(&read.0).copied().unwrap_or(false),
            read.1,
            &blocks,
        )
    }

    /// C# `ThisFieldNames`（4251–4267）：闭包体里 `this.<field>` 读到的字段名（可重复）。
    fn this_field_names(closure: &SemanticMethod) -> Vec<String> {
        let mut names = Vec::new();
        for statement in closure
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &expression.kind
                    && matches!(
                        &receiver.kind,
                        SemanticExpressionKind::Parameter { index: -1, .. }
                    )
                {
                    names.push(key.name.to_string());
                }
            }
        }
        names
    }
}
