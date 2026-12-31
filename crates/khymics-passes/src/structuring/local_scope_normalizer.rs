//! Port of `Khymics.Decompiler/Structuring/LocalScopeNormalizer.cs` (1397 lines):
//! 决定哪些局部必须提前声明。
//!
//! C# 的局部只在声明所在的那层花括号里活着，而反编译出来的赋值经常落在 <c>if</c> 里、读却在
//! 外面；这种局部只能提前声明。但"用一次就完"的局部占了大多数，把它们一律提到方法开头，
//! 开头就是几十行 <c>default</c>，源码里那句 <c>float t = ...;</c> 反而看不见了。
//!
//! 判据是作用域包含关系：首次赋值所在的块能不能盖住这个局部的其余出现。盖得住就留在原地，
//! 由发射器在首次赋值处写成带类型的声明；盖不住才提。提到的位置是所有出现的最近公共块，
//! 不是一律方法顶——<c>if (ok) { if (c) x = a; else x = b; use(x); }</c> 的 <c>x</c>
//! 声明应落在 <c>ok</c> 那一层。两臂开头都是给它赋值时写成 <c>T x;</c>，不必 <c>default</c>。
//! <c>out</c> 实参是一次写入，算赋值——C# 允许 <c>M(out float enter)</c> 当声明点。
//!
//! NOTE(port): C# `StructuredDefiniteAssignment.Unproven`（Structuring/StructuredDefiniteAssignment.cs，
//! 尚未在 Rust 侧落地）以精确桩 `definite_assignment_unproven` 代替：返回空集且 `supported=false`
//! （保守：`WrittenBeforeEveryRead` 恒假、`ReleaseDefaultDeclarations` 整份不动、`InitializeUnprovenDeclarations`
//! 不改写）。待该文件落地后替换为真实调用。
//! NOTE(port): C# `LocalFunctionPlacement.Captures`（Structuring/LocalFunctionPlacement.cs，
//! 尚未在 Rust 侧落地）以精确桩 `local_function_captures` 代替（返回空映射，局部函数捕获登记为空）。
//! NOTE(port): C# `CSharpSymbolNames.DefinedLocals`（Emit/CSharpSymbolNames.cs，尚未在 Rust 侧落地为
//! 共享模块）按 structured_undefined_reads.rs 已内联的等价面 `defined_locals` 私有移植；
//! 其中 `NestedLambdaBodies.Of` 按核心 `Lambda.structured_body` 递归收集结构化体。
//! NOTE(port): C# 用引用身份（`ReferenceEquals`）判「没改过」；Rust 值语义下以结构相等表达
//! （与 structured_entry_tested_do_while_pass 等已 port 趟同口径），`WithoutPlaceholders` 的
//! 「返回原对象」以回克隆原语句表达。
//! NOTE(port): C# `InitializePlaceholders` 的占位集合带 `ReferenceEqualityComparer.Instance`（按语句
//! 对象身份），Rust 侧以 `HashSet<SemanticStatement>` 值相等表达：内容完全相同的另一句赋值会被一并改写。
//! NOTE(port): `Normalize`/`NormalizeFinal` 的入参是 C# `StructuredStatement.Block`；Rust 侧以
//! `&StructuredStatement`（块变体）表达，返回值恒为块。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, CallDispatch, ConstValue, SemanticAbi, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionWalk as CoreWalk, SemanticLocalRenumbering,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_def_use::SemanticDefUse;

use super::local_function_placement::{LocalFunctionCaptures, LocalFunctionPlacement};
use super::structured_ast::{CatchClause, StructuredStatement, StructuringFallback};
use super::structured_continuation::StructuredContinuation;
use super::structured_definite_assignment::StructuredDefiniteAssignment;
use super::structured_expression_walk::StructuredExpressionWalk as TreeWalk;
use super::structured_liveness::StructuredLiveness;
use super::structured_statement_factory::StructuredStatementFactory;

// NOTE(port): C# `LocalFunctionCaptures` 记录现由 local_function_placement.rs 提供
// （P3-10 落地后回接），本文件不再自带同名定义。

/// C# `LocalScopeNormalizer`（internal static class）：`Normalize` / `NormalizeFinal` / `WrittenLocals`。
pub struct LocalScopeNormalizer;

impl LocalScopeNormalizer {
    /// C# `Normalize(body, fallback, localBucket = 0)`。
    pub fn normalize(
        body: &StructuredStatement,
        fallback: StructuringFallback,
        local_bucket: i32,
    ) -> StructuredStatement {
        let mut scan = Scan::new(local_bucket, false, None);
        scan.visit_block(body, -1, -1);
        // goto 能跳过声明，但那只要求「跨标签使用」的局部提前声明。
        // 整份 SSA 活集都抬到方法顶，开头就是几十行 default，源码里的
        // `float t = ...` 反而看不见。Dispatcher 同样按标签区域判，不整表提升。
        let _ = fallback;
        let written = Self::written_locals(body);
        let captured_locals = StructuredLiveness::collect_captured(body);
        let mut insertions: HashMap<i32, Vec<(i32, SemanticExpression)>> = HashMap::new();
        for tracked in scan.locals.values() {
            let local_id = local_id_of(&tracked.local).unwrap_or(i32::MIN);
            if scan.is_catch_local(local_id)
                || (!scan.needs_hoist(tracked) && !scan.spans_labeled_regions(tracked))
            {
                continue;
            }

            // 整个体里没有任何一处写它的局部（没有整值赋值 / out 实参，也没有经它的字段写、按地址写、按引用交出去）：
            // 它的读由发射器写成「未定义局部值」，那是缺陷标记。在这里补一句 default 它就算「有定义」，发射成 `float x = 0f;`，
            // 读到的 0 和真算出来的值再也分不出——前面哪一趟把定义弄丢了（帧上一格的写被删、读被提成局部）都悄悄变成 0。
            if !written.contains(&local_id) {
                continue;
            }

            let mut point = scan.insertion_point(tracked);
            // 插入点在循环里、那里有对它的写、从插入点起又证不出每次读之前都写过：值是绕回边带进来的，
            // 循环体里的 default 每圈都会把它冲掉——同 NormalizeFinal，声明挪到最外层那个循环之前。
            // 但被 lambda / 局部函数捕获的循环内变量绝不可提到循环外（C# 5+ 每轮独立闭包实例语义）！
            if scan.in_loop(point.0)
                && !captured_locals.contains(&local_id)
                && tracked
                    .occurrences
                    .iter()
                    .any(|occurrence| occurrence.is_assignment)
                && !scan.written_before_every_read(point, local_id)
            {
                point = scan.outside_loops(point);
            }

            add_insertion(&mut insertions, point.0, point.1, tracked.local.clone());
        }

        Self::apply(body, &insertions)
    }

    /// C# `NormalizeFinal(body, localBucket = 0, sink = true)`。
    /// 结构化的最后一步：`Normalize` 之后还有几十趟 resugaring，共享尾巴的复制、
    /// skip-goto 反转、foreach / using 收拢都会把局部的首次赋值挪进更深的块，或把读挪到它前面。
    /// 发射器在首次赋值处写声明，这时就成了 CS0103。这里按最终的树再核对一遍，只补仍然不成立的声明：
    /// 首次出现不是赋值、首次赋值的块盖不住其余出现，或者（方法里有 goto 时）它能被 goto 跳过。
    /// 声明本来就成立的局部（包括 `Normalize` 已经放到方法顶的）原样不动。
    pub fn normalize_final(
        body: &StructuredStatement,
        local_bucket: i32,
        sink: bool,
    ) -> StructuredStatement {
        let captured_by_lambda = local_function_captures(body);
        let captured_locals = StructuredLiveness::collect_captured(body);
        let mut scan = Scan::new(local_bucket, true, Some(captured_by_lambda));
        scan.visit_block(body, -1, -1);
        scan.adopt_orphans();
        let labeled = scan.has_labels() && scan.has_jumps();
        let defined = defined_locals(body);
        let mut insertions: HashMap<i32, Vec<(i32, SemanticExpression)>> = HashMap::new();
        for tracked in scan.locals.values() {
            let local_id = local_id_of(&tracked.local).unwrap_or(i32::MIN);
            // 从没赋过值的局部，发射器写成「未定义局部值」占位：那是缺陷标记，不补成 default 掩盖掉。
            if scan.is_catch_local(local_id)
                || scan.is_head_declared(local_id)
                || !defined.contains(&local_id)
            {
                continue;
            }

            if !scan.needs_hoist(tracked) && !scan.can_skip_first_assignment(tracked) {
                continue;
            }

            if labeled && !captured_locals.contains(&local_id) {
                add_insertion(&mut insertions, 0, 0, tracked.local.clone());
                continue;
            }

            let insertion = scan.insertion_point(tracked);
            // 被 lambda / 局部函数捕获的循环内变量绝不可提到循环外（C# 5+ 每轮独立闭包实例语义）！
            let (block, index) = if captured_locals.contains(&local_id) {
                insertion
            } else {
                scan.outside_loops(insertion)
            };
            add_insertion(&mut insertions, block, index, tracked.local.clone());
        }

        let declared = Self::apply(body, &insertions);
        if labeled {
            return declared;
        }

        let released =
            Self::initialize_unproven_declarations(&Self::release_default_declarations(&declared));
        // goto 都消掉了：早先为它们提到方法顶、又证明了读不到的声明不再需要待在那里，按最终的树再放一次，`for (i = 0; …)` 也才写得成 `for (int i = 0; …)`。
        // 但外层分配、循环内被闭包捕获的共享变量作用域锚点（`x = Uninitialized()`）绝不可剥离下沉到循环体内！
        if sink {
            let sunk = Self::without_placeholders(&released, &captured_locals);
            if sunk != released {
                return Self::normalize_final(&sunk, local_bucket, false);
            }
        }
        released
    }

    /// C# `WrittenLocals(body)`：体里被写过的局部：发射器认的定义（整值赋值、out 实参、foreach / using / catch 头），加上只算「可能定义」的那些
    /// （值类型局部的字段写、按地址写、按引用交出去——<c>T t = default; t.x = …;</c> 的 default 是该补的）。
    pub fn written_locals(body: &StructuredStatement) -> HashSet<i32> {
        let mut written = defined_locals(body);
        let mut semantics: Vec<&SemanticStatement> = Vec::new();
        collect_semantic_refs(body, &mut semantics);
        let headers = Self::headers(body);
        let defined = SemanticDefUse::possibly_defined(semantics.into_iter(), headers.iter());
        written.extend(defined);
        written
    }

    /// C# `WrittenLocals` 里的静态 `Headers` 枚举。
    fn headers(statement: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().flat_map(Self::headers).collect()
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let mut output = vec![condition.clone()];
                output.extend(Self::headers(then));
                if let Some(otherwise) = otherwise {
                    output.extend(Self::headers(otherwise));
                }
                output
            }
            StructuredStatement::While {
                condition, body, ..
            }
            | StructuredStatement::DoWhile {
                condition, body, ..
            }
            | StructuredStatement::For {
                condition, body, ..
            } => {
                let mut output = vec![condition.clone()];
                output.extend(Self::headers(body));
                output
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                let mut output = vec![collection.clone()];
                output.extend(Self::headers(body));
                output
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                let mut output = vec![initializer.clone()];
                output.extend(Self::headers(body));
                output
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                let mut output = vec![selector.clone()];
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = case {
                        output.extend(Self::headers(body));
                    }
                }
                output.extend(Self::headers(default));
                output
            }
            StructuredStatement::Try { body, handler, .. } => {
                let StructuredStatement::Try {
                    catches, finally, ..
                } = statement
                else {
                    return Vec::new();
                };
                let mut output = Self::headers(body);
                output.extend(Self::headers(handler));
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        if let Some(filter) = &clause.filter {
                            output.push(filter.clone());
                        }
                        output.extend(Self::headers(&clause.body));
                    }
                }
                if let Some(fin) = finally {
                    output.extend(Self::headers(fin));
                }
                output
            }
            _ => Vec::new(),
        }
    }

    /// 去掉各层块里的 <c>x = Uninitialized()</c>（保留外层分配、内层循环闭包捕获的共享作用域锚点）；没有时返回原对象。
    fn without_placeholders(
        body: &StructuredStatement,
        captured_locals: &HashSet<i32>,
    ) -> StructuredStatement {
        let statements = block_statements(body);
        let mut kept: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut changed = false;
        for (i, statement) in statements.iter().enumerate() {
            if let Some(target_id) = uninitialized_local_target(statement)
                && !(captured_locals.contains(&target_id)
                    && Self::is_captured_in_later_loop(statements, i + 1, target_id))
            {
                changed = true;
                continue;
            }

            let inner = match statement {
                StructuredStatement::Block { .. } => {
                    Self::without_placeholders(statement, captured_locals)
                }
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => Self::same(
                    statement,
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(Self::without_placeholders(then, captured_locals)),
                        otherwise: otherwise.as_ref().map(|otherwise| {
                            Box::new(Self::without_placeholders(otherwise, captured_locals))
                        }),
                        evidence: evidence.clone(),
                    },
                ),
                StructuredStatement::While {
                    condition,
                    body: loop_body,
                    evidence,
                } => Self::same(
                    statement,
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(Self::without_placeholders(loop_body, captured_locals)),
                        evidence: evidence.clone(),
                    },
                ),
                StructuredStatement::DoWhile {
                    body: loop_body,
                    condition,
                    evidence,
                } => Self::same(
                    statement,
                    StructuredStatement::DoWhile {
                        body: Box::new(Self::without_placeholders(loop_body, captured_locals)),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    },
                ),
                StructuredStatement::For {
                    initializer,
                    condition,
                    iterator,
                    body: loop_body,
                    evidence,
                    extra_initializers,
                    extra_iterators,
                } => Self::same(
                    statement,
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        body: Box::new(Self::without_placeholders(loop_body, captured_locals)),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
                    },
                ),
                StructuredStatement::ForEach {
                    item,
                    collection,
                    body: loop_body,
                    evidence,
                    typed_item,
                } => Self::same(
                    statement,
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(Self::without_placeholders(loop_body, captured_locals)),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    },
                ),
                StructuredStatement::Using {
                    resource,
                    initializer,
                    body: loop_body,
                    evidence,
                    is_lock,
                } => Self::same(
                    statement,
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(Self::without_placeholders(loop_body, captured_locals)),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    },
                ),
                StructuredStatement::Switch {
                    selector,
                    cases,
                    default,
                    evidence,
                } => Self::same(
                    statement,
                    StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(
                            cases
                                .iter()
                                .map(|case| match case {
                                    StructuredStatement::SwitchCase {
                                        matches,
                                        body: case_body,
                                        evidence: case_evidence,
                                        includes_default,
                                    } => StructuredStatement::SwitchCase {
                                        matches: matches.clone(),
                                        body: Box::new(Self::without_placeholders(
                                            case_body,
                                            captured_locals,
                                        )),
                                        evidence: case_evidence.clone(),
                                        includes_default: *includes_default,
                                    },
                                    other => other.clone(),
                                })
                                .collect::<Vec<_>>(),
                        ),
                        default: Box::new(Self::without_placeholders(default, captured_locals)),
                        evidence: evidence.clone(),
                    },
                ),
                StructuredStatement::Try {
                    body: try_body,
                    handler,
                    evidence,
                    exception,
                    catch_type,
                    is_finally,
                    catches,
                    finally,
                    is_fault,
                } => Self::same(
                    statement,
                    StructuredStatement::Try {
                        body: Box::new(Self::without_placeholders(try_body, captured_locals)),
                        handler: Box::new(Self::without_placeholders(handler, captured_locals)),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: if catches.is_empty() {
                            catches.clone()
                        } else {
                            Arc::from(
                                catches
                                    .iter()
                                    .map(|clause| CatchClause {
                                        body: Box::new(Self::without_placeholders(
                                            &clause.body,
                                            captured_locals,
                                        )),
                                        evidence: clause.evidence.clone(),
                                        exception: clause.exception.clone(),
                                        catch_type: clause.catch_type.clone(),
                                        filter: clause.filter.clone(),
                                    })
                                    .collect::<Vec<_>>(),
                            )
                        },
                        finally: finally
                            .as_ref()
                            .map(|fin| Box::new(Self::without_placeholders(fin, captured_locals))),
                        is_fault: *is_fault,
                    },
                ),
                _ => statement.clone(),
            };
            changed |= inner != *statement;
            kept.push(inner);
        }

        if changed {
            StructuredStatementFactory::block(kept)
        } else {
            body.clone()
        }
    }

    fn is_captured_in_later_loop(
        statements: &[StructuredStatement],
        start_index: usize,
        local_id: i32,
    ) -> bool {
        for statement in statements.iter().skip(start_index) {
            if Self::contains_loop_capturing(statement, local_id, false) {
                return true;
            }
        }
        false
    }

    fn contains_loop_capturing(
        statement: &StructuredStatement,
        local_id: i32,
        in_loop: bool,
    ) -> bool {
        if in_loop
            && TreeWalk::all(statement).iter().any(|expression| {
                matches!(expression.kind, SemanticExpressionKind::Lambda { .. })
                    && CoreWalk::all(Some(expression)).iter().any(|inner| {
                        matches!(&inner.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    })
            })
        {
            return true;
        }

        match statement {
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::contains_loop_capturing(item, local_id, in_loop)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_loop_capturing(then, local_id, in_loop)
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::contains_loop_capturing(otherwise, local_id, in_loop)
                    })
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. } => {
                Self::contains_loop_capturing(body, local_id, true)
            }
            StructuredStatement::Using { body, .. } => {
                Self::contains_loop_capturing(body, local_id, in_loop)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|case| match case {
                    StructuredStatement::SwitchCase { body, .. } => {
                        Self::contains_loop_capturing(body, local_id, in_loop)
                    }
                    _ => false,
                }) || Self::contains_loop_capturing(default, local_id, in_loop)
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::contains_loop_capturing(body, local_id, in_loop)
                    || Self::contains_loop_capturing(handler, local_id, in_loop)
                    || (!catches.is_empty()
                        && catches.iter().any(|clause| {
                            Self::contains_loop_capturing(&clause.body, local_id, in_loop)
                        }))
                    || finally
                        .as_ref()
                        .is_some_and(|fin| Self::contains_loop_capturing(fin, local_id, in_loop))
            }
            _ => false,
        }
    }

    /// 记录的 with 总给新对象：内容没变（用 Dump 比太贵，比各子块引用）时还回原对象。
    /// NOTE(port): C# `StructuredEntryTestedDoWhilePass.Children` 在 Rust 侧为本文件私有
    /// `children_of`（同 C# 958–992 原式），序列相等以值相等表达。
    fn same(original: &StructuredStatement, rewritten: StructuredStatement) -> StructuredStatement {
        if children_of_refs(original) == children_of_refs(&rewritten) {
            original.clone()
        } else {
            rewritten
        }
    }

    /// 首次出现就是 <c>x = default</c> 的局部（作用域提升补的声明——两臂都赋值、汇合后才读的局部大多是这种——或 lowering 的清零）
    /// 先当成不带初值的声明，交给 `InitializeUnprovenDeclarations` 按 C# 明确赋值判：每次读之前每条路径都写过时
    /// 这个 default 读不到，写成 <c>T x;</c>；证不出的照旧 <c>= default</c>。只改块里的语句：for 的初始化句不动（<c>for (T i; …)</c> 不合法）。
    fn release_default_declarations(body: &StructuredStatement) -> StructuredStatement {
        let mut first: HashMap<i32, Option<SemanticStatement>> = HashMap::new();
        collect_first_occurrences(body, &mut first, true);
        let mut declarations: HashMap<i32, SemanticStatement> = HashMap::new();
        for (id, assign) in first.iter() {
            if let Some(assign) = assign
                && is_runtime_intrinsic_named(assign, "Default")
            {
                declarations.insert(*id, assign.clone());
            }
        }
        if declarations.is_empty() {
            return body.clone();
        }

        // 证不出的那些随后由 InitializeUnprovenDeclarations 改回 default；判不了的结构（返回空不等于都证得）整份不动。
        let released = Self::initialize_placeholders_block(
            body,
            &declarations.values().cloned().collect(),
            "Uninitialized",
        );
        let candidate_ids: HashSet<i32> = declarations.keys().copied().collect();
        let (_unproven, supported) = definite_assignment_unproven(&released, &candidate_ids, None);
        if supported { released } else { body.clone() }
    }

    /// <c>x = Uninitialized()</c>（φ 占位）在首次出现处发射成不带初值的 <c>T x;</c>，C# 要求每次读之前每条路径都赋过值。
    /// 这种局部的首个占位改成 <c>default</c>（`StructuredDefiniteAssignment`）。占位处的值本来就无意义、
    /// 首次出现之前它也还没有值，写 default 不动语义。方法里有标签时声明已按上面的规则提到方法顶并写 default。
    fn initialize_unproven_declarations(body: &StructuredStatement) -> StructuredStatement {
        let mut first: HashMap<i32, Option<SemanticStatement>> = HashMap::new();
        collect_first_occurrences(body, &mut first, false);
        let candidates: HashSet<i32> = first
            .iter()
            .filter(|(_, value)| value.is_some())
            .map(|(id, _)| *id)
            .collect();
        if candidates.is_empty() {
            return body.clone();
        }

        let (unproven, _supported) = definite_assignment_unproven(body, &candidates, None);
        if unproven.is_empty() {
            return body.clone();
        }

        let placeholders: HashSet<SemanticStatement> = unproven
            .iter()
            .filter_map(|id| first.get(id).and_then(|value| value.clone()))
            .collect();
        Self::initialize_placeholders_block(body, &placeholders, "Default")
    }

    fn initialize_placeholders_block(
        block: &StructuredStatement,
        placeholders: &HashSet<SemanticStatement>,
        value: &str,
    ) -> StructuredStatement {
        StructuredStatementFactory::block(
            block_statements(block)
                .iter()
                .map(|statement| Self::initialize_placeholders(statement, placeholders, value)),
        )
    }

    fn initialize_placeholders(
        statement: &StructuredStatement,
        placeholders: &HashSet<SemanticStatement>,
        value: &str,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence: semantic_evidence,
            } if placeholders.contains(semantic) => {
                let SemanticStatementKind::Assign {
                    target,
                    value: old_value,
                } = &semantic.kind
                else {
                    return statement.clone();
                };
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(runtime_intrinsic(
                                value,
                                target.ty.clone(),
                                old_value.evidence.clone(),
                            )),
                        },
                        evidence: semantic.evidence.clone(),
                    },
                    evidence: semantic_evidence.clone(),
                }
            }
            StructuredStatement::Block { .. } => {
                Self::initialize_placeholders_block(statement, placeholders, value)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::initialize_placeholders(then, placeholders, value)),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::initialize_placeholders(
                        otherwise,
                        placeholders,
                        value,
                    ))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body: loop_body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::initialize_placeholders(
                    loop_body,
                    placeholders,
                    value,
                )),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body: loop_body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::initialize_placeholders(
                    loop_body,
                    placeholders,
                    value,
                )),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body: loop_body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::initialize_placeholders(
                    loop_body,
                    placeholders,
                    value,
                )),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body: loop_body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::initialize_placeholders(
                    loop_body,
                    placeholders,
                    value,
                )),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body: loop_body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::initialize_placeholders(
                    loop_body,
                    placeholders,
                    value,
                )),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| match case {
                            StructuredStatement::SwitchCase {
                                matches,
                                body: case_body,
                                evidence: case_evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::initialize_placeholders(
                                    case_body,
                                    placeholders,
                                    value,
                                )),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::initialize_placeholders(default, placeholders, value)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try {
                body: try_body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::initialize_placeholders(try_body, placeholders, value)),
                handler: Box::new(Self::initialize_placeholders(handler, placeholders, value)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| CatchClause {
                                body: Box::new(Self::initialize_placeholders(
                                    &clause.body,
                                    placeholders,
                                    value,
                                )),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::initialize_placeholders(fin, placeholders, value))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn apply(
        body: &StructuredStatement,
        insertions: &HashMap<i32, Vec<(i32, SemanticExpression)>>,
    ) -> StructuredStatement {
        if insertions.is_empty() {
            return body.clone();
        }

        let mut next_id: i32 = 0;
        Self::rewrite_block(body, insertions, &mut next_id)
    }

    fn rewrite_block(
        block: &StructuredStatement,
        insertions: &HashMap<i32, Vec<(i32, SemanticExpression)>>,
        next_id: &mut i32,
    ) -> StructuredStatement {
        if !matches!(block, StructuredStatement::Block { .. }) {
            // C# 入参恒为 Block；非块体（Rust 侧不应出现）原样返回。
            return Self::rewrite_statement(block, insertions, next_id);
        }
        let id = *next_id;
        *next_id += 1;
        let mut statements: Vec<StructuredStatement> = block_statements(block)
            .iter()
            .map(|statement| Self::rewrite_statement(statement, insertions, next_id))
            .collect();

        if let Some(items) = insertions.get(&id) {
            // 按插入下标分组、从大到小插入（C# GroupBy + OrderByDescending）。
            let mut groups: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
            for (index, local) in items {
                groups.entry(*index).or_default().push(local.clone());
            }
            let mut keys: Vec<i32> = groups.keys().copied().collect();
            keys.sort_unstable_by(|a, b| b.cmp(a));
            for key in keys {
                let host = if key >= 0 && (key as usize) < statements.len() {
                    Some(statements[key as usize].clone())
                } else {
                    None
                };
                let mut group = groups.remove(&key).unwrap_or_default();
                group.sort_by_key(|local| local_id_of(local).unwrap_or(i32::MIN));
                let declarations: Vec<StructuredStatement> = group
                    .iter()
                    .map(|local| {
                        let local_id = local_id_of(local).unwrap_or(i32::MIN);
                        let uninitialized = matches!(&host, Some(StructuredStatement::If { .. }))
                            && Self::both_arms_assign_without_prior_read(
                                host.as_ref().expect("host is If"),
                                local_id,
                            );
                        declare(local, uninitialized)
                    })
                    .collect();
                let at = key.clamp(0, statements.len() as i32) as usize;
                for (offset, declaration) in declarations.into_iter().enumerate() {
                    statements.insert(at + offset, declaration);
                }
            }
        }

        StructuredStatementFactory::block(statements)
    }

    fn rewrite_statement(
        statement: &StructuredStatement,
        insertions: &HashMap<i32, Vec<(i32, SemanticExpression)>>,
        next_id: &mut i32,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => {
                Self::rewrite_block(statement, insertions, next_id)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, insertions, next_id)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise, insertions, next_id))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body: loop_body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(loop_body, insertions, next_id)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body: loop_body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(loop_body, insertions, next_id)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body: loop_body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::rewrite_block(loop_body, insertions, next_id)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| match case {
                            StructuredStatement::SwitchCase {
                                matches,
                                body: case_body,
                                evidence: case_evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(case_body, insertions, next_id)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, insertions, next_id)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try {
                body: try_body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => {
                let rewritten_body = Self::rewrite_block(try_body, insertions, next_id);
                let rewritten_handler = Self::rewrite_block(handler, insertions, next_id);
                let rewritten_catches = if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| CatchClause {
                                body: Box::new(Self::rewrite_block(
                                    &clause.body,
                                    insertions,
                                    next_id,
                                )),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                };
                StructuredStatement::Try {
                    body: Box::new(rewritten_body),
                    handler: Box::new(rewritten_handler),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: rewritten_catches,
                    finally: finally
                        .as_ref()
                        .map(|fin| Box::new(Self::rewrite_block(fin, insertions, next_id))),
                    is_fault: *is_fault,
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body: loop_body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::rewrite_block(loop_body, insertions, next_id)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body: loop_body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::rewrite_block(loop_body, insertions, next_id)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            _ => statement.clone(),
        }
    }

    /// C# 明确赋值：两臂都在读之前写过，声明就可以是 <c>T x;</c>。
    fn both_arms_assign_without_prior_read(
        conditional: &StructuredStatement,
        local_id: i32,
    ) -> bool {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            ..
        } = conditional
        else {
            return false;
        };
        !reads_local_expression(condition, local_id)
            && Self::walk_assign(then, local_id) == AssignScan::Assigned
            && Self::walk_assign(otherwise, local_id) == AssignScan::Assigned
    }

    fn walk_assign(block: &StructuredStatement, local_id: i32) -> AssignScan {
        for statement in unwrap_statements(block_statements(block)) {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }
            let step = Self::step_assign(statement, local_id);
            if matches!(step, AssignScan::Assigned | AssignScan::ReadFirst) {
                return step;
            }
        }
        AssignScan::Neutral
    }

    fn step_assign(statement: &StructuredStatement, local_id: i32) -> AssignScan {
        match statement {
            StructuredStatement::Block { .. } => Self::walk_assign(statement, local_id),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                if reads_local_expression(condition, local_id) {
                    return AssignScan::ReadFirst;
                }
                let then_scan = Self::walk_assign(then, local_id);
                if then_scan == AssignScan::ReadFirst {
                    return AssignScan::ReadFirst;
                }
                let Some(otherwise) = otherwise else {
                    return AssignScan::Neutral;
                };
                let missed = Self::walk_assign(otherwise, local_id);
                if missed == AssignScan::ReadFirst {
                    AssignScan::ReadFirst
                } else if then_scan == AssignScan::Assigned && missed == AssignScan::Assigned {
                    AssignScan::Assigned
                } else {
                    AssignScan::Neutral
                }
            }
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if local_id_of_arc(target) == Some(local_id) => {
                if reads_local_expression(value, local_id) {
                    AssignScan::ReadFirst
                } else {
                    AssignScan::Assigned
                }
            }
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                if reads_local_statement(semantic, local_id) {
                    AssignScan::ReadFirst
                } else {
                    AssignScan::Neutral
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                if reads_local_expression(condition, local_id)
                    || Self::walk_assign(body, local_id) != AssignScan::Neutral
                {
                    AssignScan::ReadFirst
                } else {
                    AssignScan::Neutral
                }
            }
            StructuredStatement::DoWhile {
                condition, body, ..
            } => {
                if reads_local_expression(condition, local_id)
                    || Self::walk_assign(body, local_id) != AssignScan::Neutral
                {
                    AssignScan::ReadFirst
                } else {
                    AssignScan::Neutral
                }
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
                if reads_local_statement(initializer, local_id)
                    || (!extra_initializers.is_empty()
                        && extra_initializers
                            .iter()
                            .any(|extra| reads_local_statement(extra, local_id)))
                    || reads_local_expression(condition, local_id)
                    || reads_local_statement(iterator, local_id)
                    || (!extra_iterators.is_empty()
                        && extra_iterators
                            .iter()
                            .any(|extra| reads_local_statement(extra, local_id)))
                    || Self::walk_assign(body, local_id) != AssignScan::Neutral
                {
                    AssignScan::ReadFirst
                } else {
                    AssignScan::Neutral
                }
            }
            _ => {
                if mentions_local(statement, local_id) {
                    AssignScan::ReadFirst
                } else {
                    AssignScan::Neutral
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssignScan {
    Neutral,
    Assigned,
    ReadFirst,
}

/// 一次出现：在哪个块的第几条语句，是赋值还是读，落在第几个标签区域，是全文第几条语句。
#[derive(Clone, Copy, Debug)]
struct Occurrence {
    block: i32,
    index: i32,
    is_assignment: bool,
    region: i32,
    order: i32,
}

#[derive(Clone, Debug)]
struct Tracked {
    local: SemanticExpression,
    occurrences: Vec<Occurrence>,
}

/// C# `Scan`：登记每个局部出现过的块 / 下标 / 区域 / 顺序，并回答盖没盖住、插入点在哪。
struct Scan<'a> {
    local_bucket: i32,
    skip_abi_placeholders: bool,
    local_functions: Option<HashMap<String, LocalFunctionCaptures>>,
    /// 每个块的父块，以及它挂在父块第几条语句下。
    blocks: Vec<(i32, i32)>,
    region: i32,
    /// 按文本顺序给语句编号；goto 和标签各记下自己的号。
    order: i32,
    gotos: Vec<(i32, String)>,
    labels: HashMap<String, i32>,
    locals: HashMap<i32, Tracked>,
    /// 别的编号段里的局部；只有外层方法体把语句级直接赋过值的那些收养过来。
    foreign: HashMap<i32, Tracked>,
    directly_assigned: HashSet<i32>,
    catch_locals: HashSet<i32>,
    /// foreach 的循环变量、using 的资源：由语句头自己声明，不能再提。
    head_declared: HashSet<i32>,
    /// 循环体（含 dispatcher 各段）的块编号。
    loop_bodies: HashSet<i32>,
    /// 按块号存的块本身（`WrittenBeforeEveryRead` 要看块里的语句）。
    nodes: Vec<&'a StructuredStatement>,
}

impl<'a> Scan<'a> {
    fn new(
        local_bucket: i32,
        skip_abi_placeholders: bool,
        local_functions: Option<HashMap<String, LocalFunctionCaptures>>,
    ) -> Self {
        Self {
            local_bucket,
            skip_abi_placeholders,
            local_functions,
            blocks: Vec::new(),
            region: 0,
            order: 0,
            gotos: Vec::new(),
            labels: HashMap::new(),
            locals: HashMap::new(),
            foreign: HashMap::new(),
            directly_assigned: HashSet::new(),
            catch_locals: HashSet::new(),
            head_declared: HashSet::new(),
            loop_bodies: HashSet::new(),
            nodes: Vec::new(),
        }
    }

    /// 只登记本方法体自己编号段里的局部。lambda 块图里的局部在图自己结构化时声明；
    /// 图里读到的外层局部（捕获）在外层声明，图这边不能再给它安排一次 <c>default</c>。
    fn owns(&self, local: &SemanticExpression) -> bool {
        local_id_of(local)
            .is_some_and(|id| SemanticLocalRenumbering::bucket(id) == self.local_bucket)
    }

    /// 外层方法体（第 0 段）里语句级直接赋值的别段局部：lambda 块图的语句被并进了外层，局部还带着块图的编号。
    /// 外层没有更外的作用域，它不可能是捕获；发射器本来就在外层按首次赋值声明它，这里一并核对。
    fn adopt_orphans(&mut self) {
        if self.local_bucket != 0 {
            return;
        }
        let foreign: Vec<(i32, Tracked)> = self
            .foreign
            .iter()
            .filter(|(id, _)| self.directly_assigned.contains(*id))
            .map(|(id, tracked)| (*id, tracked.clone()))
            .collect();
        // NOTE(port): C# `Locals[id] = tracked` 在 _foreign 里原样保留镜像；Rust 侧同样双写。
        for (id, tracked) in foreign {
            self.locals.insert(id, tracked);
        }
    }

    fn is_catch_local(&self, id: i32) -> bool {
        self.catch_locals.contains(&id)
    }

    fn is_head_declared(&self, id: i32) -> bool {
        self.head_declared.contains(&id)
    }

    fn has_labels(&self) -> bool {
        self.region > 0
    }

    /// 有 goto（光有标签、没人跳过去不算：goto 消掉之后标签可能还留着，发射时才丢）。
    fn has_jumps(&self) -> bool {
        !self.gotos.is_empty()
    }

    /// 首次赋值能被 goto 跳过，而跳到的标签之后还读它：文本上在首次赋值之前的某条 goto
    /// 跳到它之后的标签，标签之后又有一次读。首次赋值盖得住其余出现时，只有这种读可能拿不到值
    /// （C# 判 CS0165）。在首次赋值之后的 goto 要么重走一遍它，要么本来就在它之后执行。
    fn can_skip_first_assignment(&self, tracked: &Tracked) -> bool {
        let Some(first) = tracked.occurrences.first().copied() else {
            return false;
        };
        let last_read = tracked
            .occurrences
            .iter()
            .filter(|occurrence| !occurrence.is_assignment)
            .map(|occurrence| occurrence.order)
            .max()
            .unwrap_or(-1);
        self.gotos.iter().any(|(jump_order, target)| {
            *jump_order < first.order
                && self
                    .labels
                    .get(target)
                    .is_some_and(|label| *label > first.order && last_read > *label)
        })
    }

    /// 块在某个循环体（或其内层）里。
    fn in_loop(&self, mut block: i32) -> bool {
        while block >= 0 {
            if self.loop_bodies.contains(&block) {
                return true;
            }
            block = self.blocks[block as usize].0;
        }
        false
    }

    /// 从插入点往后，块里每次读这个局部之前每条路径都写过（C# 明确赋值的保守近似）：那它不带上一圈的值，
    /// 声明留在循环里也一样。块里跳到外层循环 / switch 的 break、continue 按离开这一圈算（包一层 while (true) 再判）；
    /// 判不了的结构（goto、标签）当作证不出。
    fn written_before_every_read(&self, point: (i32, i32), local_id: i32) -> bool {
        let block = self.nodes[point.0 as usize];
        let evidence = block.evidence().clone();
        let skipped: Vec<StructuredStatement> = block_statements(block)
            .iter()
            .skip(point.1.max(0) as usize)
            .cloned()
            .collect();
        let once = StructuredStatement::While {
            condition: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(true),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: evidence.clone(),
            }),
            body: Box::new(StructuredStatementFactory::block(skipped)),
            evidence,
        };
        let wrapped = StructuredStatementFactory::block(vec![once]);
        let mut candidates: HashSet<i32> = HashSet::new();
        candidates.insert(local_id);
        let (unproven, supported) =
            definite_assignment_unproven(&wrapped, &candidates, self.local_functions.as_ref());
        supported && unproven.is_empty()
    }

    /// 插入点在循环体（或其内层）里时，换成最外层那个循环语句在它所在块里的位置。
    fn outside_loops(&self, point: (i32, i32)) -> (i32, i32) {
        let mut result = point;
        let mut block = point.0;
        while block >= 0 {
            if self.loop_bodies.contains(&block) {
                result = self.blocks[block as usize];
            }
            block = self.blocks[block as usize].0;
        }
        result
    }

    /// 出现在两个以上标签区域里：<c>goto</c> 可能跳过其中一次赋值，C# 要求提前声明。
    fn spans_labeled_regions(&self, tracked: &Tracked) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        for occurrence in &tracked.occurrences {
            seen.insert(occurrence.region);
            if seen.len() > 1 {
                return true;
            }
        }
        false
    }

    fn insertion_point(&self, tracked: &Tracked) -> (i32, i32) {
        if self.spans_labeled_regions(tracked) || tracked.occurrences.is_empty() {
            return (0, 0);
        }
        let mut lca = tracked.occurrences[0].block;
        for occurrence in tracked.occurrences.iter().skip(1) {
            lca = self.lca(lca, occurrence.block);
        }
        let index = tracked
            .occurrences
            .iter()
            .map(|occurrence| self.index_in(*occurrence, lca))
            .min()
            .unwrap_or(0);
        // 落在 for 头上（体块的 -1 位）：声明放在那条 for 之前。
        if index < 0 {
            self.blocks[lca as usize]
        } else {
            (lca, index)
        }
    }

    fn visit_block(&mut self, block: &'a StructuredStatement, parent: i32, index_in_parent: i32) {
        let id = self.blocks.len() as i32;
        self.blocks.push((parent, index_in_parent));
        self.nodes.push(block);
        for (index, statement) in block_statements(block).iter().enumerate() {
            self.visit(statement, id, index as i32);
        }
    }

    /// 首次赋值的作用域盖不住其余出现时才提。同块的出现要在它之后，嵌套块的出现要从
    /// 它之后的那条语句进去——否则那次读发生在声明之前，C# 直接判成使用未赋值的变量。
    fn needs_hoist(&self, tracked: &Tracked) -> bool {
        if tracked.occurrences.is_empty() {
            return false;
        }
        let declaration = tracked.occurrences[0];
        if !declaration.is_assignment {
            return true;
        }
        tracked
            .occurrences
            .iter()
            .skip(1)
            .any(|occurrence| !self.covers(declaration, *occurrence))
    }

    fn lca(&self, mut left: i32, mut right: i32) -> i32 {
        let mut depth_left = self.depth(left);
        let mut depth_right = self.depth(right);
        while depth_left > depth_right {
            left = self.blocks[left as usize].0;
            depth_left -= 1;
        }
        while depth_right > depth_left {
            right = self.blocks[right as usize].0;
            depth_right -= 1;
        }
        while left != right {
            left = self.blocks[left as usize].0;
            right = self.blocks[right as usize].0;
        }
        left
    }

    fn depth(&self, mut block: i32) -> i32 {
        let mut depth = 0;
        while block >= 0 {
            block = self.blocks[block as usize].0;
            depth += 1;
        }
        depth
    }

    fn index_in(&self, occurrence: Occurrence, ancestor: i32) -> i32 {
        let mut block = occurrence.block;
        let mut index = occurrence.index;
        while block != ancestor {
            let parent = self.blocks[block as usize];
            block = parent.0;
            index = parent.1;
        }
        index
    }

    fn covers(&self, declaration: Occurrence, usage: Occurrence) -> bool {
        let mut block = usage.block;
        let mut index = usage.index;
        while block != declaration.block {
            if block < 0 {
                return false;
            }
            let parent = self.blocks[block as usize];
            block = parent.0;
            index = parent.1;
        }
        index >= declaration.index
    }

    fn visit(&mut self, statement: &'a StructuredStatement, block: i32, index: i32) {
        self.order += 1;
        match statement {
            StructuredStatement::Label { name, .. } => {
                self.region += 1;
                self.labels.insert(name.to_string(), self.order);
            }
            StructuredStatement::Goto { target_label, .. } => {
                self.gotos.push((self.order, target_label.to_string()));
            }
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                self.visit_statement(semantic, block, index);
            }
            StructuredStatement::Block { .. } => {
                self.visit_block(statement, block, index);
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                self.read(condition, block, index);
                self.visit_block(then, block, index);
                if let Some(otherwise) = otherwise {
                    self.visit_block(otherwise, block, index);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                self.read(condition, block, index);
                self.loop_bodies.insert(self.blocks.len() as i32);
                self.visit_block(body, block, index);
            }
            StructuredStatement::DoWhile {
                condition, body, ..
            } => {
                self.loop_bodies.insert(self.blocks.len() as i32);
                self.visit_block(body, block, index);
                self.read(condition, block, index);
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
                // 头部声明（`for (int i = 0; …)`）只活在这条 for 里：初值、条件、步进记在循环体第一句之前（体块的 -1 位），
                // 循环之外的出现就盖不住，声明提到 for 之前（查找循环之后还读计数器）。体块的编号就是下一个块号。
                let scope = self.blocks.len() as i32;
                self.visit_statement(initializer, scope, -1);
                if !extra_initializers.is_empty() {
                    for extra in extra_initializers.iter() {
                        self.visit_statement(extra, scope, -1);
                    }
                }
                self.read(condition, scope, -1);
                self.visit_statement(iterator, scope, -1);
                if !extra_iterators.is_empty() {
                    for extra in extra_iterators.iter() {
                        self.visit_statement(extra, scope, -1);
                    }
                }
                self.loop_bodies.insert(scope);
                self.visit_block(body, block, index);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                if let Some(head) = item
                    && let Some(id) = local_id_of_arc(head)
                {
                    self.head_declared.insert(id);
                }
                self.read(collection, block, index);
                self.loop_bodies.insert(self.blocks.len() as i32);
                self.visit_block(body, block, index);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                if let Some(id) = local_id_of_arc(resource) {
                    self.head_declared.insert(id);
                }
                self.read(initializer, block, index);
                self.visit_block(body, block, index);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                self.read(selector, block, index);
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        continue;
                    };
                    self.visit_block(body, block, index);
                }
                self.visit_block(default, block, index);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                if let Some(caught) = exception
                    && let Some(id) = local_id_of_arc(caught)
                {
                    self.catch_locals.insert(id);
                }
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        if let Some(clause_exception) = &clause.exception
                            && let Some(id) = local_id_of_arc(clause_exception)
                        {
                            self.catch_locals.insert(id);
                        }
                    }
                }
                self.visit_block(body, block, index);
                self.visit_block(handler, block, index);
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        if let Some(filter) = &clause.filter {
                            self.read(filter, block, index);
                        }
                        self.visit_block(&clause.body, block, index);
                    }
                }
                if let Some(fin) = finally {
                    self.visit_block(fin, block, index);
                }
            }
            _ => {}
        }
    }

    fn visit_statement(&mut self, statement: &SemanticStatement, block: i32, index: i32) {
        // 局部函数声明：还在入口时（早一轮）不登记——按开头的位置登记会把它用到的外层局部全提到方法顶上写成 default。
        // 放到最终位置之后，体里出现的外层局部必须在这里的作用域里（C# 按文本位置查：在后面 CS0841，在兄弟块里 CS0103）。
        if let SemanticStatementKind::Expression { value } = &statement.kind
            && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
            && let Some(function_name) = name.strip_prefix("local.function:")
        {
            let captured: Vec<SemanticExpression> = self
                .local_functions
                .as_ref()
                .and_then(|functions| functions.get(function_name))
                .map(|captures| captures.all.values().cloned().collect())
                .unwrap_or_default();
            for local in &captured {
                self.record(local, block, index, false);
            }
            return;
        }

        // 发射器把「局部 = ABI 占位」整句丢掉，它不能当声明点。
        if self.skip_abi_placeholders
            && let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
            && SemanticAbi::is_placeholder(value)
        {
            return;
        }

        // 写字段、写数组元素时目标里的局部是被读的；只有直接写局部才算赋值。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
        {
            let target = target.clone();
            self.read(value, block, index);
            self.record(&target, block, index, true);
            if let Some(id) = local_id_of_arc(&target) {
                self.directly_assigned.insert(id);
            }
            return;
        }

        self.read_statement(statement, block, index);
    }

    fn read(&mut self, expression: &Arc<SemanticExpression>, block: i32, index: i32) {
        self.walk(expression, block, index);
    }

    /// 调用点：被调局部函数读到的外层局部此时要已明确赋值，按在这里读登记。
    fn record_local_function_reads(
        &mut self,
        expression: &SemanticExpression,
        block: i32,
        index: i32,
    ) {
        if self.local_functions.is_none() {
            return;
        }
        let SemanticExpressionKind::Call {
            dispatch: CallDispatch::LocalFunction,
            display_name,
            ..
        } = &expression.kind
        else {
            return;
        };
        let reads: Vec<SemanticExpression> = self
            .local_functions
            .as_ref()
            .and_then(|functions| functions.get(display_name.as_ref()))
            .map(|captures| captures.reads.values().cloned().collect())
            .unwrap_or_default();
        for local in &reads {
            if let Some(id) = local_id_of(local)
                && !self.is_recorded_at(id, block, index, false)
            {
                self.record(local, block, index, false);
            }
        }
    }

    fn read_statement(&mut self, statement: &SemanticStatement, block: i32, index: i32) {
        for expression in CoreWalk::all_statement(statement) {
            self.record_local_function_reads(&expression, block, index);
            record_out_arguments_of(&expression, self, block, index);
        }
        for expression in CoreWalk::all_statement(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && !self.is_recorded_at(*id, block, index, true)
            {
                self.record(&expression, block, index, false);
            }
        }
    }

    fn walk(&mut self, expression: &Arc<SemanticExpression>, block: i32, index: i32) {
        for item in CoreWalk::all(Some(expression)) {
            self.record_local_function_reads(&item, block, index);
            record_out_arguments_of(&item, self, block, index);
        }
        for item in CoreWalk::all(Some(expression)) {
            if let SemanticExpressionKind::Local { id, .. } = &item.kind
                && !self.is_recorded_at(*id, block, index, true)
            {
                self.record(&item, block, index, false);
            }
        }
    }

    fn record_out_arguments(
        &mut self,
        arguments: &[SemanticExpression],
        parameter_types: &[TypeConstraint],
        block: i32,
        index: i32,
    ) {
        if parameter_types.is_empty() || arguments.is_empty() {
            return;
        }
        let count = arguments.len().min(parameter_types.len());
        for argument in 0..count {
            if matches!(
                &parameter_types[argument],
                TypeConstraint::ManagedByRef {
                    direction: ByRefDirection::Out,
                    ..
                }
            ) && matches!(
                arguments[argument].kind,
                SemanticExpressionKind::Local { .. }
            ) {
                let local = arguments[argument].clone();
                self.record(&local, block, index, true);
            }
        }
    }

    fn is_recorded_at(&self, local_id: i32, block: i32, index: i32, is_assignment: bool) -> bool {
        let tracked = self
            .locals
            .get(&local_id)
            .or_else(|| self.foreign.get(&local_id));
        tracked.is_some_and(|tracked| {
            tracked.occurrences.iter().any(|occurrence| {
                occurrence.block == block
                    && occurrence.index == index
                    && occurrence.is_assignment == is_assignment
            })
        })
    }

    fn record(&mut self, local: &SemanticExpression, block: i32, index: i32, is_assignment: bool) {
        let occurrence = Occurrence {
            block,
            index,
            is_assignment,
            region: self.region,
            order: self.order,
        };
        if self.owns(local) {
            let id = local_id_of(local).unwrap_or(i32::MIN);
            let tracked = self.locals.entry(id).or_insert_with(|| Tracked {
                local: local.clone(),
                occurrences: Vec::new(),
            });
            tracked.occurrences.push(occurrence);
        } else {
            let id = local_id_of(local).unwrap_or(i32::MIN);
            let tracked = self.foreign.entry(id).or_insert_with(|| Tracked {
                local: local.clone(),
                occurrences: Vec::new(),
            });
            tracked.occurrences.push(occurrence);
        }
    }
}

/// C# `RecordOutArguments`：形参类型是 `ManagedByRef(Out)` 的同位局部实参算赋值（`out` 实参）。
fn record_out_arguments_of(
    expression: &SemanticExpression,
    scan: &mut Scan<'_>,
    block: i32,
    index: i32,
) {
    match &expression.kind {
        SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        }
        | SemanticExpressionKind::NewObject {
            arguments,
            parameter_types,
            ..
        } => {
            // arguments / parameter_types 是 Arc<[_]> 值切片，record 时需逐个克隆局部表达式。
            let arguments: Vec<SemanticExpression> = arguments.iter().cloned().collect();
            let parameter_types: Vec<TypeConstraint> = parameter_types.iter().cloned().collect();
            scan.record_out_arguments(&arguments, &parameter_types, block, index);
        }
        _ => {}
    }
}

/// 按发射顺序记每个局部的首次出现：首次出现是 <c>x = Uninitialized()</c> 时记下那一句，否则记 null。
/// <paramref name="defaults"/> 为真时 <c>x = default</c> 首次出现也记下。
fn collect_first_occurrences(
    statement: &StructuredStatement,
    first: &mut HashMap<i32, Option<SemanticStatement>>,
    defaults: bool,
) {
    fn seen(
        expression: Option<&Arc<SemanticExpression>>,
        first: &mut HashMap<i32, Option<SemanticStatement>>,
    ) {
        for item in CoreWalk::all(expression) {
            if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                first.entry(*id).or_insert(None);
            }
        }
    }

    fn seen_statement(
        semantic: &SemanticStatement,
        first: &mut HashMap<i32, Option<SemanticStatement>>,
        defaults: bool,
    ) {
        if let SemanticStatementKind::Assign { target, value } = &semantic.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
            && (name.as_ref() == "Uninitialized" || name.as_ref() == "Default")
            && (name.as_ref() == "Uninitialized" || defaults)
        {
            first.entry(*id).or_insert(Some(semantic.clone()));
        }
        for root in CoreWalk::roots(semantic) {
            seen(Some(&root), first);
        }
    }

    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            ..
        } => {
            seen_statement(semantic, first, defaults);
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                collect_first_occurrences(child, first, defaults);
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            seen(Some(condition), first);
            collect_first_occurrences(then, first, defaults);
            if let Some(otherwise) = otherwise {
                collect_first_occurrences(otherwise, first, defaults);
            }
        }
        StructuredStatement::While {
            condition, body, ..
        } => {
            seen(Some(condition), first);
            collect_first_occurrences(body, first, defaults);
        }
        StructuredStatement::DoWhile {
            condition, body, ..
        } => {
            collect_first_occurrences(body, first, defaults);
            seen(Some(condition), first);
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
            seen_statement(initializer, first, defaults);
            if !extra_initializers.is_empty() {
                for extra in extra_initializers.iter() {
                    seen_statement(extra, first, defaults);
                }
            }
            seen(Some(condition), first);
            seen_statement(iterator, first, defaults);
            if !extra_iterators.is_empty() {
                for extra in extra_iterators.iter() {
                    seen_statement(extra, first, defaults);
                }
            }
            collect_first_occurrences(body, first, defaults);
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            ..
        } => {
            seen(item.as_ref(), first);
            seen(Some(collection), first);
            collect_first_occurrences(body, first, defaults);
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            ..
        } => {
            seen(Some(resource), first);
            seen(Some(initializer), first);
            collect_first_occurrences(body, first, defaults);
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            seen(Some(selector), first);
            for case in cases.iter() {
                let StructuredStatement::SwitchCase { matches, body, .. } = case else {
                    continue;
                };
                for matched in matches.iter() {
                    let matched_arc = Arc::new(matched.clone());
                    seen(Some(&matched_arc), first);
                }
                collect_first_occurrences(body, first, defaults);
            }
            collect_first_occurrences(default, first, defaults);
        }
        StructuredStatement::Try { body, .. } => {
            let StructuredStatement::Try {
                handler,
                exception,
                catches,
                finally,
                ..
            } = statement
            else {
                return;
            };
            collect_first_occurrences(body, first, defaults);
            if !catches.is_empty() {
                for clause in catches.iter() {
                    seen(clause.exception.as_ref(), first);
                    seen(clause.filter.as_ref(), first);
                    collect_first_occurrences(&clause.body, first, defaults);
                }
            } else {
                seen(exception.as_ref(), first);
                collect_first_occurrences(handler, first, defaults);
            }
            if let Some(fin) = finally {
                collect_first_occurrences(fin, first, defaults);
            }
        }
        _ => {}
    }
}

fn add_insertion(
    insertions: &mut HashMap<i32, Vec<(i32, SemanticExpression)>>,
    block: i32,
    index: i32,
    local: SemanticExpression,
) {
    insertions.entry(block).or_default().push((index, local));
}

fn declare(local: &SemanticExpression, uninitialized: bool) -> StructuredStatement {
    let value = runtime_intrinsic(
        if uninitialized {
            "Uninitialized"
        } else {
            "Default"
        },
        local.ty.clone(),
        local.evidence.clone(),
    );
    StructuredStatement::Semantic {
        statement: SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(local.clone()),
                value: Arc::new(value),
            },
            evidence: local.evidence.clone(),
        },
        evidence: local.evidence.clone(),
    }
}

fn runtime_intrinsic(name: &str, ty: TypeConstraint, evidence: EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(name),
            arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
        ty,
        evidence,
    }
}

fn reads_local_statement(statement: &SemanticStatement, local_id: i32) -> bool {
    CoreWalk::all_statement(statement).iter().any(
        |item| matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id),
    )
}

fn reads_local_expression(expression: &Arc<SemanticExpression>, local_id: i32) -> bool {
    CoreWalk::all(Some(expression)).iter().any(
        |item| matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id),
    )
}

fn mentions_local(statement: &StructuredStatement, local_id: i32) -> bool {
    TreeWalk::all(statement).iter().any(
        |item| matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id),
    )
}

fn unwrap_statements(statements: &[StructuredStatement]) -> &[StructuredStatement] {
    if statements.len() == 1
        && let StructuredStatement::Block {
            statements: nested, ..
        } = &statements[0]
    {
        return unwrap_statements(nested);
    }
    statements
}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn local_id_of_arc(expression: &Arc<SemanticExpression>) -> Option<i32> {
    local_id_of(expression)
}

/// C# `x = Uninitialized()` 的目标局部号（`WithoutPlaceholders` 用）。
fn uninitialized_local_target(statement: &StructuredStatement) -> Option<i32> {
    let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
    else {
        return None;
    };
    let target_id = local_id_of_arc(target)?;
    match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == "Uninitialized" =>
        {
            Some(target_id)
        }
        _ => None,
    }
}

/// 该赋值的值是不是名为 `name` 的 RuntimeIntrinsic（`ReleaseDefaultDeclarations` 用）。
fn is_runtime_intrinsic_named(assign: &SemanticStatement, name: &str) -> bool {
    let SemanticStatementKind::Assign { value, .. } = &assign.kind else {
        return false;
    };
    matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name: intrinsic, .. } if intrinsic.as_ref() == name)
}

/// `TreeWalk::semantics` 的按引用版（同样的先序与 Try 口径），避免克隆每条语义语句与 try 体。
fn collect_semantic_refs<'a>(
    statement: &'a StructuredStatement,
    output: &mut Vec<&'a SemanticStatement>,
) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => output.push(statement),
        StructuredStatement::Block { statements, .. } => {
            for item in statements.iter() {
                collect_semantic_refs(item, output);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect_semantic_refs(then, output);
            if let Some(otherwise) = otherwise {
                collect_semantic_refs(otherwise, output);
            }
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => collect_semantic_refs(body, output),
        StructuredStatement::For {
            initializer,
            extra_initializers,
            iterator,
            extra_iterators,
            body,
            ..
        } => {
            output.push(initializer);
            output.extend(extra_initializers.iter());
            output.push(iterator);
            output.extend(extra_iterators.iter());
            collect_semantic_refs(body, output);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for case in cases.iter() {
                let StructuredStatement::SwitchCase { body, .. } = case else {
                    continue;
                };
                collect_semantic_refs(body, output);
            }
            collect_semantic_refs(default, output);
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            is_finally,
            ..
        } => {
            collect_semantic_refs(body, output);
            if !catches.is_empty() {
                for clause in catches.iter() {
                    collect_semantic_refs(&clause.body, output);
                }
            } else if !*is_finally {
                collect_semantic_refs(handler, output);
            }
            if let Some(fin) = finally {
                collect_semantic_refs(fin, output);
            } else if *is_finally {
                collect_semantic_refs(handler, output);
            }
        }
        _ => {}
    }
}

/// `StructuredEntryTestedDoWhilePass.Children`（StructuredEntryTestedDoWhilePass.cs:958–992）
/// 的私有等价面：块给其语句、其余给直接子块、try 按 TryChildren。按引用返回，比较时按值比。
fn children_of_refs<'a>(statement: &'a StructuredStatement) -> Vec<&'a StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().collect(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children = vec![then.as_ref()];
            if let Some(otherwise) = otherwise {
                children.push(otherwise.as_ref());
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<&StructuredStatement> = cases
                .iter()
                .map(|case| match case {
                    StructuredStatement::SwitchCase { body, .. } => body.as_ref(),
                    other => other,
                })
                .collect();
            children.push(default.as_ref());
            children
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            let mut children = vec![body.as_ref()];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    children.push(clause.body.as_ref());
                }
            } else if !block_statements(handler).is_empty()
                || !matches!(handler.as_ref(), StructuredStatement::Block { .. })
            {
                children.push(handler.as_ref());
            }
            if let Some(fin) = finally {
                children.push(fin.as_ref());
            }
            children
        }
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------
// NOTE(port) 桩：尚未落地的前置文件（见文件头 NOTE）。签名与 C# 一一对应，
// 待对应文件落地后删除本节改为真实调用。

/// NOTE(port): C# `LocalFunctionPlacement.Captures(body) -> Dictionary<string, LocalFunctionCaptures>`
/// （Structuring/LocalFunctionPlacement.cs:87）尚未在 Rust 侧落地；精确桩：返回空映射。
fn local_function_captures(body: &StructuredStatement) -> HashMap<String, LocalFunctionCaptures> {
    LocalFunctionPlacement::captures(body)
}

/// NOTE(port): C# `StructuredDefiniteAssignment.Unproven(body, candidates, out supported, localFunctions)`
/// （Structuring/StructuredDefiniteAssignment.cs:21）尚未在 Rust 侧落地；
/// 精确桩：返回 (`∅`, supported=false)——判不了的结构按 C# 约定整份不判（返回空 ≠ 都证得）。
fn definite_assignment_unproven(
    body: &StructuredStatement,
    candidates: &HashSet<i32>,
    local_functions: Option<&HashMap<String, LocalFunctionCaptures>>,
) -> (HashSet<i32>, bool) {
    StructuredDefiniteAssignment::unproven_supported(body, candidates, local_functions)
}

// ---------------------------------------------------------------------
// NOTE(port): `CSharpSymbolNames.DefinedLocals`（Emit/CSharpSymbolNames.cs:74，经
// `CollectDefinitions`）的私有等价面，与 structured_undefined_reads.rs 已内联版本同口径。

/// 发射时算作有定义的局部（直接赋值、out 实参、foreach / using 头、lambda 体里的赋值）。
fn defined_locals(body: &StructuredStatement) -> HashSet<i32> {
    let mut result: HashSet<i32> = HashSet::new();
    collect_definitions(body, &mut result);
    result
}

fn collect_definitions(statement: &StructuredStatement, result: &mut HashSet<i32>) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            collect_from_statement(statement, result);
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                collect_definitions(child, result);
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            collect_from_header(condition, result);
            collect_definitions(then, result);
            if let Some(otherwise) = otherwise {
                collect_definitions(otherwise, result);
            }
        }
        StructuredStatement::While {
            condition, body, ..
        }
        | StructuredStatement::DoWhile {
            condition, body, ..
        } => {
            collect_from_header(condition, result);
            collect_definitions(body, result);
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
            collect_from_statement(initializer, result);
            if !extra_initializers.is_empty() {
                for extra in extra_initializers.iter() {
                    collect_from_statement(extra, result);
                }
            }
            collect_from_header(condition, result);
            collect_from_statement(iterator, result);
            if !extra_iterators.is_empty() {
                for extra in extra_iterators.iter() {
                    collect_from_statement(extra, result);
                }
            }
            collect_definitions(body, result);
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            ..
        } => {
            // foreach 的循环变量由语句自己定义。
            if let Some(element) = item
                && let Some(id) = local_id_of_arc(element)
            {
                result.insert(id);
            }
            collect_from_header(collection, result);
            collect_definitions(body, result);
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            ..
        } => {
            // using 的资源局部由语句自己定义。
            if let Some(id) = local_id_of_arc(resource) {
                result.insert(id);
            }
            collect_from_header(initializer, result);
            collect_definitions(body, result);
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            collect_from_header(selector, result);
            for case in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = case {
                    collect_definitions(body, result);
                }
            }
            collect_definitions(default, result);
        }
        StructuredStatement::Try {
            body,
            handler,
            exception,
            catches,
            finally,
            ..
        } => {
            if let Some(caught) = exception
                && let Some(id) = local_id_of_arc(caught)
            {
                result.insert(id);
            }
            collect_definitions(body, result);
            collect_definitions(handler, result);
            if !catches.is_empty() {
                for clause in catches.iter() {
                    if let Some(clause_caught) = &clause.exception
                        && let Some(id) = local_id_of_arc(clause_caught)
                    {
                        result.insert(id);
                    }
                    if let Some(filter) = &clause.filter {
                        collect_from_header(filter, result);
                    }
                    collect_definitions(&clause.body, result);
                }
            }
            if let Some(fin) = finally {
                collect_definitions(fin, result);
            }
        }
        _ => {}
    }
}

/// 语句头上的式子（条件、集合、选择子）：out 实参，和式子里 lambda 结构化体的赋值。
fn collect_from_header(expression: &Arc<SemanticExpression>, result: &mut HashSet<i32>) {
    collect_out_locals_in(Some(expression), result);
    // C# `NestedLambdaBodies.Of(expression)`：式子里带结构化体的 lambda。
    for item in CoreWalk::all(Some(expression)) {
        if let SemanticExpressionKind::Lambda {
            structured_body: Some(structured),
            ..
        } = &item.kind
        {
            collect_definitions(structured.as_ref(), result);
        }
    }
}

fn collect_from_statement(statement: &SemanticStatement, result: &mut HashSet<i32>) {
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
        && let Some(id) = local_id_of_arc(target)
    {
        result.insert(id);
    }
    let all = CoreWalk::all_statement(statement);
    for item in all.iter() {
        collect_out_locals_of(item, result);
    }
    // C# `NestedLambdaBodies.Of(statement)`：语句里带结构化体的 lambda。
    for item in all.iter() {
        if let SemanticExpressionKind::Lambda {
            structured_body: Some(structured),
            ..
        } = &item.kind
        {
            collect_definitions(structured.as_ref(), result);
        }
    }
}

fn collect_out_locals_in(expression: Option<&Arc<SemanticExpression>>, result: &mut HashSet<i32>) {
    if let Some(expression) = expression {
        for item in CoreWalk::all(Some(expression)).iter() {
            collect_out_locals_of(item, result);
        }
    }
}

/// C# `CollectOutLocals`：Call / NewObject 实参里形参类型是 ManagedByRef 且方向不是 In 的同位局部实参。
fn collect_out_locals_of(item: &Arc<SemanticExpression>, result: &mut HashSet<i32>) {
    let (args, param_types): (&[SemanticExpression], &[TypeConstraint]) = match &item.kind {
        SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } => (arguments, parameter_types),
        SemanticExpressionKind::NewObject {
            arguments,
            parameter_types,
            ..
        } => (arguments, parameter_types),
        _ => return,
    };
    if param_types.is_empty() || args.is_empty() {
        return;
    }
    let count = args.len().min(param_types.len());
    for index in 0..count {
        if let TypeConstraint::ManagedByRef { direction, .. } = &param_types[index]
            && *direction != ByRefDirection::In
            && let Some(id) = local_id_of(&args[index])
        {
            result.insert(id);
        }
    }
}
