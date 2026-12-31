//! Port of `Khymics.Decompiler/Structuring/StructuredForEachPass.cs` (1859 lines):
//! 把 C# 编译器为 `foreach` 生成的展开收回去：
//! ```text
//! en = coll.GetEnumerator();
//! try { while (en.MoveNext()) { cur = en.Current; 体 } }
//! catch (…) { …personality…; en.Dispose(); … }      // finally 的异常路
//! en.Dispose();                                       // finally 的正常路
//! ```
//! 判据全部按形状：枚举器局部在 try 之外只在这三处出现（GetEnumerator 的目标、正常路的 Dispose、
//! 处理器里的 Dispose）；处理器里除 Dispose、Itanium personality（`__cxa_*`、resume、合成 noreturn）
//! 之外的调用，都得在 try 之后的续流里也出现（il2cpp 的 finally 把续流复制进了异常路）。
//! 体里只允许在开头读一次 Current，别处不再碰枚举器。与 Unity 版本无关：这是 C# 编译器 + il2cpp
//! 对 finally 的固定编法。
//!
//! NOTE(port): C# 的 `FreshIds.EmptyMethods = context.FieldLookup as IEmptyMethodLookup`
//! 在 Rust 侧由上下文的单独面 `empty_methods` 承接（trait 对象不能向下转型，管道装配
//! 把同一适配器的该面传入）；槽位缺失时 `dispose_is_empty` 恒假：空 Dispose 时裸 while
//! 不会由此折叠（保守方向，不误折）。
//! （保守方向，不误折）。待上下文补上该槽位后在 `rewrite` 里接线即可。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, ConstValue, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk as CoreWalk, SemanticStatement,
    SemanticStatementKind, SyntheticNoreturn, TypeConstraint,
};

use crate::semantics::empty_method_lookup::IEmptyMethodLookup;
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_compiler_check::StructuredCompilerCheck;
use super::structured_continuation::StructuredContinuation;
use super::structured_cxx_personality::StructuredCxxPersonality;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredForEachPass : IStructuredResugaringPass`。
pub struct StructuredForEachPass;

/// 新局部与原局部同段取号（`StructuredLocalNumbering`）：按全体最大号加一会落进嵌套 lambda 的编号段，
/// 与那个 lambda 自己结构化时造的循环变量撞号（g2 GameCamera.PushOutOfColliders 与它的局部函数 IsStrictlyValid 共用了 item#1102180）。
// NOTE(port): C# 的 `FreshIds` 是可变类（`Mentions` 字典、`Folded` 属性、`Take` 会改编号器内部状态）；
// Rust 的 `StructuredRewrite::map_blocks` 要求闭包是 `Fn`，故内部状态全部走内部可变性
// （`RefCell` 编号器/计数、`Cell` folded），辅助函数一律取 `&FreshIds`。
struct FreshIds {
    /// 枚举器类型的 `Dispose()` 是否被证明为空方法。空 Dispose 的 `bl` 在降层时整条丢掉，
    /// 结构体枚举器的 `foreach` 因此在机器码里没有 finally 的痕迹。
    /// NOTE(port): C# 以 `context.FieldLookup as IEmptyMethodLookup` 填此槽；Rust 由 `context.empty_methods` 接线（见文件头 NOTE）。
    empty_methods: Option<Arc<dyn IEmptyMethodLookup + Send + Sync>>,
    folded: Cell<bool>,
    /// 整个方法里每个局部出现的次数（不算 `x = Default()` / `Uninitialized()` 提升声明）。
    mentions: RefCell<HashMap<i32, i32>>,
    numbering: RefCell<StructuredLocalNumbering>,
}

impl FreshIds {
    fn new(
        numbering: StructuredLocalNumbering,
        mentions: HashMap<i32, i32>,
        empty_methods: Option<Arc<dyn IEmptyMethodLookup + Send + Sync>>,
    ) -> Self {
        Self {
            empty_methods,
            folded: Cell::new(false),
            mentions: RefCell::new(mentions),
            numbering: RefCell::new(numbering),
        }
    }

    /// 与 `near` 同段的新编号；段满了为 None（不收这个 foreach）。
    fn take(&self, near: i32) -> Option<i32> {
        self.numbering.borrow_mut().allocate(near)
    }

    fn mention_count(&self, id: i32) -> i32 {
        self.mentions.borrow().get(&id).copied().unwrap_or(0)
    }
}

/// 表达式是局部时它的编号。
fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// 块内语句切片；非块返回空切片。
fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn is_default_or_uninitialized(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if matches!(name.as_ref(), "Default" | "Uninitialized"))
}

/// 造一个新局部表达式（C# `new SemanticExpression.Local(id, name, type, evidence)`）。
fn make_local(
    id: i32,
    preferred_name: Option<Arc<str>>,
    ty: &TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Local {
            id,
            preferred_name,
            ssa_identity: 0,
        },
        ty.clone(),
        evidence.clone(),
    ))
}

fn local_preferred_name(expression: &SemanticExpression) -> Option<Arc<str>> {
    match &expression.kind {
        SemanticExpressionKind::Local { preferred_name, .. } => preferred_name.clone(),
        _ => None,
    }
}

fn assign_statement(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}

fn semantic_structured(statement: SemanticStatement, evidence: EvidenceSet) -> StructuredStatement {
    StructuredStatement::Semantic {
        statement,
        evidence,
    }
}

/// 可见语句（去掉不可见句的克隆）。
fn visible_statements(block: &StructuredStatement) -> Vec<StructuredStatement> {
    block_statements(block)
        .iter()
        .filter(|statement| !StructuredContinuation::is_invisible(statement))
        .cloned()
        .collect()
}

/// Try 的处理器块（非 Try 时原样返回，调用方只在 Try 上用）。
fn handler_block(statement: &StructuredStatement) -> &StructuredStatement {
    match statement {
        StructuredStatement::Try { handler, .. } => handler,
        _ => statement,
    }
}

/// `[start..]` 的安全切片（C# 的 `Skip(afterLoop)` 从不越界抛错）。
fn slice_from(statements: &[StructuredStatement], start: i32) -> &[StructuredStatement] {
    statements.get(start.max(0) as usize..).unwrap_or(&[])
}

impl IStructuredResugaringPass for StructuredForEachPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        // C# 此处取 `context.FieldLookup as IEmptyMethodLookup` 填 `FreshIds.EmptyMethods`；
        // Rust 侧该面由管道装配单独传入 `context.empty_methods`（见文件头 NOTE）。
        let fresh = FreshIds::new(
            StructuredLocalNumbering::new(&body),
            Self::count_mentions(&body),
            context.empty_methods.clone(),
        );
        let rewritten = Self::rewrite_block(&body, &fresh);
        if fresh.folded.get() {
            Box::new(Self::drop_item_declarations(&Self::drop_unused_defaults(
                &rewritten,
            )))
        } else {
            Box::new(rewritten)
        }
    }
}

impl StructuredForEachPass {
    fn count_mentions(body: &StructuredStatement) -> HashMap<i32, i32> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        for statement in Self::semantics(body) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && local_id(target).is_some()
                && is_default_or_uninitialized(value)
            {
                continue;
            }

            for local in CoreWalk::all_statement(&statement) {
                if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                    *counts.entry(*id).or_insert(0) += 1;
                }
            }
        }

        counts
    }

    fn rewrite_block(block: &StructuredStatement, fresh: &FreshIds) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: initial,
            ..
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = initial
            .iter()
            .map(|statement| Self::rewrite_nested(statement, fresh))
            .collect();
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0usize;
        while index < statements.len() {
            Self::collapse_enumerator_copy(&mut statements, index, fresh);
            Self::sink_enumerator_into_arms(&mut statements, index, fresh);
            Self::expand_contains_loop(&mut statements, index);
            if index >= statements.len() {
                break;
            }

            match Self::try_fold(&statements, index, fresh) {
                Some((folded, consumed)) => {
                    // 提前的循环不变量和 foreach 一起返回成一个 Block：直接摊进当前层，别多一层大括号。
                    if let StructuredStatement::Block {
                        statements: spliced,
                        ..
                    } = &folded
                    {
                        output.extend(spliced.iter().cloned());
                    } else {
                        output.push(folded);
                    }

                    index = consumed;
                    fresh.folded.set(true);
                }
                None => output.push(statements[index].clone()),
            }

            index += 1;
        }

        StructuredStatementFactory::block(output)
    }

    /// feedback 入口。
    fn rewrite_nested(statement: &StructuredStatement, fresh: &FreshIds) -> StructuredStatement {
        StructuredRewrite::map_blocks(statement, &|inner: &StructuredStatement| {
            Self::rewrite_block(inner, fresh)
        })
    }

    /// <summary>
    /// async 里的 foreach：枚举器要跨 await，C# 把它放进状态机字段（`<>7__wrap1 = coll.GetEnumerator()`），大结构体逐段拷进去，走完再清零。
    /// 折回宿主之后是 `a = coll.GetEnumerator(); b = default; b._list = a._list; b._current = a.Current; while (b.MoveNext()) { … } b._list = null; …`。
    /// a 只出现在这几句里时 b 就是 a：拷贝、清零都去掉，循环按 a 收。
    /// </summary>
    fn collapse_enumerator_copy(
        statements: &mut Vec<StructuredStatement>,
        start: usize,
        fresh: &FreshIds,
    ) {
        let Some((Some(source), _)) = Self::try_get_enumerator(&statements[start]) else {
            return;
        };
        let Some(source_id) = local_id(&source) else {
            return;
        };

        let mut cursor = start + 1;
        let mut copied: HashSet<i32> = HashSet::new();
        let mut mentions = 0i32;
        while cursor < statements.len() {
            let advance = match &statements[cursor] {
                StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                    SemanticStatementKind::Assign { target, value }
                        if local_id(target).is_some() && is_default_or_uninitialized(value) =>
                    {
                        true
                    }
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Field { .. }) =>
                    {
                        match Self::root_local_id(target) {
                            Some(holder)
                                if Self::root_local_id(value) == Some(source_id)
                                    && holder != source_id =>
                            {
                                copied.insert(holder);
                                mentions += CoreWalk::all(Some(value))
                                    .iter()
                                    .filter(|local| local_id(local) == Some(source_id))
                                    .count() as i32;
                                true
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                },
                _ => false,
            };
            if !advance {
                break;
            }
            cursor += 1;
        }

        // 整颗拷进了提升字段（逐段拷贝已经并成一次赋值）：循环直接打在这颗上，只剩走完的清零。
        if copied.is_empty()
            && cursor < statements.len()
            && matches!(&statements[cursor], StructuredStatement::While { .. })
            && Self::enumerator_of(&statements[cursor]).and_then(|e| local_id(&e))
                == Some(source_id)
        {
            let mut tail = cursor + 1;
            while tail < statements.len() && Self::is_enumerator_clear(&statements[tail], source_id)
            {
                // 这几句没了，后面按使用次数判断枚举器有没有别的用处时不能再算它们。
                let mut table = fresh.mentions.borrow_mut();
                *table.entry(source_id).or_insert(0) -= 1;
                drop(table);
                tail += 1;
            }

            statements.drain(cursor + 1..tail);
            return;
        }

        if copied.len() != 1 || cursor >= statements.len() {
            return;
        }
        let Some(moved) = Self::enumerator_of(&statements[cursor]) else {
            return;
        };
        let Some(moved_id) = local_id(&moved) else {
            return;
        };
        if !copied.contains(&moved_id) || fresh.mention_count(source_id) != mentions + 1 {
            return;
        }

        let mut end = cursor + 1;
        while end < statements.len() && Self::is_enumerator_clear(&statements[end], moved_id) {
            end += 1;
        }

        let renamed =
            Self::rewrite_expressions_stmt(&statements[cursor], &move |expression: Arc<
                SemanticExpression,
            >| {
                if local_id(&expression) == Some(moved_id) {
                    source.clone()
                } else {
                    expression
                }
            });
        statements.drain(start + 1..end);
        statements.insert(start + 1, renamed);
    }

    fn is_enumerator_clear(statement: &StructuredStatement, enumerator_id: i32) -> bool {
        let StructuredStatement::Semantic { statement: sem, .. } = statement else {
            return false;
        };
        let SemanticStatementKind::Assign { target, value } = &sem.kind else {
            return false;
        };
        matches!(&target.kind, SemanticExpressionKind::Field { .. })
            && Self::root_local_id(target) == Some(enumerator_id)
            && (StructuredCompilerCheck::is_null_like(value)
                || is_default_or_uninitialized(value)
                || SemanticConstants::try_int64(value) == Some(0))
    }

    /// <summary>
    /// 两臂各有一个 foreach 遍历同一个集合，clang 把 GetEnumerator 外提到了分支前面：`e = coll.GetEnumerator(); if (c) { while (e.MoveNext()) A } else { while (e.MoveNext()) B }`。
    /// e 别处不出现时抄回各臂（条件不碰 e，没有调用）。
    /// </summary>
    fn sink_enumerator_into_arms(
        statements: &mut Vec<StructuredStatement>,
        start: usize,
        fresh: &FreshIds,
    ) {
        if start + 1 >= statements.len() {
            return;
        }
        let Some((Some(enumerator), _)) = Self::try_get_enumerator(&statements[start]) else {
            return;
        };
        let Some(enumerator_id) = local_id(&enumerator) else {
            return;
        };

        let (condition, evidence, first, second) = {
            let StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } = &statements[start + 1]
            else {
                return;
            };
            let Some(otherwise) = otherwise else {
                return;
            };
            let Some(first) = Self::single_while(then) else {
                return;
            };
            let Some(second) = Self::single_while(otherwise) else {
                return;
            };
            (condition.clone(), evidence.clone(), first, second)
        };

        if Self::enumerator_of(&first).and_then(|e| local_id(&e)) != Some(enumerator_id)
            || Self::enumerator_of(&second).and_then(|e| local_id(&e)) != Some(enumerator_id)
            || !Self::async_condition_is_pure(&condition)
            || CoreWalk::all(Some(&condition))
                .iter()
                .any(|node| local_id(node) == Some(enumerator_id))
        {
            return;
        }

        let acquire = statements[start].clone();
        let then_block = Self::rewrite_block(
            &StructuredStatementFactory::block([acquire.clone(), first]),
            fresh,
        );
        let else_block =
            Self::rewrite_block(&StructuredStatementFactory::block([acquire, second]), fresh);
        statements[start + 1] = StructuredStatement::If {
            condition,
            then: Box::new(then_block),
            otherwise: Some(Box::new(else_block)),
            evidence,
        };
        statements.remove(start);
    }

    /// 第一条可见语句（恰好一条）是 While 时的克隆。
    fn single_while(block: &StructuredStatement) -> Option<StructuredStatement> {
        let statements = block_statements(block);
        if statements.len() == 1 && matches!(&statements[0], StructuredStatement::While { .. }) {
            Some(statements[0].clone())
        } else {
            None
        }
    }

    fn async_condition_is_pure(condition: &Arc<SemanticExpression>) -> bool {
        CoreWalk::all(Some(condition))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Unary { operator, .. } => !matches!(
                    operator.as_ref(),
                    "++" | "--" | "post++" | "post--" | "cast" | "unbox"
                ),
                SemanticExpressionKind::Binary { operator, .. } => {
                    !matches!(operator.as_ref(), "/" | "%")
                }
                _ => false,
            })
    }

    /// <summary>
    /// 只问有没有的 foreach：`flag = false; foreach (x in c) if (P(x)) { flag = true; break; }`，clang 把旗标和 MoveNext 的结果并成一个，
    /// 成了 `do { flag = e.MoveNext(); } while (flag && !P(e.Current));`。写回 while，下面按普通 foreach 收。
    /// </summary>
    fn expand_contains_loop(statements: &mut Vec<StructuredStatement>, start: usize) {
        if start + 1 >= statements.len() || Self::try_get_enumerator(&statements[start]).is_none() {
            return;
        }

        let mut at = start + 1;
        let mut skipped_init_target: Option<i32> = None;
        if let StructuredStatement::Semantic { statement: sem, .. } = &statements[at]
            && let SemanticStatementKind::Assign { target, value } = &sem.kind
            && local_id(target).is_some()
            && (matches!(&value.kind, SemanticExpressionKind::Constant { .. })
                || is_default_or_uninitialized(value))
        {
            skipped_init_target = local_id(target);
            at += 1;
        }

        if at >= statements.len() {
            return;
        }
        let StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } = &statements[at]
        else {
            return;
        };
        let body_statements = block_statements(body);
        if body_statements.len() != 1 {
            return;
        }
        let (flag, move_next) = match &body_statements[0] {
            StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                SemanticStatementKind::Assign { target, value } if local_id(target).is_some() => {
                    (target.clone(), value.clone())
                }
                _ => return,
            },
            _ => return,
        };
        let Some(flag_id) = local_id(&flag) else {
            return;
        };
        let keep_going = match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => {
                if local_id(left) != Some(flag_id) {
                    return;
                }
                right.clone()
            }
            _ => return,
        };

        if !Self::is_any_move_next(&move_next)
            // 不得在 GetEnumerator() 之前把 flag 改写成 false 若 GetEnumerator() 本身会读 flag；
            // 也不得跳过对 flag 自身的初始化（例如 `flag = true`）或改写依赖 `flag` 的 keepGoing。
            || Self::mentions(&statements[start], flag_id)
            || skipped_init_target == Some(flag_id)
            || CoreWalk::all(Some(&keep_going))
                .iter()
                .any(|expr| local_id(expr) == Some(flag_id))
        {
            return;
        }

        let evidence = evidence.clone();
        let make_set = |value: bool| -> StructuredStatement {
            // `SemanticStatement.Assign(flag, new SemanticExpression.Constant(value, flag.Type, evidence), evidence)`
            let constant = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(value),
                    written_to_register: false,
                },
                flag.ty.clone(),
                evidence.clone(),
            ));
            semantic_structured(
                assign_statement(flag.clone(), constant, &evidence),
                evidence.clone(),
            )
        };
        let found = StructuredStatement::If {
            condition: StructuredStatementFactory::negate(&keep_going),
            then: Box::new(StructuredStatementFactory::block([
                make_set(true),
                StructuredStatement::Break {
                    evidence: evidence.clone(),
                },
            ])),
            otherwise: None,
            evidence: evidence.clone(),
        };
        statements[at] = StructuredStatement::While {
            condition: move_next,
            body: Box::new(StructuredStatementFactory::block([found])),
            evidence: evidence.clone(),
        };
        // 走完没找到时旗标是假：赋值放在 GetEnumerator 前面，GetEnumerator 和循环还挨着。
        statements.insert(start, make_set(false));
    }

    fn root_local_id(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::root_local_id(receiver),
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } => Self::root_local_id(receiver),
            SemanticExpressionKind::Unary { operand, .. } => Self::root_local_id(operand),
            _ => None,
        }
    }

    /// <summary>
    /// foreach 自己声明循环变量。循环还是 `do { x = e.Current; } while (用 x)` 时 x 要声明在循环外面，那句 `x = Uninitialized()` 留到现在
    /// 就是重复声明（CS0136）：只有循环里提到它时删掉。
    /// </summary>
    fn drop_item_declarations(body: &StructuredStatement) -> StructuredStatement {
        let total = StructuredExpressionWalk::count_locals(body);
        let inside_loops: RefCell<HashMap<i32, i32>> = RefCell::new(HashMap::new());

        // NOTE(port): C# 的局部函数 `Visit`/`Rewrite` 捕获可变字典；Rust 闭包须为 `Fn`，
        // 故 Visit 传 `&RefCell<HashMap<…>>`，Rewrite 在 Visit 写满后取 `&HashMap` 快照。
        fn visit(
            block: &StructuredStatement,
            scope: JumpScope,
            inside_loops: &RefCell<HashMap<i32, i32>>,
        ) {
            for statement in block_statements(block) {
                if let StructuredStatement::ForEach {
                    item: Some(item_expr),
                    ..
                } = statement
                    && let Some(item_id) = local_id(item_expr)
                {
                    let inside = StructuredExpressionWalk::count_locals(statement)
                        .get(&item_id)
                        .copied()
                        .unwrap_or(0);
                    *inside_loops.borrow_mut().entry(item_id).or_insert(0) += inside;
                }

                let _ = StructuredRewrite::map_children(
                    statement,
                    scope,
                    &|child: &StructuredStatement, inner: JumpScope| {
                        visit(child, inner, inside_loops);
                        child.clone()
                    },
                );
            }
        }

        visit(body, JumpScope::root(None), &inside_loops);
        if inside_loops.borrow().is_empty() {
            return body.clone();
        }
        let inside_loops = inside_loops.into_inner();

        fn rewrite(
            block: &StructuredStatement,
            scope: JumpScope,
            inside_loops: &HashMap<i32, i32>,
            total: &IndexMap<i32, i32>,
        ) -> StructuredStatement {
            fn declares_default(statement: &StructuredStatement) -> Option<i32> {
                let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                    return None;
                };
                let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                    return None;
                };
                if is_default_or_uninitialized(value) {
                    local_id(target)
                } else {
                    None
                }
            }

            let kept: Vec<StructuredStatement> = block_statements(block)
                .iter()
                .filter(|statement| match declares_default(statement) {
                    None => true,
                    Some(declared_id) => match inside_loops.get(&declared_id) {
                        None => true,
                        Some(inside) => total.get(&declared_id).copied().unwrap_or(0) > *inside + 1,
                    },
                })
                .map(|statement| {
                    StructuredRewrite::map_children(
                        statement,
                        scope,
                        &|child: &StructuredStatement, inner: JumpScope| {
                            rewrite(child, inner, inside_loops, total)
                        },
                    )
                })
                .collect();
            StructuredStatementFactory::block(kept)
        }

        rewrite(body, JumpScope::root(None), &inside_loops, &total)
    }

    /// <summary>foreach 折完之后不再被提到的 `en = Default()` 提升声明删掉。</summary>
    fn drop_unused_defaults(body: &StructuredStatement) -> StructuredStatement {
        let mut mentioned: HashMap<i32, i32> = HashMap::new();
        for local in Self::semantics(body)
            .iter()
            .flat_map(|stmt| CoreWalk::all_statement(&stmt))
            .filter(|expr| matches!(&expr.kind, SemanticExpressionKind::Local { .. }))
        {
            if let Some(id) = local_id(&local) {
                *mentioned.entry(id).or_insert(0) += 1;
            }
        }

        let kept: Vec<StructuredStatement> = block_statements(body)
            .iter()
            .filter(|statement| {
                let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                    return true;
                };
                let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                    return true;
                };
                let Some(declared_id) = local_id(target) else {
                    return true;
                };
                if !is_default_or_uninitialized(value) {
                    return true;
                }
                mentioned.get(&declared_id).copied().unwrap_or(0) > 1
            })
            .cloned()
            .collect();
        StructuredStatementFactory::block(kept)
    }

    fn try_fold(
        statements: &[StructuredStatement],
        start: usize,
        fresh: &FreshIds,
    ) -> Option<(StructuredStatement, usize)> {
        // 至少 GetEnumerator + 循环两条：空 Dispose 的 bl 在降层时整条丢掉，循环后面不一定还有语句。
        if start + 1 >= statements.len() {
            return None;
        }
        let (bound_enumerator, collection) = Self::try_get_enumerator(&statements[start])?;

        // 结构体枚举器经 sret 落进栈槽时调用上没挂结果局部，作用域提升又会把
        // `en = Default()` 放在 GetEnumerator 与 while 之间：跳过那句，枚举器局部从 while 的 MoveNext 接收者认。
        let mut cursor = start + 1;
        let mut hoisted: Option<Arc<SemanticExpression>> = None;
        if let StructuredStatement::Semantic { statement: sem, .. } = &statements[cursor]
            && let SemanticStatementKind::Assign { target, value } = &sem.kind
            && local_id(target).is_some()
            && is_default_or_uninitialized(value)
        {
            hoisted = Some(target.clone());
            cursor += 1;
        }

        // 编译器会把循环不变量（SIMD 常量 `v9 = dup(#inf)`、纯算术）提到 GetEnumerator 与循环之间。
        // 这些语句不依赖枚举器、也没有副作用，挪到 foreach 前面不改变语义。
        let mut invariants: Vec<StructuredStatement> = Vec::new();

        // GetEnumerator 的结果已有局部时，那句提升声明若是别的局部的（内层 foreach 的 `en2 = Default()` 被作用域规整
        // 提到了这里：g2 ABsHandler.ConfigureGAGlobalCustomEventFields），它只是一句没有副作用的声明，同循环不变量一样挪到前面。
        if let (Some(other), Some(result)) = (&hoisted, &bound_enumerator)
            && local_id(other) != local_id(result)
        {
            invariants.push(statements[cursor - 1].clone());
            hoisted = None;
        }

        while cursor + 1 < statements.len() && Self::is_hoisted_invariant(&statements[cursor]) {
            invariants.push(statements[cursor].clone());
            cursor += 1;
        }

        if cursor >= statements.len() {
            return None;
        }

        // 有 finally 时循环包在 try 里；没有可抛调用时 clang 不发落地点，循环直接裸露。
        // 归约失败时循环是 `L: if (MoveNext) { …; goto L } else Dispose`，不是 while。
        // try 已经收成 finally 的，Dispose 在 finally 里，try 之后没有第二份。
        let mut guarded: Option<StructuredStatement> = None;
        let mut enumerator: Option<Arc<SemanticExpression>> = None;
        let mut item: Option<Arc<SemanticExpression>> = None;
        let mut body_block: StructuredStatement =
            StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let mut evidence: EvidenceSet = statements[cursor].evidence().clone();
        // 取 Current 的那一句带着转换（castclass / unbox.any）：循环变量的类型是源码里写出来的那个。
        let mut converted = false;
        let mut after_loop: i32 = -1;
        let mut goto_form = false;
        let mut trailing_exit: Option<StructuredStatement> = None;

        if matches!(&statements[cursor], StructuredStatement::Try { .. }) {
            let candidate = statements[cursor].clone();
            guarded = Some(candidate.clone());
            let (cand_is_finally, cand_body) = match &candidate {
                StructuredStatement::Try {
                    body, is_finally, ..
                } => (*is_finally, body.clone()),
                _ => unreachable!(),
            };
            let mut only: Option<StructuredStatement> = None;
            let cand_statements = block_statements(&cand_body);
            if cand_statements.len() == 1
                && matches!(&cand_statements[0], StructuredStatement::While { .. })
            {
                only = Some(cand_statements[0].clone());
            } else if cand_is_finally && cand_statements.len() == 2 {
                // try 体是循环加一句 return（循环头出口的收尾被抄进了 try：VoodooSauceCore.InstantiateChildClass 的 `return t;`）。
                // 值是局部 / 形参 / 常量，finally 只碰枚举器：挪到 foreach 之后一样（C# 的 return 先求值、再跑 finally）。
                if matches!(&cand_statements[0], StructuredStatement::While { .. })
                    && let StructuredStatement::Semantic { statement: sem, .. } =
                        &cand_statements[1]
                    && let SemanticStatementKind::Return { value } = &sem.kind
                    && value.as_ref().is_none_or(|v| {
                        matches!(
                            &v.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                                | SemanticExpressionKind::Constant { .. }
                        )
                    })
                {
                    only = Some(cand_statements[0].clone());
                    trailing_exit = Some(cand_statements[1].clone());
                }
            }

            let mut matched = false;
            if let Some(only_stmt) = &only
                && let Some(from_while) = Self::enumerator_of(only_stmt)
                && let Some(from_id) = local_id(&from_while)
                && Self::try_loop_shape(
                    only_stmt,
                    from_id,
                    &mut item,
                    &mut body_block,
                    &mut converted,
                )
            {
                enumerator = Some(from_while);
                evidence = only_stmt.evidence().clone();
                matched = true;
            }

            if !matched {
                let mut enum_out = collection.clone();
                let mut item_out: Option<Arc<SemanticExpression>> = None;
                let mut body_out: StructuredStatement =
                    StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                let mut after_out: i32 = 0;
                let mut evidence_out = EvidenceSet::empty();
                let mut converted_out = false;
                if Self::try_goto_loop_shape(
                    cand_statements,
                    0,
                    fresh,
                    false,
                    &mut enum_out,
                    &mut item_out,
                    &mut body_out,
                    &mut after_out,
                    &mut evidence_out,
                    &mut converted_out,
                ) {
                    enumerator = Some(enum_out);
                    item = item_out;
                    body_block = body_out;
                    evidence = evidence_out;
                    converted = converted_out;
                    goto_form = true;
                    matched = true;
                }
            }
            if !matched {
                return None;
            }
        } else {
            if matches!(&statements[cursor], StructuredStatement::While { .. })
                && let Some(from_bare) = Self::enumerator_of(&statements[cursor])
                && let Some(from_id) = local_id(&from_bare)
                && Self::try_loop_shape(
                    &statements[cursor],
                    from_id,
                    &mut item,
                    &mut body_block,
                    &mut converted,
                )
            {
                enumerator = Some(from_bare);
                evidence = statements[cursor].evidence().clone();
            } else {
                let mut enum_out = collection.clone();
                let mut item_out: Option<Arc<SemanticExpression>> = None;
                let mut body_out: StructuredStatement =
                    StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
                let mut after_out: i32 = -1;
                let mut evidence_out = EvidenceSet::empty();
                let mut converted_out = false;
                if Self::try_goto_loop_shape(
                    statements,
                    cursor,
                    fresh,
                    true,
                    &mut enum_out,
                    &mut item_out,
                    &mut body_out,
                    &mut after_out,
                    &mut evidence_out,
                    &mut converted_out,
                ) {
                    enumerator = Some(enum_out);
                    item = item_out;
                    body_block = body_out;
                    evidence = evidence_out;
                    converted = converted_out;
                    after_loop = after_out;
                    goto_form = true;
                } else {
                    return None;
                }
            }
        }

        let enumerator = enumerator?;
        let enumerator_id = local_id(&enumerator)?;

        let finally_shape = matches!(
            &guarded,
            Some(StructuredStatement::Try {
                is_finally: true,
                ..
            })
        );
        // 裸 while 之后没有 Dispose 调用：结构体枚举器的 Dispose 若被证明是空方法（入口第一条指令就是 ret），
        // 它的 bl 在降层时已经整条丢掉，foreach 隐含的 finally 没有留下任何痕迹——这不是源码里没写 Dispose。
        // il2cpp 有时仍留着 finally 的异常路骨架（存异常、重抛，见 IsRethrowOnly）：那也是空 finally。
        let dispose_length = Self::dispose_length(statements, cursor + 1, enumerator_id, fresh);
        let rethrow_ok = match &guarded {
            None => true,
            Some(g) => {
                matches!(
                    g,
                    StructuredStatement::Try {
                        is_finally: false,
                        ..
                    }
                ) && Self::is_rethrow_only(g)
            }
        };
        let dispose_elided = !goto_form
            && dispose_length == 0
            && rethrow_ok
            && Self::dispose_is_empty(fresh, &enumerator);
        if after_loop < 0 {
            after_loop = if finally_shape || dispose_elided {
                (cursor + 1) as i32
            } else {
                cursor as i32 + 1 + dispose_length
            };
        }

        let trace = crate::cached_env!("IL2CPP_TRACE_FOREACH") == Some("1");
        let enumerator_name = local_preferred_name(&enumerator);
        let no = |why: &str| {
            if trace {
                eprintln!(
                    "[foreach] 枚举器 {} {} 放弃：{}（guarded={} finally={} goto={} dispose={} elided={}）",
                    enumerator_id,
                    enumerator_name.as_deref().unwrap_or(""),
                    why,
                    guarded.is_some(),
                    finally_shape,
                    goto_form,
                    dispose_length,
                    dispose_elided,
                );
            }
        };

        let collection_locals: HashSet<i32> = CoreWalk::all(Some(&collection))
            .iter()
            .filter_map(|local| local_id(local))
            .collect();
        if matches!(&bound_enumerator, Some(bound) if local_id(bound) != Some(enumerator_id))
            || matches!(&hoisted, Some(h) if local_id(h) != Some(enumerator_id))
            || invariants.iter().any(|statement| {
                Self::mentions(statement, enumerator_id)
                    || collection_locals
                        .iter()
                        .any(|id| StructuredLocalWrites::writes(statement, *id))
                    || StructuredExpressionWalk::all(statement)
                        .iter()
                        .filter_map(|local| local_id(local))
                        .any(|id| StructuredLocalWrites::writes_expression(&collection, id))
            })
            || finally_shape
                && !matches!(&guarded, Some(g) if Self::is_dispose_only(handler_block(g), enumerator_id, fresh))
            || !finally_shape
                && !dispose_elided
                && (guarded.is_some() || !goto_form)
                && dispose_length == 0
        {
            no("枚举器对不上或 Dispose 不成形");
            return None;
        }

        // Current 没有单独赋给局部、而是内联在体里各处（`sb.AppendLine(en._current)`）时，造一个循环变量
        // 把这些读换掉。对于可能含副作用或会抛异常的非值类型自定义枚举器，仅当 Current 在循环体顶层被无条件读取时才提升到循环头。
        if item.is_none()
            && Self::reads_current(&body_block, enumerator_id)
            && (Self::is_known_pure_struct_enumerator(&enumerator.ty)
                || Self::reads_current_unconditionally(&body_block, enumerator_id))
        {
            let Some(made) = Self::fresh_item(fresh, &body_block, enumerator_id) else {
                no("造循环变量失败");
                return None;
            };
            item = Some(made.clone());
            body_block = Self::replace_current_reads(&body_block, enumerator_id, &made);
        }

        // 体开头取过 Current，体里又读了一次（`current = en.Current; value = en.Current.Value`，标量替换把两次读拆开了）：循环变量没被改写时就是它。
        if let Some(taken) = item.clone()
            && Self::reads_current(&body_block, enumerator_id)
            && !Self::semantics(&body_block).iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if Self::root_local_id(target) == local_id(&taken))
            })
        {
            body_block = Self::replace_current_reads(&body_block, enumerator_id, &taken);
        }

        // 体里不能再碰枚举器；处理器只能经 Dispose / personality / 续流副本碰它。挪出来的 return 也不能读枚举器与循环变量。
        if trailing_exit.as_ref().is_some_and(|exit_stmt| {
            Self::mentions(exit_stmt, enumerator_id)
                || item
                    .as_ref()
                    .and_then(|it| local_id(it))
                    .is_some_and(|id| Self::mentions(exit_stmt, id))
        }) {
            no("续流读枚举器");
            return None;
        }

        let handler_bad = match &guarded {
            Some(g) if !finally_shape && !dispose_elided => !Self::handler_is_finally_cleanup(
                handler_block(g),
                enumerator_id,
                slice_from(statements, after_loop),
            ),
            _ => false,
        };
        if Self::mentions(&body_block, enumerator_id) || handler_bad {
            no("体里还碰枚举器或处理器不是 finally");
            return None;
        }

        // try 之后（Dispose 之后）不能再读枚举器——直到它被下一个 GetEnumerator 重新装进去（两个连续的
        // foreach 常共用同一个栈槽）；循环变量在循环之后、被重新赋值之前还被读到的，源码就不是 foreach。
        if Self::read_before_rewrite(slice_from(statements, after_loop), enumerator_id) {
            no("循环后还读枚举器");
            return None;
        }

        // 循环之后还要读取到的那个元素（`current = e.Current; if (p) break; …; use(current)`），
        // 或循环体里按 ref/out 传参（如 Unsafe.As<T, long>(ref item)）或被直接改写的元素（ECMA-334 §13.9.5 禁止对 foreach 变量取 ref/赋值，CS1656/CS1657）：
        // 在循环体开头抄给可写局部。
        if let Some(escaping) = item.clone() {
            let escaping_id = local_id(&escaping);
            let is_escaping = escaping_id.is_some_and(|id| {
                Self::read_before_rewrite(slice_from(statements, after_loop), id)
                    || Self::used_as_writable_or_by_ref(&body_block, id)
            });
            if is_escaping {
                let Some(id) = escaping_id.and_then(|eid| fresh.take(eid)) else {
                    no("循环变量改名失败");
                    return None;
                };
                let own = make_local(
                    id,
                    local_preferred_name(&escaping),
                    &escaping.ty,
                    &escaping.evidence,
                );
                let mut new_body: Vec<StructuredStatement> = vec![semantic_structured(
                    assign_statement(escaping.clone(), own.clone(), &evidence),
                    evidence.clone(),
                )];
                new_body.extend(block_statements(&body_block).iter().cloned());
                body_block = StructuredStatementFactory::block(new_body);
                item = Some(own);
            }
            // 循环变量在循环外另有出现（两个 foreach 共用一个槽、或作用域提升的 `item = Default()`）时，
            // foreach 自己的声明会和外面的撞车：体内改用一个新局部。
            else if escaping_id.is_some_and(|id| {
                statements
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| (*idx as i32) < start as i32 || (*idx as i32) >= after_loop)
                    .any(|(_, stmt)| Self::mentions(stmt, id))
            }) {
                let Some(id) = escaping_id.and_then(|eid| fresh.take(eid)) else {
                    no("循环变量改名失败");
                    return None;
                };
                let renamed = make_local(
                    id,
                    local_preferred_name(&escaping),
                    &escaping.ty,
                    &escaping.evidence,
                );
                body_block = Self::rewrite_expressions_block(&body_block, &|expression: Arc<
                    SemanticExpression,
                >| {
                    if local_id(&expression) == escaping_id {
                        renamed.clone()
                    } else {
                        expression
                    }
                });
                item = Some(renamed);
            }
        }

        let typed_item = item.as_ref().is_some_and(|typed| {
            (Self::is_untyped_enumerator(&enumerator) || converted)
                && Self::is_specific_item_type(&typed.ty)
        });
        let mut folded = StructuredStatement::ForEach {
            item: item.clone(),
            collection: collection.clone(),
            body: Box::new(body_block),
            evidence: evidence.clone(),
            typed_item,
        };
        if !invariants.is_empty() {
            let mut all = invariants;
            all.push(folded);
            folded = StructuredStatementFactory::block(all);
        }

        if let Some(exit_stmt) = trailing_exit {
            folded = StructuredStatementFactory::block([folded, exit_stmt]);
        }

        let consumed = (after_loop - 1).max(0) as usize;
        Some((folded, consumed))
    }

    /// <summary>
    /// 循环体里是否直接改写 `local_id_value`、或其本身作为 ref/out 实参传入（如 `Unsafe.As&lt;T, long&gt;(ref item)`）：
    /// ECMA-334 §13.9.5 规定 foreach 迭代变量为只读变量，不允许赋值或按 ref/out 传递（CS1656 / CS1657）。
    /// </summary>
    fn used_as_writable_or_by_ref(body: &StructuredStatement, local_id_value: i32) -> bool {
        fn by_ref_argument(
            arguments: &[SemanticExpression],
            parameter_types: &[TypeConstraint],
            local_id_value: i32,
        ) -> bool {
            for i in 0..arguments.len().min(parameter_types.len()) {
                if let TypeConstraint::ManagedByRef { direction, .. } = &parameter_types[i]
                    && *direction != ByRefDirection::In
                    && local_id(&arguments[i]) == Some(local_id_value)
                {
                    return true;
                }
            }
            false
        }

        for statement in Self::semantics(body) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && (local_id(target) == Some(local_id_value)
                    || (matches!(&target.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(recv), .. }
                        if matches!(recv.ty, TypeConstraint::ManagedValue { .. }))
                        && Self::root_local_id(target) == Some(local_id_value)))
            {
                return true;
            }

            for expr in CoreWalk::all_statement(&statement) {
                match &expr.kind {
                    SemanticExpressionKind::Unary { operator, operand }
                        if matches!(operator.as_ref(), "&" | "ref" | "out")
                            && local_id(operand) == Some(local_id_value) =>
                    {
                        return true;
                    }
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } if !parameter_types.is_empty() => {
                        if by_ref_argument(arguments, parameter_types, local_id_value) {
                            return true;
                        }
                    }
                    SemanticExpressionKind::NewObject {
                        arguments,
                        parameter_types,
                        ..
                    } if !parameter_types.is_empty() => {
                        if by_ref_argument(arguments, parameter_types, local_id_value) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }

        false
    }

    /// <summary>
    /// 非泛型的 `System.Collections.IEnumerator`，或 Hashtable / SortedList 交回的 `IDictionaryEnumerator`：Current 声明成 object
    /// （iTween.CleanArgs 的 `foreach (DictionaryEntry item in args)` 写成 var 就成了 object，`item.Key` 编不过）。
    /// </summary>
    fn is_untyped_enumerator(enumerator: &SemanticExpression) -> bool {
        matches!(&enumerator.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if key.namespace.as_ref() == "System.Collections"
                && matches!(key.name.as_ref(), "IEnumerator" | "IDictionaryEnumerator"))
    }

    /// <summary>循环变量有比 object 更具体的类型：那是 castclass / unbox.any 的目标。</summary>
    fn is_specific_item_type(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object" =>
            {
                false
            }
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedValue { .. }
            | TypeConstraint::Enum { .. } => true,
            _ => false,
        }
    }

    /// <summary>
    /// 空 finally 的异常路：il2cpp 把捕获的异常存进一个槽（2021.2 起是 `FinallyHelper::StoreException`，m_Exception 在偏移 0；
    /// 更早是 `__last_unhandled_exception`），跑 finally 体，再把它重抛。finally 体为空时处理器里只剩 personality、
    /// 把 `e` 存进槽的写和 `throw e`——没有任何源码层面的动作。存的槽在哪不看：重抛之后这个帧就没了。
    /// clang 给生命期不相交的栈槽染色复用，异常槽常与 try 之后已死的结构体枚举器共用一格，帧变量恢复后那次存成了
    /// `enumerator._list = e`（trench TrenchEnemy.Attack、SoundManager 共 9 处）：写进值类型局部（及其值类型字段链）
    /// 的同样是本帧的存储。写进引用（堆上对象）的不算——重抛之后还看得见。
    /// </summary>
    fn is_rethrow_only(guarded: &StructuredStatement) -> bool {
        fn is_personality(value: &SemanticExpression) -> bool {
            StructuredCxxPersonality::is_begin_catch(value)
                || StructuredCxxPersonality::is_personality_value(value)
        }

        fn is_frame_storage(target: &SemanticExpression) -> bool {
            match &target.kind {
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } => {
                    matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                        && (local_id(receiver).is_some() || is_frame_storage(receiver))
                }
                _ => false,
            }
        }

        fn unconverted(value: &SemanticExpression) -> &SemanticExpression {
            let mut current = value;
            while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
                if operator.as_ref() != "cast" {
                    break;
                }
                current = operand;
            }
            current
        }

        let StructuredStatement::Try {
            handler, exception, ..
        } = guarded
        else {
            return false;
        };
        let visible = visible_statements(handler);
        if visible.is_empty() {
            return false;
        }
        let thrown_id = match &visible[visible.len() - 1] {
            StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                SemanticStatementKind::Throw { value, .. } => match local_id(value) {
                    Some(id) => id,
                    None => return false,
                },
                _ => return false,
            },
            _ => return false,
        };
        if let Some(caught) = exception
            && local_id(caught) != Some(thrown_id)
        {
            return false;
        }

        visible[..visible.len() - 1]
            .iter()
            .all(|statement| match statement {
                StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                    SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                        !arguments.is_empty() && local_id(&arguments[0]) == Some(thrown_id)
                    }
                    SemanticStatementKind::Assign { target, value } => {
                        if local_id(target).is_some() {
                            is_personality(value)
                        } else if matches!(&target.kind, SemanticExpressionKind::Field { .. }) {
                            is_frame_storage(target)
                                && local_id(unconverted(value)) == Some(thrown_id)
                        } else {
                            false
                        }
                    }
                    SemanticStatementKind::Expression { value } => is_personality(value),
                    _ => false,
                },
                _ => false,
            })
    }

    fn dispose_is_empty(fresh: &FreshIds, enumerator: &SemanticExpression) -> bool {
        let Some(lookup) = &fresh.empty_methods else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty, .. } = &enumerator.ty else {
            return false;
        };
        lookup.is_empty_instance_method(ty, "Dispose")
    }

    /// <summary>finally 里只有一份 Dispose（`DisposeLength` 认的那几种，外加不可见句）。</summary>
    fn is_dispose_only(
        handler: &StructuredStatement,
        enumerator_id: i32,
        fresh: &FreshIds,
    ) -> bool {
        let visible = visible_statements(handler);
        !visible.is_empty()
            && Self::dispose_length(&visible, 0, enumerator_id, fresh) as usize == visible.len()
    }

    /// <summary>
    /// 从 `index` 起的 finally 副本（try 之后正常路上那份、finally 体、goto 形的出口臂）占几句，不是就返回 0。
    /// C# 规范的 foreach 展开里 finally 只有这几种：枚举器类型实现 IDisposable 时是 `en.Dispose()`
    /// （引用类型带 `if (en != null)`）；不 sealed、又不实现 IDisposable 的（非泛型 `IEnumerator`）是
    /// `IDisposable d = en as IDisposable; if (d != null) d.Dispose();`——两句，d 是编译器的临时量，别处不出现；
    /// sealed 且不实现的根本没有 finally（不归这里）。
    /// </summary>
    fn dispose_length(
        statements: &[StructuredStatement],
        index: usize,
        enumerator_id: i32,
        fresh: &FreshIds,
    ) -> i32 {
        if index >= statements.len() {
            return 0;
        }

        if Self::is_dispose(&statements[index], enumerator_id) {
            return 1;
        }

        if index + 1 >= statements.len() {
            return 0;
        }
        let alias_id = match &statements[index] {
            StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                SemanticStatementKind::Assign { target, value } => {
                    let Some(alias_id) = local_id(target) else {
                        return 0;
                    };
                    match &value.kind {
                        SemanticExpressionKind::Unary { operator, operand }
                            if operator.as_ref() == "as" =>
                        {
                            if !Self::is_enumerator(Some(operand), enumerator_id) {
                                return 0;
                            }
                            alias_id
                        }
                        _ => return 0,
                    }
                }
                _ => return 0,
            },
            _ => return 0,
        };
        if !Self::is_dispose(&statements[index + 1], alias_id) {
            return 0;
        }

        let mut local = 0i32;
        for statement in &statements[index..index + 2] {
            for semantic in Self::semantics(statement) {
                for expr in CoreWalk::all_statement(&semantic) {
                    if local_id(&expr) == Some(alias_id) {
                        local += 1;
                    }
                }
            }
        }
        if fresh.mention_count(alias_id) == local {
            2
        } else {
            0
        }
    }

    /// <summary>
    /// 提到循环前面的不变量：给局部赋一个没有调用、没有内存读的纯表达式（常量、寄存器算术、
    /// `arm64.dup` 这类 lane 常量、栈上值类型的字段：`float y = desiredPos.y`），
    /// 或作用域提升放在这里的声明（`v = Default()`，几个局部各一句：sa RagdollBuilder.BuildCapsules）。
    /// GetEnumerator 改不到这些值，挪到它前面不改变语义。
    /// </summary>
    fn is_hoisted_invariant(statement: &StructuredStatement) -> bool {
        let StructuredStatement::Semantic { statement: sem, .. } = statement else {
            return false;
        };
        let SemanticStatementKind::Assign { target, value } = &sem.kind else {
            return false;
        };
        if local_id(target).is_none() {
            return false;
        }

        for expression in CoreWalk::all(Some(value)) {
            match &expression.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. } => continue,
                SemanticExpressionKind::Binary { operator, .. }
                    if !matches!(operator.as_ref(), "/" | "%") =>
                {
                    continue;
                }
                SemanticExpressionKind::Unary { operator, .. }
                    if !matches!(
                        operator.as_ref(),
                        "++" | "--" | "post++" | "post--" | "cast" | "unbox"
                    ) =>
                {
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "Default" | "Uninitialized") =>
                {
                    continue;
                }
                // 仅允许外提严格无外部副作用的纯空/容量缓冲区构造（如 StringBuilder / List<T> / Dictionary<K,V> / HashSet<T>），
                // 绝不外提任意 `new System.*(...)`（如 FileStream / Mutex / HttpClient / List<T>(collection)）。
                SemanticExpressionKind::NewObject { .. }
                    if Self::is_pure_empty_container_ctor(&expression) =>
                {
                    continue;
                }
                SemanticExpressionKind::Field { .. }
                    if StructuredLocalWrites::stack_root(&expression).is_some() =>
                {
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref().starts_with("arm64.") && !name.as_ref().contains("ld") =>
                {
                    continue;
                }
                _ => return false,
            }
        }

        true
    }

    fn is_pure_empty_container_ctor(created: &SemanticExpression) -> bool {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &created.kind
        else {
            return false;
        };
        let ok_type = match (object_type.namespace.as_ref(), object_type.name.as_ref()) {
            ("System.Text", "StringBuilder") => true,
            (
                "System.Collections.Generic",
                "List`1" | "Dictionary`2" | "HashSet`1" | "Queue`1" | "Stack`1",
            ) => true,
            _ => false,
        };
        if !ok_type {
            return false;
        }

        // 只认无参构造，或单整数容量构造（且不含负常数）。传入另一个集合的构造会读取该集合，不安全。
        arguments.is_empty()
            || (arguments.len() == 1
                && matches!(arguments[0].ty, TypeConstraint::Integer { .. })
                && !matches!(
                    SemanticConstants::try_int64(&arguments[0]),
                    Some(cap) if cap < 0
                ))
    }

    /// <summary>while 条件（或 `x = en.MoveNext()` 首句）里 MoveNext 的接收者。</summary>
    fn enumerator_of(loop_stmt: &StructuredStatement) -> Option<Arc<SemanticExpression>> {
        let StructuredStatement::While {
            condition, body, ..
        } = loop_stmt
        else {
            return None;
        };
        let mut move_next: &SemanticExpression = condition;
        if !Self::is_any_move_next(move_next) {
            let body_statements = block_statements(body);
            if let Some(StructuredStatement::Semantic { statement: sem, .. }) =
                body_statements.first()
                && let SemanticStatementKind::Assign { value, .. } = &sem.kind
            {
                move_next = value;
            }
        }

        let mut current = move_next;
        for _ in 0..3 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() != "!" => {
                    current = operand;
                }
                _ => break,
            }
        }

        let receiver = match &current.kind {
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } if Self::method_name(current) == "MoveNext" => receiver.clone(),
            _ => return None,
        };

        let mut target: &SemanticExpression = &receiver;
        for _ in 0..3 {
            match &target.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    target = operand;
                }
                _ => break,
            }
        }

        if local_id(target).is_some() {
            Some(Arc::new(target.clone()))
        } else {
            None
        }
    }

    pub(crate) fn is_any_move_next(expression: &SemanticExpression) -> bool {
        let mut current = expression;
        for _ in 0..3 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() != "!" => {
                    current = operand;
                }
                _ => break,
            }
        }

        matches!(&current.kind, SemanticExpressionKind::Call { .. })
            && Self::method_name(current) == "MoveNext"
    }

    /// <summary>
    /// `en = coll.GetEnumerator()`，或结构体枚举器经 sret 写进局部的 `coll.GetEnumerator()`
    /// （调用的 `SemanticExpression.Call.StructureReturn` 是那个局部）。
    /// </summary>
    fn try_get_enumerator(
        statement: &StructuredStatement,
    ) -> Option<(Option<Arc<SemanticExpression>>, Arc<SemanticExpression>)> {
        let StructuredStatement::Semantic { statement: sem, .. } = statement else {
            return None;
        };
        match &sem.kind {
            SemanticStatementKind::Assign { target, value } if local_id(target).is_some() => {
                let source = Self::collection_of(value)?;
                Some((Some(target.clone()), source))
            }
            SemanticStatementKind::Expression { value } => {
                let source = Self::collection_of(value)?;
                // sret 写进栈槽的结构体枚举器：调用上可能挂着结果局部，也可能没有。
                let enumerator = match &value.kind {
                    SemanticExpressionKind::Call {
                        structure_return: Some(sret),
                        ..
                    } if local_id(sret).is_some() => Some(sret.clone()),
                    _ => None,
                };
                Some((enumerator, source))
            }
            _ => None,
        }
    }

    /// <summary>`coll.GetEnumerator()`（可带一层转换）→ coll。</summary>
    fn collection_of(value: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let mut current = value;
        for _ in 0..3 {
            match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = operand;
                }
                _ => break,
            }
        }

        match &current.kind {
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                arguments,
                ..
            } if arguments.is_empty() && Self::method_name(current) == "GetEnumerator" => {
                Some(receiver.clone())
            }
            _ => None,
        }
    }

    fn method_name(call: &SemanticExpression) -> String {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return String::new();
        };
        let name: &str = match method {
            Some(m) => m.name.as_ref(),
            None => display_name.as_ref(),
        };
        match name.rfind('.') {
            Some(dot) => name[dot + 1..].to_owned(),
            None => name.to_owned(),
        }
    }

    /// <summary>
    /// `en.Dispose()`，或引用类型枚举器的 `if (en != null) en.Dispose();`——C# 编译器给 foreach 生成的 finally
    /// 本来就是后者（落地点那份里 en 已证非空，clang 删了判空；正常路上的副本还带着）。
    /// </summary>
    fn is_dispose(statement: &StructuredStatement, enumerator_id: i32) -> bool {
        let direct = match statement {
            StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                SemanticStatementKind::Expression { value } => match &value.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        ..
                    } => {
                        Self::method_name(value) == "Dispose"
                            && arguments.is_empty()
                            && Self::is_enumerator(receiver.as_deref(), enumerator_id)
                    }
                    _ => false,
                },
                _ => false,
            },
            _ => false,
        };
        if direct {
            return true;
        }

        let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            ..
        } = statement
        else {
            return false;
        };
        let visible: Vec<&StructuredStatement> = block_statements(then)
            .iter()
            .filter(|item| !StructuredContinuation::is_invisible(item))
            .collect();
        if visible.len() != 1 || !Self::is_dispose(visible[0], enumerator_id) {
            return false;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return false;
        };
        operator.as_ref() == "!="
            && ((Self::is_enumerator(Some(left), enumerator_id)
                && StructuredCompilerCheck::is_null_like(right))
                || (Self::is_enumerator(Some(right), enumerator_id)
                    && StructuredCompilerCheck::is_null_like(left)))
    }

    fn is_enumerator(expression: Option<&SemanticExpression>, enumerator_id: i32) -> bool {
        let mut current = expression;
        for _ in 0..3 {
            match current {
                Some(expr) => match &expr.kind {
                    SemanticExpressionKind::Unary { operand, .. } => {
                        current = Some(operand);
                    }
                    _ => break,
                },
                None => break,
            }
        }

        matches!(current, Some(expr) if local_id(expr) == Some(enumerator_id))
    }

    /// <summary>
    /// `while (en.MoveNext()) { cur = en.Current; … }`，或 `while (true) { x = en.MoveNext(); if (!x) break; … }`。
    /// </summary>
    fn try_loop_shape(
        loop_stmt: &StructuredStatement,
        enumerator_id: i32,
        item: &mut Option<Arc<SemanticExpression>>,
        body: &mut StructuredStatement,
        converted: &mut bool,
    ) -> bool {
        *item = None;
        *converted = false;
        let StructuredStatement::While {
            condition,
            body: loop_body,
            ..
        } = loop_stmt
        else {
            return false;
        };
        *body = loop_body.as_ref().clone();
        let mut statements: Vec<StructuredStatement> = block_statements(loop_body).to_vec();
        if !Self::is_move_next(condition, enumerator_id) {
            if !matches!(SemanticConstants::try_int64(condition), Some(v) if v != 0)
                || statements.len() < 2
            {
                return false;
            }

            // x = en.MoveNext(); if (!x) break;
            let flag_id = match &statements[0] {
                StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                    SemanticStatementKind::Assign { target, value } => match local_id(target) {
                        Some(id) if Self::is_move_next(value, enumerator_id) => id,
                        _ => return false,
                    },
                    _ => return false,
                },
                _ => return false,
            };
            let shape_ok = match &statements[1] {
                StructuredStatement::If {
                    condition: exit,
                    then,
                    otherwise: None,
                    ..
                } => {
                    let then_statements = block_statements(then);
                    then_statements.len() == 1
                        && matches!(&then_statements[0], StructuredStatement::Break { .. })
                        && Self::is_negation_of(exit, flag_id)
                }
                _ => false,
            };
            if !shape_ok {
                return false;
            }

            statements.drain(0..2);
        }

        *item = Self::take_item(&mut statements, enumerator_id, converted);
        *body = StructuredStatementFactory::block(statements);
        true
    }

    /// <summary>
    /// 体开头的 `x = en.Current` 是循环变量（取出后从体里删掉）。闭包环境分配时字段清零，标量替换后清零落在它前面
    /// （sa ChatManager.FilterWithPreprocessors：`foreach (var p in list) { Result result = null; Run(() => result = p.Process()); }`
    /// 成了 `result = null; p = en.Current;`）：前面只是给别的局部赋常量 / 默认值 / 别的局部或形参、不碰 x 时，
    /// 与取 Current 换了先后也一样（碰了枚举器的体整个不收）。
    /// </summary>
    /// <param name="converted">
    /// 取出来的那一句是 `x = (T)en.Current`：C# 的 `foreach (T x in c)` 按声明的类型给每个元素插一次显式转换（castclass / unbox.any），
    /// 机器码里就是这次转换。循环变量得写出 T——写 `var` 是元素类型（Spine SkeletonJson 的 `foreach (Dictionary&lt;string, object&gt; boneMap in (List&lt;object&gt;)root["bones"])`
    /// 写成 var 之后 `boneMap.ContainsKey` / `boneMap["parent"]` 落在 object 上，一个文件四十几处编译错误）。
    /// </param>
    fn take_item(
        statements: &mut Vec<StructuredStatement>,
        enumerator_id: i32,
        converted: &mut bool,
    ) -> Option<Arc<SemanticExpression>> {
        *converted = false;
        for index in 0..statements.len() {
            let (target_id, target, value) = match &statements[index] {
                StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                    SemanticStatementKind::Assign { target, value } => match local_id(target) {
                        Some(id) => (id, target.clone(), value.clone()),
                        None => return None,
                    },
                    _ => return None,
                },
                _ => return None,
            };

            if Self::is_current(&value, enumerator_id) {
                if statements[..index]
                    .iter()
                    .any(|statement| Self::mentions(statement, target_id))
                {
                    return None;
                }

                statements.remove(index);
                *converted = Self::is_converted_current(&value);
                return Some(target);
            }

            if !(matches!(
                &value.kind,
                SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
            ) || is_default_or_uninitialized(&value))
            {
                return None;
            }
        }

        None
    }

    /// <summary>
    /// 归约失败时的 foreach：`L: if (en.MoveNext()) { cur = en.Current; …; goto L } else Dispose`，
    /// 或 `L: if (!en.MoveNext()) Dispose; else { …; goto L }`。
    /// 2020–6000 的 C# 编译器都是这一套 MoveNext/Current/Dispose，和 Unity 版本无关。
    /// </summary>
    #[allow(clippy::too_many_arguments)]
    fn try_goto_loop_shape(
        statements: &[StructuredStatement],
        start: usize,
        fresh: &FreshIds,
        require_sibling_dispose: bool,
        enumerator: &mut Arc<SemanticExpression>,
        item: &mut Option<Arc<SemanticExpression>>,
        body: &mut StructuredStatement,
        after_loop: &mut i32,
        evidence: &mut EvidenceSet,
        converted: &mut bool,
    ) -> bool {
        *item = None;
        *converted = false;
        *body = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        *after_loop = start as i32;
        *evidence = EvidenceSet::empty();

        let mut cursor = start;
        let mut label: Option<Arc<str>> = None;
        if cursor < statements.len() {
            if let StructuredStatement::Label { name, .. } = &statements[cursor] {
                label = Some(name.clone());
                cursor += 1;
            }
        }

        if cursor >= statements.len() {
            return false;
        }
        let (condition, then_block, else_block, cond_evidence) = match &statements[cursor] {
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => (
                condition.clone(),
                then.clone(),
                otherwise.clone(),
                evidence.clone(),
            ),
            _ => return false,
        };

        let mut enumerator_out = enumerator.clone();
        let mut negated = false;
        if !Self::try_move_next_condition(&condition, &mut enumerator_out, &mut negated) {
            return false;
        }
        let Some(enumerator_id) = local_id(&enumerator_out) else {
            return false;
        };

        let looping = if negated {
            else_block.clone()
        } else {
            Some(then_block.clone())
        };
        let exiting = if negated {
            Some(then_block.clone())
        } else {
            else_block.clone()
        };
        let Some(looping) = looping else {
            return false;
        };
        let Some(label) = label else {
            return false;
        };
        let mut loop_body: StructuredStatement =
            StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        if !Self::ends_with_goto(&looping, &label, &mut loop_body) {
            return false;
        }

        let mut loop_statements: Vec<StructuredStatement> = block_statements(&loop_body).to_vec();
        *item = Self::take_item(&mut loop_statements, enumerator_id, converted);
        *body = StructuredStatementFactory::block(loop_statements);
        *evidence = cond_evidence;
        *enumerator = enumerator_out;

        if let Some(exiting) = &exiting
            && Self::is_dispose_only(exiting, enumerator_id, fresh)
        {
            *after_loop = (cursor + 1) as i32;
            return true;
        }

        if exiting.is_none()
            && require_sibling_dispose
            && Self::dispose_length(statements, cursor + 1, enumerator_id, fresh) > 0
        {
            let length = Self::dispose_length(statements, cursor + 1, enumerator_id, fresh);
            *after_loop = (cursor + 1) as i32 + length;
            return true;
        }

        if exiting.is_none() && !require_sibling_dispose {
            *after_loop = (cursor + 1) as i32;
            return true;
        }

        false
    }

    pub(crate) fn try_move_next_condition(
        condition: &SemanticExpression,
        enumerator: &mut Arc<SemanticExpression>,
        negated: &mut bool,
    ) -> bool {
        *negated = false;
        let mut current = condition;
        if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
            && operator.as_ref() == "!"
        {
            *negated = true;
            current = operand;
        }

        if !Self::is_any_move_next(current) {
            return false;
        }

        let mut peeled = current;
        for _ in 0..3 {
            match &peeled.kind {
                SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() != "!" => {
                    peeled = operand;
                }
                _ => break,
            }
        }

        let receiver = match &peeled.kind {
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } if Self::method_name(peeled) == "MoveNext" => receiver.clone(),
            _ => return false,
        };

        let mut target: &SemanticExpression = &receiver;
        for _ in 0..3 {
            match &target.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    target = operand;
                }
                _ => break,
            }
        }

        if local_id(target).is_some() {
            *enumerator = Arc::new(target.clone());
            true
        } else {
            false
        }
    }

    fn ends_with_goto(
        block: &StructuredStatement,
        label: &str,
        body: &mut StructuredStatement,
    ) -> bool {
        let mut statements: Vec<StructuredStatement> = block_statements(block).to_vec();
        while !statements.is_empty()
            && StructuredContinuation::is_invisible(statements.last().unwrap())
        {
            statements.pop();
        }

        let ends = matches!(
            statements.last(),
            Some(StructuredStatement::Goto { target_label, .. })
                if target_label.as_ref() == label
        );
        if statements.is_empty() || !ends {
            *body = block.clone();
            return false;
        }

        statements.pop();
        *body = StructuredStatementFactory::block(statements);
        true
    }

    fn is_move_next(expression: &SemanticExpression, enumerator_id: i32) -> bool {
        let mut current = expression;
        for _ in 0..3 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() != "!" => {
                    current = operand;
                }
                _ => break,
            }
        }

        match &current.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                arguments.is_empty()
                    && Self::method_name(current) == "MoveNext"
                    && Self::is_enumerator(receiver.as_deref(), enumerator_id)
            }
            _ => false,
        }
    }

    /// <summary>取 Current 的式子外面包着引用转换 / 拆箱（不是数值的截宽、扩展）。</summary>
    fn is_converted_current(expression: &SemanticExpression) -> bool {
        let mut current = expression;
        for _ in 0..3 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand } => {
                    if matches!(operator.as_ref(), "cast" | "castvalue")
                        && matches!(
                            current.ty,
                            TypeConstraint::ManagedReference { .. }
                                | TypeConstraint::ManagedValue { .. }
                                | TypeConstraint::Enum { .. }
                        )
                    {
                        return true;
                    }
                    current = operand;
                }
                _ => break,
            }
        }

        false
    }

    fn is_current(expression: &SemanticExpression, enumerator_id: i32) -> bool {
        let mut current = expression;
        for _ in 0..3 {
            match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = operand;
                }
                _ => break,
            }
        }

        match &current.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                arguments.is_empty()
                    && matches!(
                        Self::method_name(current).as_str(),
                        "get_Current" | "Current"
                    )
                    && Self::is_enumerator(receiver.as_deref(), enumerator_id)
            }
            SemanticExpressionKind::Field { key, receiver, .. } => {
                matches!(key.name.as_ref(), "Current" | "current" | "_current")
                    && Self::is_enumerator(receiver.as_deref(), enumerator_id)
            }
            _ => false,
        }
    }

    /// <summary>后续语句里枚举器在被重新赋值（GetEnumerator 的 sret / 直接赋值）之前有没有被读到。</summary>
    fn read_before_rewrite(following: &[StructuredStatement], enumerator_id: i32) -> bool {
        Self::first_access(following, enumerator_id) == Access::Read
    }

    /// <summary>
    /// 沿语句顺序第一次碰到它是读还是整颗重写。分支里的赋值只管那条分支：两条路都重写才算重写（`if (!found) item = -1; use(item);` 读到的还是循环留下的值）；
    /// 循环可能一次都不走、try / switch 说不清走了哪条，里面的赋值都不算；读就是读。
    /// </summary>
    fn first_access(statements: &[StructuredStatement], id: i32) -> Access {
        for statement in statements {
            match statement {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => {
                    if let SemanticStatementKind::Assign { target, value } = &semantic.kind
                        && local_id(target) == Some(id)
                        && !CoreWalk::all(Some(value))
                            .iter()
                            .any(|local| local_id(local) == Some(id))
                    {
                        return Access::Rewritten;
                    }

                    if let SemanticStatementKind::Expression { value } = &semantic.kind
                        && matches!(&value.kind, SemanticExpressionKind::Call { structure_return: Some(buffer), .. } if local_id(buffer) == Some(id))
                    {
                        return Access::Rewritten;
                    }

                    if CoreWalk::all_statement(semantic)
                        .iter()
                        .any(|local| local_id(local) == Some(id))
                    {
                        return Access::Read;
                    }
                }
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    ..
                } => {
                    if CoreWalk::all(Some(condition))
                        .iter()
                        .any(|local| local_id(local) == Some(id))
                    {
                        return Access::Read;
                    }

                    let first = Self::first_access(block_statements(then), id);
                    let second = match otherwise {
                        Some(otherwise) => Self::first_access(block_statements(otherwise), id),
                        None => Access::None,
                    };
                    if first == Access::Read || second == Access::Read {
                        return Access::Read;
                    }

                    if first == Access::Rewritten && second == Access::Rewritten {
                        return Access::Rewritten;
                    }
                }
                StructuredStatement::Block { .. } => {
                    let inner = Self::first_access(block_statements(statement), id);
                    if inner != Access::None {
                        return inner;
                    }
                }
                _ => {
                    // 循环、try、switch：里面第一次碰到是读就是读；是重写也可能没走到，接着往下看。
                    if Self::children(statement)
                        .iter()
                        .any(|child| Self::first_access(child, id) == Access::Read)
                        || Self::header(statement)
                            .iter()
                            .flat_map(|expr| CoreWalk::all(Some(expr)))
                            .any(|local| local_id(&local) == Some(id))
                    {
                        return Access::Read;
                    }
                }
            }
        }

        Access::None
    }

    fn children(statement: &StructuredStatement) -> Vec<&[StructuredStatement]> {
        match statement {
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => {
                vec![block_statements(body)]
            }
            StructuredStatement::Try { body, handler, .. } => {
                vec![block_statements(body), block_statements(handler)]
            }
            StructuredStatement::Switch { cases, default, .. } => {
                let mut result: Vec<&[StructuredStatement]> = cases
                    .iter()
                    .map(|case| match case {
                        StructuredStatement::SwitchCase { body, .. } => block_statements(body),
                        _ => &[],
                    })
                    .collect();
                result.push(block_statements(default));
                result
            }
            _ => Vec::new(),
        }
    }

    fn header(statement: &StructuredStatement) -> Vec<Arc<SemanticExpression>> {
        fn assign_value(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
            match &statement.kind {
                SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
                _ => None,
            }
        }

        match statement {
            StructuredStatement::While { condition, .. }
            | StructuredStatement::DoWhile { condition, .. } => {
                vec![condition.clone()]
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                ..
            } => {
                let mut result: Vec<Arc<SemanticExpression>> = Vec::new();
                if let Some(value) = assign_value(initializer) {
                    result.push(value);
                }
                result.push(condition.clone());
                if let Some(value) = assign_value(iterator) {
                    result.push(value);
                }
                result
            }
            StructuredStatement::ForEach { collection, .. } => {
                vec![collection.clone()]
            }
            StructuredStatement::Using { initializer, .. } => vec![initializer.clone()],
            StructuredStatement::Switch { selector, .. } => {
                vec![selector.clone()]
            }
            _ => Vec::new(),
        }
    }

    fn reads_current(body: &StructuredStatement, enumerator_id: i32) -> bool {
        Self::semantics(body)
            .iter()
            .flat_map(|stmt| CoreWalk::all_statement(&stmt))
            .any(|expression| Self::is_current(&expression, enumerator_id))
    }

    /// <summary>新的循环变量：编号取整个方法里没用过的，类型取自第一处 Current 读。</summary>
    fn fresh_item(
        fresh: &FreshIds,
        body: &StructuredStatement,
        enumerator_id: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let sample = Self::semantics(body)
            .iter()
            .flat_map(|stmt| CoreWalk::all_statement(&stmt))
            .find(|expression| Self::is_current(expression, enumerator_id))?;
        let id = fresh.take(enumerator_id)?;
        Some(make_local(
            id,
            Some(Arc::from("item")),
            &sample.ty,
            &sample.evidence,
        ))
    }

    fn replace_current_reads(
        body: &StructuredStatement,
        enumerator_id: i32,
        item: &Arc<SemanticExpression>,
    ) -> StructuredStatement {
        Self::rewrite_expressions_block(body, &|expression: Arc<SemanticExpression>| {
            if Self::is_current(&expression, enumerator_id) {
                item.clone()
            } else {
                expression
            }
        })
    }

    fn rewrite_expressions_block(
        block: &StructuredStatement,
        rewrite: &impl Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> StructuredStatement {
        match block {
            StructuredStatement::Block { .. } => {
                let mapped: Vec<StructuredStatement> = block_statements(block)
                    .iter()
                    .map(|statement| Self::rewrite_expressions_stmt(statement, rewrite))
                    .collect();
                StructuredStatementFactory::block(mapped)
            }
            _ => Self::rewrite_expressions_stmt(block, rewrite),
        }
    }

    fn rewrite_expressions_stmt(
        statement: &StructuredStatement,
        rewrite: &impl Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> StructuredStatement {
        fn map_expression(
            expression: &Arc<SemanticExpression>,
            rewrite: &impl Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
        ) -> Arc<SemanticExpression> {
            SemanticExpressionRewrite::expression(expression.clone(), rewrite, false)
        }

        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: SemanticExpressionRewrite::statement(semantic, rewrite, false),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => {
                Self::rewrite_expressions_block(statement, rewrite)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: map_expression(condition, rewrite),
                then: Box::new(Self::rewrite_expressions_stmt(then, rewrite)),
                otherwise: otherwise
                    .as_ref()
                    .map(|o| Box::new(Self::rewrite_expressions_stmt(o, rewrite))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: map_expression(condition, rewrite),
                body: Box::new(Self::rewrite_expressions_stmt(body, rewrite)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_expressions_stmt(body, rewrite)),
                condition: map_expression(condition, rewrite),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: SemanticExpressionRewrite::statement(initializer, rewrite, false),
                extra_initializers: if extra_initializers.is_empty() {
                    extra_initializers.clone()
                } else {
                    Arc::from(
                        extra_initializers
                            .iter()
                            .map(|extra| {
                                SemanticExpressionRewrite::statement(extra, rewrite, false)
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                condition: map_expression(condition, rewrite),
                iterator: SemanticExpressionRewrite::statement(iterator, rewrite, false),
                extra_iterators: if extra_iterators.is_empty() {
                    extra_iterators.clone()
                } else {
                    Arc::from(
                        extra_iterators
                            .iter()
                            .map(|extra| {
                                SemanticExpressionRewrite::statement(extra, rewrite, false)
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                body: Box::new(Self::rewrite_expressions_stmt(body, rewrite)),
                evidence: evidence.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: map_expression(collection, rewrite),
                body: Box::new(Self::rewrite_expressions_stmt(body, rewrite)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: map_expression(initializer, rewrite),
                body: Box::new(Self::rewrite_expressions_stmt(body, rewrite)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::GotoCase {
                case_value,
                evidence,
            } => StructuredStatement::GotoCase {
                case_value: case_value
                    .as_ref()
                    .map(|value| map_expression(value, rewrite)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: map_expression(selector, rewrite),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| match case {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: Arc::from(
                                    matches
                                        .iter()
                                        .map(|m| {
                                            (*map_expression(&Arc::new(m.clone()), rewrite)).clone()
                                        })
                                        .collect::<Vec<_>>(),
                                ),
                                body: Box::new(Self::rewrite_expressions_stmt(body, rewrite)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_expressions_stmt(default, rewrite)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::rewrite_expressions_stmt(body, rewrite)),
                handler: Box::new(Self::rewrite_expressions_stmt(handler, rewrite)),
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
                            .map(|clause| super::structured_ast::CatchClause {
                                body: Box::new(Self::rewrite_expressions_stmt(
                                    &clause.body,
                                    rewrite,
                                )),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.as_ref().map(|f| map_expression(f, rewrite)),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::rewrite_expressions_stmt(fin, rewrite))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn is_known_pure_struct_enumerator(ty: &TypeConstraint) -> bool {
        let TypeConstraint::ManagedValue { ty: owner, .. } = ty else {
            return false;
        };
        matches!(
            owner.namespace.as_ref(),
            "System.Collections.Generic" | "System.Collections"
        ) || (owner.name.as_ref().ends_with("Enumerator")
            && (owner.namespace.as_ref().starts_with("System.")
                || owner.namespace.as_ref().starts_with("Unity.")
                || owner.namespace.as_ref().starts_with("UnityEngine")))
    }

    fn reads_current_unconditionally(body: &StructuredStatement, enumerator_id: i32) -> bool {
        for statement in block_statements(body) {
            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
            {
                if CoreWalk::all_statement(semantic)
                    .iter()
                    .any(|expr| Self::is_current_read(expr, enumerator_id))
                {
                    return true;
                }

                if matches!(
                    semantic.kind,
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                ) {
                    return false;
                }

                continue;
            }

            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } = statement
            {
                if CoreWalk::all(Some(condition))
                    .iter()
                    .any(|expr| Self::is_current_read(expr, enumerator_id))
                {
                    return true;
                }

                // 若在顶层无条件分支前先遇到了条件分支，两臂均无条件读时才算无条件。
                if let Some(otherwise) = otherwise
                    && Self::reads_current_unconditionally(then, enumerator_id)
                    && Self::reads_current_unconditionally(otherwise, enumerator_id)
                {
                    return true;
                }

                return false;
            }

            return false;
        }

        false
    }

    fn is_current_read(expression: &SemanticExpression, enumerator_id: i32) -> bool {
        let call_ok = match &expression.kind {
            SemanticExpressionKind::Call { receiver, .. } => {
                Self::method_name(expression) == "get_Current"
                    && Self::is_enumerator(receiver.as_deref(), enumerator_id)
            }
            _ => false,
        };
        if call_ok {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static: false,
            } => {
                matches!(key.name.as_ref(), "Current" | "_current" | "current")
                    && Self::is_enumerator(receiver.as_deref(), enumerator_id)
            }
            _ => false,
        }
    }

    pub(crate) fn is_negation_of(condition: &SemanticExpression, flag_id: i32) -> bool {
        let negated = match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                local_id(operand) == Some(flag_id)
            }
            _ => false,
        };
        if negated {
            return true;
        }
        match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "==" && local_id(left) == Some(flag_id) => {
                matches!(&right.kind, SemanticExpressionKind::Constant { value, .. }
                    if matches!(value, ConstValue::I64(0) | ConstValue::I32(0) | ConstValue::U64(0) | ConstValue::Bool(false)))
            }
            _ => false,
        }
    }

    /// <summary>
    /// 处理器是 finally 的异常路：必须以重抛/展开结束（不重抛的是吞并异常的用户 catch，绝不可删除！），
    /// 枚举器只经 Dispose 出现，其余调用要么是 personality，要么在续流里存在完全相同（声明类型+方法名）的调用。
    /// </summary>
    fn handler_is_finally_cleanup(
        handler: &StructuredStatement,
        enumerator_id: i32,
        continuation: &[StructuredStatement],
    ) -> bool {
        fn call_signature(call: &SemanticExpression) -> String {
            match &call.kind {
                SemanticExpressionKind::Call {
                    method,
                    display_name,
                    arguments,
                    ..
                } => match method {
                    Some(m) => format!(
                        "{}::{}/{}",
                        m.declaring_type.full_name(),
                        m.name,
                        arguments.len()
                    ),
                    None => {
                        format!("?:{}/{}", display_name, arguments.len())
                    }
                },
                _ => String::new(),
            }
        }

        let mut disposed = false;
        let mut rethrows_or_unwinds = false;
        let continuation_calls: HashSet<String> = continuation
            .iter()
            .flat_map(Self::semantics)
            .flat_map(|stmt| CoreWalk::all_statement(&stmt))
            .filter(|expr| matches!(&expr.kind, SemanticExpressionKind::Call { .. }))
            .map(|expr| call_signature(&expr))
            .collect();

        for statement in Self::semantics(handler) {
            if matches!(statement.kind, SemanticStatementKind::Throw { .. })
                || SyntheticNoreturn::is_terminator(&statement)
            {
                rethrows_or_unwinds = true;
            }

            // 用户 catch 里的堆写（字段/数组/指针写或 StoreIntrinsic）绝不是纯 finally Dispose 清理。
            let heap_write = match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => matches!(
                    &target.kind,
                    SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                        | SemanticExpressionKind::Dereference { .. }
                ),
                SemanticStatementKind::StoreIntrinsic { .. } => true,
                _ => false,
            };
            if heap_write {
                return false;
            }

            for expression in CoreWalk::all_statement(&statement) {
                match &expression.kind {
                    SemanticExpressionKind::NewObject { .. }
                        if !KnownPureCalls::is_pure(&expression) =>
                    {
                        return false;
                    }
                    SemanticExpressionKind::Call { receiver, .. }
                        if Self::method_name(&expression) == "Dispose"
                            && Self::is_enumerator(receiver.as_deref(), enumerator_id) =>
                    {
                        disposed = true;
                    }
                    SemanticExpressionKind::Local { .. }
                        if local_id(&expression) == Some(enumerator_id) =>
                    {
                        // 只允许作为 Dispose 的接收者出现（上面那一分支已经把它连同调用一起看过了）。
                        if !Self::is_dispose_receiver_only(&statement, enumerator_id) {
                            return false;
                        }
                    }
                    SemanticExpressionKind::Call {
                        method,
                        display_name,
                        ..
                    } if StructuredCxxPersonality::is_cxa(&expression, "rethrow")
                        || StructuredCxxPersonality::is_cxa(&expression, "throw")
                        || method
                            .as_ref()
                            .map(|m| m.name.as_ref())
                            .unwrap_or_else(|| display_name.as_ref())
                            .contains("_Unwind_Resume") =>
                    {
                        rethrows_or_unwinds = true;
                    }
                    SemanticExpressionKind::Call { .. }
                        if !StructuredCxxPersonality::is_personality_value(&expression)
                            && !continuation_calls.contains(&call_signature(&expression)) =>
                    {
                        return false;
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if StructuredCxxPersonality::is_cxa(&expression, "rethrow")
                            || StructuredCxxPersonality::is_cxa(&expression, "throw")
                            || name.as_ref().contains("_Unwind_Resume") =>
                    {
                        rethrows_or_unwinds = true;
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.as_ref().starts_with("call.")
                            && !StructuredCxxPersonality::is_personality_value(&expression)
                            && !StructuredCxxPersonality::is_cxa(&expression, "begin_catch")
                            && !StructuredCxxPersonality::is_cxa(&expression, "end_catch") =>
                    {
                        return false;
                    }
                    _ => {}
                }
            }
        }

        disposed && rethrows_or_unwinds
    }

    fn is_dispose_receiver_only(statement: &SemanticStatement, enumerator_id: i32) -> bool {
        for expression in CoreWalk::all_statement(statement) {
            let SemanticExpressionKind::Call { receiver, .. } = &expression.kind else {
                continue;
            };
            if Self::method_name(&expression) == "Dispose"
                && Self::is_enumerator(receiver.as_deref(), enumerator_id)
            {
                continue;
            }

            if receiver.is_some() && Self::is_enumerator(receiver.as_deref(), enumerator_id) {
                return false;
            }
        }

        // 除 Dispose 接收者之外的出现（实参、赋值右边）都算越界。
        let mentions = CoreWalk::all_statement(statement)
            .iter()
            .filter(|local| local_id(local) == Some(enumerator_id))
            .count();
        let disposes = CoreWalk::all_statement(statement)
            .iter()
            .filter(|call| {
                matches!(&call.kind, SemanticExpressionKind::Call { receiver, .. }
                    if Self::method_name(call) == "Dispose"
                        && Self::is_enumerator(receiver.as_deref(), enumerator_id))
            })
            .count();
        mentions == disposes
    }

    fn semantics(statement: &StructuredStatement) -> Vec<SemanticStatement> {
        fn collect(statement: &StructuredStatement, out: &mut Vec<SemanticStatement>) {
            fn expression_statement(
                value: &Arc<SemanticExpression>,
                evidence: &EvidenceSet,
            ) -> SemanticStatement {
                SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: value.clone(),
                    },
                    evidence: evidence.clone(),
                }
            }

            match statement {
                StructuredStatement::Semantic {
                    statement: semantic,
                    ..
                } => out.push(semantic.clone()),
                StructuredStatement::Block { .. } => {
                    for item in block_statements(statement) {
                        collect(item, out);
                    }
                }
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => {
                    out.push(expression_statement(condition, evidence));
                    collect(then, out);
                    if let Some(otherwise) = otherwise {
                        collect(otherwise, out);
                    }
                }
                StructuredStatement::While {
                    condition,
                    body,
                    evidence,
                } => {
                    out.push(expression_statement(condition, evidence));
                    collect(body, out);
                }
                StructuredStatement::DoWhile {
                    body,
                    condition,
                    evidence,
                } => {
                    out.push(expression_statement(condition, evidence));
                    collect(body, out);
                }
                StructuredStatement::For {
                    initializer,
                    condition,
                    iterator,
                    body,
                    evidence,
                    extra_initializers,
                    extra_iterators,
                } => {
                    out.push(initializer.clone());
                    if !extra_initializers.is_empty() {
                        out.extend(extra_initializers.iter().cloned());
                    }
                    out.push(expression_statement(condition, evidence));
                    out.push(iterator.clone());
                    if !extra_iterators.is_empty() {
                        out.extend(extra_iterators.iter().cloned());
                    }
                    collect(body, out);
                }
                StructuredStatement::ForEach {
                    collection,
                    body,
                    evidence,
                    ..
                } => {
                    out.push(expression_statement(collection, evidence));
                    collect(body, out);
                }
                StructuredStatement::Using {
                    initializer,
                    body,
                    evidence,
                    ..
                } => {
                    out.push(expression_statement(initializer, evidence));
                    collect(body, out);
                }
                StructuredStatement::Switch {
                    selector,
                    cases,
                    default,
                    evidence,
                } => {
                    out.push(expression_statement(selector, evidence));
                    for case in cases.iter() {
                        if let StructuredStatement::SwitchCase { body, .. } = case {
                            collect(body, out);
                        }
                    }
                    collect(default, out);
                }
                StructuredStatement::Try { .. } => {
                    if let StructuredStatement::Try { body, .. } = statement {
                        collect(body, out);
                    }
                    for clause in statement.try_all_catches() {
                        if let Some(filter) = &clause.filter {
                            out.push(expression_statement(filter, &clause.evidence));
                        }
                        collect(&clause.body, out);
                    }
                    if let Some(finally_block) = statement.try_effective_finally() {
                        collect(&finally_block, out);
                    }
                }
                _ => {}
            }
        }

        let mut out: Vec<SemanticStatement> = Vec::new();
        collect(statement, &mut out);
        out
    }

    pub(crate) fn mentions(statement: &StructuredStatement, id: i32) -> bool {
        StructuredExpressionWalk::all(statement)
            .iter()
            .any(|local| local_id(local) == Some(id))
    }
}

/// 沿语句顺序第一次碰到它是读还是整颗重写。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    None,
    Read,
    Rewritten,
}
