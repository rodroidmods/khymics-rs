//! Port of `Khymics.Decompiler/Structuring/StructuredEntryTestedDoWhilePass.cs` (1204 lines):
//! 首轮测试在入口处必定成立的 do-while 就是 while：`if (worldsMaxCount < 1) return; do { Load(num); num++; } while (num < worldsMaxCount);`
//! （LevelManager.LoadAllWorlds，num 初值 0）→ `while (num < worldsMaxCount) { … }`，后面的 for 识别再收成 for、零次守卫再去掉；
//! `if (segments >= midEndIdx) { int k = 0; do { …; k++; } while (k <= num30); }`（RopeVisual，num30 = segments - midEndIdx）、
//! `if (length >= 1) { do { …; i--; } while (i + 1 > 0); }`（Car，i = length - 1）同理。LLVM 旋转循环时把首轮测试提成了守卫
//! （或证明了它必过），循环本身只剩体末的测试。
//! 判据：沿结构树收集此处成立的事实——外层 if 的条件在 then 臂成立、取反后在 else 臂成立；`if (c) { …离开 }`（then 臂落不出、没有 else）之后的同块语句里 ¬c 成立；
//! 被写即失效；循环体从循环不变的事实开始（循环里写过的局部 / 形参、有调用或存储时读内存的原子去掉），switch、try 从空集开始，标签处清空。
//! 同块里的局部赋值记下值（按赋值之前的状态展开）；`L = Math.Max(a, b)` / `Math.Min(a, b)`（有符号整数）记下 L 与两个实参的大小关系。
//! 有符号整数的比较写成线性式 L ≥ 0（局部、形参、字段读、内联 getter 是原子，整数常数系数），局部有已知值时展开。
//! do-while 的条件在此处（就是入口）被某条事实推出（同一线性式、常数不小于它），或展开后是成立的常量，就写成 while。
//! 推理与 clang 生成守卫时一样不考虑有符号溢出。while 在入口多求值一次条件：被推出的只有可线性化的比较（没有调用；`||` 推出一边就短路，另一边不求值），
//! 其中的字段 / getter 原子必定出现在某条事实或局部值里——那次读已在这条路上先求值过、接收者此后没变，多求值一次不会多抛异常。
//! 无符号比较、浮点比较不认。不按类型名、方法名或 Unity 版本。
//!
//! 守卫与首轮测试说的是同一件事（化成同一个线性式，因此也没有调用）、then 臂只剩纯的局部赋值和这个循环、那些局部在 if 外不出现时，
//! 守卫不成立的那条路上循环一圈也不跑、那几句赋值也没人看：去掉 if，初值与循环落进同一块，for 识别才收得成 for
//! （`if (length >= 1) { do … while (i + 1 > 0); }`，i = length - 1）。
//!
//! NOTE(port): C# 用引用身份（`ReferenceEquals`）判「没改过」决定是否复用原节点；
//! Rust 值语义下以结构相等表达（与 structured_head_read_loop_pass 等已port趟
//! 同口径）。`Linear.Terms` 的 `ImmutableSortedDictionary` 镜像为 `BTreeMap`，
//! `ImmutableDictionary`/`ImmutableList` 镜像为 `IndexMap`/`Vec`（插入序保留）。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk as CoreExpressionWalk, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};
use super::value_function_templates::ValueFunctionTemplates;

/// C# `StructuredEntryTestedDoWhilePass : IStructuredResugaringPass`。
pub struct StructuredEntryTestedDoWhilePass;

impl Default for StructuredEntryTestedDoWhilePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredEntryTestedDoWhilePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredEntryTestedDoWhilePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if matches!(&*body, StructuredStatement::Block { .. }) {
            // 只改 do-while / while / for；体里没有循环时整趟是恒等变换，直接原样返回。
            if !has_loop(&body) {
                return body;
            }
            // 整个方法体里每个局部出现的次数：守卫里那几句赋值的局部在 if 外还有没有人用。
            let rewriter = Rewriter {
                mentions: StructuredExpressionWalk::count_locals(&body),
            };
            Box::new(rewriter.block(&body, State::empty(), true).0)
        } else {
            body
        }
    }
}

fn has_loop(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::While { .. }
        | StructuredStatement::DoWhile { .. }
        | StructuredStatement::For { .. } => true,
        _ => children_of_refs(statement).iter().any(|child| has_loop(child)),
    }
}

/// Σ 系数·原子 + 常数。原子按结构写成的键（局部 L 编号、形参 P 下标、字段 / getter 带接收者链）。
#[derive(Clone, Debug, PartialEq)]
struct Linear {
    terms: BTreeMap<String, i64>,
    constant: i64,
    /// 这条事实说的是 L ≠ 0，不是 L ≥ 0。
    non_zero: bool,
}

impl Linear {
    fn of(constant: i64) -> Self {
        Self {
            terms: BTreeMap::new(),
            constant,
            non_zero: false,
        }
    }

    fn atom(key: String) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(key, 1);
        Self {
            terms,
            constant: 0,
            non_zero: false,
        }
    }

    fn plus(&self, other: &Linear, scale: i64) -> Linear {
        let mut terms = self.terms.clone();
        for (key, coefficient) in &other.terms {
            let sum = terms
                .get(key)
                .copied()
                .unwrap_or(0)
                .wrapping_add(scale.wrapping_mul(*coefficient));
            if sum == 0 {
                terms.remove(key);
            } else {
                terms.insert(key.clone(), sum);
            }
        }

        Linear {
            terms,
            constant: self
                .constant
                .wrapping_add(scale.wrapping_mul(other.constant)),
            non_zero: false,
        }
    }

    fn scale(&self, factor: i64) -> Linear {
        if factor == 0 {
            Linear::of(0)
        } else {
            Linear {
                terms: self
                    .terms
                    .iter()
                    .map(|(key, value)| (key.clone(), value.wrapping_mul(factor)))
                    .collect(),
                constant: self.constant.wrapping_mul(factor),
                non_zero: false,
            }
        }
    }

    fn same_terms(&self, other: &Linear) -> bool {
        self.terms == other.terms
    }
}

/// 此处成立的事实（每条是 L ≥ 0）与同块里还有效的局部值。
#[derive(Clone, Debug)]
struct State {
    facts: Vec<Linear>,
    values: IndexMap<i32, Linear>,
    /// 成立的 L ≠ 0。整数上 L ≥ 0 且 L ≠ 0 就是 L - 1 ≥ 0（`n >= 1` 且 `n != 1` 推出 `n >= 2`）。
    distinct: Vec<Linear>,
    /// L = Min(a, b)（局部的原子键）：a、b 都不小于 c 时 L 也不小于 c。
    minimums: IndexMap<String, (Linear, Linear)>,
}

impl State {
    fn empty() -> Self {
        Self {
            facts: Vec::new(),
            values: IndexMap::new(),
            distinct: Vec::new(),
            minimums: IndexMap::new(),
        }
    }

    fn with_facts(&self, facts: Vec<Linear>) -> State {
        let added = facts;
        let mut distinct = self.distinct.clone();
        distinct.extend(added.iter().filter(|fact| fact.non_zero).cloned());
        let mut known = self.facts.clone();
        known.extend(added.iter().filter(|fact| !fact.non_zero).cloned());
        if !distinct.is_empty() {
            let snapshot = known.clone();
            for fact in &snapshot {
                let matched = distinct.iter().any(|item| {
                    (fact.same_terms(item) && fact.constant == item.constant)
                        || (fact.same_terms(&item.scale(-1))
                            && fact.constant == item.constant.wrapping_neg())
                });
                if matched {
                    known.push(fact.plus(&Linear::of(-1), 1));
                }
            }
        }

        State {
            facts: known,
            values: self.values.clone(),
            distinct,
            minimums: self.minimums.clone(),
        }
    }

    /// 写了这些局部 / 形参（以及可能改了内存）之后：提到它们的事实、读到它们的值作废。
    fn kill(&self, writes: &Writes) -> State {
        let kept = self.rebind(writes);
        let mut facts = kept.facts.clone();
        facts.retain(|linear| !touches(writes, linear));
        let mut values = IndexMap::new();
        for (key, value) in &kept.values {
            if !writes.locals.contains(key) && !touches(writes, value) {
                values.insert(*key, value.clone());
            }
        }
        let mut distinct = kept.distinct.clone();
        distinct.retain(|linear| !touches(writes, linear));
        let mut minimums = IndexMap::new();
        for (key, (first, second)) in &kept.minimums {
            if !touches(writes, &Linear::atom(key.clone()))
                && !touches(writes, first)
                && !touches(writes, second)
            {
                minimums.insert(key.clone(), (first.clone(), second.clone()));
            }
        }
        State {
            facts,
            values,
            distinct,
            minimums,
        }
    }

    /// 作废之前：正好装着某个要作废的原子的局部（`n = this.count`、`a = b` 之后 n、a 没被改写）
    /// 替那个原子留下事实——改的是内存 / b，n、a 里还是那次读到的值，按它们说的事实照样成立
    /// （`n = this.count; if (n < 1) return; Refresh(); for (i = 0; i != n; i++)`）。
    fn rebind(&self, writes: &Writes) -> State {
        let mut holders: IndexMap<String, String> = IndexMap::new();
        for (id, value) in &self.values {
            if value.constant == 0
                && value.terms.len() == 1
                && let Some((key, coefficient)) = value.terms.iter().next()
                && *coefficient == 1
                && touches(writes, &Linear::atom(key.clone()))
            {
                holders
                    .entry(key.clone())
                    .or_insert_with(|| format!("L{id}"));
            }
        }

        if holders.is_empty() {
            return self.clone();
        }

        let rename = |linear: &Linear| -> Linear {
            if !linear.terms.keys().any(|key| holders.contains_key(key)) {
                return linear.clone();
            }

            let mut renamed = Linear::of(linear.constant);
            for (key, coefficient) in &linear.terms {
                let holder = holders.get(key).cloned().unwrap_or_else(|| key.clone());
                renamed = renamed.plus(&Linear::atom(holder), *coefficient);
            }

            renamed
        };

        let held: HashSet<String> = holders.values().cloned().collect();
        let mut values = IndexMap::new();
        for (key, value) in &self.values {
            if !held.contains(&format!("L{key}")) {
                values.insert(*key, rename(value));
            }
        }
        State {
            facts: self.facts.iter().map(&rename).collect(),
            values,
            distinct: self.distinct.clone(),
            minimums: self.minimums.clone(),
        }
    }
}

/// 一段语句写到的局部、形参，与有没有可能改内存（调用、存储、分配）。
#[derive(Clone, Debug)]
struct Writes {
    locals: HashSet<i32>,
    parameters: HashSet<i32>,
    memory: bool,
    /// 有调用或别的说不清写了什么的东西。没有时内存只被下面这些字段写和数组元素写改过（托管内存：写数组元素改不了字段，写字段 f 改不了别的字段）。
    unknown: bool,
    /// 写过的字段名（值类型字段链上的每一层都算）。
    fields: HashSet<String>,
}

impl Writes {
    fn none(&self) -> bool {
        self.locals.is_empty() && self.parameters.is_empty() && !self.memory
    }
}

struct Rewriter {
    /// 整个方法体里每个局部出现的次数（C# `mentions` 字段；Rewrite 时恒已算出）。
    mentions: IndexMap<i32, i32>,
}

impl Rewriter {
    /// 落出这一块就到方法结束（方法体本身；尾位置 if 的两臂；后面紧跟 `return;` 的 if 的两臂）。
    fn block(
        &self,
        block: &StructuredStatement,
        state: State,
        tail: bool,
    ) -> (StructuredStatement, State) {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return (block.clone(), state);
        };
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut state = state;
        for index in 0..statements.len() {
            let statement = &statements[index];
            // 尾位置：块的末句（块本身在尾位置），或者后面紧跟一句不带值的 return。
            let at_tail = if index == statements.len() - 1 {
                tail
            } else {
                matches!(
                    &statements[index + 1],
                    StructuredStatement::Semantic {
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Return { value: None },
                            ..
                        },
                        ..
                    }
                )
            };
            let (rewritten, after) = self.statement(statement, state, at_tail);
            // C# `!ReferenceEquals(rewritten, statement)`；Rust 值语义下以结构相等表达。
            if rewritten != *statement {
                changed = true;
            }
            // 去掉的守卫：臂里的语句摊回这一块。
            if matches!(statement, StructuredStatement::If { .. })
                && let StructuredStatement::Block {
                    statements: hoisted,
                    ..
                } = &rewritten
            {
                output.extend(hoisted.iter().cloned());
            } else {
                output.push(rewritten);
            }

            state = after;
        }

        if changed {
            (
                StructuredStatement::Block {
                    statements: Arc::from(output),
                    evidence: evidence.clone(),
                },
                state,
            )
        } else {
            (block.clone(), state)
        }
    }

    fn statement(
        &self,
        statement: &StructuredStatement,
        state: State,
        tail: bool,
    ) -> (StructuredStatement, State) {
        match statement {
            StructuredStatement::Label { .. } => (statement.clone(), State::empty()),
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => (statement.clone(), semantic_stmt(semantic, state)),
            StructuredStatement::Block { .. } => self.block(statement, state, tail),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let then_facts = facts(condition, false, &state.values);
                let (then_block, _) = self.block(then, state.with_facts(then_facts), tail);
                let otherwise_block: Option<StructuredStatement> =
                    otherwise.as_ref().map(|else_block| {
                        let else_facts = facts(condition, true, &state.values);
                        self.block(else_block, State::with_facts_of(&state, else_facts), tail)
                            .0
                    });
                if otherwise.is_none()
                    && let Some(hoisted) = self.unguarded(condition, &then_block, &state)
                {
                    return (hoisted, killed(state, statement));
                }

                let otherwise_unchanged = match (&otherwise_block, otherwise) {
                    (None, None) => true,
                    (Some(block), Some(original)) => *block == **original,
                    _ => false,
                };
                let rewritten = if then_block == **then && otherwise_unchanged {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(then_block),
                        otherwise: otherwise_block.map(Box::new),
                        evidence: evidence.clone(),
                    }
                };
                // then 臂落不出、没有 else：之后的同块语句只经由 ¬c 到达，状态就是 if 之前的（then 臂的写到不了这里）。
                if otherwise.is_none() && !falls_through(then) {
                    let negated_facts = facts(condition, true, &state.values);
                    return (rewritten, state.with_facts(negated_facts));
                }

                (rewritten, killed(state, statement))
            }
            // 循环体从循环不变的事实开始：提到循环里（体、条件、初始化 / 迭代）写过的局部 / 形参，循环里有调用或存储时还有读内存的原子，
            // 这些事实与值去掉，剩下的在每一圈开头都成立（TrackTerrain.BuildMesh：外层循环里的内层 do-while 用到外层之前的 `num7 = Math.Max(1, num4)`）。
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let (body_block, _) = self.block(body, killed(state.clone(), statement), false);
                let rewritten = if implied(condition, &state) {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(body_block),
                        evidence: evidence.clone(),
                    }
                } else if body_block == **body {
                    statement.clone()
                } else {
                    StructuredStatement::DoWhile {
                        body: Box::new(body_block),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    }
                };
                (rewritten, killed(state, statement))
            }
            // while / for 的体只在条件刚测过成立时进入：体的开头除了循环不变的事实还有条件本身（SeaWaterPlane.AddGridIndices：
            // `for (i = 0; i < num; i++) { int j = 0; do { … j++; } while (num != j); }`，入口处由 i < num 与 i ≥ 0 推得 num ≠ 0）。
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let entry = killed(state.clone(), statement);
                let entry_facts = facts(condition, false, &entry.values);
                let (body_block, _) = self.block(body, entry.with_facts(entry_facts), false);
                let rewritten = if body_block == **body {
                    statement.clone()
                } else {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(body_block),
                        evidence: evidence.clone(),
                    }
                };
                let final_stmt = bottom_tested(&rewritten, &state, tail).unwrap_or(rewritten);
                (final_stmt, killed(state, statement))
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
                let entry = killed(state.clone(), statement);
                let exit = exact_exit(statement, &state);
                let exit_condition = exit.as_ref().unwrap_or(condition);
                let inside_facts = facts(exit_condition, false, &entry.values);
                let mut inside = entry.with_facts(inside_facts);
                // 只往一个方向走的计数器（`i = e; …; i += c`，c > 0，体里不写 i，e 在循环里不变）：每一圈开头 i ≥ e（递减时 i ≤ e）。
                if let Some((counter, delta)) = step(statement)
                    && let Some(initial_value) = assign_value(initializer)
                    && let Some(initial) = linearize(initial_value, &state.values, 0)
                    && !touches(&writes_of(statement), &initial)
                {
                    let counter_id = local_id(&counter).expect("Step 的计数器恒为局部");
                    let counter_atom = Linear::atom(format!("L{counter_id}"));
                    let fact = if delta > 0 {
                        counter_atom.plus(&initial, -1)
                    } else {
                        initial.plus(&counter_atom, -1)
                    };
                    inside = inside.with_facts(vec![fact]);
                }

                let (body_block, _) = self.block(body, inside, false);
                let rewritten = if body_block == **body && exit.is_none() {
                    statement.clone()
                } else {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: match exit {
                            Some(exit_expr) => exit_expr,
                            None => condition.clone(),
                        },
                        iterator: iterator.clone(),
                        body: Box::new(body_block),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
                    }
                };
                (rewritten, killed(state, statement))
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let (body_block, _) = self.block(body, killed(state.clone(), statement), false);
                let rewritten = if body_block == **body {
                    statement.clone()
                } else {
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(body_block),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    }
                };
                (rewritten, killed(state, statement))
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let (body_block, _) = self.block(body, State::empty(), false);
                let rewritten = if body_block == **body {
                    statement.clone()
                } else {
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(body_block),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    }
                };
                (rewritten, killed(state, statement))
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let rewritten = StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(
                        cases
                            .iter()
                            .map(|item| match item {
                                StructuredStatement::SwitchCase {
                                    matches,
                                    body,
                                    evidence,
                                    includes_default,
                                } => StructuredStatement::SwitchCase {
                                    matches: matches.clone(),
                                    body: Box::new(self.block(body, State::empty(), false).0),
                                    evidence: evidence.clone(),
                                    includes_default: *includes_default,
                                },
                                other => other.clone(),
                            })
                            .collect::<Vec<_>>(),
                    ),
                    default: Box::new(self.block(default, State::empty(), false).0),
                    evidence: evidence.clone(),
                };
                (rewritten, killed(state, statement))
            }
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
            } => {
                let rewritten = StructuredStatement::Try {
                    body: Box::new(self.block(body, State::empty(), false).0),
                    handler: Box::new(self.block(handler, State::empty(), false).0),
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
                                    body: Box::new(
                                        self.block(&clause.body, State::empty(), false).0,
                                    ),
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
                        .map(|fin| Box::new(self.block(fin, State::empty(), false).0)),
                    is_fault: *is_fault,
                };
                (rewritten, killed(state, statement))
            }
            _ => {
                let after = killed(state, statement);
                (statement.clone(), after)
            }
        }
    }

    /// `if (G) { Q; while (C) B }`（没有 else）：G 与 C 在入口处（Q 之后）化成同一个线性式，Q 只是纯的局部赋值、它们的局部在 if 外不出现——
    /// 去掉 if 不改行为（G 不成立时 C 也不成立，循环不跑，Q 的结果没人看；G 读的东西 C 在入口照样读）。返回摊开后的块，否则 null。
    fn unguarded(
        &self,
        guard: &Arc<SemanticExpression>,
        then: &StructuredStatement,
        state: &State,
    ) -> Option<StructuredStatement> {
        // C# `If.Statement` is a BlockSyntax; the Rust `If.then` is a bare
        // statement. Treat a non-block then-arm as a one-statement sequence.
        let then_owned: Vec<StructuredStatement> = match then {
            StructuredStatement::Block { statements, .. } => statements.to_vec(),
            other => vec![other.clone()],
        };
        let then_statements = &then_owned[..];
        if then_statements.is_empty() {
            return None;
        }
        let loop_stmt = &then_statements[then_statements.len() - 1];
        let prefix = &then_statements[..then_statements.len() - 1];
        let StructuredStatement::While {
            condition: loop_condition,
            ..
        } = loop_stmt
        else {
            return None;
        };
        let (relation_left, relation_op, relation_right) = match &guard.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") => {
                (left.clone(), operator.clone(), right.clone())
            }
            _ => return None,
        };
        let (test_left, test_op, test_right) = match &loop_condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") => {
                (left.clone(), operator.clone(), right.clone())
            }
            _ => return None,
        };
        let expected = relation(&relation_left, &relation_op, &relation_right, &state.values)?;
        let mut inside = state.with_facts(vec![expected.clone()]);
        // The counter of the loop test, if it is a plain local.
        let counter_id = local_id(&test_left).or_else(|| local_id(&test_right));
        for stmt in prefix {
            let sem_stmt = match stmt {
                StructuredStatement::Semantic { statement, .. } => statement,
                _ => return None,
            };
            let (target_id, value) = match &sem_stmt.kind {
                SemanticStatementKind::Assign { target, value } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => (*id, value.clone()),
                    _ => return None,
                },
                _ => return None,
            };
            if !pure_value(&value) {
                // A hoisted declaration (`x = Default()`) only introduces the
                // local: it contributes no linear fact. Skip it (but keep it in
                // the returned block) unless it redefines the loop counter.
                let is_default_declaration = matches!(
                    &value.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if name.as_ref() == "Default" && arguments.is_empty()
                );
                if is_default_declaration && Some(target_id) != counter_id {
                    continue;
                }
                return None;
            }
            let count_in_then = StructuredExpressionWalk::all(then)
                .iter()
                .filter(|node| local_id(node) == Some(target_id))
                .count() as i32;
            if count_in_then != self.mentions.get(&target_id).copied().unwrap_or(0) {
                return None;
            }

            inside = semantic_stmt(sem_stmt, inside);
        }

        let entry = relation(&test_left, &test_op, &test_right, &inside.values)?;
        if entry.same_terms(&expected) && entry.constant == expected.constant {
            Some(then.clone())
        } else {
            None
        }
    }
}

impl State {
    fn with_facts_of(state: &State, facts: Vec<Linear>) -> State {
        state.with_facts(facts)
    }
}

/// 出口测试在体末的 `while (true)` 写成顶部测试：`while (true) { 体; if (C) 出口; v = v + d; }`，或两个寄存器的写法
/// `while (true) { w = v + d; 体; if (C) 出口; v = w; }`（CoinsScreen.StepGemParticles：`num = count - 1; …; if (num <= 0) return; count = num;`，
/// 源码 `for (int i = gemParticles.Count - 1; i >= 0; i--)`）。第 j 圈跑当且仅当上一圈的 C 不成立，上一圈的 v 是 j - d（w 就是 j），
/// 所以顶部条件 T(j) = ¬C[v := j - d, w := j]。两种写法之间只差 v 的那一次更新，C 在两处读到的别的量一样。
/// 顶部在入口多求一次：入口处 T 要由事实推出，推得出的线性比较里的字段 / getter 原子在这条路上已经读过（不会多抛异常），
/// 调用推不出、只可能落在短路掉的另一支里（入口不求值）；以后每圈的 T 与原来的 C 之间只隔 v 的那次更新，读到的都一样。
/// 判据：体里不写 v、w（除了 w 的那句定义），没有 continue、标签与 goto；
/// 出口是 break，或是 return 且体里没有跳出这个循环的 break（return 挪到循环之后；循环在方法尾时不带值的 return 不用补）；入口处推得出 T(v)。
/// 更新写成 `v = v + d`，后面的 for 识别才收得住。
fn bottom_tested(
    loop_stmt: &StructuredStatement,
    state: &State,
    tail: bool,
) -> Option<StructuredStatement> {
    let (condition, body, loop_evidence) = match loop_stmt {
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => (condition.clone(), (**body).clone(), evidence.clone()),
        _ => return None,
    };
    let statements = statements_of(&body);
    if !is_true(&condition) || statements.len() < 2 {
        return None;
    }
    let last = &statements[statements.len() - 1];
    let (counter, update) = match last {
        StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } => match &target.kind {
            SemanticExpressionKind::Local { .. } => (target.clone(), value.clone()),
            _ => return None,
        },
        _ => return None,
    };
    let counter_id = local_id(&counter)?;
    let (exit_test, test_evidence, exit_stmt) = match &statements[statements.len() - 2] {
        StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            evidence,
        } => {
            let then_statements = statements_of(then);
            if then_statements.len() != 1 {
                return None;
            }
            (
                condition.clone(),
                evidence.clone(),
                then_statements[0].clone(),
            )
        }
        _ => return None,
    };
    let exit_is_break = matches!(exit_stmt, StructuredStatement::Break { .. });
    if !exit_is_break
        && !matches!(
            &exit_stmt,
            StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Return { .. },
                    ..
                },
                ..
            }
        )
    {
        return None;
    }

    // 步长：v = v ± k，或 v = w 而体的第一句是 w = v ± k。
    let mut next: Option<Arc<SemanticExpression>> = None;
    let mut delta = offset(&update, counter_id);
    if delta.is_none()
        && let SemanticExpressionKind::Local { id: copied_id, .. } = &update.kind
        && let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind:
                        SemanticStatementKind::Assign {
                            target: defined,
                            value: step_value,
                        },
                    ..
                },
            ..
        } = &statements[0]
        && let SemanticExpressionKind::Local { id: defined_id, .. } = &defined.kind
        && defined_id == copied_id
        && *defined_id != counter_id
    {
        next = Some(defined.clone());
        delta = offset(step_value, counter_id);
    }

    let d = delta?;

    let inner_start = if next.is_some() { 1 } else { 0 };
    let inner = StructuredStatementFactory::block(
        statements[inner_start..statements.len() - 2]
            .iter()
            .cloned(),
    );
    let writes = writes_of(&inner);
    if writes.locals.contains(&counter_id)
        || next.as_ref().is_some_and(|next_expr| {
            local_id(next_expr).is_some_and(|id| writes.locals.contains(&id))
        })
        || leaves_body(&inner, exit_is_break)
    {
        return None;
    }

    // 旋成顶部测试后，退出前会多跑一次 counter = counter + d：
    // - 若 exit 本身读 counter（如 `if (v <= 1) return v;`），多跑一次会让返回值差 d！
    // - 若 exit 是 break，循环结束后 counter 仍可能在后续语句或外层循环中被读到；
    //   仅当方法尾（不再落到后续语句）或 counter 除本循环与单次前驱赋值外不被读时才安全。
    let reads_counter_or_next = StructuredExpressionWalk::all(&exit_stmt)
        .iter()
        .any(|node| {
            local_id(node) == Some(counter_id)
                || (next.is_some()
                    && local_id(node)
                        .is_some_and(|id| local_id(next.as_ref().expect("checked")) == Some(id)))
        });
    if reads_counter_or_next {
        return None;
    }

    if exit_is_break && !tail {
        return None;
    }

    let mut substitutions: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
    substitutions.insert(counter_id, shifted(&counter, d.wrapping_neg()));
    if let Some(next_expr) = &next {
        substitutions.insert(local_id(next_expr)?, counter.clone());
    }

    let top = simplified(&StructuredStatementFactory::negate(&substitute(
        &exit_test,
        &substitutions,
    )));
    if !implied(&top, state) {
        return None;
    }

    let stepped = SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: counter.clone(),
            value: shifted(&counter, d),
        },
        evidence: test_evidence.clone(),
    };
    let mut body_statements: Vec<StructuredStatement> = statements[..statements.len() - 2].to_vec();
    body_statements.push(StructuredStatement::Semantic {
        statement: stepped,
        evidence: test_evidence.clone(),
    });
    let body_block = StructuredStatementFactory::block(body_statements);
    let rotated = StructuredStatement::While {
        condition: top,
        body: Box::new(body_block),
        evidence: loop_evidence,
    };
    // 循环在方法尾、出口是不带值的 return：落出循环就到方法结束，不另补 return（入口守卫才认得出是同一个条件、可以去掉）。
    let exit_is_bare_return = matches!(
        &exit_stmt,
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Return { value: None },
                ..
            },
            ..
        }
    );
    if exit_is_break || (tail && exit_is_bare_return) {
        Some(rotated)
    } else {
        Some(StructuredStatementFactory::block([rotated, exit_stmt]))
    }
}

fn is_true(condition: &Arc<SemanticExpression>) -> bool {
    matches!(
        &condition.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            ..
        }
    ) || SemanticConstants::try_int64(condition).is_some_and(|value| value != 0)
        && !matches!(condition.ty, TypeConstraint::Float { .. })
}

/// v = v ± k / v = k + v 的带符号步长（k 是非零整数常数）。
fn offset(value: &SemanticExpression, counter: i32) -> Option<i64> {
    match &value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                && *id == counter
                && let Some(k) = integer_constant(right)
                && k != 0
            {
                return Some(k);
            }
            if let SemanticExpressionKind::Local { id, .. } = &right.kind
                && *id == counter
                && let Some(k) = integer_constant(left)
                && k != 0
            {
                return Some(k);
            }
            None
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "-" => {
            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                && *id == counter
                && let Some(k) = integer_constant(right)
                && k != 0
            {
                return Some(k.wrapping_neg());
            }
            None
        }
        _ => None,
    }
}

fn shifted(counter: &Arc<SemanticExpression>, delta: i64) -> Arc<SemanticExpression> {
    if delta == 0 {
        return counter.clone();
    }
    let constant_value = if matches!(&counter.ty, TypeConstraint::Integer { width: 64, .. }) {
        ConstValue::I64(delta.wrapping_abs())
    } else {
        ConstValue::I32(delta.wrapping_abs() as i32)
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(if delta > 0 { "+" } else { "-" }),
            left: counter.clone(),
            right: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: constant_value,
                    written_to_register: false,
                },
                ty: counter.ty.clone(),
                evidence: counter.evidence.clone(),
            }),
        },
        ty: counter.ty.clone(),
        evidence: counter.evidence.clone(),
    })
}

/// `(v ± c1) op c2` → `v op (c2 ∓ c1)`；`v > -1` → `v >= 0`。别的形状原样。
fn simplified(condition: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let (operator, left_expr, right_expr) = match &condition.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!=") => {
            (operator.clone(), left.clone(), right.clone())
        }
        _ => return condition.clone(),
    };
    if is_unsigned(&left_expr)
        || is_unsigned(&right_expr)
        || integer_constant(&right_expr).is_none()
    {
        return condition.clone();
    }
    let right_value = integer_constant(&right_expr).expect("checked above");
    let constant_template = match &right_expr.kind {
        SemanticExpressionKind::Constant { .. } => (*right_expr).clone(),
        _ => return condition.clone(),
    };

    let (left, mut bound) = match &left_expr.kind {
        SemanticExpressionKind::Binary {
            operator: shift_op,
            left: local,
            right: amount,
        } if matches!(shift_op.as_ref(), "+" | "-")
            && matches!(local.kind, SemanticExpressionKind::Local { .. })
            && !is_unsigned(local)
            && integer_constant(amount).is_some() =>
        {
            let k = integer_constant(amount).expect("checked above");
            let subtrahend = if shift_op.as_ref() == "+" {
                k
            } else {
                k.wrapping_neg()
            };
            let Some(computed) = right_value.checked_sub(subtrahend) else {
                return condition.clone();
            };
            if matches!(&local.ty, TypeConstraint::Integer { width: 32, .. })
                && (computed < i32::MIN as i64 || computed > i32::MAX as i64)
            {
                return condition.clone();
            }
            (local.clone(), computed)
        }
        _ => (left_expr.clone(), right_value),
    };

    let mut op = operator.as_ref().to_string();
    if op == ">" && bound == -1 {
        op = ">=".to_string();
        bound = 0;
    }

    if Arc::ptr_eq(&left, &left_expr) && bound == right_value && op == *operator {
        return condition.clone();
    }

    let new_right_value = match &constant_template.kind {
        SemanticExpressionKind::Constant {
            value: ConstValue::I64(_),
            ..
        } => ConstValue::I64(bound),
        _ => ConstValue::I32(bound as i32),
    };
    let new_right = Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: new_right_value,
            written_to_register: match &constant_template.kind {
                SemanticExpressionKind::Constant {
                    written_to_register,
                    ..
                } => *written_to_register,
                _ => false,
            },
        },
        ty: constant_template.ty.clone(),
        evidence: constant_template.evidence.clone(),
    });
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(op.as_str()),
            left,
            right: new_right,
        },
        ty: condition.ty.clone(),
        evidence: condition.evidence.clone(),
    })
}

/// 体里有跳出这个循环的 continue（以及有 return 出口时的 break）、标签或 goto：顶部测试的写法改变它们的去向。
fn leaves_body(statement: &StructuredStatement, break_allowed: bool) -> bool {
    match statement {
        StructuredStatement::Continue { .. }
        | StructuredStatement::Label { .. }
        | StructuredStatement::Goto { .. } => true,
        StructuredStatement::Break { .. } => !break_allowed,
        StructuredStatement::Block { statements, .. } => statements
            .iter()
            .any(|child| leaves_body(child, break_allowed)),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            leaves_body(then, break_allowed)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| leaves_body(otherwise, break_allowed))
        }
        StructuredStatement::Try { body, handler, .. } => {
            leaves_body(body, break_allowed) || leaves_body(handler, break_allowed)
        }
        StructuredStatement::Using { body, .. } => leaves_body(body, break_allowed),
        // 内层循环 / switch 里的 break、continue 是它们自己的；标签与 goto 照样不认。
        StructuredStatement::While { .. }
        | StructuredStatement::DoWhile { .. }
        | StructuredStatement::For { .. }
        | StructuredStatement::ForEach { .. }
        | StructuredStatement::Switch { .. } => has_label_or_goto(statement),
        _ => false,
    }
}

fn has_label_or_goto(statement: &StructuredStatement) -> bool {
    matches!(
        statement,
        StructuredStatement::Label { .. } | StructuredStatement::Goto { .. }
    ) || children_of_refs(statement)
        .iter()
        .any(|child| has_label_or_goto(child))
}

/// for 的计数器与步长：初值写给局部 i、步进是 `i = i ± c` / `i = c + i`（c 是非零整数常数）、体里不写 i。
fn step(loop_stmt: &StructuredStatement) -> Option<(Arc<SemanticExpression>, i64)> {
    let (initializer, iterator, body) = match loop_stmt {
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            ..
        } => (initializer, iterator, body),
        _ => return None,
    };
    let (counter_target, counter_value) = match &initializer.kind {
        SemanticStatementKind::Assign { target, value } => (target, value),
        _ => return None,
    };
    let counter_id = match &counter_target.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return None,
    };
    let _ = counter_value;
    let (iterator_target, iterator_value) = match &iterator.kind {
        SemanticStatementKind::Assign { target, value } => (target, value),
        _ => return None,
    };
    let stepped_id = match &iterator_target.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return None,
    };
    if stepped_id != counter_id {
        return None;
    }

    let delta = match &iterator_value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                && *id == counter_id
            {
                integer_constant(right)
            } else if let SemanticExpressionKind::Local { id, .. } = &right.kind
                && *id == counter_id
            {
                integer_constant(left)
            } else {
                None
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "-" => {
            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                && *id == counter_id
            {
                integer_constant(right).map(|value| value.wrapping_neg())
            } else {
                None
            }
        }
        _ => None,
    };
    match delta {
        Some(step_value) if step_value != 0 && !writes_of(body).locals.contains(&counter_id) => {
            Some((counter_target.clone(), step_value))
        }
        _ => None,
    }
}

fn integer_constant(expression: &SemanticExpression) -> Option<i64> {
    if matches!(expression.ty, TypeConstraint::Float { .. }) {
        None
    } else {
        SemanticConstants::try_int64(expression)
    }
}

/// LFTR 写成的出口 `i != B` 写回源码的 `i < B`（递减时 `i > B`）。LLVM 只在算得出趟数时把 `i < B` 换成
/// `i != B`（IndVarSimplify 的 LFTR），那时首轮就有 i ≤ B。步长是 ±1、体里不写 i、B 在循环里不变（可线性化：只有局部、形参、
/// 字段与纯 getter 读，循环里改了内存时字段读不算不变）时，每一圈开头都有 i ≤ B，两种写法逐圈同真同假。
/// 判据：循环入口（初值代进去之后）推得出 B - i ≥ 0（递减时 i - B ≥ 0）。计数器写在左边（`num != j` → `j < num`）。
fn exact_exit(loop_stmt: &StructuredStatement, before: &State) -> Option<Arc<SemanticExpression>> {
    let (condition, initializer) = match loop_stmt {
        StructuredStatement::For {
            condition,
            initializer,
            ..
        } => (condition, initializer),
        _ => return None,
    };
    let (counter, delta) = step(loop_stmt)?;
    if delta != 1 && delta != -1 {
        return None;
    }
    let (test_op, test_left, test_right) = match &condition.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "!=" => (operator.clone(), left.clone(), right.clone()),
        _ => return None,
    };
    let _ = test_op;
    let counter_id = local_id(&counter)?;
    let bound: Arc<SemanticExpression> = if local_id(&test_left) == Some(counter_id) {
        test_right.clone()
    } else if local_id(&test_right) == Some(counter_id) {
        test_left.clone()
    } else {
        return None;
    };
    let writes = writes_of(loop_stmt);
    let start = semantic_stmt(initializer, before.clone());
    if CoreExpressionWalk::all(Some(&bound))
        .iter()
        .any(|node| local_id(node).is_some_and(|id| id == counter_id))
    {
        return None;
    }
    let limit = linearize(&bound, &killed(before.clone(), loop_stmt).values, 0)?;
    if touches(&writes, &limit) {
        return None;
    }
    if !implied_relation(
        &counter,
        if delta > 0 { "<=" } else { ">=" },
        &bound,
        &start,
    ) {
        return None;
    }
    let _ = &test_left;

    // 倒数到 -1 为止就是源码惯用的 i >= 0（i > -1 与它等价）。
    let is_minus_one = delta < 0
        && matches!(
            &bound.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::I32(_) | ConstValue::I64(_),
                ..
            }
        )
        && integer_constant(&bound) == Some(-1);
    let (new_op, new_right) = if is_minus_one {
        let value = match &bound.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::I32(_),
                ..
            } => ConstValue::I32(0),
            _ => ConstValue::I64(0),
        };
        let mut right = (*bound).clone();
        if let SemanticExpressionKind::Constant { value: slot, .. } = &mut right.kind {
            *slot = value;
        }
        (">=", Arc::new(right))
    } else if delta > 0 {
        ("<", bound.clone())
    } else {
        (">", bound.clone())
    };
    Some(Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(new_op),
            left: counter.clone(),
            right: new_right,
        },
        ty: condition.ty.clone(),
        evidence: condition.evidence.clone(),
    }))
}

/// 不抛异常、没有副作用的值：局部、形参、常量、this / 常量静态字段与它们的（非除法、非自增）运算。
fn pure_value(value: &Arc<SemanticExpression>) -> bool {
    CoreExpressionWalk::all(Some(value))
        .iter()
        .all(|node| match &node.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Binary { operator, .. } => {
                !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
            }
            SemanticExpressionKind::Unary { operator, .. } => !matches!(
                operator.as_ref(),
                "pre_inc" | "post_inc" | "pre_dec" | "post_dec" | "cast" | "unbox" | "box"
            ),
            SemanticExpressionKind::Field {
                is_static: true,
                receiver: None,
                ..
            } => KnownPureCalls::is_constant_field(node),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ),
            _ => false,
        })
}

/// 一句语义语句之后：赋给局部的记下值（按赋值之前的状态展开），写到的局部与（调用 / 存储时）内存作废。
fn semantic_stmt(statement: &SemanticStatement, state: State) -> State {
    let wrapped = StructuredStatement::Semantic {
        statement: statement.clone(),
        evidence: statement.evidence.clone(),
    };
    let mut after = killed(state.clone(), &wrapped);
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
        && let Some(known) = linearize(value, &state.values, 0)
    {
        after.values.insert(*id, known);
    }

    // Math.Max(a, b) 不小于 a、b，Math.Min(a, b) 不大于 a、b（System.Math 的整数重载）：记成此处成立的事实
    // （TrackTerrain.BuildMesh 的 `num7 = Math.Max(1, num4); … do { … num12++; } while (num7 != num12);` 入口处推得出 0 < num7）。
    // 实参按赋值之前的状态展开（它们在写 L 之前求值）。
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let SemanticExpressionKind::Local { id: bounded_id, .. } = &target.kind
        && let SemanticExpressionKind::Call {
            method: Some(method),
            arguments,
            ..
        } = &value.kind
        && method.declaring_type.namespace.as_ref() == "System"
        && method.declaring_type.name.as_ref() == "Math"
        && matches!(method.name.as_ref(), "Max" | "Min")
        && arguments.len() == 2
        && matches!(
            &target.ty,
            TypeConstraint::Integer {
                width,
                signedness,
                ..
            } if *width > 1 && *signedness != Signedness::Unsigned
        )
        && let Some(result) = linearize(target, &after.values, 0)
    {
        let _ = bounded_id;
        let name = method.name.to_string();
        for argument in arguments.iter() {
            if let Some(bound) = linearize(argument, &state.values, 0) {
                let fact = if name == "Max" {
                    result.plus(&bound, -1)
                } else {
                    bound.plus(&result, -1)
                };
                after = after.with_facts(vec![fact]);
            }
        }

        if name == "Min"
            && result.constant == 0
            && result.terms.len() == 1
            && let Some((minimum, coefficient)) = result.terms.iter().next()
            && *coefficient == 1
            && let Some(low) = linearize(&arguments[0], &state.values, 0)
            && let Some(high) = linearize(&arguments[1], &state.values, 0)
        {
            after.minimums.insert(minimum.clone(), (low, high));
        }
    }

    // new T[n] 的长度就是 n，之后不会变。
    // NOTE(port): C# `NewArray.Rank == 1` 在 Rust 侧等价于 `ExtraLengths` 为空
    // （Rank 定义为 1 + ExtraLengths.Length）。
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let SemanticExpressionKind::Local { id: array_id, .. } = &target.kind
        && let SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            ..
        } = &value.kind
        && extra_lengths.is_empty()
        && let Some(size) = linearize(length, &state.values, 0)
    {
        let atom = Linear::atom(format!("L{array_id}.#Length"));
        after = after.with_facts(vec![atom.plus(&size, -1), size.plus(&atom, -1)]);
    }

    after
}

fn killed(state: State, statement: &StructuredStatement) -> State {
    let writes = writes_of(statement);
    if writes.none() {
        state
    } else {
        state.kill(&writes)
    }
}

fn writes_of(statement: &StructuredStatement) -> Writes {
    let mut written: HashSet<i32> = HashSet::new();
    let mut parameters: HashSet<i32> = HashSet::new();
    let mut fields: HashSet<String> = HashSet::new();
    let mut unknown = false;
    let mut elements = false;
    // 零值占位（Default / Uninitialized：作用域提升补的声明、结构体清零）只是个值，不碰内存；分配出来的新数组也碰不到已有的东西。
    // 整棵树只走一遍表达式：未知副作用与表达式里的写/按引用传出/自增/取地址/lambda 捕获都在这里判。
    for node in StructuredExpressionWalk::all(statement) {
        let is_call_unknown = matches!(&node.kind, SemanticExpressionKind::Call { .. })
            && !InlinedAccessorPurity::is_pure_load(&node)
            && !ValueFunctionTemplates::is_math(&node);
        let is_new_object = matches!(node.kind, SemanticExpressionKind::NewObject { .. });
        let is_intrinsic_unknown = match &node.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                !name.starts_with("arm64.")
                    && !name.starts_with("ssa.")
                    && !matches!(name.as_ref(), "Default" | "Uninitialized")
            }
            _ => false,
        };
        unknown |= is_call_unknown || is_new_object || is_intrinsic_unknown;

        match &node.kind {
            SemanticExpressionKind::Call {
                method,
                arguments,
                parameter_types,
                ..
            } => {
                let unresolved = method.is_none() && parameter_types.is_empty();
                for index in 0..arguments.len() {
                    if !unresolved
                        && (parameter_types.is_empty()
                            || index >= parameter_types.len()
                            || !matches!(
                                parameter_types[index],
                                TypeConstraint::ManagedByRef { .. }
                            ))
                    {
                        continue;
                    }

                    match StructuredLocalWrites::stack_root(&arguments[index]) {
                        Some(root) => match &root.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                written.insert(*id);
                            }
                            SemanticExpressionKind::Parameter { index: pindex, .. }
                                if *pindex >= 0 =>
                            {
                                parameters.insert(*pindex);
                            }
                            _ => {}
                        },
                        None => {}
                    }
                }
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } if !parameter_types.is_empty() => {
                for index in 0..arguments.len().min(parameter_types.len()) {
                    if !matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. }) {
                        continue;
                    }

                    match StructuredLocalWrites::stack_root(&arguments[index]) {
                        Some(root) => match &root.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                written.insert(*id);
                            }
                            SemanticExpressionKind::Parameter { index: pindex, .. }
                                if *pindex >= 0 =>
                            {
                                parameters.insert(*pindex);
                            }
                            _ => {}
                        },
                        None => {}
                    }
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "pre_inc" | "post_inc" | "pre_dec" | "post_dec"
                ) =>
            {
                match StructuredLocalWrites::stack_root(operand) {
                    Some(root) => match &root.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            written.insert(*id);
                        }
                        SemanticExpressionKind::Parameter { index: pindex, .. } if *pindex >= 0 => {
                            parameters.insert(*pindex);
                        }
                        _ => {
                            unknown = true;
                        }
                    },
                    None => {
                        unknown = true;
                    }
                }
            }
            SemanticExpressionKind::AddressOf { target } => {
                match StructuredLocalWrites::stack_root(target) {
                    Some(root) => match &root.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            written.insert(*id);
                        }
                        SemanticExpressionKind::Parameter { index: pindex, .. } if *pindex >= 0 => {
                            parameters.insert(*pindex);
                        }
                        _ => {}
                    },
                    None => {}
                }

                unknown = true;
            }
            SemanticExpressionKind::Lambda { .. } => {
                for captured in CoreExpressionWalk::all(Some(&node)) {
                    match &captured.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            written.insert(*id);
                        }
                        SemanticExpressionKind::Parameter { index: pindex, .. } if *pindex >= 0 => {
                            parameters.insert(*pindex);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    collect_statements(
        statement,
        &mut written,
        &mut parameters,
        &mut fields,
        &mut unknown,
        &mut elements,
    );
    let memory = unknown || elements || !fields.is_empty();
    Writes {
        locals: written,
        parameters,
        memory,
        unknown,
        fields,
    }
}

/// 写到的局部与形参（整句赋值、按引用传出、循环 / using / catch 声明的变量）与有没有存储（字段 / 元素 / 未知存储）。
/// 只处理语句级规则并递归子块；表达式级规则由 `writes_of` 一次性走完整棵树。
fn collect_statements(
    statement: &StructuredStatement,
    written: &mut HashSet<i32>,
    parameters: &mut HashSet<i32>,
    fields: &mut HashSet<String>,
    unknown: &mut bool,
    elements: &mut bool,
) {
    let mut visit_semantic = |semantic: &SemanticStatement| {
        match &semantic.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    written.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => {
                    parameters.insert(*index);
                }
                _ => {
                    let mut path: &SemanticExpression = target;
                    loop {
                        if matches!(path.kind, SemanticExpressionKind::ArrayElement { .. }) {
                            *elements = true;
                            break;
                        }

                        match &path.kind {
                            SemanticExpressionKind::Field {
                                key,
                                receiver: Some(receiver),
                                ..
                            } => {
                                fields.insert(key.name.to_string());
                                path = receiver;
                            }
                            SemanticExpressionKind::Field { key, .. } => {
                                fields.insert(key.name.to_string());
                                break;
                            }
                            _ => {
                                if !matches!(
                                    path.kind,
                                    SemanticExpressionKind::Local { .. }
                                        | SemanticExpressionKind::Parameter { .. }
                                ) {
                                    *unknown = true;
                                }
                                break;
                            }
                        }
                    }
                }
            },
            SemanticStatementKind::StoreIntrinsic { .. } => {
                *unknown = true;
            }
            _ => {}
        }
    };

    match statement {
        StructuredStatement::Semantic { statement, .. } => visit_semantic(statement),
        StructuredStatement::For {
            initializer,
            extra_initializers,
            iterator,
            extra_iterators,
            ..
        } => {
            visit_semantic(initializer);
            for extra in extra_initializers.iter() {
                visit_semantic(extra);
            }
            visit_semantic(iterator);
            for extra in extra_iterators.iter() {
                visit_semantic(extra);
            }
        }
        _ => {}
    }

    match statement {
        StructuredStatement::ForEach {
            item: Some(item), ..
        } => {
            if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                written.insert(*id);
            }
        }
        StructuredStatement::Using { resource, .. } => {
            if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                written.insert(*id);
            }
        }
        StructuredStatement::Try {
            exception, catches, ..
        } => {
            if let Some(exception) = exception
                && let SemanticExpressionKind::Local { id, .. } = &exception.kind
            {
                written.insert(*id);
            }

            if !catches.is_empty() {
                for clause in catches.iter() {
                    if let Some(clause_ex) = &clause.exception
                        && let SemanticExpressionKind::Local { id, .. } = &clause_ex.kind
                    {
                        written.insert(*id);
                    }
                }
            }
        }
        _ => {}
    }

    for child in children_of_refs(statement) {
        collect_statements(child, written, parameters, fields, unknown, elements);
    }
}

fn children_of_refs<'a>(statement: &'a StructuredStatement) -> Vec<&'a StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().collect(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut output = vec![then.as_ref()];
            if let Some(otherwise) = otherwise {
                output.push(otherwise.as_ref());
            }
            output
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut output: Vec<&StructuredStatement> = cases
                .iter()
                .map(|item| match item {
                    StructuredStatement::SwitchCase { body, .. } => body.as_ref(),
                    other => other,
                })
                .collect();
            output.push(default.as_ref());
            output
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            let mut output = vec![body.as_ref()];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    output.push(clause.body.as_ref());
                }
            } else if !statements_of(handler).is_empty() {
                output.push(handler.as_ref());
            }
            if let Some(fin) = finally {
                output.push(fin.as_ref());
            }
            output
        }
        _ => Vec::new(),
    }
}

/// 条件在 c 成立（`negated` 为假）或不成立时给出的事实。
fn facts(
    condition: &SemanticExpression,
    negated: bool,
    values: &IndexMap<i32, Linear>,
) -> Vec<Linear> {
    match &condition.kind {
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
            facts(operand, !negated, values)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "&&" && !negated => {
            let mut output = facts(left, false, values);
            output.extend(facts(right, false, values));
            output
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "||" && negated => {
            let mut output = facts(left, true, values);
            output.extend(facts(right, true, values));
            output
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "==" | "!=") => {
            if (operator.as_ref() == "==") != negated
                && let Some(at_least) = relation(left, ">=", right, values)
                && let Some(at_most) = relation(left, "<=", right, values)
            {
                return vec![at_least, at_most];
            }
            if (operator.as_ref() == "==") == negated
                && let Some(mut difference) = relation(left, ">=", right, values)
            {
                difference.non_zero = true;
                return vec![difference];
            }
            Vec::new()
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") => {
            let op = if negated {
                negate_op(operator)
            } else {
                operator.as_ref()
            };
            match relation(left, op, right, values) {
                Some(fact) => vec![fact],
                None => Vec::new(),
            }
        }
        _ => Vec::new(),
    }
}

fn negate_op(op: &str) -> &'static str {
    match op {
        "<" => ">=",
        "<=" => ">",
        ">" => "<=",
        _ => "<",
    }
}

/// `a op b`（有符号整数）写成 L ≥ 0：`a < b` ⇔ `b - a - 1 ≥ 0`，余类推。
fn relation(
    left: &SemanticExpression,
    op: &str,
    right: &SemanticExpression,
    values: &IndexMap<i32, Linear>,
) -> Option<Linear> {
    if is_unsigned(left) || is_unsigned(right) || is_float(left) || is_float(right) {
        return None;
    }
    let a = linearize(left, values, 0)?;
    let b = linearize(right, values, 0)?;

    match op {
        "<" => Some(b.plus(&a, -1).plus(&Linear::of(-1), 1)),
        "<=" => Some(b.plus(&a, -1)),
        ">" => Some(a.plus(&b, -1).plus(&Linear::of(-1), 1)),
        ">=" => Some(a.plus(&b, -1)),
        _ => None,
    }
}

/// 此处（循环入口）条件必定成立：每个合取项都被某条事实推出，或展开后是成立的常量。LFTR 写成的 `i != n` 出口，
/// 入口处推得出 `i < n` 或 `i > n` 就成立（`if (n < 1) return; i = 0; do … while (i != n)`）。
fn implied(condition: &SemanticExpression, state: &State) -> bool {
    match &condition.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "&&" => implied(left, state) && implied(right, state),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "||" => implied(left, state) || implied(right, state),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") => {
            implied_relation(left, operator, right, state)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "!=" => {
            implied_relation(left, "<", right, state) || implied_relation(left, ">", right, state)
        }
        _ => false,
    }
}

fn implied_relation(
    left: &SemanticExpression,
    op: &str,
    right: &SemanticExpression,
    state: &State,
) -> bool {
    match relation(left, op, right, &state.values) {
        Some(goal) => proved(&goal, state, &state.minimums),
        None => false,
    }
}

fn proved(goal: &Linear, state: &State, minimums: &IndexMap<String, (Linear, Linear)>) -> bool {
    if goal.terms.is_empty() {
        return goal.constant >= 0;
    }

    if covers(goal, &state.facts) {
        return true;
    }

    // 要 Min(a, b) 不小于什么，a、b 都不小于它就够了（`num = Min(8, count); if (count >= 1) … while (i != num)`）。
    for (key, (first, second)) in minimums {
        if goal.terms.get(key).copied().unwrap_or(0) == 1 {
            let rest = goal.plus(&Linear::atom(key.clone()), -1);
            let mut others = minimums.clone();
            others.shift_remove(key);
            return proved(&rest.plus(first, 1), state, &others)
                && proved(&rest.plus(second, 1), state, &others);
        }
    }

    false
}

/// 某条事实、或两条事实之和与目标是同一线性式且常数不大于目标的常数（F ≥ 0、F1 + F2 ≥ 0 都推出 F + d ≥ 0，d ≥ 0）：
/// 外层 for 的 `i < num`（num - i - 1 ≥ 0）与 `i ≥ 0` 加起来就是 num - 1 ≥ 0。
fn covers(goal: &Linear, facts: &[Linear]) -> bool {
    if facts
        .iter()
        .any(|fact| fact.same_terms(goal) && goal.constant >= fact.constant)
    {
        return true;
    }

    for first in 0..facts.len() {
        for second in first + 1..facts.len() {
            let sum = facts[first].plus(&facts[second], 1);
            if sum.same_terms(goal) && goal.constant >= sum.constant {
                return true;
            }
        }
    }

    false
}

fn linearize(
    expression: &SemanticExpression,
    values: &IndexMap<i32, Linear>,
    depth: i32,
) -> Option<Linear> {
    if depth > 8 {
        return None;
    }

    if !matches!(expression.ty, TypeConstraint::Float { .. })
        && let Some(constant) = SemanticConstants::try_int64(expression)
    {
        return Some(Linear::of(constant));
    }

    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => match values.get(id) {
            Some(known) => Some(known.clone()),
            None => {
                if is_integer(expression) {
                    Some(Linear::atom(format!("L{id}")))
                } else {
                    None
                }
            }
        },
        SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => {
            if is_integer(expression) {
                Some(Linear::atom(format!("P{index}")))
            } else {
                None
            }
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(operator.as_ref(), "sign_extend" | "int_convert" | "cast")
                && !matches!(
                    &expression.ty,
                    TypeConstraint::Integer {
                        signedness: Signedness::Unsigned,
                        ..
                    }
                )
                && !is_unsigned(operand)
                && !is_float(operand) =>
        {
            linearize(operand, values, depth + 1)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if operator.as_ref() == "truncate"
                && matches!(
                    &expression.ty,
                    TypeConstraint::Integer {
                        width,
                        signedness,
                        ..
                    } if *width >= 32 && *signedness != Signedness::Unsigned
                )
                && is_array_length(operand) =>
        {
            linearize(operand, values, depth + 1)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(operator.as_ref(), "-" | "neg") =>
        {
            linearize(operand, values, depth + 1).map(|linear| linear.scale(-1))
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-") => {
            let left_linear = linearize(left, values, depth + 1)?;
            let right_linear = linearize(right, values, depth + 1)?;
            Some(left_linear.plus(&right_linear, if operator.as_ref() == "+" { 1 } else { -1 }))
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "*" => {
            if let Some(factor) = SemanticConstants::try_int64(right)
                && let Some(scaled) = linearize(left, values, depth + 1)
            {
                return Some(scaled.scale(factor));
            }
            if let Some(factor) = SemanticConstants::try_int64(left)
                && let Some(scaled) = linearize(right, values, depth + 1)
            {
                return Some(scaled.scale(factor));
            }
            None
        }
        SemanticExpressionKind::Field { .. } | SemanticExpressionKind::Call { .. } => {
            if is_integer(expression) {
                atom_key(expression).map(Linear::atom)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// 字段读与内联 getter 的原子键：接收者链按结构写（局部 L 编号、形参 P 下标、this、静态声明类型）。
fn atom_key(expression: &SemanticExpression) -> Option<String> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(format!("L{id}")),
        SemanticExpressionKind::Parameter { index: -1, .. } => Some("this".to_string()),
        SemanticExpressionKind::Parameter { index, .. } => Some(format!("P{index}")),
        SemanticExpressionKind::Field {
            key,
            receiver: None,
            is_static: true,
        } => Some(format!(
            "S:{}.{}.{}",
            key.declaring_type.namespace, key.declaring_type.name, key.name
        )),
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } => {
            if key.name.as_ref() == "Length" && ManagedArrayType::is_array(&receiver.ty) {
                if let Some(array) = atom_key(receiver) {
                    return Some(format!("{array}.#Length"));
                }
            }
            atom_key(receiver).map(|owner| format!("{owner}.{}", key.name))
        }
        SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(receiver),
            ..
        } if InlinedAccessorPurity::is_pure_load(expression) => {
            let owner = atom_key(receiver)?;
            let name: &str = match method {
                Some(method_key) => &method_key.name,
                None => display_name,
            };
            Some(format!("{owner}.{name}()"))
        }
        _ => None,
    }
}

fn is_integer(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.ty,
        TypeConstraint::Integer { width, .. } if *width > 1
    )
}

/// 常数的类型只是立即数的写法（`cmp w8, #2` 的 2 常定成无符号）：比较有没有符号看运算符和另一边。
fn is_unsigned(expression: &SemanticExpression) -> bool {
    !matches!(expression.kind, SemanticExpressionKind::Constant { .. })
        && !is_array_length(expression)
        && matches!(
            &expression.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        )
}

/// 数组长度按 uint 读进来（max_length），值是非负的 int。
fn is_array_length(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } => key.name.as_ref() == "Length" && ManagedArrayType::is_array(&receiver.ty),
        _ => false,
    }
}

fn is_float(expression: &SemanticExpression) -> bool {
    matches!(expression.ty, TypeConstraint::Float { .. })
        || matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_) | ConstValue::F64(_),
                ..
            }
        )
}

/// 块能不能正常落出：末句是 return / throw / break / continue / goto 就不能（只看末句，保守）。
fn falls_through(block: &StructuredStatement) -> bool {
    let StructuredStatement::Block { statements, .. } = block else {
        // C# 形参恒为 Block；非块按末句本身判（保守等价面）。
        return falls_through_statement(block);
    };
    if statements.is_empty() {
        return true;
    }
    falls_through_statement(&statements[statements.len() - 1])
}

fn falls_through_statement(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Semantic { statement, .. } => !matches!(
            statement.kind,
            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
        ),
        StructuredStatement::Break { .. }
        | StructuredStatement::Continue { .. }
        | StructuredStatement::Goto { .. } => false,
        StructuredStatement::Block { .. } => falls_through(statement),
        _ => true,
    }
}

/// 线性式读到了被写的东西：提到被写的局部 / 形参，或者改了内存时读内存的原子。
fn touches(writes: &Writes, linear: &Linear) -> bool {
    linear.terms.keys().any(|key| {
        mentions(key, &writes.locals)
            || mentions_parameter(key, &writes.parameters)
            || writes.memory
                && is_memory(key)
                && (writes.unknown || reads_field(key, &writes.fields))
    })
}

fn mentions_parameter(key: &str, parameters: &HashSet<i32>) -> bool {
    if parameters.is_empty() {
        return false;
    }
    let chars: Vec<char> = key.chars().collect();
    if chars.len() < 2 || chars[0] != 'P' || !chars[1].is_ascii_digit() {
        return false;
    }
    let mut end = 1usize;
    while end < chars.len() && chars[end].is_ascii_digit() {
        end += 1;
    }
    let text: String = chars[1..end].iter().collect();
    match text.parse::<i32>() {
        Ok(index) => parameters.contains(&index),
        Err(_) => false,
    }
}

/// 原子键按 `.` 分段：段名是写过的字段，或者是 getter（不知道读哪个字段，有字段写就算）。
fn reads_field(key: &str, fields: &HashSet<String>) -> bool {
    !fields.is_empty()
        && key
            .split('.')
            .any(|part| part.ends_with("()") || fields.contains(part))
}

fn mentions(key: &str, locals: &HashSet<i32>) -> bool {
    !locals.is_empty() && local_ids(key).iter().any(|id| locals.contains(id))
}

/// 原子键里提到的局部编号（L 后跟编号，字段 / getter 的接收者链里也可能有）。
fn local_ids(key: &str) -> Vec<i32> {
    let chars: Vec<char> = key.chars().collect();
    let mut output = Vec::new();
    let mut index = 0usize;
    while index < chars.len() {
        if chars[index] != 'L'
            || index + 1 >= chars.len()
            || !chars[index + 1].is_ascii_digit()
            || (index > 0 && chars[index - 1].is_alphanumeric())
        {
            index += 1;
            continue;
        }

        let mut end = index + 1;
        while end < chars.len() && chars[end].is_ascii_digit() {
            end += 1;
        }

        let text: String = chars[index + 1..end].iter().collect();
        if let Ok(id) = text.parse::<i32>() {
            output.push(id);
        }

        index = end;
    }
    output
}

/// 读内存的原子（字段、getter）：调用 / 存储之后作废。数组长度不会变，接收者局部没被改写就还成立。
fn is_memory(key: &str) -> bool {
    key.contains('.') && !is_array_length_of_local(key)
}

const ARRAY_LENGTH_ATOM: &str = "#Length";

fn is_array_length_of_local(key: &str) -> bool {
    if !key.ends_with(&format!(".{ARRAY_LENGTH_ATOM}")) {
        return false;
    }
    let char_count = key.chars().count();
    let first_dot = key
        .char_indices()
        .find(|(_, ch)| *ch == '.')
        .map(|(byte_index, _)| key[..byte_index].chars().count());
    first_dot == Some(char_count - ARRAY_LENGTH_ATOM.len() - 1)
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn assign_value(statement: &SemanticStatement) -> Option<&Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => Some(value),
        _ => None,
    }
}

// NOTE(port): C# `ForLoopResugaringPass.Substitute`（`internal static`）在 Rust 侧
// `for_loop_resugaring_pass.rs` 中只是私有 `fn substitute`，无公共面；此处按原文本地
// 镜像（SemanticExpressionMap.Map 按局部编号替换）。待该函数公开后删除并改引之。
fn substitute(
    expression: &Arc<SemanticExpression>,
    substitutions: &HashMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    SemanticExpressionMap::map(expression.clone(), &|node| {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind
            && let Some(replacement) = substitutions.get(id)
        {
            replacement.clone()
        } else {
            node
        }
    })
}
