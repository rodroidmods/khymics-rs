//! Port of `Khymics.Decompiler/Structuring/StructuredMidTestLoopPass.cs` (977 lines):
//! 把出口在中段的 `while (true)` 转成出口在末尾，交给 do-while / for 的识别。
//!
//! clang 编计数循环时常把下一个下标提前算好、测完出口再拷回：
//! `while (true) { t = i + 1; 体(i); if (t >= n) break; i = t; }`（源码 `for (i = 0; i < n; i++) 体(i)`）。
//! 出口后面那几句只在继续的路上执行，于是出口卡在中段，认不出 do-while，更认不出 for。两步改写，都只看数据流：
//! 1. 出口之后的语句全是只在寄存器上算的局部赋值、出口条件不读它们的目标、这些目标在循环出口处不活跃
//! （循环之前的守卫读它不算：`if (count >= 1) { while (true) { num = count - 1; …; if (num <= 0) break; count = num; } }`）：
//! 挪到出口之前。出口那条路上多执行的这几句只写出口之后读不到的局部，不可观察。
//! 2. 下一值临时量：体里一句 `t = i + 1`、`i = t` 紧挨出口（do-while 的体末同样）、t 循环外不读、
//! 两句之间不写 i：出口处 t 等于 i，改成体末 `i = i + 1`、出口条件读 i，两句之间读 t 的地方写成 `i + 1`。
//! 判据不绑类型名、方法名或 Unity 版本。
//!
//! NOTE(port): C# 靠 `ReferenceEquals` 判「没改写」定不动点；Rust 侧改写函数在内容未变时
//! 原样返回克隆（Block 未变返回原块克隆、保留其证据），等价面以内容相等代替引用相等。
//! NOTE(port): C# `SemanticConstants.TryInt64` 在 Rust 侧无对应公共面（`khymics_core::ir`
//! 未导出），此处按 `Khymics.Decompiler/Semantics/SemanticConstants.cs` 的 `TryInt64(object)`
//! 逐字本地镜像（浮点整值规则一并照抄）。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk as CoreExpressionWalk, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use crate::semantics::known_pure_calls::KnownPureCalls;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_liveness::StructuredLiveness;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredMidTestLoopPass : IStructuredResugaringPass`。
pub struct StructuredMidTestLoopPass;

impl IStructuredResugaringPass for StructuredMidTestLoopPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        // 整份体里每个局部被读的次数。本趟只搬动语句、删掉的只有被读次数随之减少的下一值临时量，
        // 「循环里的读数等于全体读数」就说明循环外没有读——删过之后只会更保守。
        // 嵌套循环要到不动点：里层先改时，它出口那条路上的那份更新还摆在外层出口之后（外层的回边上）；外层转好之后那份才紧跟在
        // 里层循环后面，里层才删得掉（RopeVisual / TrackTerrain 拼三角形：外层 `num5 += 6` 在 `if (num6 >= segments) break;` 之后）。
        let mut body = body;
        for _round in 0..4 {
            let total = Totals::new(&body);
            let next = Self::block(&body, &total);
            if next == *body {
                break;
            }

            body = Box::new(next);
        }

        body
    }
}

/// 整份体里每个局部被读的次数，整份体上的活跃性（问循环出口处还活不活），以及只被赋值过一次的局部的那个值。
struct Totals<'a> {
    counts: HashMap<i32, i32>,
    liveness: StructuredLiveness<'a>,
    root: &'a StructuredStatement,
    single_cache: RefCell<HashMap<i32, Option<Arc<SemanticExpression>>>>,
}

impl<'a> Totals<'a> {
    fn new(root: &'a StructuredStatement) -> Self {
        Self {
            counts: StructuredMidTestLoopPass::reads(root),
            liveness: StructuredLiveness::new(root),
            root,
            single_cache: RefCell::new(HashMap::new()),
        }
    }

    /// 整份体里只有一句整句赋值、别处不改写的局部的那个值；别的给 null。
    fn single(&self, id: i32) -> Option<Arc<SemanticExpression>> {
        if let Some(known) = self.single_cache.borrow().get(&id) {
            return known.clone();
        }

        let value = match StructuredMidTestLoopPass::assignments(self.root, id) {
            Some(values) if values.len() == 1 => {
                Some(values.into_iter().next().expect("checked above"))
            }
            _ => None,
        };
        self.single_cache.borrow_mut().insert(id, value.clone());
        value
    }
}

impl StructuredMidTestLoopPass {
    fn block(block: &StructuredStatement, total: &Totals) -> StructuredStatement {
        let statements = statements_of(block);
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0;
        while index < statements.len() {
            let statement_ref = &statements[index];
            let rewritten = Self::statement(statement_ref, total);
            // 旋转要看得到循环后面的兄弟语句：出口那条路上的同一次更新常被摆在循环之后（见 Rotate）。
            let rotated = match &rewritten {
                StructuredStatement::While { condition, .. } if is_true_constant(condition) => {
                    Self::rotate(&rewritten, statement_ref, total, &statements[index + 1..])
                }
                _ => None,
            };
            if let Some((rotated, copies)) = rotated {
                output.push(rotated);
                if !copies.is_empty() {
                    let last = *copies.keys().max().expect("checked above");
                    for offset in 0..=last {
                        match copies.get(&offset) {
                            None => output.push(statements[index + 1 + offset].clone()),
                            Some(None) => {}
                            Some(Some(replacement)) => output.push(replacement.clone()),
                        }
                    }

                    index += last + 1;
                }

                changed = true;
                index += 1;
                continue;
            }

            if rewritten != *statement_ref {
                changed = true;
            }
            output.push(rewritten);
            index += 1;
        }

        if changed {
            StructuredStatementFactory::block(output)
        } else {
            block.clone()
        }
    }

    fn statement(statement: &StructuredStatement, total: &Totals) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement, total),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let rewritten_then = Self::block(then, total);
                let rewritten_else = otherwise
                    .as_ref()
                    .map(|else_block| Box::new(Self::block(else_block, total)));
                if rewritten_then == **then && rewritten_else == *otherwise {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(rewritten_then),
                        otherwise: rewritten_else,
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
                ..
            } => {
                let rewritten_body = Self::block(body, total);
                if rewritten_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(rewritten_body),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                // do-while 的体末拷回、条件读下一值（UINavbar：do { …; num3 = num + 1; …SetSiblingIndex(num3)…; num = num3; } while (num3 != n)）。
                let do_body = Self::block(body, total);
                let with_body = StructuredStatement::DoWhile {
                    body: Box::new(do_body.clone()),
                    condition: condition.clone(),
                    evidence: evidence.clone(),
                };
                if let Some((folded_statements, folded_condition)) = Self::next_value(
                    statements_of(&do_body),
                    condition,
                    true,
                    &total.counts,
                    &Self::reads(&with_body),
                ) {
                    return StructuredStatement::DoWhile {
                        body: Box::new(StructuredStatementFactory::block(folded_statements)),
                        condition: folded_condition,
                        evidence: evidence.clone(),
                    };
                }

                if do_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::DoWhile {
                        body: Box::new(do_body),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    }
                }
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
                let for_body = Self::block(body, total);
                if for_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        body: Box::new(for_body),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
                    }
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let each_body = Self::block(body, total);
                if each_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(each_body),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    }
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let using_body = Self::block(body, total);
                if using_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(using_body),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    }
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let rewritten_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::block(body, total)),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect();
                let rewritten_default = Self::block(default, total);
                let same_cases = rewritten_cases.iter().zip(cases.iter()).all(|(new, old)| {
                    let StructuredStatement::SwitchCase { body: new_body, .. } = new else {
                        return true;
                    };
                    let StructuredStatement::SwitchCase { body: old_body, .. } = old else {
                        return true;
                    };
                    new_body == old_body
                });
                if same_cases && rewritten_default == **default {
                    statement.clone()
                } else {
                    StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(rewritten_cases),
                        default: Box::new(rewritten_default),
                        evidence: evidence.clone(),
                    }
                }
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
                let tried = Self::block(body, total);
                let rewritten_handler = Self::block(handler, total);
                if tried == **body && rewritten_handler == **handler {
                    statement.clone()
                } else {
                    StructuredStatement::Try {
                        body: Box::new(tried),
                        handler: Box::new(rewritten_handler),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    }
                }
            }
            other => other.clone(),
        }
    }

    /// 出口之后的语句挪到出口之前。`site` 是树里原来那条循环语句（活跃性按它的位置问）。
    /// `copies`：循环之后那些副本在 `following` 里的下标 → 换成什么（null 是删掉）——
    /// 挪动的语句写的局部若在出口之后还可能被读，LLVM 旋转循环时把出口那条路上的同一次更新摆在了循环之后
    /// （`while (true) { …; if (k + 1 == n) break; k = k + 1; t += 6; } t += 6;`，RopeVisual / TrackTerrain 拼三角形的 `tris[t++]`×6）：
    /// 紧跟在循环后、与挪动语句逐句相同的那几句，就是这条路上的那份，挪过去之后删掉，每条路上执行的还是同样几句。
    /// 那份也可能算进了另一个局部（SSA 出口给最后一次更新另起了名字：回边 `num6 += normal.y`、循环后 `num3 = num6 + normal.y`，
    /// Car.OnCollisionEnter）：值相同、而挪动目标在循环外只在这一句里读，挪过去之后这句写成 `num3 = num6`（值记在映射里，null 是删掉）。
    /// 出口块里 break 之前可以还有只在出口执行的语句（`if (num6 >= segments) { _trisDirty = true; break; }`）：
    /// 它们在挪动语句之后执行，不读挪动目标、不写挪动语句读的局部时看不出先后。
    fn rotate(
        loop_stmt: &StructuredStatement,
        site: &StructuredStatement,
        total: &Totals,
        following: &[StructuredStatement],
    ) -> Option<(
        StructuredStatement,
        HashMap<usize, Option<StructuredStatement>>,
    )> {
        let (condition, body, loop_evidence) = match loop_stmt {
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => (condition.clone(), (**body).clone(), evidence.clone()),
            _ => return None,
        };

        // 体末的 continue 和落到体末一样是进下一轮，去掉它出口之后的尾巴才看得清。
        let mut statements: Vec<StructuredStatement> = statements_of(&body).to_vec();
        let last_visible =
            StructuredContinuation::previous_visible(&statements, statements.len() as i32);
        if last_visible >= 0
            && matches!(
                statements[last_visible as usize],
                StructuredStatement::Continue { .. }
            )
        {
            statements.remove(last_visible as usize);
        }

        statements = Self::unfold(statements);
        let exit = statements.iter().rposition(|item| {
            let StructuredStatement::If {
                then,
                otherwise: None,
                ..
            } = item
            else {
                return false;
            };
            let then_statements = statements_of(then);
            then_statements.len() >= 1
                && matches!(
                    then_statements.last(),
                    Some(StructuredStatement::Break { .. })
                )
                && then_statements[..then_statements.len() - 1]
                    .iter()
                    .all(|statement| {
                        matches!(statement, StructuredStatement::Semantic { .. })
                            && !StructuredContinuation::always_transfers(statement)
                    })
        });
        let exit = exit?;

        let test = statements[exit].clone();
        let (test_condition, test_then, test_evidence) = match &test {
            StructuredStatement::If {
                condition,
                then,
                evidence,
                ..
            } => (condition.clone(), (**then).clone(), evidence.clone()),
            _ => unreachable!("exit 处恒为 If"),
        };
        let test_then_statements = statements_of(&test_then).to_vec();
        let exit_only: Vec<StructuredStatement> =
            test_then_statements[..test_then_statements.len() - 1].to_vec();
        let inside = Self::reads(loop_stmt);
        if exit == statements.len() - 1 {
            // 出口已经在末尾（寄存器搬运把拷回挪上去了）：只收下一值临时量。
            return Self::next_value(
                &statements[..statements.len() - 1],
                &test_condition,
                false,
                &total.counts,
                &inside,
            )
            .map(|(folded_statements, folded_condition)| {
                let mut body_statements = folded_statements;
                body_statements.push(StructuredStatement::If {
                    condition: folded_condition,
                    then: Box::new(test_then.clone()),
                    otherwise: None,
                    evidence: test_evidence.clone(),
                });
                (
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(StructuredStatementFactory::block(body_statements)),
                        evidence: loop_evidence.clone(),
                    },
                    HashMap::new(),
                )
            });
        }

        let tail: Vec<StructuredStatement> = statements[exit + 1..].to_vec();
        // 循环之后的副本只在这是唯一出口时删得掉：别的 break 落到循环之后，那条路上没执行挪进去的语句，副本还得留着。
        let single = Self::breaks(&StructuredStatementFactory::block(statements.clone())) == 1;
        let mut targets: HashSet<i32> = HashSet::new();
        let mut read: HashSet<i32> = HashSet::new();
        let mut cursor = 0usize;
        // 出口条件里没有调用时，尾里读 this 上字段的拷贝（回边重读：MenuGameBombs 的 `bombItems = this.bombItems`）也能挪：
        // this 不为空、读字段没有副作用，挪到条件之前读到的仍是同一个值（条件不改字段）。
        let condition_calls = CoreExpressionWalk::all(Some(&test_condition))
            .iter()
            .any(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::RuntimeIntrinsic { .. }
                )
            });
        let head: Vec<StructuredStatement> = statements[..exit].to_vec();
        // 找副本时越过的无关语句、副本读的局部、按副本改写过的挪动语句（tail 下标 → 新写法）、改名副本写的局部。
        let mut skipped: Vec<StructuredStatement> = Vec::new();
        let mut copy_reads: HashSet<i32> = HashSet::new();
        let mut restated: HashMap<usize, StructuredStatement> = HashMap::new();
        let mut renamed_targets: HashSet<i32> = HashSet::new();
        let mut copies: HashMap<usize, Option<StructuredStatement>> = HashMap::new();
        for at in 0..tail.len() {
            let item = &tail[at];
            if StructuredContinuation::is_invisible(item) {
                continue;
            }

            let (target_arc, value_arc, target_id, assign_evidence, structured_evidence) =
                match item {
                    StructuredStatement::Semantic {
                        statement:
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign { target, value },
                                evidence: assign_evidence,
                            },
                        evidence: structured_evidence,
                    } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => (
                        target.clone(),
                        value.clone(),
                        match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!("checked above"),
                        },
                        assign_evidence.clone(),
                        structured_evidence.clone(),
                    ),
                    _ => return None,
                };
            if !(Self::is_register_only(&value_arc)
                || (!condition_calls && Self::is_self_field_read(&value_arc)))
            {
                return None;
            }

            let reads_of_value: HashSet<i32> = CoreExpressionWalk::all(Some(&value_arc))
                .iter()
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .collect();
            if total.counts.get(&target_id).copied().unwrap_or(0)
                != inside.get(&target_id).copied().unwrap_or(0)
            {
                // 循环外还读它：循环之后按顺序找这句的副本——出口那条路上的同一次更新，挪过去之后删掉。
                // 它读的局部若是前面挪动的语句写的，副本也读那个局部、那个局部也就在循环外被读，它自己的副本必定排在前面——
                // 出口那条路上执行的就是同一串语句。没有副本时，出口之后还可能读到它（不只是循环之前的守卫读它）就不挪。
                let found = if single {
                    Self::find_copy(
                        at,
                        &target_arc,
                        &value_arc,
                        &tail,
                        following,
                        cursor,
                        total,
                        &inside,
                        &head,
                        &mut copy_reads,
                        &mut renamed_targets,
                    )
                } else {
                    None
                };
                if let Some((position, replacement, form)) = found {
                    skipped.extend(
                        following[cursor..position]
                            .iter()
                            .filter(|statement| !StructuredContinuation::is_invisible(statement))
                            .cloned(),
                    );
                    copies.insert(position, replacement);
                    if let Some(form) = form {
                        restated.insert(
                            at,
                            StructuredStatement::Semantic {
                                statement: SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: target_arc.clone(),
                                        value: form,
                                    },
                                    evidence: assign_evidence.clone(),
                                },
                                evidence: structured_evidence.clone(),
                            },
                        );
                    }

                    cursor = position + 1;
                } else if total.liveness.live_after(site, target_id) {
                    return None;
                }
            }

            targets.insert(target_id);
            read.extend(reads_of_value);
        }

        // 条件不读挪过去的语句写的局部（否则条件变值）；也不可能写它们读的局部——作为调用的实参或接收者出现的局部
        // 可能经 out / ref、结构体实例方法被改写，挪到条件之前就读到了旧值。
        let condition_reads: HashSet<i32> = CoreExpressionWalk::all(Some(&test_condition))
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let condition_may_write: HashSet<i32> = {
            let mut ids = HashSet::new();
            for node in CoreExpressionWalk::all(Some(&test_condition)) {
                let yielded: Vec<Arc<SemanticExpression>> = match &node.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        ..
                    } => {
                        let mut values = vec![receiver.clone().unwrap_or_else(|| node.clone())];
                        values.extend(arguments.iter().map(|argument| Arc::new(argument.clone())));
                        values
                    }
                    SemanticExpressionKind::NewObject { arguments, .. } => arguments
                        .iter()
                        .map(|argument| Arc::new(argument.clone()))
                        .collect(),
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
                        .iter()
                        .map(|argument| Arc::new(argument.clone()))
                        .collect(),
                    _ => Vec::new(),
                };
                for yielded_node in yielded {
                    if let SemanticExpressionKind::Local { id, .. } = &yielded_node.kind {
                        ids.insert(*id);
                    }
                }
            }
            ids
        };
        let exit_reads: HashSet<i32> = exit_only
            .iter()
            .flat_map(StructuredExpressionWalk::all)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        // 出口块与越过的无关语句在原程序里排在副本之前、在新程序里排在挪进去的写之后：都不能写挪动语句与副本读的局部、不能写挪动目标；
        // 越过的语句也不读挪动目标。改名副本写的局部只在原程序的出口路上先被写过，挪动语句与副本都不能读它。
        let mut settled: HashSet<i32> = HashSet::new();
        settled.extend(read.iter().copied());
        settled.extend(targets.iter().copied());
        settled.extend(copy_reads.iter().copied());
        let stepped: HashSet<i32> = targets.intersection(&condition_reads).copied().collect();
        if targets.is_empty()
            || read.intersection(&condition_may_write).next().is_some()
            || exit_reads.intersection(&targets).next().is_some()
            || exit_only.iter().any(|statement| {
                settled.iter().any(|id| {
                    Self::writes(statement, *id)
                        || StructuredLocalWrites::writes(statement, *id)
                })
            })
            || skipped.iter().any(|statement| {
                StructuredExpressionWalk::all(statement).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if targets.contains(id))
                }) || settled
                    .iter()
                    .any(|id| StructuredLocalWrites::writes(statement, *id))
            })
            || read
                .union(&copy_reads)
                .any(|id| renamed_targets.contains(id))
            || Self::shifted(&test_condition, &tail, &stepped, total).is_none()
        {
            return None;
        }

        let shifted_condition =
            Self::shifted(&test_condition, &tail, &stepped, total).expect("checked above");
        let test = StructuredStatement::If {
            condition: shifted_condition.clone(),
            then: Box::new(test_then),
            otherwise: None,
            evidence: test_evidence.clone(),
        };
        let mut rotated: Vec<StructuredStatement> = head;
        rotated.extend(tail.iter().enumerate().map(|(index, statement)| {
            restated
                .get(&index)
                .cloned()
                .unwrap_or_else(|| statement.clone())
        }));
        let merged_body =
            match Self::next_value(&rotated, &shifted_condition, false, &total.counts, &inside) {
                Some((merged_statements, merged_condition)) => {
                    let mut statements = merged_statements;
                    statements.push(StructuredStatement::If {
                        condition: merged_condition,
                        then: test_then_of(&test),
                        otherwise: None,
                        evidence: test_evidence.clone(),
                    });
                    statements
                }
                None => {
                    let mut statements = rotated;
                    statements.push(test);
                    statements
                }
            };
        Some((
            StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(StructuredStatementFactory::block(merged_body)),
                evidence: loop_evidence,
            },
            copies,
        ))
    }

    // 第 at 句挪动语句 `target = value` 在循环之后的副本：从 cursor 往后，越过不可见语句与无关的寄存器赋值。
    // 给回副本的下标、换成什么（null 是删掉）、挪动语句改写成的值（null 是不改）。
    #[allow(clippy::too_many_arguments)]
    fn find_copy(
        at: usize,
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        tail: &[StructuredStatement],
        following: &[StructuredStatement],
        cursor: usize,
        total: &Totals,
        inside: &HashMap<i32, i32>,
        head: &[StructuredStatement],
        copy_reads: &mut HashSet<i32>,
        renamed_targets: &mut HashSet<i32>,
    ) -> Option<(
        usize,
        Option<StructuredStatement>,
        Option<Arc<SemanticExpression>>,
    )> {
        let target_id = match &target.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        let once = tail
            .iter()
            .filter(|statement| Self::writes(statement, target_id))
            .count()
            == 1;
        let mut position = cursor;
        while position < following.len() {
            let candidate = &following[position];
            if StructuredContinuation::is_invisible(candidate) {
                position += 1;
                continue;
            }

            if StructuralEquality::equal_structured(candidate, &tail[at]) {
                return Some((position, None, None));
            }

            if once
                && let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target: copied_target,
                                    value: copied,
                                },
                            evidence: copy_evidence,
                        },
                    evidence: candidate_evidence,
                } = candidate
                && let SemanticExpressionKind::Local {
                    id: copied_to_id, ..
                } = &copied_target.kind
            {
                // SSA 出口给最后一次更新另起了名字：值相同、挪动目标在循环外只在这一句里读，这句写成 `renamed = target`。
                if *copied_to_id != target_id
                    && StructuralEquality::equal_expression(copied, value)
                    && total.counts.get(&target_id).copied().unwrap_or(0) as i64
                        - inside.get(&target_id).copied().unwrap_or(0) as i64
                        == CoreExpressionWalk::all(Some(copied))
                            .iter()
                            .filter(|node| {
                                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == target_id)
                            })
                            .count() as i64
                {
                    renamed_targets.insert(*copied_to_id);
                    return Some((
                        position,
                        Some(StructuredStatement::Semantic {
                            statement: SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: copied_target.clone(),
                                    value: target.clone(),
                                },
                                evidence: copy_evidence.clone(),
                            },
                            evidence: candidate_evidence.clone(),
                        }),
                        None,
                    ));
                }

                // 同一个目标、按出口之前体里的定义展开后「根 + 常数偏移」相同（TrackTerrain：体里 `num15 = num10 + 1`、回边 `num10 = num15 + 5`、
                // 循环后 `num10 += 6`）：两处算的是同一个值。挪进去的那句写成副本的形式——以目标自己为根的步进，下面的 for 才认得出。
                if *copied_to_id == target_id
                    && Self::is_register_only(copied)
                    && Self::same_width(value, copied)
                {
                    let (root, offset) = Self::at_exit(value, at, head, tail);
                    let (copy_root, copy_offset) = Self::at_exit(copied, at, head, tail);
                    if offset == copy_offset
                        && StructuralEquality::equal_expression(&root, &copy_root)
                    {
                        copy_reads.extend(CoreExpressionWalk::all(Some(copied)).iter().filter_map(
                            |node| match &node.kind {
                                SemanticExpressionKind::Local { id, .. } => Some(*id),
                                _ => None,
                            },
                        ));
                        return Some((position, None, Some(copied.clone())));
                    }
                }
            }

            // 越过不会抛的寄存器赋值：出口那条路上它与挪进去的写谁先谁后看不出来（读写挪动语句碰到的局部的，最后统一查）。
            // 它若整颗重写了挪动目标，后面那句就不是出口那份更新——不再往后找（目标在出口处不活跃时照样能挪）。
            let (other_id, independent) = match candidate {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target: other,
                                    value: independent,
                                },
                            ..
                        },
                    ..
                } if matches!(other.kind, SemanticExpressionKind::Local { .. }) => (
                    match &other.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!("checked above"),
                    },
                    independent,
                ),
                _ => return None,
            };
            if other_id == target_id || !Self::is_register_only(independent) {
                return None;
            }

            position += 1;
        }

        None
    }

    // 表达式在体末、第 at 句挪动语句处的「根 + 常数偏移」：根是局部、它在出口之前的体里最后一次被写是顶层的整句赋值、
    // 定义的根是另一个局部或常量，且那之后（体里余下的语句、排在 at 之前的挪动语句）这两个局部都不再被写（含 ref / out、字段写）时，
    // 换成定义的根、偏移相加。每一圈走到出口都执行过那次定义，它在这里仍然成立。
    fn at_exit(
        expression: &Arc<SemanticExpression>,
        at: usize,
        head: &[StructuredStatement],
        tail: &[StructuredStatement],
    ) -> (Arc<SemanticExpression>, i64) {
        let (mut root, mut offset) = Self::linear(expression);
        for _depth in 0..4 {
            let local_id = match &root.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => break,
            };
            let Some(defined) = head
                .iter()
                .rposition(|statement| StructuredLocalWrites::writes(statement, local_id))
            else {
                break;
            };
            let definition = match &head[defined] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => value.clone(),
                _ => break,
            };
            let (inner, step) = Self::linear(&definition);
            if !matches!(
                inner.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. }
            ) {
                break;
            }
            if matches!(&inner.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) {
                break;
            }
            if !Self::same_width(expression, &definition) {
                break;
            }
            if tail[..at]
                .iter()
                .any(|statement| StructuredLocalWrites::writes(statement, local_id))
            {
                break;
            }
            if let SemanticExpressionKind::Local { id: again, .. } = &inner.kind
                && (head[defined + 1..]
                    .iter()
                    .any(|statement| StructuredLocalWrites::writes(statement, *again))
                    || tail[..at]
                        .iter()
                        .any(|statement| StructuredLocalWrites::writes(statement, *again)))
            {
                break;
            }

            root = inner;
            offset += step;
        }

        (root, offset)
    }

    /// 两颗整数运算同宽（都定了宽度时宽度相同；没定型的不拦，与 `Linear` 一致）。
    fn same_width(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.ty, &right.ty) {
            (
                TypeConstraint::Integer { width: a, .. },
                TypeConstraint::Integer { width: b, .. },
            ) => a == b,
            (TypeConstraint::Integer { .. }, _) | (_, TypeConstraint::Integer { .. }) => false,
            _ => true,
        }
    }

    /// 条件读到的挪动目标只能是步进 `v = v ± k`（尾里只写它这一次、k 是整数常量、加减本身是整数运算——v 的声明类型可以还没定，
    /// TrackTerrain 溢出到栈上的计数器这时还是 Conflict）：挪过去之后条件读到的是步进后的 v，
    /// 把 v 换回 `v ∓ k`——模 2^n 下恰是原值——再合并常数偏移（`Offsets`）。合并之后 v 带着偏移出现的次数比原条件多的不收：
    /// `if (num + 1 >= count) break; num++;` 成了 `num >= count`、`if (num == num2) break; num2++;` 成了 `num2 == num + 1`，
    /// 而 `if (a[i] == 0) break; i++;` 会成 `a[i - 1]`、`if (i < 0) break; i--;` 会成 `i + 1 < 0`（越界时也挪不成 `i < -1`），不像源码。
    /// 不读挪动目标的条件原样返回；不收时返回 null。
    fn shifted(
        condition: &Arc<SemanticExpression>,
        tail: &[StructuredStatement],
        stepped: &HashSet<i32>,
        total: &Totals,
    ) -> Option<Arc<SemanticExpression>> {
        if stepped.is_empty() {
            return Some(condition.clone());
        }

        let mut back: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for id in stepped.iter() {
            let writers: Vec<&StructuredStatement> =
                tail.iter().filter(|item| Self::writes(item, *id)).collect();
            if writers.len() != 1 {
                return None;
            }

            let (local_arc, value_arc) = match writers[0] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                    (target.clone(), value.clone())
                }
                _ => return None,
            };
            // 下一值先算进了临时量（`t = i - 1; if (i < 1) break; i = t;`）：步进还是那一步。
            let effective = match &value_arc.kind {
                SemanticExpressionKind::Local { id: next_id, .. } => {
                    total.single(*next_id).unwrap_or_else(|| value_arc.clone())
                }
                _ => value_arc.clone(),
            };
            let (root, delta) = Self::linear(&effective);
            let root_id = match &root.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => return None,
            };
            if delta == 0 || root_id != *id {
                return None;
            }

            back.insert(*id, Self::offset(&local_arc, -delta, Some(&value_arc.ty)));
        }

        let rewritten = Self::offsets(
            SemanticExpressionRewrite::expression(
                condition.clone(),
                &|node: Arc<SemanticExpression>| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        back.get(id).cloned().unwrap_or(node)
                    }
                    _ => node,
                },
                false,
            ),
            stepped,
            total,
        );
        if Self::shifts(&rewritten, stepped) <= Self::shifts(condition, stepped) {
            return Some(rewritten);
        }

        // 倒数循环 `if (i < 1) break; i--;`：挪过去是 `i + 1 < 1`，就是 `i < 0`（源码的 `i >= 0`，这种比较与生成守卫时一样不考虑溢出）；
        // 测的是旧计数（`index = count - 1; …; if (count < 2) break; count = index;`，RayfireMan 倒着删列表元素）挪过去是 `count + 1 < 2`，就是 `count < 1`。
        // 常数移位之后绝对值变大的（`i + 1 < 0` 成 `i < -1`）不像源码，不收。
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &rewritten.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") {
            return None;
        }
        let SemanticExpressionKind::Constant {
            value: bound_value, ..
        } = &right.kind
        else {
            return None;
        };
        let _ = bound_value;
        let TypeConstraint::Integer { signedness, .. } = &left.ty else {
            return None;
        };
        if *signedness == khymics_core::ir::Signedness::Unsigned {
            return None;
        }

        let (root2, shift) = Self::linear(left);
        let counter = match &root2.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        if shift == 0 || !stepped.contains(&counter) {
            return None;
        }

        let limit = Self::try_int64(right)?;
        let shifted_limit = limit.wrapping_sub(shift);
        if !(shifted_limit == 0
            || (limit != i64::MIN
                && shifted_limit != i64::MIN
                && shifted_limit.unsigned_abs() < limit.unsigned_abs()))
        {
            return None;
        }

        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: root2,
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(shifted_limit),
                        written_to_register: false,
                    },
                    ty: right.ty.clone(),
                    evidence: right.evidence.clone(),
                }),
            },
            ty: rewritten.ty.clone(),
            evidence: rewritten.evidence.clone(),
        }))
    }

    // 带偏移出现的步进目标：合并之后比原条件多就不像源码了（原来就带偏移的偏置计数 `num - 3` 成 `num - 4` 照收）。
    fn shifts(expression: &Arc<SemanticExpression>, stepped: &HashSet<i32>) -> usize {
        CoreExpressionWalk::all(Some(expression))
            .iter()
            .filter(|node| {
                let SemanticExpressionKind::Binary { operator, .. } = &node.kind else {
                    return false;
                };
                if !matches!(operator.as_ref(), "+" | "-") {
                    return false;
                }
                let (root, offset) = Self::linear(node);
                offset != 0
                    && matches!(&root.kind, SemanticExpressionKind::Local { id, .. } if stepped.contains(id))
            })
            .count()
    }

    /// `this.f`：一层、实例字段、接收者就是 this（不会为空，读不抛）。
    fn is_self_field_read(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Parameter { index: -1, .. })
        )
    }

    /// 合并整数常数偏移，只做模 2^n 下恒等的改写：`(x ± a) ± b` 合成 `x ± (a ± b)`（同一个值）；`==` / `!=` 一侧是
    /// `bare` 里的局部带偏移 k（见 `Unshifted`）时，k 挪到另一侧（等式两边同减一个数仍等价）。
    /// LLVM 提到循环外的不变量也折回去：`t + k` 里 t 只被赋值过一次、值是 `r - k`，r 也只被赋值过一次（`single`）——
    /// 两个都是定值，`t + k` 就是 r（LocalizationManager.HasLanguage 的 `num = count - 1`、出口 `num + 1 == i` 成 `count == i`）。
    fn offsets(
        expression: Arc<SemanticExpression>,
        bare: &HashSet<i32>,
        total: &Totals,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionRewrite::expression(
            expression,
            &|node: Arc<SemanticExpression>| Self::offsets_rewrite(node, bare, total),
            false,
        )
    }

    fn offsets_rewrite(
        node: Arc<SemanticExpression>,
        bare: &HashSet<i32>,
        total: &Totals,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &node.kind
        else {
            return node;
        };

        if matches!(operator.as_ref(), "+" | "-") {
            let (root, offset) = Self::linear(&node);
            // LLVM 提到循环外的不变量也折回去。
            if offset != 0
                && let SemanticExpressionKind::Local { id: hoisted, .. } = &root.kind
                && let Some(value) = total.single(*hoisted)
            {
                let (inner_root, back) = Self::linear(&value);
                if back == -offset
                    && let SemanticExpressionKind::Local { id: root_id, .. } = &inner_root.kind
                    && total.single(*root_id).is_some()
                {
                    return inner_root;
                }
            }

            if !Arc::ptr_eq(&root, &node) {
                return Self::offset(&root, offset, Some(&node.ty));
            }
        }

        if matches!(operator.as_ref(), "==" | "!=") {
            if let Some((left_side, offset)) = Self::unshifted(left, bare) {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: left_side,
                        right: Self::offsets(
                            Self::offset(right, -offset, Some(&left.ty)),
                            bare,
                            total,
                        ),
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }

            if let Some((right_side, offset)) = Self::unshifted(right, bare) {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: Self::offsets(
                            Self::offset(left, -offset, Some(&right.ty)),
                            bare,
                            total,
                        ),
                        right: right_side,
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }
        }

        node
    }

    /// 整份体里对局部 `id` 的赋值：只有整句 `id = v`（含 for 的初值 / 步进）时给出各个 v；
    /// 有别的写法（值类型字段写、按地址传、foreach / using / catch 声明）给 null。
    fn assignments(
        statement: &StructuredStatement,
        id: i32,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        let mut values: Vec<Arc<SemanticExpression>> = Vec::new();
        if Self::collect_assignments(statement, id, &mut values) {
            Some(values)
        } else {
            None
        }
    }

    fn collect_assignments(
        item: &StructuredStatement,
        id: i32,
        values: &mut Vec<Arc<SemanticExpression>>,
    ) -> bool {
        match item {
            StructuredStatement::Semantic { statement, .. } => {
                Self::assign_leaf(statement, id, values)
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .all(|child| Self::collect_assignments(child, id, values)),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                !Self::passes(condition, id)
                    && Self::collect_assignments(then, id, values)
                    && otherwise
                        .as_ref()
                        .is_none_or(|otherwise| Self::collect_assignments(otherwise, id, values))
            }
            StructuredStatement::While {
                condition, body, ..
            } => !Self::passes(condition, id) && Self::collect_assignments(body, id, values),
            StructuredStatement::DoWhile {
                body, condition, ..
            } => !Self::passes(condition, id) && Self::collect_assignments(body, id, values),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                Self::assign_leaf(initializer, id, values)
                    && !Self::passes(condition, id)
                    && Self::assign_leaf(iterator, id, values)
                    && Self::collect_assignments(body, id, values)
            }
            StructuredStatement::ForEach {
                item: foreach_item,
                collection,
                body,
                ..
            } => {
                foreach_item
                    .as_ref()
                    .is_none_or(|item| local_id(item) != Some(id))
                    && !Self::passes(collection, id)
                    && Self::collect_assignments(body, id, values)
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                local_id(resource) != Some(id)
                    && !Self::passes(initializer, id)
                    && Self::collect_assignments(body, id, values)
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                !Self::passes(selector, id)
                    && cases.iter().all(|arm| match arm {
                        StructuredStatement::SwitchCase { body, .. } => {
                            Self::collect_assignments(body, id, values)
                        }
                        _ => true,
                    })
                    && Self::collect_assignments(default, id, values)
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                ..
            } => {
                exception
                    .as_ref()
                    .is_none_or(|caught| local_id(caught) != Some(id))
                    && Self::collect_assignments(body, id, values)
                    && Self::collect_assignments(handler, id, values)
            }
            _ => true,
        }
    }

    fn assign_leaf(
        semantic: &SemanticStatement,
        id: i32,
        values: &mut Vec<Arc<SemanticExpression>>,
    ) -> bool {
        if let SemanticStatementKind::Assign { target, value } = &semantic.kind
            && local_id(target) == Some(id)
        {
            values.push(value.clone());
            return !Self::passes(value, id);
        }

        !StructuredLocalWrites::writes_statement(semantic, id)
    }

    fn passes(expression: &Arc<SemanticExpression>, id: i32) -> bool {
        StructuredLocalWrites::writes_statement(
            &SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: expression.clone(),
                },
                evidence: expression.evidence.clone(),
            },
            id,
        )
    }

    /// 等式一侧去掉偏移：`bare` 里的局部带偏移 k，或这样的值截成更窄的整数——截断与加减可交换，模 2^w 下
    /// `(int)(v - 1) == n` 就是 `(int)v == n + 1`（TrackTerrain 加宽到 64 位的计数器与 int 上界比）。给回去掉偏移的那一侧和 k。
    fn unshifted(
        side: &Arc<SemanticExpression>,
        bare: &HashSet<i32>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        if let SemanticExpressionKind::Unary { operator, operand } = &side.kind
            && matches!(
                operator.as_ref(),
                "truncate" | "cast" | "int_convert" | "uint_convert"
            )
            && let TypeConstraint::Integer { width: narrow, .. } = &side.ty
            && *narrow > 1
            && let TypeConstraint::Integer { width: wide, .. } = &operand.ty
            && narrow < wide
            && let Some((inner, offset)) = Self::unshifted(operand, bare)
        {
            return Some((
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: inner,
                    },
                    ty: side.ty.clone(),
                    evidence: side.evidence.clone(),
                }),
                offset,
            ));
        }

        let (root, offset) = Self::linear(side);
        if offset != 0
            && let SemanticExpressionKind::Local { id, .. } = &root.kind
            && bare.contains(id)
        {
            return Some((root, offset));
        }

        None
    }

    /// 整数表达式拆成「根 + 常数偏移」：`(x + 2) - 1` 是 (x, 1)。不是整数加减常数的给 (自身, 0)。
    /// 不带 f 的 `+` / `-` 本来就是整数（地址）运算，类型还停在 Conflict / 未定的也算；浮点、托管类型的不算。
    fn linear(expression: &Arc<SemanticExpression>) -> (Arc<SemanticExpression>, i64) {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return (expression.clone(), 0);
        };
        if !matches!(operator.as_ref(), "+" | "-")
            || matches!(
                expression.ty,
                TypeConstraint::Float { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::Enum { .. }
            )
        {
            return (expression.clone(), 0);
        }

        let (inner, constant, sign): (Option<Arc<SemanticExpression>>, i64, i64) =
            match (operator.as_ref(), &left.kind, &right.kind) {
                ("+", _, SemanticExpressionKind::Constant { .. }) => match Self::try_int64(right) {
                    Some(value) => (Some(left.clone()), value, 1),
                    None => (None, 0, 0),
                },
                ("+", SemanticExpressionKind::Constant { .. }, _) => match Self::try_int64(left) {
                    Some(value) => (Some(right.clone()), value, 1),
                    None => (None, 0, 0),
                },
                ("-", _, SemanticExpressionKind::Constant { .. }) => match Self::try_int64(right) {
                    Some(value) => (Some(left.clone()), value, -1),
                    None => (None, 0, 0),
                },
                _ => (None, 0, 0),
            };
        let Some(inner) = inner else {
            return (expression.clone(), 0);
        };
        if constant < i32::MIN as i64 || constant > i32::MAX as i64 {
            return (expression.clone(), 0);
        }

        let (root, offset) = Self::linear(&inner);
        let total = offset + sign * constant;
        if (i32::MIN as i64..=i32::MAX as i64).contains(&total) {
            (root, total)
        } else {
            (expression.clone(), 0)
        }
    }

    /// `root ± |offset|`。新节点取 `type`（被它替换的那个整数运算的类型）：计数器自己常还停在 Conflict
    /// （LLVM 把 int 计数器加宽进了 x 寄存器），拿它的类型会把原来定了宽度的 `2 + i` 变成未定型，发射成 `(int)((object)(i + 1))`
    /// （StaticShadowMap.RedistributeTileCentersEvenly）。没给整数类型时才用 root 的类型。
    fn offset(
        root: &Arc<SemanticExpression>,
        offset: i64,
        ty: Option<&TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        if offset == 0 {
            return root.clone();
        }

        let typed = match ty {
            Some(ty @ TypeConstraint::Integer { .. }) => ty.clone(),
            _ => root.ty.clone(),
        };

        if let SemanticExpressionKind::Constant { .. } = &root.kind
            && let Some(value) = Self::try_int64(root)
        {
            let total = value.wrapping_add(offset);
            if (i32::MIN as i64..=i32::MAX as i64).contains(&total) {
                let mut constant = (**root).clone();
                if let SemanticExpressionKind::Constant { value, .. } = &mut constant.kind {
                    *value = ConstValue::I64(total);
                }
                return Arc::new(constant);
            }
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if offset > 0 { "+" } else { "-" }),
                left: root.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(offset.wrapping_abs()),
                        written_to_register: false,
                    },
                    ty: typed.clone(),
                    evidence: root.evidence.clone(),
                }),
            },
            ty: typed,
            evidence: root.evidence.clone(),
        })
    }

    /// 把体尾的双臂 if 摊成「出口 if + 留在循环里的语句」：结构化给出的出口多是这种形态，和出口在中段是同一回事。
    /// - if 是体末一句：一臂离开循环（以 break / return / throw 收尾），另一臂以 continue 收尾或落空（落到体末也是进下一轮）——
    /// `if (num > 0) { count = num; continue; } else break;`（ShopScreen 倒序遍历）成 `if (num <= 0) break; count = num;`。
    /// - if 后面还有一段只会离开循环的语句 Z（不含标签）：一臂以 continue 收尾、另一臂落进 Z——Z 只从那一臂可达，并进那一臂：
    /// `if (a) { r = 1; } else { if (c) break; i++; continue; } return r;`（LocalizationManager.HasLanguage）成
    /// `if (a) { r = 1; return r; } if (c) break; i++;`。
    /// 留下的那臂末尾的 continue 去掉；臂里别的跳转仍指向这个循环，不受影响。认不出时原样返回。
    fn unfold(statements: Vec<StructuredStatement>) -> Vec<StructuredStatement> {
        let Some(at) = statements.iter().rposition(|item| {
            matches!(
                item,
                StructuredStatement::If {
                    otherwise: Some(_),
                    ..
                }
            )
        }) else {
            return statements;
        };

        let conditional = statements[at].clone();
        let (cond_condition, cond_then, cond_else, cond_evidence) = match &conditional {
            StructuredStatement::If {
                condition,
                then,
                otherwise: Some(otherwise),
                evidence,
            } => (
                condition.clone(),
                (**then).clone(),
                (**otherwise).clone(),
                evidence.clone(),
            ),
            _ => unreachable!("checked above"),
        };
        let rest: Vec<StructuredStatement> = statements[at + 1..]
            .iter()
            .filter(|item| !StructuredContinuation::is_invisible(item))
            .cloned()
            .collect();
        let unfolded: Option<(
            Arc<SemanticExpression>,
            Vec<StructuredStatement>,
            Vec<StructuredStatement>,
        )> = if rest.is_empty() {
            let mut kept_then: Vec<StructuredStatement> = Vec::new();
            let mut kept_else: Vec<StructuredStatement> = Vec::new();
            if Self::leaves(&cond_then) && Self::stays(&cond_else, &mut kept_else) {
                Some((
                    cond_condition.clone(),
                    statements_of(&cond_then).to_vec(),
                    kept_else,
                ))
            } else if Self::leaves(&cond_else) && Self::stays(&cond_then, &mut kept_then) {
                Some((
                    StructuredStatementFactory::negate(&cond_condition),
                    statements_of(&cond_else).to_vec(),
                    kept_then,
                ))
            } else {
                None
            }
        } else if Self::leaves(&StructuredStatementFactory::block(rest.clone()))
            && !rest.iter().any(StructuredLabels::contains_label)
        {
            let mut kept_then: Vec<StructuredStatement> = Vec::new();
            let mut kept_else: Vec<StructuredStatement> = Vec::new();
            if !StructuredContinuation::ends_with_transfer(&cond_then)
                && Self::block_continues(&cond_else, &mut kept_else)
            {
                let mut leave = statements_of(&cond_then).to_vec();
                leave.extend(rest.iter().cloned());
                Some((cond_condition.clone(), leave, kept_else))
            } else if !StructuredContinuation::ends_with_transfer(&cond_else)
                && Self::block_continues(&cond_then, &mut kept_then)
            {
                let mut leave = statements_of(&cond_else).to_vec();
                leave.extend(rest.iter().cloned());
                Some((
                    StructuredStatementFactory::negate(&cond_condition),
                    leave,
                    kept_then,
                ))
            } else {
                None
            }
        } else {
            return statements;
        };

        let Some((exit_condition, leave, stay)) = unfolded else {
            return statements;
        };

        let test = StructuredStatement::If {
            condition: exit_condition,
            then: Box::new(StructuredStatementFactory::block(leave)),
            otherwise: None,
            evidence: cond_evidence,
        };
        let mut output: Vec<StructuredStatement> = statements[..at].to_vec();
        output.push(test);
        output.extend(stay);
        output
    }

    /// 本循环的 break 个数：内层循环、switch 里的属于它们自己。
    fn breaks(statement: &StructuredStatement) -> i32 {
        match statement {
            StructuredStatement::Break { .. } => 1,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(Self::breaks).sum()
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::breaks(then)
                    + otherwise
                        .as_ref()
                        .map_or(0, |otherwise| Self::breaks(otherwise))
            }
            StructuredStatement::Using { body, .. } => Self::breaks(body),
            StructuredStatement::Try { body, handler, .. } => {
                Self::breaks(body) + Self::breaks(handler)
            }
            _ => 0,
        }
    }

    /// 块一定离开循环：末句（跳过不可见语句）是 break / return / throw，或两臂都离开的 if。
    fn leaves(block: &StructuredStatement) -> bool {
        let statements = statements_of(block);
        let last = StructuredContinuation::previous_visible(statements, statements.len() as i32);
        if last < 0 {
            return false;
        }

        match &statements[last as usize] {
            StructuredStatement::Break { .. } => true,
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. },
                        ..
                    },
                ..
            } => true,
            StructuredStatement::Block { .. } => Self::leaves(&statements[last as usize]),
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => Self::leaves(then) && Self::leaves(otherwise),
            _ => false,
        }
    }

    /// 块留在循环里：以 continue 收尾（去掉它），或者根本不转移（落到体末）。
    fn stays(block: &StructuredStatement, kept: &mut Vec<StructuredStatement>) -> bool {
        Self::block_continues(block, kept)
            || !StructuredContinuation::ends_with_transfer(block) && {
                *kept = statements_of(block).to_vec();
                true
            }
    }

    /// 块以 continue 收尾：`kept` 是去掉它之后的语句。
    fn block_continues(block: &StructuredStatement, kept: &mut Vec<StructuredStatement>) -> bool {
        *kept = statements_of(block).to_vec();
        let last = StructuredContinuation::previous_visible(kept, kept.len() as i32);
        if last < 0 || !matches!(kept[last as usize], StructuredStatement::Continue { .. }) {
            return false;
        }

        kept.remove(last as usize);
        true
    }

    /// 体末是拷回 `i = t`、紧接着测条件 c（`while (true) { …; i = t; if (c) break; }` 或 `do { …; i = t; } while (c)`），
    /// 体里顶层唯一一句 `t = i + k`（k 是常量，哪边都行）：定义删掉、拷回改成 `i = i + k`、条件里的 t 换成 i，
    /// 两句之间读 t 的地方写成 `i + k`——两句之间 i 没变，就是同一个值（UINavbar 的 `SetSiblingIndex(num3)` 成源码的 `SetSiblingIndex(i + 1)`）。
    /// 要求：t 循环外不读、定义之前的语句不提到 t（读到的是上一轮的值）、别处不改写 t（含经 ref / out）；
    /// 两句之间不写 i（含经 ref / out）、没有标签（别处 goto 进来时 t 不是 i + k）、没有 lambda 提到 t（闭包捕获的是变量，换成 i 就变了义）；
    /// 条件不经 ref / out 改写 i（否则条件里的 t 换成 i 就可能读到改过的值）。两句之间的 break / return 离开循环、t 再不被读；
    /// while (true) 里的 continue 回到体首、t 从没变的 i 重算，都无妨。`continues_to_condition`（do-while）：本循环的 continue
    /// 直接去测条件，那里 t 还不等于 i——拷回之前都不能有。
    fn next_value(
        statements: &[StructuredStatement],
        condition: &Arc<SemanticExpression>,
        continues_to_condition: bool,
        total: &HashMap<i32, i32>,
        inside: &HashMap<i32, i32>,
    ) -> Option<(Vec<StructuredStatement>, Arc<SemanticExpression>)> {
        if statements.len() < 2 {
            return None;
        }

        let copy_at = statements.len() - 1;
        let (copied_arc, next_id, copied_id, copy_evidence) = match &statements[copy_at] {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        evidence,
                    },
                ..
            } if matches!(target.kind, SemanticExpressionKind::Local { .. })
                && matches!(value.kind, SemanticExpressionKind::Local { .. }) =>
            {
                (
                    target.clone(),
                    match &value.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!("checked above"),
                    },
                    match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!("checked above"),
                    },
                    evidence.clone(),
                )
            }
            _ => return None,
        };
        if next_id == copied_id {
            return None;
        }

        let first = (0..copy_at).rev().find(|index| {
            matches!(
                &statements[*index],
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, .. },
                        ..
                    },
                    ..
                } if local_id(target) == Some(next_id)
            )
        })?;
        let increment_arc = match &statements[first] {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { value, .. },
                        ..
                    },
                ..
            } if matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "+") => {
                value.clone()
            }
            _ => return None,
        };
        let (increm_left, increm_right) = match &increment_arc.kind {
            SemanticExpressionKind::Binary { left, right, .. } => (left.clone(), right.clone()),
            _ => unreachable!("checked above"),
        };
        let counter_arc = match (&increm_left.kind, &increm_right.kind) {
            (SemanticExpressionKind::Local { .. }, SemanticExpressionKind::Constant { .. }) => {
                increm_left.clone()
            }
            (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Local { .. }) => {
                increm_right.clone()
            }
            _ => return None,
        };
        let counter_id = match &counter_arc.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => unreachable!("checked above"),
        };
        if counter_id != copied_id {
            return None;
        }

        let before = &statements[..first];
        let between = &statements[first + 1..copy_at];
        let condition_statement = SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: condition.clone(),
            },
            evidence: copy_evidence.clone(),
        };
        if total.get(&next_id).copied().unwrap_or(0) != inside.get(&next_id).copied().unwrap_or(0)
            || before
                .iter()
                .flat_map(StructuredExpressionWalk::all)
                .any(|node| is_local(&node, next_id))
            || between.iter().any(|item| {
                StructuredLocalWrites::writes(item, next_id)
                    || StructuredLocalWrites::writes(item, counter_id)
                    || StructuredLabels::contains_label(item)
            })
            || between
                .iter()
                .flat_map(StructuredExpressionWalk::all)
                .filter(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
                .any(|lambda| {
                    CoreExpressionWalk::all(Some(&lambda))
                        .iter()
                        .any(|node| is_local(node, next_id))
                })
            || StructuredLocalWrites::writes_statement(&condition_statement, counter_id)
            || StructuredLocalWrites::writes_statement(&condition_statement, next_id)
            || (continues_to_condition && statements[..copy_at].iter().any(Self::continues_here))
        {
            return None;
        }

        let mut rewritten: Vec<StructuredStatement> = statements.to_vec();
        let none_mapper: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        for index in first + 1..copy_at {
            let mapped = StructuredExpressionMap::map(
                &rewritten[index],
                &|node: Arc<SemanticExpression>| {
                    if is_local(&node, next_id) {
                        increment_arc.clone()
                    } else {
                        node
                    }
                },
                none_mapper,
            );
            rewritten[index] = mapped;
        }

        rewritten[copy_at] = StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: copied_arc,
                    value: increment_arc.clone(),
                },
                evidence: copy_evidence,
            },
            evidence: statements[copy_at].evidence().clone(),
        };
        rewritten.remove(first);
        Some((
            rewritten,
            SemanticExpressionRewrite::expression(
                condition.clone(),
                &|node: Arc<SemanticExpression>| {
                    if is_local(&node, next_id) {
                        counter_arc.clone()
                    } else {
                        node
                    }
                },
                false,
            ),
        ))
    }

    /// 本循环的 continue：内层循环里的属于它们自己，switch 里的仍是本循环的。
    fn continues_here(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Continue { .. } => true,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::continues_here)
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::continues_here(then)
                    || otherwise.as_ref().is_some_and(|b| Self::continues_here(b))
            }
            StructuredStatement::Using { body, .. } => Self::continues_here(body),
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::continues_here(body)
                    || Self::continues_here(handler)
                    || (!catches.is_empty()
                        && catches
                            .iter()
                            .any(|clause| Self::continues_here(&clause.body)))
                    || finally
                        .as_ref()
                        .is_some_and(|fin| Self::continues_here(fin))
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|item| match item {
                    StructuredStatement::SwitchCase { body, .. } => Self::continues_here(body),
                    _ => false,
                }) || Self::continues_here(default)
            }
            _ => false,
        }
    }

    /// 每个局部被读的次数（整句赋值、for 的初值 / 步进、foreach / using / catch 声明的局部作为写入目标不算读）。
    fn reads(statement: &StructuredStatement) -> HashMap<i32, i32> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        Self::count_reads(statement, &mut counts);
        counts
    }

    fn count_reads(item: &StructuredStatement, counts: &mut HashMap<i32, i32>) {
        match item {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                Self::count_expression(value, counts);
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
                Self::count_assign_value(initializer, counts);
                for extra in extra_initializers.iter() {
                    Self::count_assign_value(extra, counts);
                }

                Self::count_expression(condition, counts);
                Self::count_assign_value(iterator, counts);
                for extra in extra_iterators.iter() {
                    Self::count_assign_value(extra, counts);
                }

                Self::count_reads(body, counts);
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                Self::count_expression(collection, counts);
                Self::count_reads(body, counts);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                Self::count_expression(initializer, counts);
                Self::count_reads(body, counts);
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::count_reads(body, counts);
                Self::count_reads(handler, counts);
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        if let Some(filter) = &clause.filter {
                            Self::count_expression(filter, counts);
                        }

                        Self::count_reads(&clause.body, counts);
                    }
                }

                if let Some(fin) = finally {
                    Self::count_reads(fin, counts);
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::count_reads(child, counts);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::count_expression(condition, counts);
                Self::count_reads(then, counts);
                if let Some(otherwise) = otherwise {
                    Self::count_reads(otherwise, counts);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::count_expression(condition, counts);
                Self::count_reads(body, counts);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::count_reads(body, counts);
                Self::count_expression(condition, counts);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::count_expression(selector, counts);
                for arm in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = arm {
                        Self::count_reads(body, counts);
                    }
                }

                Self::count_reads(default, counts);
            }
            _ => {
                // 其余语句（含 dispatcher）里出现的局部一律按读算。
                for node in StructuredExpressionWalk::all(item) {
                    Self::add_read(&node, counts);
                }
            }
        }
    }

    /// C# `For.Initializer.Value` / `Iterator.Value`：初值 / 步进恒为整句赋值；非赋值时按整句计数兜底。
    fn count_assign_value(statement: &SemanticStatement, counts: &mut HashMap<i32, i32>) {
        if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
            Self::count_expression(value, counts);
        } else {
            for node in CoreExpressionWalk::all_statement(statement) {
                Self::add_read(&node, counts);
            }
        }
    }

    fn count_expression(expression: &Arc<SemanticExpression>, counts: &mut HashMap<i32, i32>) {
        for node in CoreExpressionWalk::all(Some(expression)) {
            Self::add_read(&node, counts);
        }
    }

    fn add_read(node: &SemanticExpression, counts: &mut HashMap<i32, i32>) {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            *counts.entry(*id).or_insert(0) += 1;
        }
    }

    /// 只在寄存器 / 栈上算、不会抛：常量、局部、形参与它们的整数 / 浮点运算和数值转换（整数除法、取余、引用转换除外——会抛），
    /// 栈上值类型的字段读，不会抛的纯库函数，Unity 数学值类型的构造。多在出口那条路上算一次看不出差别。
    fn is_register_only(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                    && Self::is_register_only(left)
                    && Self::is_register_only(right)
            }
            // 数值之间的转换不会抛；引用转换（castclass）、装箱/拆箱与自增自减均不可重排。
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(
                    operator.as_ref(),
                    "pre_inc" | "post_inc" | "pre_dec" | "post_dec" | "box" | "unbox"
                ) && (operator.as_ref() != "cast"
                    || (Self::is_numeric(&expression.ty) && Self::is_numeric(&operand.ty)))
                    && Self::is_register_only(operand)
            }
            // 栈上值类型（值类型局部 / 形参及其值类型字段）的字段读：不为空，只有写这个局部才改得了它
            // （条件里经 ref / 实例方法写它的，调用方按 conditionMayWrite 挡住）。Car.OnCollisionEnter 的 `num6 += normal.y`。
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(owner),
                ..
            } => Self::on_stack(owner),
            // 不会抛的纯函数：Unity 数学类型的静态方法 / 运算符（契约同 KnownPureCalls，C# 实现里没有异常路径）与 Math.Min / Max；
            // 别的 System.Math 不收（Math.Abs(int.MinValue)、MathF.Sign(NaN) 会抛）。OffTrackFailTrigger 的 `num2 = Mathf.Min(num2, num8)`。
            SemanticExpressionKind::Call {
                method, arguments, ..
            } => {
                let Some(method) = method else {
                    return false;
                };
                KnownPureCalls::is_pure(expression)
                    && (method.declaring_type.namespace.as_ref() == "UnityEngine"
                        || matches!(method.name.as_ref(), "Min" | "Max"))
                    && arguments.iter().all(Self::is_register_only)
            }
            // Unity 数学值类型的构造（就地构造、不分配，构造器只写字段）。
            SemanticExpressionKind::NewObject { arguments, .. } => {
                KnownPureCalls::is_pure_new_object(expression)
                    && arguments.iter().all(Self::is_register_only)
            }
            _ => false,
        }
    }

    /// 值类型局部、按值传入的值类型形参，以及它们的（嵌套）值类型字段。
    fn on_stack(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => {
                matches!(expression.ty, TypeConstraint::ManagedValue { .. })
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                *index >= 0 && matches!(expression.ty, TypeConstraint::ManagedValue { .. })
            }
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(inner),
                ..
            } => {
                matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                    && Self::on_stack(inner)
            }
            _ => false,
        }
    }

    fn is_numeric(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
        )
    }

    fn writes(statement: &StructuredStatement, local_id: i32) -> bool {
        !matches!(
            statement,
            StructuredStatement::Semantic { .. }
                | StructuredStatement::Block { .. }
                | StructuredStatement::If { .. }
                | StructuredStatement::While { .. }
                | StructuredStatement::DoWhile { .. }
                | StructuredStatement::For { .. }
                | StructuredStatement::ForEach { .. }
                | StructuredStatement::Using { .. }
                | StructuredStatement::Switch { .. }
                | StructuredStatement::Try { .. }
                | StructuredStatement::Break { .. }
                | StructuredStatement::Continue { .. }
        ) || StructuredLocalWrites::writes(statement, local_id)
    }

    /// C# `SemanticConstants.TryInt64(SemanticExpression, out long)` 的镜像：常量整数才当立即数
    /// （ARM 负位移常被装箱成 `ulong`，按补码读回才是位移）。
    fn try_int64(expression: &SemanticExpression) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::I8(v) => Some(*v as i64),
            ConstValue::I16(v) => Some(*v as i64),
            ConstValue::I32(v) => Some(*v as i64),
            ConstValue::I64(v) => Some(*v),
            ConstValue::U8(v) => Some(*v as i64),
            ConstValue::U16(v) => Some(*v as i64),
            ConstValue::U32(v) => Some(*v as i64),
            ConstValue::U64(v) => Some(*v as i64),
            ConstValue::Char(v) => Some(*v as i64),
            // 指针被误定成 float 时，位移会落成 32f。整数值才当立即数。
            ConstValue::F32(v) => {
                let real = *v as f64;
                if real.is_finite()
                    && real == real.trunc()
                    && real >= i64::MIN as f64
                    && real <= i64::MAX as f64
                {
                    Some(real as i64)
                } else {
                    None
                }
            }
            ConstValue::F64(v) => {
                let real = *v;
                if real.is_finite()
                    && real == real.trunc()
                    && real >= i64::MIN as f64
                    && real <= i64::MAX as f64
                {
                    Some(real as i64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

/// 取出口 if 的 Then 块（`test with { Condition = … }` 的等价重建辅助）。
fn test_then_of(test: &StructuredStatement) -> Box<StructuredStatement> {
    match test {
        StructuredStatement::If { then, .. } => then.clone(),
        _ => Box::new(StructuredStatementFactory::block([])),
    }
}

/// 块内语句切片；非 Block 按空片处理，本趟调用点恒为块。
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

fn is_local(node: &SemanticExpression, id: i32) -> bool {
    local_id(node) == Some(id)
}

fn is_true_constant(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            ..
        }
    )
}
