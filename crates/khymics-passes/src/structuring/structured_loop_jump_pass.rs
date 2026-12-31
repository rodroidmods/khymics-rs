//! Port of `Khymics.Decompiler/Structuring/StructuredLoopJumpPass.cs` (438 lines):
//! 把能写成 `break` / `continue` 的 goto 写回去。判据只看结构位置：
//! `goto L` 之后接着执行的语句，与在同一处写 `break`（跳出最内层的循环 / switch）或
//! `continue`（最内层循环的下一圈）之后接着执行的语句是同一个位置，就用后者。
//!
//! 「接着执行的位置」：跳过标签与不可见语句的下一条语句；落到语句表末尾就往外走——if 臂、块、try、using
//! 之后的语句；while 体末尾是回到头部测条件（与 continue、跳到 while 前标签同一处）；for / do-while / foreach
//! 体末尾是走步进 / 条件（只与 continue 同一处，跳到它们前面的标签会重新初始化，不算）；switch 分支末尾不算任何位置。
//! 支配树结构化为了下游抄写安全，跨循环的 continue / 跳出循环的 break 一律写成 goto；
//! 跳到外层循环头的 goto 若最内层循环正好是外层循环体的最后一句，就是 break。
//!
//! 再一种：最内层循环 / switch 里某条路的尾巴（以跳转收尾），与这个循环 / switch 之后接着执行的那几句逐句相同
//! （跳转按实际落点比，`goto L` 与外面的 `break` 落到同一处也算同一句）——尾巴复制把循环出口的代码
//! 抄进了内层。那条尾巴就是 `break`。
//!
//! NOTE(port): C# `PositionIndex.ListInfo.Statements` 与 `Rewriter` 都直接引用原树
//! 的 `ImmutableArray<StructuredStatement>`；Rust 侧以借用原树的切片（`&'a [StructuredStatement]`）
//! 表达同一引用面，重写产物为克隆重建的新树。`Frame.Statement` 在 Rust 侧存克隆的语句
//! （C# 只用它判型与判空：While / Switch / null），等价面不变。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredLoopJumpPass`（`IControlFlowRewrite`）。
pub struct StructuredLoopJumpPass;

impl IStructuredResugaringPass for StructuredLoopJumpPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut index = PositionIndex::default();
        index.visit(block_statements(&body), "", ListKind::Root, None, None, -1);
        if index.labels.is_empty() {
            return body;
        }

        let mut rewriter = Rewriter {
            index: &index,
            changed: false,
        };
        let rewritten = rewriter.list(block_statements(&body), "", &[]);
        if rewriter.changed {
            Box::new(StructuredStatementFactory::block(rewritten))
        } else {
            body
        }
    }
}

impl IControlFlowRewrite for StructuredLoopJumpPass {}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

/// 给一个 Block 变体换上新语句表（C# `block with { Statements = … }`，证据不变）。
fn with_block_statements(
    block: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    let mut rebuilt = block.clone();
    if let StructuredStatement::Block {
        statements: slot, ..
    } = &mut rebuilt
    {
        *slot = Arc::from(statements);
    }
    rebuilt
}

/// C# `ListKind`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ListKind {
    Root,
    Through,
    WhileBody,
    StepBody,
    SwitchArm,
    Opaque,
}

/// C# `ListInfo` 记录（Statements 面为借用原树的切片）。
struct ListInfo<'a> {
    statements: &'a [StructuredStatement],
    kind: ListKind,
    container_path: Option<String>,
    parent_list: Option<String>,
    parent_index: i32,
}

/// C# `PositionIndex`。
#[derive(Default)]
struct PositionIndex<'a> {
    lists: HashMap<String, ListInfo<'a>>,
    labels: HashMap<String, (String, i32)>,
    duplicated: HashSet<String>,
}

impl<'a> PositionIndex<'a> {
    fn visit(
        &mut self,
        statements: &'a [StructuredStatement],
        path: &str,
        kind: ListKind,
        container: Option<String>,
        parent_list: Option<String>,
        parent_index: i32,
    ) {
        self.lists.insert(
            path.to_string(),
            ListInfo {
                statements,
                kind,
                container_path: container,
                parent_list,
                parent_index,
            },
        );
        for (index, statement) in statements.iter().enumerate() {
            let index_i = index as i32;
            let statement_path = format!("{path}/{index}");
            match statement {
                StructuredStatement::Label { name, .. } => {
                    let name = name.to_string();
                    if self.labels.contains_key(&name) {
                        self.duplicated.insert(name);
                    } else {
                        self.labels.insert(name, (path.to_string(), index_i));
                    }
                }
                StructuredStatement::Block {
                    statements: inner, ..
                } => {
                    self.visit(
                        inner,
                        &format!("{statement_path}N"),
                        ListKind::Through,
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                }
                StructuredStatement::If {
                    then, otherwise, ..
                } => {
                    self.visit(
                        block_statements(then),
                        &format!("{statement_path}T"),
                        ListKind::Through,
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                    if let Some(otherwise) = otherwise {
                        self.visit(
                            block_statements(otherwise),
                            &format!("{statement_path}E"),
                            ListKind::Through,
                            Some(statement_path.clone()),
                            Some(path.to_string()),
                            index_i,
                        );
                    }
                }
                StructuredStatement::While { body, .. } => {
                    self.visit(
                        block_statements(body),
                        &format!("{statement_path}B"),
                        ListKind::WhileBody,
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                }
                StructuredStatement::DoWhile { body, .. } => {
                    self.visit(
                        block_statements(body),
                        &format!("{statement_path}B"),
                        ListKind::StepBody,
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                }
                StructuredStatement::For { body, .. } => {
                    self.visit(
                        block_statements(body),
                        &format!("{statement_path}B"),
                        ListKind::StepBody,
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                }
                StructuredStatement::ForEach { body, .. } => {
                    self.visit(
                        block_statements(body),
                        &format!("{statement_path}B"),
                        ListKind::StepBody,
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                }
                StructuredStatement::Using { body, .. } => {
                    self.visit(
                        block_statements(body),
                        &format!("{statement_path}U"),
                        ListKind::Through,
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                }
                StructuredStatement::Switch { cases, default, .. } => {
                    for (arm, case) in cases.iter().enumerate() {
                        let StructuredStatement::SwitchCase { body, .. } = case else {
                            continue;
                        };
                        self.visit(
                            block_statements(body),
                            &format!("{statement_path}C{arm}"),
                            ListKind::SwitchArm,
                            Some(statement_path.clone()),
                            Some(path.to_string()),
                            index_i,
                        );
                    }
                    self.visit(
                        block_statements(default),
                        &format!("{statement_path}D"),
                        ListKind::SwitchArm,
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                }
                StructuredStatement::Try {
                    body,
                    handler,
                    is_finally,
                    ..
                } => {
                    self.visit(
                        block_statements(body),
                        &format!("{statement_path}TB"),
                        ListKind::Through,
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                    self.visit(
                        block_statements(handler),
                        &format!("{statement_path}TH"),
                        if *is_finally {
                            ListKind::Opaque
                        } else {
                            ListKind::Through
                        },
                        Some(statement_path.clone()),
                        Some(path.to_string()),
                        index_i,
                    );
                }
                _ => {}
            }
        }
    }

    /// 从语句表 `list` 的第 `index` 处起，接着执行的位置。
    fn next(&self, list: &str, index: i32) -> String {
        let mut list = list.to_string();
        let mut index = index;
        for _guard in 0..4096 {
            let info = self
                .lists
                .get(&list)
                .expect("PositionIndex.Next 的语句表应已索引。");
            let statements = info.statements;
            while (index as usize) < statements.len()
                && (matches!(
                    statements[index as usize],
                    StructuredStatement::Label { .. }
                ) || StructuredContinuation::is_invisible(&statements[index as usize]))
            {
                index += 1;
            }

            if (index as usize) < statements.len() {
                let path = format!("{list}/{index}");
                return if matches!(
                    statements[index as usize],
                    StructuredStatement::While { .. }
                ) {
                    format!("head:{path}")
                } else {
                    format!("stmt:{path}")
                };
            }

            match info.kind {
                ListKind::Root => return "end".to_string(),
                ListKind::WhileBody => {
                    return format!(
                        "head:{}",
                        info.container_path
                            .as_deref()
                            .expect("WhileBody 必有容器路径。")
                    );
                }
                ListKind::StepBody => {
                    return format!(
                        "step:{}",
                        info.container_path
                            .as_deref()
                            .expect("StepBody 必有容器路径。")
                    );
                }
                ListKind::Through => {
                    list = info.parent_list.clone().expect("Through 必有外层语句表。");
                    index = info.parent_index + 1;
                }
                _ => return format!("none:{list}"),
            }
        }

        format!("none:{list}")
    }

    /// 语句之后接着执行的那段语句表与起点（跳过标签 / 不可见语句；落到 if 臂、块、try 末尾就到外层接着找）。
    /// 落到循环体末尾、switch 分支末尾、方法末尾则没有。
    fn following(&self, statement_path: &str) -> Option<(String, usize)> {
        let cut = statement_path.rfind('/').expect("语句路径必含 '/'。");
        let mut list = statement_path[..cut].to_string();
        let mut index = statement_path[cut + 1..]
            .parse::<usize>()
            .expect("语句路径尾部必为下标。")
            + 1;
        for _guard in 0..4096 {
            let info = self
                .lists
                .get(&list)
                .expect("PositionIndex.Following 的语句表应已索引。");
            while index < info.statements.len()
                && (matches!(info.statements[index], StructuredStatement::Label { .. })
                    || StructuredContinuation::is_invisible(&info.statements[index]))
            {
                index += 1;
            }

            if index < info.statements.len() {
                return Some((list, index));
            }

            if info.kind != ListKind::Through {
                return None;
            }

            list = info.parent_list.clone().expect("Through 必有外层语句表。");
            index = (info.parent_index + 1) as usize;
        }

        None
    }

    fn after_statement(&self, statement_path: &str) -> String {
        let cut = statement_path.rfind('/').expect("语句路径必含 '/'。");
        self.next(
            &statement_path[..cut],
            statement_path[cut + 1..]
                .parse::<i32>()
                .expect("语句路径尾部必为下标。")
                + 1,
        )
    }
}

/// C# `Frame` 记录：`Statement` 是循环 / switch；try 体的标记帧为空（break / continue 可以穿过，尾巴比较不行）。
struct Frame {
    path: String,
    statement: Option<StructuredStatement>,
}

/// C# `Rewriter`。
struct Rewriter<'a> {
    index: &'a PositionIndex<'a>,
    changed: bool,
}

const MAXIMUM_TAIL: usize = 16;

impl<'a> Rewriter<'a> {
    fn list(
        &mut self,
        statements: &'a [StructuredStatement],
        path: &str,
        frames: &[Frame],
    ) -> Vec<StructuredStatement> {
        let mut builder: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for (position, statement) in statements.iter().enumerate() {
            builder.push(self.statement(statement, &format!("{path}/{position}"), frames));
        }

        if let Some(start) = self.tail_break(statements, path, frames) {
            let evidence = statements[start].evidence().clone();
            builder.truncate(start);
            builder.push(StructuredStatement::Break { evidence });
            self.changed = true;
        }

        builder
    }

    /// 本表从哪一句起的尾巴与最内层循环 / switch 之后接着执行的那几句相同（取最长的）。
    fn tail_break(
        &self,
        statements: &[StructuredStatement],
        path: &str,
        frames: &[Frame],
    ) -> Option<usize> {
        let owner = frames.last()?;
        if owner.statement.is_none() || statements.is_empty() {
            return None;
        }

        let (parent_path, start) = self.index.following(&owner.path)?;
        let parent = self
            .index
            .lists
            .get(&parent_path)
            .expect("Following 给出的语句表应已索引。")
            .statements;

        let outer: &[Frame] = &frames[..frames.len() - 1];
        let last = statements.len() - 1;
        if StructuredContinuation::can_complete_normally(&statements[last]) {
            return None;
        }

        for from in statements.len().saturating_sub(MAXIMUM_TAIL)..=last {
            let length = statements.len() - from;
            if start + length > parent.len() {
                continue;
            }

            let mut same = true;
            for offset in 0..length {
                let same_here = self.same(
                    &statements[from + offset],
                    &format!("{path}/{}", from + offset),
                    frames,
                    &parent[start + offset],
                    &format!("{parent_path}/{}", start + offset),
                    outer,
                );
                same = same && same_here;
                if !same {
                    break;
                }
            }

            if same {
                return Some(from);
            }
        }

        None
    }

    /// 两句执行起来一样：普通语句结构相同；跳转落到同一处；if / 块逐句比。别的复合语句不比。
    fn same(
        &self,
        left: &StructuredStatement,
        left_path: &str,
        left_frames: &[Frame],
        right: &StructuredStatement,
        right_path: &str,
        right_frames: &[Frame],
    ) -> bool {
        if Self::is_jump(left) && Self::is_jump(right) {
            return match self.target(left, left_path, left_frames) {
                Some(left_target) => self
                    .target(right, right_path, right_frames)
                    .is_some_and(|right_target| right_target == left_target),
                None => false,
            };
        }

        match (left, right) {
            (
                StructuredStatement::Semantic { statement: a, .. },
                StructuredStatement::Semantic { statement: b, .. },
            ) => StructuralEquality::equal_statement(a, b),
            (
                StructuredStatement::Block { statements: a, .. },
                StructuredStatement::Block { statements: b, .. },
            ) => self.same_list(
                a,
                &format!("{left_path}N"),
                left_frames,
                b,
                &format!("{right_path}N"),
                right_frames,
            ),
            (
                StructuredStatement::If {
                    condition: a_condition,
                    then: a_then,
                    otherwise: a_else,
                    ..
                },
                StructuredStatement::If {
                    condition: b_condition,
                    then: b_then,
                    otherwise: b_else,
                    ..
                },
            ) => {
                StructuralEquality::equal_expression(a_condition, b_condition)
                    && self.same_list(
                        block_statements(a_then),
                        &format!("{left_path}T"),
                        left_frames,
                        block_statements(b_then),
                        &format!("{right_path}T"),
                        right_frames,
                    )
                    && match (a_else, b_else) {
                        (None, None) => true,
                        (Some(x), Some(y)) => self.same_list(
                            block_statements(x),
                            &format!("{left_path}E"),
                            left_frames,
                            block_statements(y),
                            &format!("{right_path}E"),
                            right_frames,
                        ),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn same_list(
        &self,
        left: &[StructuredStatement],
        left_path: &str,
        left_frames: &[Frame],
        right: &[StructuredStatement],
        right_path: &str,
        right_frames: &[Frame],
    ) -> bool {
        if left.len() != right.len() {
            return false;
        }

        for position in 0..left.len() {
            if !self.same(
                &left[position],
                &format!("{left_path}/{position}"),
                left_frames,
                &right[position],
                &format!("{right_path}/{position}"),
                right_frames,
            ) {
                return false;
            }
        }

        true
    }

    fn is_jump(statement: &StructuredStatement) -> bool {
        matches!(
            statement,
            StructuredStatement::Goto { .. }
                | StructuredStatement::Break { .. }
                | StructuredStatement::Continue { .. }
        )
    }

    /// 跳转实际落到的位置（与 `PositionIndex.Next` 同一套记号）。
    fn target(&self, jump: &StructuredStatement, _path: &str, frames: &[Frame]) -> Option<String> {
        let breakable = frames.iter().rev().find(|frame| frame.statement.is_some());
        let loop_frame = frames.iter().rev().find(|frame| {
            matches!(&frame.statement, Some(statement) if !matches!(statement, StructuredStatement::Switch { .. }))
        });
        match jump {
            StructuredStatement::Goto { target_label, .. }
                if !self.index.duplicated.contains(target_label.as_ref())
                    && self.index.labels.contains_key(target_label.as_ref()) =>
            {
                let (list, index) = self
                    .index
                    .labels
                    .get(target_label.as_ref())
                    .expect("guard 已确认标签存在。");
                Some(self.index.next(list, *index))
            }
            StructuredStatement::Break { .. } => {
                breakable.map(|frame| self.index.after_statement(&frame.path))
            }
            StructuredStatement::Continue { .. } => loop_frame.map(|frame| {
                let prefix = if matches!(frame.statement, Some(StructuredStatement::While { .. })) {
                    "head:"
                } else {
                    "step:"
                };
                format!("{prefix}{}", frame.path)
            }),
            _ => None,
        }
    }

    fn block(
        &mut self,
        block: &'a StructuredStatement,
        path: &str,
        frames: &[Frame],
    ) -> StructuredStatement {
        let statements = self.list(block_statements(block), path, frames);
        with_block_statements(block, statements)
    }

    fn statement(
        &mut self,
        statement: &'a StructuredStatement,
        path: &str,
        frames: &[Frame],
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Goto {
                target_label,
                evidence,
            } => {
                let jump = StructuredStatement::Goto {
                    target_label: target_label.clone(),
                    evidence: evidence.clone(),
                };
                self.jump(&jump, frames)
                    .unwrap_or_else(|| statement.clone())
            }
            StructuredStatement::Block { .. } => self.block(statement, &format!("{path}N"), frames),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.block(then, &format!("{path}T"), frames)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise, &format!("{path}E"), frames))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition, body, ..
            } => {
                let mut inner_frames: Vec<Frame> = frames
                    .iter()
                    .map(|frame| Frame {
                        path: frame.path.clone(),
                        statement: frame.statement.clone(),
                    })
                    .collect();
                inner_frames.push(Frame {
                    path: path.to_string(),
                    statement: Some(statement.clone()),
                });
                StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(self.block(body, &format!("{path}B"), &inner_frames)),
                    evidence: statement.evidence().clone(),
                }
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                let mut inner_frames: Vec<Frame> = frames
                    .iter()
                    .map(|frame| Frame {
                        path: frame.path.clone(),
                        statement: frame.statement.clone(),
                    })
                    .collect();
                inner_frames.push(Frame {
                    path: path.to_string(),
                    statement: Some(statement.clone()),
                });
                StructuredStatement::DoWhile {
                    body: Box::new(self.block(body, &format!("{path}B"), &inner_frames)),
                    condition: condition.clone(),
                    evidence: statement.evidence().clone(),
                }
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                extra_initializers,
                extra_iterators,
                ..
            } => {
                let mut inner_frames: Vec<Frame> = frames
                    .iter()
                    .map(|frame| Frame {
                        path: frame.path.clone(),
                        statement: frame.statement.clone(),
                    })
                    .collect();
                inner_frames.push(Frame {
                    path: path.to_string(),
                    statement: Some(statement.clone()),
                });
                StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(self.block(body, &format!("{path}B"), &inner_frames)),
                    evidence: statement.evidence().clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                typed_item,
                ..
            } => {
                let mut inner_frames: Vec<Frame> = frames
                    .iter()
                    .map(|frame| Frame {
                        path: frame.path.clone(),
                        statement: frame.statement.clone(),
                    })
                    .collect();
                inner_frames.push(Frame {
                    path: path.to_string(),
                    statement: Some(statement.clone()),
                });
                StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(self.block(body, &format!("{path}B"), &inner_frames)),
                    evidence: statement.evidence().clone(),
                    typed_item: *typed_item,
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                is_lock,
                ..
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(self.block(body, &format!("{path}U"), frames)),
                evidence: statement.evidence().clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                let mut inner_frames: Vec<Frame> = frames
                    .iter()
                    .map(|frame| Frame {
                        path: frame.path.clone(),
                        statement: frame.statement.clone(),
                    })
                    .collect();
                inner_frames.push(Frame {
                    path: path.to_string(),
                    statement: Some(statement.clone()),
                });
                let rewritten_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .enumerate()
                    .map(|(arm, case)| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } = case
                        else {
                            return case.clone();
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(self.block(
                                body,
                                &format!("{path}C{arm}"),
                                &inner_frames,
                            )),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(rewritten_cases),
                    default: Box::new(self.block(default, &format!("{path}D"), &inner_frames)),
                    evidence: statement.evidence().clone(),
                }
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
                ..
            } => {
                let mut marked: Vec<Frame> = frames
                    .iter()
                    .map(|frame| Frame {
                        path: frame.path.clone(),
                        statement: frame.statement.clone(),
                    })
                    .collect();
                marked.push(Frame {
                    path: path.to_string(),
                    statement: None,
                });
                StructuredStatement::Try {
                    body: Box::new(self.block(body, &format!("{path}TB"), &marked)),
                    // finally 里的跳转另有规矩，不动。
                    handler: if *is_finally {
                        handler.clone()
                    } else {
                        Box::new(self.block(handler, &format!("{path}TH"), &marked))
                    },
                    evidence: statement.evidence().clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                }
            }
            _ => statement.clone(),
        }
    }

    fn jump(
        &mut self,
        jump: &StructuredStatement,
        frames: &[Frame],
    ) -> Option<StructuredStatement> {
        let StructuredStatement::Goto {
            target_label,
            evidence,
        } = jump
        else {
            return None;
        };
        if frames.iter().all(|frame| frame.statement.is_none())
            || self.index.duplicated.contains(target_label.as_ref())
            || !self.index.labels.contains_key(target_label.as_ref())
        {
            return None;
        }

        let (list, label_index) = self
            .index
            .labels
            .get(target_label.as_ref())
            .expect("guard 已确认标签存在。")
            .clone();
        let target = self.index.next(&list, label_index);
        let breakable = frames.iter().rev().find(|frame| frame.statement.is_some());
        if let Some(breakable) = breakable
            && self.index.after_statement(&breakable.path) == target
        {
            self.changed = true;
            return Some(StructuredStatement::Break {
                evidence: evidence.clone(),
            });
        }

        let loop_frame = frames.iter().rev().find(|frame| {
            matches!(&frame.statement, Some(statement) if !matches!(statement, StructuredStatement::Switch { .. }))
        });
        if let Some(loop_frame) = loop_frame {
            let prefix = if matches!(
                loop_frame.statement,
                Some(StructuredStatement::While { .. })
            ) {
                "head:"
            } else {
                "step:"
            };
            if target == format!("{prefix}{}", loop_frame.path) {
                self.changed = true;
                return Some(StructuredStatement::Continue {
                    evidence: evidence.clone(),
                });
            }
        }

        None
    }
}
