//! Port of `Khymics.Decompiler/Structuring/StructuredIndexOffsetPass.cs` (373 lines):
//! 下标偏移写回下标。clang 把源码里每处写的 `i + 1` 合成一个寄存器（公共子表达式），又常把循环下标的步进排到体的中间，
//! 于是出了一串只在下标里用的偏移局部：Dreamteck 的网格复制（game_3）
//! `while (num3 < triangles.Length) { int index = num3; int index3 = num3 + 2; int num4 = num3 + 1; num3 = num4 + 2; … triangles[index] … triangles2[num4] … }`，
//! 源码 `for (int i = 0; i < triangles.Length; i += 3) { newTris[i] = triangles[i]; newTris[i + 1] = triangles[i + 1]; … }`；
//! CameraBloom 的 `int index = i + 1; … bloomPyramid[index] …`（源码三处都写 `bloomPyramid[num5 + 1]`）。两步：
//! 1. （先合链）偏移局部的偏移局部合到同一个基上：`L = B ± d1; …; M = L ± d2`，L 全方法只定义一次、其间同一层不写 B、没有标签，
//!    合出来正好是 B（M 是 B 的拷贝）或 M 就是 B（B 自己的步进）时，M 的值换成 `B ± (d1 + d2)`（模运算下精确，不看 L 别处怎么用）。GameAnalytics Studio.GetGameNames 的
//!    `a = x + 1; b = a - 1; x = b + 1; … ToString(a) … Games[b]` 里 b 就是 x，之后两步才认得出步进和下标。
//! 2. 循环体里的归纳步进 `B = E`（E 只在寄存器上算，读 B 本身或体里先前由 B 算出的偏移局部）：之后同一层的语句不读写 B、不写 E 读的局部，
//!    没有离开这一圈的跳转（break / continue / return / throw / goto，内层循环、switch 自己的 break 不算）和标签，B 不在 try 里赋值、
//!    不在 lambda 里出现——挪到体的末尾（进下一圈、求循环条件之前，B 的值与原来一样）。
//! 3. 只定义一次的偏移局部 `L = B` / `L = B ± d`（B 是局部，d 是整数常数或寄存器里的不变量，见 `Base`；L 与 B 同宽）：
//!    读都在定义之后同一层的语句里，每处都在下标里（数组元素的下标、索引器的第一个实参，可隔着 ± 偏移与数值转换）或在 B 自己的步进
//!    `B = L ± k` 里；其间值读的局部都不变（B 的步进那句只能是最后一处读）、没有标签——每处换成值（与外层的常数偏移合并），删掉定义。
//! 判据只看数据流与用法，不看名字。
//!
//! `StructuredConstantOffsetFoldPass.Fold` 走已移植的 `structured_constant_offset_fold_pass`；
//! `ScalarizedValueMerge.Writes` 按原式逐字镜像为本地 `scalarized_writes`
//! （与 `structured_width_compare_folding_pass.rs` 同口径）。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::scalarized_value_merge::ScalarizedValueMerge;
use super::structured_ast::StructuredStatement;
use super::structured_constant_offset_fold_pass::StructuredConstantOffsetFoldPass;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredIndexOffsetPass : IStructuredResugaringPass`。
pub struct StructuredIndexOffsetPass;

impl Default for StructuredIndexOffsetPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredIndexOffsetPass {
    pub fn new() -> Self {
        Self
    }

    /// 偏移局部的基准 B：值是 `B`、`B ± d` 或 `d + B`，d 是寄存器里的不变量——整数常数、整数局部 / 形参，或局部数组的 `Length`
    /// （数组建好长度就不变；`triangles.Length + i`，源码 `newTris[i + triangles.Length]`）。别的为 null。
    fn base(value: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &value.kind {
            SemanticExpressionKind::Local { .. } => Some(value.clone()),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                if matches!(left.kind, SemanticExpressionKind::Local { .. })
                    && Self::is_offset(right)
                {
                    return Some(left.clone());
                }
                if operator.as_ref() == "+"
                    && matches!(right.kind, SemanticExpressionKind::Local { .. })
                    && Self::is_offset(left)
                {
                    return Some(right.clone());
                }
                None
            }
            _ => None,
        }
    }

    fn is_offset(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => {
                !matches!(
                    value,
                    ConstValue::Null
                        | ConstValue::Bool(_)
                        | ConstValue::Char(_)
                        | ConstValue::F32(_)
                        | ConstValue::F64(_)
                        | ConstValue::Str(_)
                ) && !matches!(expression.ty, TypeConstraint::Float { .. })
                    && SemanticConstants::try_int64(expression).is_some()
            }
            SemanticExpressionKind::Local { .. } => {
                matches!(expression.ty, TypeConstraint::Integer { .. })
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                *index >= 0 && matches!(expression.ty, TypeConstraint::Integer { .. })
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: _,
            } if key.name.as_ref() == "Length" => {
                matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
                    || matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0)
            }
            _ => false,
        }
    }

    fn same_width(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::Integer { width: a, .. },
                TypeConstraint::Integer { width: b, .. },
            ) => *a > 1 && *a == *b,
            _ => false,
        }
    }

    /// 只在寄存器上算：局部、形参、常数与它们的整数 / 浮点运算、选择（不读内存、不调用）。
    fn is_register_value(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_register_value(left) && Self::is_register_value(right)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::is_register_value(operand),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if SemanticSubstitution::is_select(name) => {
                arguments.iter().all(Self::is_register_value)
            }
            _ => false,
        }
    }

    /// 离开这一圈或从别处进来：标签、goto、return、throw，以及属于这一层循环的 break / continue
    /// （内层循环里的、switch 里的 break 只离开它们自己）。
    fn leaves_the_iteration(
        statement: &StructuredStatement,
        break_nested: bool,
        continue_nested: bool,
    ) -> bool {
        match statement {
            StructuredStatement::Break { .. } => !break_nested,
            StructuredStatement::Continue { .. } => !continue_nested,
            StructuredStatement::Label { .. } | StructuredStatement::Goto { .. } => true,
            StructuredStatement::Semantic { statement, .. } => matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. } => {
                Self::leaves_the_iteration(body, true, true)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return false;
                    };
                    Self::leaves_the_iteration(body, true, continue_nested)
                }) || Self::leaves_the_iteration(default, true, continue_nested)
            }
            _ => Self::children(statement)
                .iter()
                .any(|child| Self::leaves_the_iteration(child, break_nested, continue_nested)),
        }
    }

    fn children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        match statement {
            StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
            StructuredStatement::If {
                then, otherwise, ..
            } => match otherwise {
                Some(otherwise) => vec![(**then).clone(), (**otherwise).clone()],
                None => vec![(**then).clone()],
            },
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
            StructuredStatement::Switch { cases, default, .. } => {
                let mut children: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase { body, .. } = case else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        (**body).clone()
                    })
                    .collect();
                children.push((**default).clone());
                children
            }
            StructuredStatement::Try { body, handler, .. } => {
                vec![(**body).clone(), (**handler).clone()]
            }
            _ => Vec::new(),
        }
    }

    fn statements(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        let mut result = vec![statement.clone()];
        for child in Self::children(statement) {
            result.extend(Self::statements(&child));
        }
        result
    }
}

/// C# `Rewriter`（私有嵌套类）：`counts` 全方法出现次数、`pinned` 钉住集、
/// `writes` 按需缓存的 `ScalarizedValueMerge.Writes`；Rust 侧以 `RefCell`/`Cell`
/// 内装表达构造器捕获的可变状态（`map_children` 的闭包面为 `Fn`）。
struct Rewriter {
    counts: RefCell<IndexMap<i32, i32>>,
    pinned: HashSet<i32>,
    root: StructuredStatement,
    writes_cache: RefCell<HashMap<i32, i32>>,
    changed: Cell<bool>,
}

impl Rewriter {
    fn writes(&self, id: i32) -> i32 {
        if let Some(cached) = self.writes_cache.borrow().get(&id) {
            return *cached;
        }
        let value = scalarized_writes(&self.root, id);
        self.writes_cache.borrow_mut().insert(id, value);
        value
    }

    fn block(&self, block: &StructuredStatement, loop_body: bool) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| self.nested(statement))
            .collect();
        // 每句里各局部的出现次数，建一次、改写过的那句再重算（一句可能是整条循环，候选多时反复走子树太贵）。
        let mut occurrences: Vec<IndexMap<i32, i32>> = statements
            .iter()
            .map(StructuredExpressionWalk::count_locals)
            .collect();
        self.rebase(&mut statements, &mut occurrences);
        if loop_body {
            self.sink(&mut statements, &mut occurrences);
        }

        self.expand(&mut statements, &mut occurrences);
        StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        }
    }

    fn nested(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body, true)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body, true)),
                condition: condition.clone(),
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
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(self.block(body, true)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            _ => StructuredRewrite::map_children(
                statement,
                JumpScope::root(None),
                &|child: &StructuredStatement, _scope: JumpScope| self.block(child, false),
            ),
        }
    }

    /// 偏移链合到同一个基上（见类说明第 0 步）。
    fn rebase(
        &self,
        statements: &mut Vec<StructuredStatement>,
        occurrences: &mut Vec<IndexMap<i32, i32>>,
    ) {
        for index in 1..statements.len() {
            let (semantic_evidence, statement_evidence, target, value) = match &statements[index] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            evidence: statement_evidence,
                        },
                    evidence: semantic_evidence,
                } if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+" | "-")) =>
                {
                    (
                        semantic_evidence.clone(),
                        statement_evidence.clone(),
                        target.clone(),
                        value.clone(),
                    )
                }
                _ => continue,
            };
            let Some(offset) = Self::constant_offset(&value) else {
                continue;
            };
            let target_id = local_id(&target).expect("checked above");
            let offset_id = local_id(&offset).expect("ConstantOffset 恒为局部");
            if offset_id == target_id
                || self.pinned.contains(&offset_id)
                || !StructuredIndexOffsetPass::same_width(&target.ty, &offset.ty)
                || self.writes(offset_id) != 1
            {
                continue;
            }

            let Some(definition) = statements[..index]
                .iter()
                .rposition(|statement| StructuredLocalWrites::writes(statement, offset_id))
            else {
                continue;
            };
            let shifted = match &statements[definition] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target: defined_target,
                                    value: shifted,
                                },
                            ..
                        },
                    ..
                } if local_id(defined_target) == Some(offset_id) => shifted.clone(),
                _ => continue,
            };
            let root_candidate: Option<Arc<SemanticExpression>> = if matches!(
                shifted.kind,
                SemanticExpressionKind::Local { .. }
            ) {
                Some(shifted.clone())
            } else if matches!(&shifted.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+" | "-"))
            {
                Self::constant_offset(&shifted)
            } else {
                None
            };
            let Some(root) = root_candidate else {
                continue;
            };
            let root_id = local_id(&root).expect("checked above");
            if root_id == offset_id
                || self.pinned.contains(&root_id)
                || !StructuredIndexOffsetPass::same_width(&offset.ty, &root.ty)
            {
                continue;
            }
            if (definition + 1..index).any(|position| {
                StructuredLocalWrites::writes(&statements[position], root_id)
                    || StructuredIndexOffsetPass::statements(&statements[position])
                        .iter()
                        .any(|item| matches!(item, StructuredStatement::Label { .. }))
            }) {
                continue;
            }

            let substituted = Self::substitute_local(&value, offset_id, &shifted);
            let rebased = folded(substituted);
            if SemanticExpressionWalk::all(Some(&rebased))
                .iter()
                .any(|node| local_id(node) == Some(offset_id))
            {
                continue;
            }
            // 只合两种：合完正好是基本身（M 是 B 的拷贝），或者 M 就是 B（B 自己的步进）。别的值用途（k = index + 5）留着那个中间局部。
            let copied_root = local_id(&rebased) == Some(root_id);
            if !copied_root && target_id != root_id {
                continue;
            }

            statements[index] = StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target,
                        value: rebased,
                    },
                    evidence: statement_evidence,
                },
                evidence: semantic_evidence,
            };
            occurrences[index] = StructuredExpressionWalk::count_locals(&statements[index]);
            {
                let mut counts = self.counts.borrow_mut();
                *counts.entry(offset_id).or_insert(0) -= 1;
                *counts.entry(root_id).or_insert(0) += 1;
            }
            self.changed.set(true);
        }
    }

    /// `L + c` / `c + L` / `L - c`（c 是整数常数）里的 L。
    fn constant_offset(value: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let (operator, left, right) = match &value.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => (operator.clone(), left.clone(), right.clone()),
            _ => return None,
        };
        if matches!(left.kind, SemanticExpressionKind::Local { .. })
            && Self::is_integer_constant(&right)
        {
            return Some(left);
        }
        if operator.as_ref() == "+"
            && Self::is_integer_constant(&left)
            && matches!(right.kind, SemanticExpressionKind::Local { .. })
        {
            return Some(right);
        }
        None
    }

    fn is_integer_constant(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if !matches!(value, ConstValue::Null | ConstValue::Bool(_) | ConstValue::Char(_) | ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Str(_)))
            && !matches!(expression.ty, TypeConstraint::Float { .. })
            && SemanticConstants::try_int64(expression).is_some()
    }

    fn substitute_local(
        value: &Arc<SemanticExpression>,
        offset_id: i32,
        shifted: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return value.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: if local_id(left) == Some(offset_id) {
                    shifted.clone()
                } else {
                    left.clone()
                },
                right: if local_id(right) == Some(offset_id) {
                    shifted.clone()
                } else {
                    right.clone()
                },
            },
            ty: value.ty.clone(),
            evidence: value.evidence.clone(),
        })
    }

    /// 循环体里的归纳步进沉到体的末尾（见类说明第 1 步）；体尾一句 continue 什么也不改，步进放在它前面。
    fn sink(
        &self,
        statements: &mut Vec<StructuredStatement>,
        occurrences: &mut Vec<IndexMap<i32, i32>>,
    ) {
        let end = if !statements.is_empty()
            && matches!(
                statements[statements.len() - 1],
                StructuredStatement::Continue { .. }
            ) {
            statements.len() - 1
        } else {
            statements.len()
        };
        if end < 2 {
            return;
        }
        for index in (0..end - 1).rev() {
            let (counter_id, step) = match &statements[index] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } => match local_id(target) {
                    Some(counter_id) => (counter_id, value.clone()),
                    None => continue,
                },
                _ => continue,
            };
            if self.pinned.contains(&counter_id)
                || !StructuredIndexOffsetPass::is_register_value(&step)
                || !Self::steps(&step, counter_id, &statements[..index])
            {
                continue;
            }

            let reads: HashSet<i32> = SemanticExpressionWalk::all(Some(&step))
                .iter()
                .filter_map(|node| local_id(node))
                .collect();
            if (index + 1..end).any(|position| {
                occurrences[position].contains_key(&counter_id)
                    || reads
                        .iter()
                        .any(|read| StructuredLocalWrites::writes(&statements[position], *read))
                    || StructuredIndexOffsetPass::leaves_the_iteration(
                        &statements[position],
                        false,
                        false,
                    )
            }) {
                continue;
            }

            let counted = occurrences.remove(index);
            let update = statements.remove(index);
            statements.insert(end - 1, update);
            occurrences.insert(end - 1, counted);
            self.changed.set(true);
        }
    }

    /// 步进的值读计数器本身，或读体里先前由计数器算出的偏移局部（`num4 = num3 + 1; num3 = num4 + 2`）。
    fn steps(step: &Arc<SemanticExpression>, counter: i32, before: &[StructuredStatement]) -> bool {
        let offsets: HashSet<i32> = before
            .iter()
            .filter_map(|statement| {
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
                let root = StructuredIndexOffsetPass::base(value)?;
                if local_id(&root) == Some(counter) {
                    local_id(target)
                } else {
                    None
                }
            })
            .collect();
        SemanticExpressionWalk::all(Some(step)).iter().any(
            |node| matches!(local_id(node), Some(id) if id == counter || offsets.contains(&id)),
        )
    }

    /// 只定义一次、只在下标与步进里读的偏移局部换回 `B ± c`（见类说明第 2 步）。
    fn expand(
        &self,
        statements: &mut Vec<StructuredStatement>,
        occurrences: &mut Vec<IndexMap<i32, i32>>,
    ) {
        let mut index: i32 = 0;
        while index < statements.len() as i32 {
            let index_usize = index as usize;
            let (local_expr, value) = match &statements[index_usize] {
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
                _ => {
                    index += 1;
                    continue;
                }
            };
            let local_id_value = local_id(&local_expr).expect("checked above");
            let Some(root) = StructuredIndexOffsetPass::base(&value) else {
                index += 1;
                continue;
            };
            let root_id = local_id(&root).expect("Base 恒为局部");
            if !StructuredIndexOffsetPass::same_width(&local_expr.ty, &root.ty)
                || self.pinned.contains(&root_id)
            {
                index += 1;
                continue;
            }

            let uses: Vec<i32> = occurrences
                .iter()
                .map(|map| map.get(&local_id_value).copied().unwrap_or(0))
                .collect();
            let last = uses.iter().rposition(|count| *count > 0);
            let after_sum: i32 = uses.iter().skip(index_usize + 1).sum();
            let total = self
                .counts
                .borrow()
                .get(&local_id_value)
                .copied()
                .unwrap_or(0);
            if after_sum != total - 1 {
                index += 1;
                continue;
            }

            let operands: Vec<i32> = SemanticExpressionWalk::all(Some(&value))
                .iter()
                .filter_map(|node| local_id(node))
                .filter(|id| *id != root_id)
                .collect();
            let mut rewritten: Option<Vec<StructuredStatement>> = Some(Vec::new());
            if let Some(last_index) = last {
                for position in index_usize + 1..=last_index {
                    let statement = &statements[position];
                    if StructuredIndexOffsetPass::statements(statement)
                        .iter()
                        .any(|item| matches!(item, StructuredStatement::Label { .. }))
                        || operands.iter().any(|operand| {
                            self.pinned.contains(operand)
                                || StructuredLocalWrites::writes(statement, *operand)
                        })
                        || (StructuredLocalWrites::writes(statement, root_id)
                            && !(position == last_index && Self::is_step(statement, root_id)))
                        || Self::replace(statement, local_id_value, root_id, &value).is_none()
                    {
                        rewritten = None;
                        break;
                    }

                    rewritten.as_mut().expect("checked above").push(
                        Self::replace(statement, local_id_value, root_id, &value)
                            .expect("checked above"),
                    );
                }
            }

            let Some(rewritten) = rewritten else {
                index += 1;
                continue;
            };

            if let Some(last_index) = last {
                for position in index_usize + 1..=last_index {
                    statements[position] = rewritten[position - index_usize - 1].clone();
                    occurrences[position] =
                        StructuredExpressionWalk::count_locals(&statements[position]);
                }
            }

            // 定义里的那次 B 没了，每处 L 换成了一次 B。
            {
                let mut counts = self.counts.borrow_mut();
                *counts.entry(root_id).or_insert(0) += after_sum - 1;
                counts.shift_remove(&local_id_value);
            }
            statements.remove(index_usize);
            occurrences.remove(index_usize);
            index -= 1;
            self.changed.set(true);
            index += 1;
        }
    }

    /// B 自己的步进 `B = E`：E 只在寄存器上算（求值时不会经 ref / out 先改了 B 再读 L 换成的 `B ± c`）。
    fn is_step(statement: &StructuredStatement, root: i32) -> bool {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind:
                        SemanticStatementKind::Assign {
                            target,
                            value: step,
                        },
                    ..
                },
            ..
        } = statement
        else {
            return false;
        };
        local_id(target) == Some(root) && StructuredIndexOffsetPass::is_register_value(step)
    }

    /// 把下标里、B 的步进右边的 L 换成它的值；还剩别处的 L（当值用、当实参传）时为 null。
    fn replace(
        statement: &StructuredStatement,
        local: i32,
        root: i32,
        value: &Arc<SemanticExpression>,
    ) -> Option<StructuredStatement> {
        // 区间里写 B 的只有最后那句步进（Expand 已按 IsStep 查过）。
        let stepped = match statement {
            StructuredStatement::Semantic {
                statement:
                    stmt @ SemanticStatement {
                        kind:
                            SemanticStatementKind::Assign {
                                target,
                                value: step,
                            },
                        evidence,
                    },
                evidence: semantic_evidence,
            } if local_id(target) == Some(root) => {
                let _ = stmt;
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: offset_expr(step, local, value),
                        },
                        evidence: evidence.clone(),
                    },
                    evidence: semantic_evidence.clone(),
                }
            }
            _ => statement.clone(),
        };
        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        let replaced = StructuredExpressionMap::map(
            &stepped,
            &|node: Arc<SemanticExpression>| match &node.kind {
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    extra_indices,
                } => Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: array.clone(),
                        index: offset_expr(index, local, value),
                        second: second
                            .as_ref()
                            .map(|trailing| offset_expr(trailing, local, value)),
                        extra_indices: extra_indices.clone(),
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                }),
                SemanticExpressionKind::Call {
                    method,
                    receiver: Some(_),
                    arguments,
                    ..
                } if method
                    .as_ref()
                    .is_some_and(|key| matches!(key.name.as_ref(), "get_Item" | "set_Item"))
                    && !arguments.is_empty() =>
                {
                    let mut new_arguments: Vec<SemanticExpression> =
                        arguments.iter().cloned().collect();
                    new_arguments[0] =
                        (*offset_expr(&Arc::new(arguments[0].clone()), local, value)).clone();
                    let mut cloned = (*node).clone();
                    let SemanticExpressionKind::Call {
                        arguments: call_arguments,
                        ..
                    } = &mut cloned.kind
                    else {
                        unreachable!("checked above")
                    };
                    *call_arguments = Arc::from(new_arguments);
                    Arc::new(cloned)
                }
                _ => node,
            },
            none,
        );
        if StructuredExpressionWalk::count_locals(&replaced).contains_key(&local) {
            None
        } else {
            Some(replaced)
        }
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// C# `Folded`：`StructuredConstantOffsetFoldPass.Fold(expression) ?? expression`。
fn folded(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    StructuredConstantOffsetFoldPass::fold(&expression).unwrap_or(expression)
}

fn offset_expr(
    index: &Arc<SemanticExpression>,
    local: i32,
    value: &Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    match &index.kind {
        SemanticExpressionKind::Local { id, .. } if *id == local => value.clone(),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-") => folded(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: offset_expr(left, local, value),
                right: offset_expr(right, local, value),
            },
            ty: index.ty.clone(),
            evidence: index.evidence.clone(),
        })),
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "cast"
                    | "int_convert"
                    | "uint_convert"
                    | "zero_extend"
                    | "sign_extend"
                    | "truncate"
            ) =>
        {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: offset_expr(operand, local, value),
                },
                ty: index.ty.clone(),
                evidence: index.evidence.clone(),
            })
        }
        _ => index.clone(),
    }
}

/// C# `ScalarizedValueMerge.Writes` 的镜像（见文件头 NOTE(port)）。
fn scalarized_writes(statement: &StructuredStatement, id: i32) -> i32 {
    ScalarizedValueMerge::writes(statement, id)
}

impl IStructuredResugaringPass for StructuredIndexOffsetPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let counts = StructuredExpressionWalk::count_locals(&body);

        // 在 try 体里赋值的局部（抛出时 catch 与之后的代码看得到它赋没赋上）、在 lambda 里出现的局部（回调时读写）都不动。
        let mut pinned: HashSet<i32> = HashSet::new();
        for guarded in StructuredIndexOffsetPass::statements(&body) {
            let StructuredStatement::Try { body: try_body, .. } = &guarded else {
                continue;
            };
            for statement in StructuredIndexOffsetPass::statements(try_body) {
                let id = match &statement {
                    StructuredStatement::Semantic {
                        statement:
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign { target, .. },
                                ..
                            },
                        ..
                    } => local_id(target).unwrap_or(-1),
                    _ => -1,
                };
                if id >= 0 {
                    pinned.insert(id);
                }
            }
        }
        for lambda in StructuredExpressionWalk::all(&body) {
            if matches!(lambda.kind, SemanticExpressionKind::Lambda { .. }) {
                for local in SemanticExpressionWalk::all(Some(&lambda)) {
                    if let Some(id) = local_id(&local) {
                        pinned.insert(id);
                    }
                }
            }
        }

        let rewriter = Rewriter {
            counts: RefCell::new(counts),
            pinned,
            root: (*body).clone(),
            writes_cache: RefCell::new(HashMap::new()),
            changed: Cell::new(false),
        };
        let rewritten = rewriter.block(&body, false);
        if rewriter.changed.get() {
            Box::new(rewritten)
        } else {
            body
        }
    }
}
