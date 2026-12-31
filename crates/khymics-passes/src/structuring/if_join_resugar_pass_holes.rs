//! Port of `Khymics.Decompiler/Structuring/IfJoinResugarPass.Holes.cs` (525 lines):
//! 两份尾巴只差一处值时的合并：尾巴复制（TTD / clang 的 jump threading）之后，汇合点上的 φ 值被内联进了各自那份尾巴，
//! 于是两臂末尾是同一个模板、只在一个位置上填了不同的值（`Format("+{0}", (float)E1)` 对 `Format("+{0}", (float)E2)`）。
//! 把那个值留在臂里写进一个新临时量，模板只保留一份——这就是源码里那个汇合变量。
//!
//! 只在能证明求值次序不变时做：洞只出现在后缀第一句，模板里先于洞求值的只有常量（洞本身可以有副作用，
//! 它仍在同一位置相对其它副作用求值）；洞不在赋值左边；两份值类型相同；模板值得合（后缀至少两句，或洞外至少两次调用），
//! 一句 `Log("a")` 对 `Log("b")` 这种不动——那多半是源码本来就写了两次。
//!
//! NOTE(port): C# `IfJoinResugarPass` 是 `partial` 类，`Census` 与本文件全部
//! 方法在 Rust 落为兄弟模块 `if_join_resugar_pass_holes` 里的追加
//! `impl IfJoinResugarPass` 块（`Census` 类型在此声明，主文件引用之）。
//! NOTE(port): C# 以引用身份（`ReferenceEquals(expression, hole)`）定位洞节点。
//! Rust 表达式是值（集合元素为值、子表达式多为 `Arc`），同一棵树内的节点以
//! 节点地址（`&SemanticExpression` 的 `*const`）作身份：`Unify` 记录洞的左右
//! 地址，`OnlyConstantsBefore` / `CallsOutside` / `ReplaceNode` 沿引用遍历原树
//! 按地址命中（不经会重包 `Arc` 的值遍历），与引用身份等价面一致。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};

use super::if_join_resugar_pass::IfJoinResugarPass;
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_walk::StructuredExpressionWalk as StructuredTreeWalk;
use super::structured_liveness::StructuredLiveness;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_statement_factory::StructuredStatementFactory;

/// 整个体里每个局部的出现次数；新造的临时量也记进来，外层比臂时按它判「只活在臂里」。
///
/// NOTE(port): C# `Census` 是引用类型且 `Fresh` 就地改写计数；Rust 侧多个递归
/// 函数只持 `&Census`，计数与下一编号以 `RefCell`/`Cell` 内装表达同样的就地改写。
pub(crate) struct Census {
    counts: RefCell<HashMap<i32, i32>>,
    next: Cell<i32>,
    pub(crate) captured: HashSet<i32>,
    /// 允许按换名规则 / 洞合并尾巴。受控制流闸门检查的 IfJoin 不开：闸门逐句比较、连局部编号一起比，
    /// 换了名的那一趟会被整趟撤回，连带别的合并一起丢。换名与洞由 `TailMergePass` 单独做。
    pub(crate) renames: bool,
    /// 只合带正文的后缀（至少一句不是 return / throw / break / continue）。守卫子句定形之后的那次合并用：
    /// 只差一句出口的后缀合回去，就是把守卫子句又收成 if / else。
    pub(crate) work_tails_only: bool,
    /// 允许按「臂内局部」换名（两份尾巴读的是各臂前缀里各自算出来的值）。守卫定形之后那次合并不开：
    /// 那种尾巴多半是 clang 把源码两条臂里各自那句（`Append(a)` / `Append(b)`）并进了同一块，
    /// 合回去会多出一层 if / else 和一个汇合变量；只差尾巴内部临时量名的，才是同一段收尾被复制。
    pub(crate) arm_local_renames: bool,
}

impl Census {
    pub(crate) fn new(counts: IndexMap<i32, i32>, captured: Option<HashSet<i32>>) -> Self {
        let next = StructuredLocalNumbering::next_outer_id(counts.keys().copied());
        Self {
            counts: RefCell::new(counts.into_iter().collect()),
            next: Cell::new(next),
            captured: captured.unwrap_or_default(),
            renames: false,
            work_tails_only: false,
            arm_local_renames: true,
        }
    }

    pub(crate) fn count(&self, id: i32) -> i32 {
        self.counts.borrow().get(&id).copied().unwrap_or(0)
    }

    pub(crate) fn fresh(
        &self,
        ty: &TypeConstraint,
        occurrences: i32,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        let id = self.next.get();
        self.next.set(id + 1);
        self.counts.borrow_mut().insert(id, occurrences);
        SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id,
                preferred_name: Some(Arc::from("")),
                ssa_identity: 0,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        }
    }
}

/// 一对洞：左右子树的值克隆与它们在原树中的节点地址（见文件头 NOTE）。
struct HolePair {
    left: SemanticExpression,
    right: SemanticExpression,
    left_addr: usize,
    right_addr: usize,
}

fn addr_of(expression: &SemanticExpression) -> usize {
    expression as *const SemanticExpression as usize
}

impl IfJoinResugarPass {
    const MAXIMUM_TAIL_ROUNDS: usize = 4;

    pub(crate) fn try_hole_suffix(
        then_items: &[StructuredStatement],
        else_items: &[StructuredStatement],
        census: &Census,
    ) -> Option<(
        Vec<StructuredStatement>,
        Vec<StructuredStatement>,
        usize,
        HashMap<i32, i32>,
    )> {
        let limit = then_items.len().min(else_items.len());
        for length in (1..=limit).rev() {
            let left_start = then_items.len() - length;
            let right_start = else_items.len() - length;
            let (
                StructuredStatement::Semantic {
                    statement: left_first,
                    ..
                },
                StructuredStatement::Semantic {
                    statement: right_first,
                    ..
                },
            ) = (&then_items[left_start], &else_items[right_start])
            else {
                continue;
            };
            let Some(hole) = Self::try_statement_hole(left_first, right_first) else {
                continue;
            };
            if !TypeConstraintShape::same(Some(&hole.left.ty), Some(&hole.right.ty))
                || matches!(hole.left.ty, TypeConstraint::Unknown { .. })
                || !Self::only_constants_before(left_first, hole.left_addr)
                || length < 2 && Self::calls_outside(left_first, hole.left_addr) < 2
            {
                continue;
            }

            let temporary_owned = census.fresh(&hole.left.ty, 3, &hole.left.evidence);
            let SemanticExpressionKind::Local {
                id: temporary_id, ..
            } = &temporary_owned.kind
            else {
                unreachable!("fresh 总造 Local")
            };
            let temporary_id = *temporary_id;
            let temporary = Arc::new(temporary_owned);
            let then_rebuilt = Self::rebuild(
                then_items,
                left_start,
                &then_items[left_start],
                left_first,
                &hole.left,
                hole.left_addr,
                &temporary,
            );
            let otherwise_rebuilt = Self::rebuild(
                else_items,
                right_start,
                &else_items[right_start],
                right_first,
                &hole.right,
                hole.right_addr,
                &temporary,
            );
            let (suffix, renames) = Self::common_suffix(&then_rebuilt, &otherwise_rebuilt, census);
            if suffix < length || (!renames.is_empty() && renames.contains_key(&temporary_id)) {
                continue;
            }

            return Some((then_rebuilt, otherwise_rebuilt, suffix, renames));
        }

        None
    }

    fn rebuild(
        items: &[StructuredStatement],
        start: usize,
        wrapper: &StructuredStatement,
        first: &SemanticStatement,
        hole: &SemanticExpression,
        hole_addr: usize,
        temporary: &Arc<SemanticExpression>,
    ) -> Vec<StructuredStatement> {
        let mut result: Vec<StructuredStatement> = items[..start].to_vec();
        let wrapper_evidence = match wrapper {
            StructuredStatement::Semantic { evidence, .. } => evidence.clone(),
            _ => EvidenceSet::empty(),
        };
        result.push(StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: temporary.clone(),
                    value: Arc::new(hole.clone()),
                },
                evidence: hole.evidence.clone(),
            },
            evidence: wrapper_evidence,
        });
        result.push(StructuredStatement::Semantic {
            statement: Self::replace_node_statement(first, hole_addr, temporary),
            evidence: wrapper.evidence().clone(),
        });
        result.extend(items[start + 1..].iter().cloned());
        result
    }

    /// 两句除一处子树外完全同形（局部可以不同名，由后面的后缀比较按换名规则核对）。洞不能在赋值左边。
    fn try_statement_hole(left: &SemanticStatement, right: &SemanticStatement) -> Option<HolePair> {
        let mut hole: Option<HolePair> = None;
        let shaped = match (&left.kind, &right.kind) {
            (
                SemanticStatementKind::Assign {
                    target: left_target,
                    value: left_value,
                },
                SemanticStatementKind::Assign {
                    target: right_target,
                    value: right_value,
                },
            ) => {
                Self::unify(left_target, right_target, &mut hole)
                    && hole.is_none()
                    && Self::unify(left_value, right_value, &mut hole)
            }
            (
                SemanticStatementKind::Expression { value: left_value },
                SemanticStatementKind::Expression { value: right_value },
            ) => Self::unify(left_value, right_value, &mut hole),
            (
                SemanticStatementKind::Return {
                    value: Some(left_value),
                },
                SemanticStatementKind::Return {
                    value: Some(right_value),
                },
            ) => Self::unify(left_value, right_value, &mut hole),
            _ => false,
        };
        if !shaped {
            return None;
        }
        hole
    }

    /// 同形比较，至多容许一处不同的子树（记进 `hole`）。
    fn unify(
        left: &SemanticExpression,
        right: &SemanticExpression,
        hole: &mut Option<HolePair>,
    ) -> bool {
        if matches!(left.kind, SemanticExpressionKind::Local { .. })
            && matches!(right.kind, SemanticExpressionKind::Local { .. })
        {
            return true;
        }

        let same: Option<bool> = match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Constant { value: first, .. },
                SemanticExpressionKind::Constant { value: second, .. },
            ) => {
                if first == second {
                    Some(true)
                } else {
                    None
                }
            }
            (
                SemanticExpressionKind::Parameter { index: first, .. },
                SemanticExpressionKind::Parameter { index: second, .. },
            ) => {
                if first == second {
                    Some(true)
                } else {
                    None
                }
            }
            (
                SemanticExpressionKind::Field {
                    key: first_key,
                    receiver: first_receiver,
                    is_static: first_static,
                },
                SemanticExpressionKind::Field {
                    key: second_key,
                    receiver: second_receiver,
                    is_static: second_static,
                },
            ) if first_key == second_key
                && first_static == second_static
                && first_receiver.is_some() == second_receiver.is_some() =>
            {
                match (first_receiver, second_receiver) {
                    (None, None) => Some(true),
                    (Some(first_recv), Some(second_recv)) => {
                        Some(Self::unify(first_recv, second_recv, hole))
                    }
                    _ => unreachable!("presence checked above"),
                }
            }
            (
                SemanticExpressionKind::Binary {
                    operator: first_op,
                    left: first_left,
                    right: first_right,
                },
                SemanticExpressionKind::Binary {
                    operator: second_op,
                    left: second_left,
                    right: second_right,
                },
            ) if first_op == second_op => Some(
                Self::unify(first_left, second_left, hole)
                    && Self::unify(first_right, second_right, hole),
            ),
            (
                SemanticExpressionKind::Unary {
                    operator: first_op,
                    operand: first_operand,
                },
                SemanticExpressionKind::Unary {
                    operator: second_op,
                    operand: second_operand,
                },
            ) if first_op == second_op
                && TypeConstraintShape::same(Some(&left.ty), Some(&right.ty)) =>
            {
                Some(Self::unify(first_operand, second_operand, hole))
            }
            (
                SemanticExpressionKind::Call {
                    display_name: first_name,
                    method: first_method,
                    dispatch: first_dispatch,
                    receiver: first_receiver,
                    arguments: first_args,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: second_name,
                    method: second_method,
                    dispatch: second_dispatch,
                    receiver: second_receiver,
                    arguments: second_args,
                    ..
                },
            ) if first_name == second_name
                && first_method == second_method
                && first_dispatch == second_dispatch
                && first_args.len() == second_args.len()
                && first_receiver.is_some() == second_receiver.is_some() =>
            {
                let receiver_same = match (first_receiver, second_receiver) {
                    (None, None) => true,
                    (Some(first_recv), Some(second_recv)) => {
                        Self::unify(first_recv, second_recv, hole)
                    }
                    _ => unreachable!("presence checked above"),
                };
                Some(receiver_same && Self::unify_all(first_args, second_args, hole))
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: first_name,
                    arguments: first_args,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: second_name,
                    arguments: second_args,
                    ..
                },
            ) if first_name == second_name && first_args.len() == second_args.len() => {
                Some(Self::unify_all(first_args, second_args, hole))
            }
            (
                SemanticExpressionKind::NewObject {
                    object_type: first_type,
                    arguments: first_args,
                    ..
                },
                SemanticExpressionKind::NewObject {
                    object_type: second_type,
                    arguments: second_args,
                    ..
                },
            ) if first_type == second_type
                && first_args.len() == second_args.len()
                && left.same_initializer_form(right) =>
            {
                Some(Self::unify_all(first_args, second_args, hole))
            }
            _ => None,
        };
        if let Some(shaped) = same {
            return shaped;
        }

        if hole.is_some() {
            return false;
        }

        *hole = Some(HolePair {
            left: left.clone(),
            right: right.clone(),
            left_addr: addr_of(left),
            right_addr: addr_of(right),
        });
        true
    }

    fn unify_all(
        left: &[SemanticExpression],
        right: &[SemanticExpression],
        hole: &mut Option<HolePair>,
    ) -> bool {
        for index in 0..left.len() {
            if !Self::unify(&left[index], &right[index], hole) {
                return false;
            }
        }

        true
    }

    /// 按 C# 求值次序（操作数自左向右、先子后父）走这一句，走到洞之前遇到的只能是常量。
    fn only_constants_before(statement: &SemanticStatement, hole_addr: usize) -> bool {
        let mut reached = false;
        let mut clean = true;
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Self::visit_only_constants(value, hole_addr, &mut reached, &mut clean);
            }
            SemanticStatementKind::Assign { target, value } => {
                Self::visit_only_constants(target, hole_addr, &mut reached, &mut clean);
                Self::visit_only_constants(value, hole_addr, &mut reached, &mut clean);
            }
            SemanticStatementKind::Expression { value } => {
                Self::visit_only_constants(value, hole_addr, &mut reached, &mut clean);
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                Self::visit_only_constants(value, hole_addr, &mut reached, &mut clean);
            }
            _ => return false,
        }

        reached && clean
    }

    fn visit_only_constants(
        expression: &SemanticExpression,
        hole_addr: usize,
        reached: &mut bool,
        clean: &mut bool,
    ) {
        if *reached || !*clean {
            return;
        }

        if addr_of(expression) == hole_addr {
            *reached = true;
            return;
        }

        for child in children_refs(expression) {
            Self::visit_only_constants(child.as_expr(), hole_addr, reached, clean);
            if *reached || !*clean {
                return;
            }
        }

        if !matches!(expression.kind, SemanticExpressionKind::Constant { .. }) {
            *clean = false;
        }
    }

    /// 洞以外的调用 / 构造次数：模板值不值得合。
    fn calls_outside(statement: &SemanticStatement, hole_addr: usize) -> i32 {
        let mut count = 0;
        for root in roots_refs(statement) {
            Self::visit_calls_outside(root.as_expr(), hole_addr, &mut count);
        }

        count
    }

    fn visit_calls_outside(expression: &SemanticExpression, hole_addr: usize, count: &mut i32) {
        if addr_of(expression) == hole_addr {
            return;
        }

        if matches!(
            expression.kind,
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
        ) {
            *count += 1;
        }

        for child in children_refs(expression) {
            Self::visit_calls_outside(child.as_expr(), hole_addr, count);
        }
    }

    /// 把语句里那一个子树（按引用找）换成 `replacement`。
    fn replace_node_statement(
        statement: &SemanticStatement,
        hole_addr: usize,
        replacement: &Arc<SemanticExpression>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(Self::replace_node_expression(
                        target,
                        hole_addr,
                        replacement,
                    )),
                    value: Arc::new(Self::replace_node_expression(value, hole_addr, replacement)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(Self::replace_node_expression(value, hole_addr, replacement)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Arc::new(Self::replace_node_expression(
                        value,
                        hole_addr,
                        replacement,
                    ))),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn replace_node_expression(
        expression: &SemanticExpression,
        hole_addr: usize,
        replacement: &Arc<SemanticExpression>,
    ) -> SemanticExpression {
        if addr_of(expression) == hole_addr {
            return (**replacement).clone();
        }

        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let child = Self::replace_node_expression(receiver, hole_addr, replacement);
                let mut out = expression.clone();
                if let SemanticExpressionKind::Field { receiver, .. } = &mut out.kind {
                    *receiver = Some(Arc::new(child));
                }
                out
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left = Self::replace_node_expression(left, hole_addr, replacement);
                let new_right = Self::replace_node_expression(right, hole_addr, replacement);
                let mut out = expression.clone();
                if let SemanticExpressionKind::Binary { left, right, .. } = &mut out.kind {
                    *left = Arc::new(new_left);
                    *right = Arc::new(new_right);
                }
                out
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let child = Self::replace_node_expression(operand, hole_addr, replacement);
                let mut out = expression.clone();
                if let SemanticExpressionKind::Unary { operand, .. } = &mut out.kind {
                    *operand = Arc::new(child);
                }
                out
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let new_receiver = receiver.as_ref().map(|receiver| {
                    Arc::new(Self::replace_node_expression(
                        receiver,
                        hole_addr,
                        replacement,
                    ))
                });
                let new_arguments = replace_all(arguments, hole_addr, replacement);
                let mut out = expression.clone();
                if let SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } = &mut out.kind
                {
                    *receiver = new_receiver;
                    *arguments = new_arguments;
                }
                out
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let new_arguments = replace_all(arguments, hole_addr, replacement);
                let mut out = expression.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut out.kind {
                    *arguments = new_arguments;
                }
                out
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let new_arguments = replace_all(arguments, hole_addr, replacement);
                let mut out = expression.clone();
                if let SemanticExpressionKind::NewObject { arguments, .. } = &mut out.kind {
                    *arguments = new_arguments;
                }
                out
            }
            _ => expression.clone(),
        }
    }

    /// 只做尾巴合并（换名 / 洞）的遍历：每个带 else 的 if 合并两臂相同的后缀，每个无 else 的 if 合并它和后面那份相同的尾巴。
    /// 不做 OrPattern、公共前缀这些受闸门保护的控制流改写。
    pub(crate) fn merge_tails(body: &StructuredStatement) -> StructuredStatement {
        let mut census = Census::new(
            StructuredTreeWalk::count_locals(body),
            Some(StructuredLiveness::collect_captured(body)),
        );
        census.renames = true;
        Self::merge_tails_in_block(body, &census)
    }

    fn merge_tails_in_block(block: &StructuredStatement, census: &Census) -> StructuredStatement {
        if !matches!(block, StructuredStatement::Block { .. }) {
            return Self::merge_tails_in_statement(block, census);
        }
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(block_statements(block).len());
        for statement in block_statements(block) {
            let rewritten = Self::merge_tails_in_statement(statement, census);
            if let StructuredStatement::Block { statements, .. } = &rewritten {
                output.extend(statements.iter().cloned());
                continue;
            }

            output.push(rewritten);
        }

        StructuredStatementFactory::block(Self::lift_fallthrough_suffixes(output, census))
    }

    fn merge_tails_in_statement(
        statement: &StructuredStatement,
        census: &Census,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::merge_tails_in_block(statement, census),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => Self::merge_if_tail(
                &make_if(
                    condition.clone(),
                    Self::merge_tails_in_block(then, census),
                    otherwise
                        .as_ref()
                        .map(|otherwise| Self::merge_tails_in_block(otherwise, census)),
                    evidence.clone(),
                ),
                census,
            ),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::merge_tails_in_block(body, census)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::merge_tails_in_block(body, census)),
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
                body: Box::new(Self::merge_tails_in_block(body, census)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::merge_tails_in_block(body, census)),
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
                initializer: initializer.clone(),
                body: Box::new(Self::merge_tails_in_block(body, census)),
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
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::merge_tails_in_block(body, census)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::merge_tails_in_block(default, census)),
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
                body: Box::new(Self::merge_tails_in_block(body, census)),
                handler: Box::new(Self::merge_tails_in_block(handler, census)),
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
                            .map(|clause: &CatchClause| CatchClause {
                                body: Box::new(Self::merge_tails_in_block(&clause.body, census)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally.as_ref().map(|finally_block| {
                    Box::new(Self::merge_tails_in_block(finally_block, census))
                }),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn merge_if_tail(conditional: &StructuredStatement, census: &Census) -> StructuredStatement {
        // 一次合掉一段后缀；剩下的 if 两臂可能又只差一处值（换名合掉 Show(text) 之后才露出 text = 模板(值)），接着合。
        let mut current = conditional.clone();
        let mut hoisted: Vec<StructuredStatement> = Vec::new();
        for _round in 0..Self::MAXIMUM_TAIL_ROUNDS {
            let StructuredStatement::If {
                condition: current_condition,
                then: current_then,
                otherwise: Some(current_otherwise),
                evidence: current_evidence,
            } = &current
            else {
                break;
            };
            let mut then_items: Vec<StructuredStatement> = block_statements(current_then).to_vec();
            let mut else_items: Vec<StructuredStatement> =
                block_statements(current_otherwise).to_vec();
            let (mut suffix, mut renames) = Self::common_suffix(&then_items, &else_items, census);
            // 洞合并同样是让共用尾巴读各臂各自的值（新起一个汇合临时量），归 ArmLocalRenames 管。
            if suffix == 0 && census.arm_local_renames {
                if let Some(holed) = Self::try_hole_suffix(&then_items, &else_items, census) {
                    (then_items, else_items, suffix, renames) = holed;
                }
            }

            if suffix == 0
                || census.work_tails_only && Self::is_bare_terminator_suffix(&then_items, suffix)
            {
                break;
            }

            let then_len = then_items.len();
            let else_len = else_items.len();
            let suffix_tail: Vec<StructuredStatement> = then_items[then_len - suffix..].to_vec();
            let _removed: Vec<StructuredStatement> = hoisted.splice(0..0, suffix_tail).collect();
            let then_prefix =
                StructuredStatementFactory::block(then_items[..then_len - suffix].iter().cloned());
            let else_prefix = Self::rename(
                &StructuredStatementFactory::block(else_items[..else_len - suffix].iter().cloned()),
                &renames,
            );
            current = Self::normalize(&make_if(
                current_condition.clone(),
                then_prefix,
                if block_statements(&else_prefix).is_empty() {
                    None
                } else {
                    Some(else_prefix)
                },
                current_evidence.clone(),
            ));
        }

        if hoisted.is_empty() {
            return conditional.clone();
        }

        // 两臂的前缀都空了：条件只剩求值。纯条件整个去掉，否则留下空 if 让后面的趟决定。
        if let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            ..
        } = &current
            && block_statements(then).is_empty()
            && Self::is_pure(condition)
        {
            return StructuredStatementFactory::block(hoisted);
        }

        let mut result = vec![current];
        result.extend(hoisted);
        StructuredStatementFactory::block(result)
    }

    /// `StructuredWorkTailMergePass`：同 `MergeTails`，但只合带正文的后缀；块末落出就是
    /// return（void 方法体）/ continue（循环体）时，比对时把这句隐含出口补在块末，合完不留。
    #[allow(dead_code)] // 待 StructuredWorkTailMergePass 接线（Late 序列）
    pub(crate) fn merge_work_tails(
        body: &StructuredStatement,
        returns_void: bool,
    ) -> StructuredStatement {
        let mut census = Census::new(
            StructuredTreeWalk::count_locals(body),
            Some(StructuredLiveness::collect_captured(body)),
        );
        census.renames = true;
        census.work_tails_only = true;
        census.arm_local_renames = false;
        let fallthrough: Option<StructuredStatement> = if returns_void {
            Some(StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Return { value: None },
                    evidence: EvidenceSet::empty(),
                },
                evidence: EvidenceSet::empty(),
            })
        } else {
            None
        };
        Self::merge_work_tails_in_block(body, &census, fallthrough.as_ref())
    }

    #[allow(dead_code)] // 待 StructuredWorkTailMergePass 接线（Late 序列）
    fn merge_work_tails_in_block(
        block: &StructuredStatement,
        census: &Census,
        fallthrough: Option<&StructuredStatement>,
    ) -> StructuredStatement {
        if !matches!(block, StructuredStatement::Block { .. }) {
            return Self::merge_work_tails_in_statement(block, census, fallthrough);
        }
        let statements = block_statements(block);
        let last = StructuredContinuation::previous_visible(statements, statements.len() as i32);
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len() + 1);
        for (index, statement) in statements.iter().enumerate() {
            let rewritten = Self::merge_work_tails_in_statement(
                statement,
                census,
                if index as i32 == last {
                    fallthrough
                } else {
                    None
                },
            );
            if let StructuredStatement::Block {
                statements: nested, ..
            } = &rewritten
            {
                output.extend(nested.iter().cloned());
                continue;
            }

            output.push(rewritten);
        }

        // 臂里抄的那份尾巴带着 return / continue，主路径上的那份靠落出：比对前补上那句出口，合完去掉。
        let implied = fallthrough.is_some()
            && !StructuredContinuation::ends_with_transfer(&StructuredStatementFactory::block(
                output.clone(),
            ));
        if implied {
            output.push(fallthrough.expect("checked above").clone());
        }

        let mut merged = Self::lift_fallthrough_suffixes(output, census);
        if implied
            && !merged.is_empty()
            && Self::is_exit(
                merged.last().expect("checked above"),
                fallthrough.expect("checked above"),
            )
        {
            merged.remove(merged.len() - 1);
        }

        StructuredStatementFactory::block(merged)
    }

    #[allow(dead_code)] // 待 StructuredWorkTailMergePass 接线（Late 序列）
    fn is_exit(statement: &StructuredStatement, exit: &StructuredStatement) -> bool {
        // C#: (Semantic { Return { Value: null } }, Semantic { Return }) | (Continue, Continue)
        match (statement, exit) {
            (
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Return { value: None },
                            ..
                        },
                    ..
                },
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Return { .. },
                            ..
                        },
                    ..
                },
            ) => true,
            (StructuredStatement::Continue { .. }, StructuredStatement::Continue { .. }) => true,
            _ => false,
        }
    }

    #[allow(dead_code)] // 待 StructuredWorkTailMergePass 接线（Late 序列）
    fn merge_work_tails_in_statement(
        statement: &StructuredStatement,
        census: &Census,
        fallthrough: Option<&StructuredStatement>,
    ) -> StructuredStatement {
        let next = StructuredStatement::Continue {
            evidence: EvidenceSet::empty(),
        };
        match statement {
            StructuredStatement::Block { .. } => {
                Self::merge_work_tails_in_block(statement, census, fallthrough)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => Self::merge_if_tail(
                &make_if(
                    condition.clone(),
                    Self::merge_work_tails_in_block(then, census, fallthrough),
                    otherwise.as_ref().map(|otherwise| {
                        Self::merge_work_tails_in_block(otherwise, census, fallthrough)
                    }),
                    evidence.clone(),
                ),
                census,
            ),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::merge_work_tails_in_block(body, census, Some(&next))),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::merge_work_tails_in_block(body, census, Some(&next))),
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
                body: Box::new(Self::merge_work_tails_in_block(body, census, Some(&next))),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::merge_work_tails_in_block(body, census, Some(&next))),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            // using / try 体里的 return / continue 先跑 Dispose / finally，与落出之后再走相同；finally 体与 switch 分支落出不是出口。
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::merge_work_tails_in_block(body, census, fallthrough)),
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
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::merge_work_tails_in_block(body, census, None)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::merge_work_tails_in_block(default, census, None)),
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
                body: Box::new(Self::merge_work_tails_in_block(body, census, fallthrough)),
                handler: Box::new(Self::merge_work_tails_in_block(
                    handler,
                    census,
                    if *is_finally { None } else { fallthrough },
                )),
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
                            .map(|clause: &CatchClause| CatchClause {
                                body: Box::new(Self::merge_work_tails_in_block(
                                    &clause.body,
                                    census,
                                    fallthrough,
                                )),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally.as_ref().map(|finally_block| {
                    Box::new(Self::merge_work_tails_in_block(finally_block, census, None))
                }),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }
}

/// C# `SemanticExpressionWalk.Children` 的按引用面（顺序照 core walk 原式）：
/// 集合元素按原树引用给出，地址与 `Unify` 走过的节点一致；lambda 体根为自有
/// `Arc`（其指针即原节点指针）。
enum ChildRef<'a> {
    Ref(&'a SemanticExpression),
    Owned(Arc<SemanticExpression>),
}

impl ChildRef<'_> {
    fn as_expr(&self) -> &SemanticExpression {
        match self {
            ChildRef::Ref(expression) => expression,
            ChildRef::Owned(expression) => expression.as_ref(),
        }
    }
}

fn children_refs(expression: &SemanticExpression) -> Vec<ChildRef<'_>> {
    let mut result: Vec<ChildRef<'_>> = Vec::new();
    match &expression.kind {
        SemanticExpressionKind::Field { receiver, .. } => {
            if let Some(receiver) = receiver {
                result.push(ChildRef::Ref(receiver));
            }
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            result.push(ChildRef::Ref(left));
            result.push(ChildRef::Ref(right));
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            result.push(ChildRef::Ref(operand));
        }
        SemanticExpressionKind::Call {
            receiver,
            structure_return,
            hidden_method_info,
            arguments,
            ..
        } => {
            if let Some(receiver) = receiver {
                result.push(ChildRef::Ref(receiver));
            }
            if let Some(structure_return) = structure_return {
                result.push(ChildRef::Ref(structure_return));
            }
            if let Some(hidden_method_info) = hidden_method_info {
                result.push(ChildRef::Ref(hidden_method_info));
            }
            result.extend(arguments.iter().map(|item| ChildRef::Ref(item)));
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            structure_return,
            float_registers,
            ..
        } => {
            result.extend(arguments.iter().map(|item| ChildRef::Ref(item)));
            if let Some(structure_return) = structure_return {
                result.push(ChildRef::Ref(structure_return));
            }
            result.extend(float_registers.iter().map(|item| ChildRef::Ref(item)));
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            result.extend(arguments.iter().map(|item| ChildRef::Ref(item)));
        }
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            result.push(ChildRef::Ref(length));
            result.extend(extra_lengths.iter().map(|item| ChildRef::Ref(item)));
            result.extend(elements.iter().map(|item| ChildRef::Ref(item)));
        }
        SemanticExpressionKind::Lambda { .. } => {
            for statement in expression.body_statements() {
                for root in SemanticExpressionWalk::roots(statement) {
                    result.push(ChildRef::Owned(root));
                }
            }
        }
        SemanticExpressionKind::Await { expression } => {
            result.push(ChildRef::Ref(expression));
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => {
            result.push(ChildRef::Ref(array));
            result.push(ChildRef::Ref(index));
            if let Some(second) = second {
                result.push(ChildRef::Ref(second));
            }
            result.extend(extra_indices.iter().map(|item| ChildRef::Ref(item)));
        }
        SemanticExpressionKind::StackAlloc { count, .. } => {
            result.push(ChildRef::Ref(count));
        }
        SemanticExpressionKind::Dereference { pointer } => {
            result.push(ChildRef::Ref(pointer));
        }
        SemanticExpressionKind::AddressOf { target } => {
            result.push(ChildRef::Ref(target));
        }
        _ => {}
    }

    result
}

/// C# `SemanticExpressionWalk.Roots` 的按引用面。
fn roots_refs(statement: &SemanticStatement) -> Vec<ChildRef<'_>> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            vec![ChildRef::Ref(target), ChildRef::Ref(value)]
        }
        SemanticStatementKind::Expression { value } => vec![ChildRef::Ref(value)],
        SemanticStatementKind::Return {
            value: Some(value), ..
        } => vec![ChildRef::Ref(value)],
        SemanticStatementKind::Throw {
            value,
            is_rethrow: false,
            ..
        } => vec![ChildRef::Ref(value)],
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            arguments.iter().map(|item| ChildRef::Ref(item)).collect()
        }
        SemanticStatementKind::ConditionalBranch { condition, .. } => {
            vec![ChildRef::Ref(condition)]
        }
        SemanticStatementKind::IndirectBranch { target } => vec![ChildRef::Ref(target)],
        _ => Vec::new(),
    }
}

fn replace_all(
    items: &[SemanticExpression],
    hole_addr: usize,
    replacement: &Arc<SemanticExpression>,
) -> Arc<[SemanticExpression]> {
    if items.is_empty() {
        return Arc::from(items);
    }
    Arc::from(
        items
            .iter()
            .map(|item| IfJoinResugarPass::replace_node_expression(item, hole_addr, replacement))
            .collect::<Vec<_>>(),
    )
}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn make_if(
    condition: Arc<SemanticExpression>,
    then: StructuredStatement,
    otherwise: Option<StructuredStatement>,
    evidence: EvidenceSet,
) -> StructuredStatement {
    StructuredStatement::If {
        condition,
        then: Box::new(then),
        otherwise: otherwise.map(Box::new),
        evidence,
    }
}
