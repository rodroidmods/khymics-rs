//! Port of `Khymics.Decompiler/Ir/SemanticExpressionWalk.cs`.

use std::sync::Arc;

use super::semantic_ir::{
    SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind,
};
use super::structured_expression_walk::StructuredExpressionWalk;

/// Pre-order traversal of semantic expressions.
pub struct SemanticExpressionWalk;

/// Small inline stack for expression walks: avoids a heap allocation for the
/// common shallow trees while spilling to a `Vec` for deep ones.
struct RefStack<'a> {
    inline: [Option<&'a SemanticExpression>; 16],
    len: usize,
    overflow: Vec<&'a SemanticExpression>,
}

impl<'a> RefStack<'a> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [None; 16],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn with(expression: &'a SemanticExpression) -> Self {
        let mut stack = Self::new();
        stack.push(expression);
        stack
    }

    #[inline]
    fn push(&mut self, expression: &'a SemanticExpression) {
        if self.len < self.inline.len() {
            self.inline[self.len] = Some(expression);
            self.len += 1;
        } else {
            self.overflow.push(expression);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<&'a SemanticExpression> {
        if !self.overflow.is_empty() {
            return self.overflow.pop();
        }
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        self.inline[self.len].take()
    }
}


pub(crate) static C_ALL_STATEMENT: crate::prof::Counter = crate::prof::Counter::new("walk.all_statement");
pub(crate) static C_ALL: crate::prof::Counter = crate::prof::Counter::new("walk.all");
pub(crate) static C_CHILDREN: crate::prof::Counter = crate::prof::Counter::new("walk.children");
pub(crate) static C_ROOTS: crate::prof::Counter = crate::prof::Counter::new("walk.roots");
pub(crate) static C_FOR_EACH_STATEMENT: crate::prof::Counter = crate::prof::Counter::new("walk.for_each_statement");
impl SemanticExpressionWalk {
    pub fn all_statement(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        C_ALL_STATEMENT.time(|| Self::all_statement_inner(statement))
    }

    fn all_statement_inner(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        let mut result = Vec::with_capacity(8);
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::collect_all_into(Some(target), &mut result);
                Self::collect_all_into(Some(value), &mut result);
            }
            SemanticStatementKind::Expression { value } => {
                Self::collect_all_into(Some(value), &mut result);
            }
            SemanticStatementKind::Return {
                value: Some(value), ..
            } => Self::collect_all_into(Some(value), &mut result),
            SemanticStatementKind::Throw {
                value,
                is_rethrow: false,
                ..
            } => Self::collect_all_into(Some(value), &mut result),
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    let argument = Arc::new(argument.clone());
                    Self::collect_all_into(Some(&argument), &mut result);
                }
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                Self::collect_all_into(Some(condition), &mut result);
            }
            SemanticStatementKind::IndirectBranch { target } => {
                Self::collect_all_into(Some(target), &mut result);
            }
            _ => {}
        }
        result
    }

    pub fn all(expression: Option<&Arc<SemanticExpression>>) -> Vec<Arc<SemanticExpression>> {
        C_ALL.time(|| {
            let mut result = Vec::with_capacity(8);
            Self::collect_all_into(expression, &mut result);
            result
        })
    }

    /// Allocation-free pre-order traversal of every expression held by a statement.
    /// Same order as `all_statement`, but visits `&SemanticExpression` in place
    /// (no `Arc` clones for array-held children, no result `Vec`).
    pub fn for_each_statement(
        statement: &SemanticStatement,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        C_FOR_EACH_STATEMENT.time(|| {
            let mut stack = RefStack::new();
            Self::push_statement_roots_refs(statement, &mut stack);
            Self::run_for_each_refs(stack, visit);
        })
    }

    /// Allocation-free borrowing counterpart of [`Self::evaluated_statement`]:
    /// pre-order over the expressions a statement evaluates, not entering
    /// lambda bodies. Same visit order as `evaluated_statement`.
    pub fn for_each_evaluated_statement(
        statement: &SemanticStatement,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        let mut stack = RefStack::new();
        Self::push_statement_roots_refs(statement, &mut stack);
        while let Some(current) = stack.pop() {
            visit(current);
            if matches!(&current.kind, SemanticExpressionKind::Lambda { .. }) {
                continue;
            }
            Self::push_children_refs(current, &mut stack);
        }
    }

    /// Borrowing counterpart of [`Self::evaluated`] for a single expression.
    pub fn for_each_evaluated_ref(
        expression: &SemanticExpression,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        let mut stack = RefStack::with(expression);
        while let Some(current) = stack.pop() {
            visit(current);
            if matches!(&current.kind, SemanticExpressionKind::Lambda { .. }) {
                continue;
            }
            Self::push_children_refs(current, &mut stack);
        }
    }

    /// 借用版「语句读到的表达式」：`Assign` 的局部目标不算读；非局部目标的接收者侧
    /// 与 `value` 一起走；其它语句走整条语句。与
    /// `expressions_of(value) + receiver_side(target)` / `all_statement` 同集合，但不克隆。
    pub fn for_each_reads(
        statement: &SemanticStatement,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::for_each(Some(value), visit);
                if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    Self::for_each(Some(target), visit);
                }
            }
            _ => Self::for_each_statement(statement, visit),
        }
    }

    pub fn for_each(
        expression: Option<&Arc<SemanticExpression>>,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        let Some(expression) = expression else {
            return;
        };
        Self::for_each_ref(expression, visit);
    }

    pub fn for_each_ref(
        expression: &SemanticExpression,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        let stack = RefStack::with(expression);
        Self::run_for_each_refs(stack, visit);
    }

    /// Allocation-free visit of direct child expressions in the same order as
    /// [`Self::children`], borrowing array-held children in place. Lambda bodies
    /// still go through `children` (structured lambdas hold owned roots).
    pub fn for_each_child(
        expression: &SemanticExpression,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        if matches!(&expression.kind, SemanticExpressionKind::Lambda { .. }) {
            for child in Self::children(expression) {
                visit(&child);
            }
            return;
        }
        let mut stack = RefStack::new();
        Self::push_children_refs(expression, &mut stack);
        while let Some(child) = stack.pop() {
            visit(child);
        }
    }

    /// Allocation-free visit of the expressions directly held by a statement,
    /// in the same order as [`Self::roots`].
    pub fn for_each_root(
        statement: &SemanticStatement,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        let mut stack = RefStack::new();
        Self::push_statement_roots_refs(statement, &mut stack);
        while let Some(root) = stack.pop() {
            visit(root);
        }
    }

    fn run_for_each_refs<'b>(
        mut stack: RefStack<'b>,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        while let Some(current) = stack.pop() {
            visit(current);
            if matches!(&current.kind, SemanticExpressionKind::Lambda { .. }) {
                for child in Self::children(current) {
                    Self::for_each_ref(&child, visit);
                }
                continue;
            }
            Self::push_children_refs(current, &mut stack);
        }
    }

    /// Short-circuiting pre-order test over a statement's expressions.
    pub fn any_statement(
        statement: &SemanticStatement,
        predicate: &mut impl FnMut(&SemanticExpression) -> bool,
    ) -> bool {
        let mut stack = RefStack::new();
        Self::push_statement_roots_refs(statement, &mut stack);
        while let Some(current) = stack.pop() {
            if predicate(current) {
                return true;
            }
            if matches!(&current.kind, SemanticExpressionKind::Lambda { .. }) {
                for child in Self::children(current) {
                    if Self::any_ref(&child, predicate) {
                        return true;
                    }
                }
                continue;
            }
            Self::push_children_refs(current, &mut stack);
        }
        false
    }

    pub fn any(
        expression: Option<&Arc<SemanticExpression>>,
        predicate: &mut impl FnMut(&SemanticExpression) -> bool,
    ) -> bool {
        let Some(expression) = expression else {
            return false;
        };
        Self::any_ref(expression, predicate)
    }

    pub fn any_ref(
        expression: &SemanticExpression,
        predicate: &mut impl FnMut(&SemanticExpression) -> bool,
    ) -> bool {
        let mut stack = RefStack::with(expression);
        while let Some(current) = stack.pop() {
            if predicate(current) {
                return true;
            }
            if matches!(&current.kind, SemanticExpressionKind::Lambda { .. }) {
                for child in Self::children(current) {
                    if Self::any_ref(&child, predicate) {
                        return true;
                    }
                }
                continue;
            }
            Self::push_children_refs(current, &mut stack);
        }
        false
    }

    fn push_statement_roots_refs<'b>(
        statement: &'b SemanticStatement,
        stack: &mut RefStack<'b>,
    ) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                stack.push(value.as_ref());
                stack.push(target.as_ref());
            }
            SemanticStatementKind::Expression { value } => stack.push(value.as_ref()),
            SemanticStatementKind::Return {
                value: Some(value), ..
            } => stack.push(value.as_ref()),
            SemanticStatementKind::Throw {
                value,
                is_rethrow: false,
                ..
            } => stack.push(value.as_ref()),
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter().rev() {
                    stack.push(argument);
                }
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                stack.push(condition.as_ref())
            }
            SemanticStatementKind::IndirectBranch { target } => stack.push(target.as_ref()),
            _ => {}
        }
    }

    /// Same push order as `push_children_reversed`, but borrowing children in place.
    fn push_children_refs<'b>(
        expression: &'b SemanticExpression,
        stack: &mut RefStack<'b>,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Field { receiver, .. } => {
                if let Some(receiver) = receiver {
                    stack.push(receiver.as_ref());
                }
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                stack.push(right.as_ref());
                stack.push(left.as_ref());
            }
            SemanticExpressionKind::Unary { operand, .. } => stack.push(operand.as_ref()),
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                hidden_method_info,
                arguments,
                ..
            } => {
                for argument in arguments.iter().rev() {
                    stack.push(argument);
                }
                if let Some(hidden) = hidden_method_info {
                    stack.push(hidden.as_ref());
                }
                if let Some(slot) = structure_return {
                    stack.push(slot.as_ref());
                }
                if let Some(receiver) = receiver {
                    stack.push(receiver.as_ref());
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments,
                structure_return,
                float_registers,
                ..
            } => {
                for register in float_registers.iter().rev() {
                    stack.push(register);
                }
                if let Some(slot) = structure_return {
                    stack.push(slot.as_ref());
                }
                for argument in arguments.iter().rev() {
                    stack.push(argument);
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter().rev() {
                    stack.push(argument);
                }
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                for element in elements.iter().rev() {
                    stack.push(element);
                }
                for extra in extra_lengths.iter().rev() {
                    stack.push(extra);
                }
                stack.push(length.as_ref());
            }
            SemanticExpressionKind::Await { expression } => stack.push(expression.as_ref()),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                for extra in extra_indices.iter().rev() {
                    stack.push(extra);
                }
                if let Some(second) = second {
                    stack.push(second.as_ref());
                }
                stack.push(index.as_ref());
                stack.push(array.as_ref());
            }
            SemanticExpressionKind::StackAlloc { count, .. } => stack.push(count.as_ref()),
            SemanticExpressionKind::Dereference { pointer } => stack.push(pointer.as_ref()),
            SemanticExpressionKind::AddressOf { target } => stack.push(target.as_ref()),
            _ => {}
        }
    }

    fn collect_all_into(
        expression: Option<&Arc<SemanticExpression>>,
        output: &mut Vec<Arc<SemanticExpression>>,
    ) {
        let Some(expression) = expression else {
            return;
        };

        // Explicit-stack pre-order: O(N) and immune to deep-tree stack overflow.
        // Children are pushed directly (no per-node Vec allocation from `children`).
        let mut stack: Vec<Arc<SemanticExpression>> = Vec::with_capacity(8);
        stack.push(expression.clone());
        while let Some(current) = stack.pop() {
            Self::push_children_reversed(&current, &mut stack);
            output.push(current);
        }
    }

    /// Push `children(expression)` onto `stack` in reverse order so that popping
    /// yields the same pre-order as `children()` without allocating per node.
    fn push_children_reversed(
        expression: &SemanticExpression,
        stack: &mut Vec<Arc<SemanticExpression>>,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Field { receiver, .. } => {
                if let Some(receiver) = receiver {
                    stack.push(receiver.clone());
                }
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                stack.push(right.clone());
                stack.push(left.clone());
            }
            SemanticExpressionKind::Unary { operand, .. } => stack.push(operand.clone()),
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                hidden_method_info,
                arguments,
                ..
            } => {
                for argument in arguments.iter().rev() {
                    stack.push(Arc::new(argument.clone()));
                }
                if let Some(hidden) = hidden_method_info {
                    stack.push(hidden.clone());
                }
                if let Some(slot) = structure_return {
                    stack.push(slot.clone());
                }
                if let Some(receiver) = receiver {
                    stack.push(receiver.clone());
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments,
                structure_return,
                float_registers,
                ..
            } => {
                for register in float_registers.iter().rev() {
                    stack.push(Arc::new(register.clone()));
                }
                if let Some(slot) = structure_return {
                    stack.push(slot.clone());
                }
                for argument in arguments.iter().rev() {
                    stack.push(Arc::new(argument.clone()));
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter().rev() {
                    stack.push(Arc::new(argument.clone()));
                }
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                for element in elements.iter().rev() {
                    stack.push(Arc::new(element.clone()));
                }
                for extra in extra_lengths.iter().rev() {
                    stack.push(Arc::new(extra.clone()));
                }
                stack.push(length.clone());
            }
            SemanticExpressionKind::Await { expression } => stack.push(expression.clone()),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                for extra in extra_indices.iter().rev() {
                    stack.push(Arc::new(extra.clone()));
                }
                if let Some(second) = second {
                    stack.push(second.clone());
                }
                stack.push(index.clone());
                stack.push(array.clone());
            }
            SemanticExpressionKind::StackAlloc { count, .. } => stack.push(count.clone()),
            SemanticExpressionKind::Dereference { pointer } => stack.push(pointer.clone()),
            SemanticExpressionKind::AddressOf { target } => stack.push(target.clone()),
            SemanticExpressionKind::Lambda { .. } => {
                for child in Self::children(expression).into_iter().rev() {
                    stack.push(child);
                }
            }
            _ => {}
        }
    }

    /// Expressions this statement itself evaluates: does not enter lambda
    /// bodies. A lambda expression only creates a delegate; calls in its body do
    /// not execute here.
    pub fn evaluated_statement(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        let mut result = Vec::new();
        for root in Self::roots(statement) {
            Self::collect_evaluated_into(Some(&root), &mut result);
        }
        result
    }

    pub fn evaluated(expression: Option<&Arc<SemanticExpression>>) -> Vec<Arc<SemanticExpression>> {
        let mut result = Vec::new();
        Self::collect_evaluated_into(expression, &mut result);
        result
    }

    fn collect_evaluated_into(
        expression: Option<&Arc<SemanticExpression>>,
        output: &mut Vec<Arc<SemanticExpression>>,
    ) {
        let Some(expression) = expression else {
            return;
        };

        let mut stack: Vec<Arc<SemanticExpression>> = Vec::with_capacity(8);
        stack.push(expression.clone());
        while let Some(current) = stack.pop() {
            output.push(current.clone());
            if matches!(&current.kind, SemanticExpressionKind::Lambda { .. }) {
                continue;
            }
            Self::push_children_reversed(&current, &mut stack);
        }
    }

    /// Direct child expressions (lambda-body statements are expanded to their
    /// expressions).
    pub fn children(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
        C_CHILDREN.time(|| Self::children_inner(expression))
    }

    fn children_inner(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
        let mut result = Vec::with_capacity(4);
        match &expression.kind {
            SemanticExpressionKind::Field { receiver, .. } => {
                if let Some(receiver) = receiver {
                    result.push(receiver.clone());
                }
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                result.push(left.clone());
                result.push(right.clone());
            }
            SemanticExpressionKind::Unary { operand, .. } => result.push(operand.clone()),
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                hidden_method_info,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    result.push(receiver.clone());
                }
                if let Some(structure_return) = structure_return {
                    result.push(structure_return.clone());
                }
                if let Some(hidden_method_info) = hidden_method_info {
                    result.push(hidden_method_info.clone());
                }
                result.extend(Self::wrap_all(arguments));
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments,
                structure_return,
                float_registers,
                ..
            } => {
                result.extend(Self::wrap_all(arguments));
                if let Some(structure_return) = structure_return {
                    result.push(structure_return.clone());
                }
                result.extend(Self::wrap_all(float_registers));
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                result.extend(Self::wrap_all(arguments));
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                result.push(length.clone());
                result.extend(Self::wrap_all(extra_lengths));
                result.extend(Self::wrap_all(elements));
            }
            SemanticExpressionKind::Lambda {
                structured_body: Some(structured),
                ..
            } => {
                result.extend(StructuredExpressionWalk::direct_roots(structured));
            }
            SemanticExpressionKind::Lambda { .. } => {
                for statement in expression.body_statements() {
                    result.extend(Self::roots(statement));
                }
            }
            SemanticExpressionKind::Await { expression } => result.push(expression.clone()),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                result.push(array.clone());
                result.push(index.clone());
                if let Some(second) = second {
                    result.push(second.clone());
                }
                result.extend(Self::wrap_all(extra_indices));
            }
            SemanticExpressionKind::StackAlloc { count, .. } => result.push(count.clone()),
            SemanticExpressionKind::Dereference { pointer } => result.push(pointer.clone()),
            SemanticExpressionKind::AddressOf { target } => result.push(target.clone()),
            _ => {}
        }

        result
    }

    fn wrap_all(items: &[SemanticExpression]) -> Vec<Arc<SemanticExpression>> {
        items.iter().map(|item| Arc::new(item.clone())).collect()
    }

    /// Expressions directly held by a statement (no child expansion).
    pub fn roots(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        C_ROOTS.time(|| Self::roots_inner(statement))
    }

    fn roots_inner(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                vec![target.clone(), value.clone()]
            }
            SemanticStatementKind::Expression { value } => vec![value.clone()],
            SemanticStatementKind::Return {
                value: Some(value), ..
            } => vec![value.clone()],
            SemanticStatementKind::Throw {
                value,
                is_rethrow: false,
                ..
            } => vec![value.clone()],
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => Self::wrap_all(arguments),
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                vec![condition.clone()]
            }
            SemanticStatementKind::IndirectBranch { target } => vec![target.clone()],
            _ => Vec::new(),
        }
    }

    /// Deepest expression nesting in the whole method. Uses an explicit stack:
    /// the number exists to stop runaway expressions, so measuring it must not
    /// exhaust the stack itself.
    pub fn max_depth(method: &SemanticMethod) -> i32 {
        let mut deepest = 0;
        let mut stack: Vec<(&SemanticExpression, i32)> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                stack.clear();
                Self::push_statement_roots_depth(statement, &mut stack);
                while let Some((current, depth)) = stack.pop() {
                    deepest = deepest.max(depth);
                    if matches!(&current.kind, SemanticExpressionKind::Lambda { .. }) {
                        for child in Self::children(current) {
                            deepest = deepest.max(depth + Self::max_depth_of(&child));
                        }
                        continue;
                    }
                    Self::push_children_refs_depth(current, depth, &mut stack);
                }
            }
        }
        deepest
    }

    fn max_depth_of(expression: &SemanticExpression) -> i32 {
        let mut deepest = 0;
        let mut stack: Vec<(&SemanticExpression, i32)> = vec![(expression, 1)];
        while let Some((current, depth)) = stack.pop() {
            deepest = deepest.max(depth);
            if matches!(&current.kind, SemanticExpressionKind::Lambda { .. }) {
                for child in Self::children(current) {
                    deepest = deepest.max(depth + Self::max_depth_of(&child));
                }
                continue;
            }
            Self::push_children_refs_depth(current, depth, &mut stack);
        }
        deepest
    }

    fn push_statement_roots_depth<'b>(
        statement: &'b SemanticStatement,
        stack: &mut Vec<(&'b SemanticExpression, i32)>,
    ) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                stack.push((value.as_ref(), 1));
                stack.push((target.as_ref(), 1));
            }
            SemanticStatementKind::Expression { value } => stack.push((value.as_ref(), 1)),
            SemanticStatementKind::Return {
                value: Some(value), ..
            } => stack.push((value.as_ref(), 1)),
            SemanticStatementKind::Throw {
                value,
                is_rethrow: false,
                ..
            } => stack.push((value.as_ref(), 1)),
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    stack.push((argument, 1));
                }
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                stack.push((condition.as_ref(), 1))
            }
            SemanticStatementKind::IndirectBranch { target } => stack.push((target.as_ref(), 1)),
            _ => {}
        }
    }

    fn push_children_refs_depth<'b>(
        expression: &'b SemanticExpression,
        depth: i32,
        stack: &mut Vec<(&'b SemanticExpression, i32)>,
    ) {
        let child = depth + 1;
        match &expression.kind {
            SemanticExpressionKind::Field { receiver, .. } => {
                if let Some(receiver) = receiver {
                    stack.push((receiver.as_ref(), child));
                }
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                stack.push((right.as_ref(), child));
                stack.push((left.as_ref(), child));
            }
            SemanticExpressionKind::Unary { operand, .. } => stack.push((operand.as_ref(), child)),
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                hidden_method_info,
                arguments,
                ..
            } => {
                for argument in arguments.iter().rev() {
                    stack.push((argument, child));
                }
                if let Some(hidden) = hidden_method_info {
                    stack.push((hidden.as_ref(), child));
                }
                if let Some(slot) = structure_return {
                    stack.push((slot.as_ref(), child));
                }
                if let Some(receiver) = receiver {
                    stack.push((receiver.as_ref(), child));
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments,
                structure_return,
                float_registers,
                ..
            } => {
                for register in float_registers.iter().rev() {
                    stack.push((register, child));
                }
                if let Some(slot) = structure_return {
                    stack.push((slot.as_ref(), child));
                }
                for argument in arguments.iter().rev() {
                    stack.push((argument, child));
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter().rev() {
                    stack.push((argument, child));
                }
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                for element in elements.iter().rev() {
                    stack.push((element, child));
                }
                for extra in extra_lengths.iter().rev() {
                    stack.push((extra, child));
                }
                stack.push((length.as_ref(), child));
            }
            SemanticExpressionKind::Await { expression } => {
                stack.push((expression.as_ref(), child))
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                for extra in extra_indices.iter().rev() {
                    stack.push((extra, child));
                }
                if let Some(second) = second {
                    stack.push((second.as_ref(), child));
                }
                stack.push((index.as_ref(), child));
                stack.push((array.as_ref(), child));
            }
            SemanticExpressionKind::StackAlloc { count, .. } => {
                stack.push((count.as_ref(), child))
            }
            SemanticExpressionKind::Dereference { pointer } => {
                stack.push((pointer.as_ref(), child))
            }
            SemanticExpressionKind::AddressOf { target } => stack.push((target.as_ref(), child)),
            _ => {}
        }
    }
}
