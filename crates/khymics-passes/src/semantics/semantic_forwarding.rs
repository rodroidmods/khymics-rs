//! Port of `Khymics.Decompiler/Semantics/SemanticForwarding.cs`.
//!
//! 顺着局部定义看穿之后，写回使用点的必须是"搬"而不是"抄"。
//! 认惯用形要看穿局部，但定义还留在原处时，把含调用 / 分配的定义式在使用点再写一遍，
//! 就让一次 `bl` 执行了两次。读内存同样不能抄：定义和使用之间可能隔着改写那块内存的
//! 调用 / 写，在使用点再读一次读到的是新值。这里看不到位置，一律写回局部；
//! 只有常数、局部、地址算式照旧可以抄。
//!
//! NOTE(port): `holders` 在 C# 是按引用比较的字典（`ReferenceEqualityComparer`），
//! Rust 用 `Arc` 指针地址映射（同一分配才命中），结构等价不算。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind, TypeConstraint,
};

use super::inlined_accessors::InlinedAccessorPurity;
use super::semantic_constants::SemanticConstants;

const MAX_DEPTH: i32 = 8;

pub struct SemanticForwarding;

impl SemanticForwarding {
    /// `origin`：使用点原来的表达式（看穿之前）。
    /// `resolved`：看穿局部之后认出来的那个值（是 `definitions` 里的定义式或其子树）。
    /// `definitions`：单赋值局部 → 定义式。
    pub fn forwardable(
        origin: &Arc<SemanticExpression>,
        resolved: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        if !Self::may_have_side_effect(resolved) && !Self::reads_memory(resolved) {
            return resolved.clone();
        }

        Self::holding_local(origin, resolved, definitions, 0, &mut HashSet::new())
            .unwrap_or_else(|| resolved.clone())
    }

    /// 单赋值局部的定义式（按引用）→ 那个局部。折叠趟拼出新表达式之后用
    /// `relocalize` 把抄过来的定义式换回局部。
    pub fn holders(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> IndexMap<usize, Arc<SemanticExpression>> {
        // 键是定义式 `Arc` 的分配地址（C# 引用等价）。
        let mut holders: IndexMap<usize, Arc<SemanticExpression>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { .. } = &target.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if let Some(definition) = definitions.get(id)
                && Arc::ptr_eq(definition, value)
            {
                holders
                    .entry(Arc::as_ptr(definition) as usize)
                    .or_insert_with(|| target.clone());
            }
        }

        holders
    }

    /// `folded` 里恰好是某个单赋值局部定义式本身（同一引用）、且抄一份就会多执行一次的子树，
    /// 换回那个局部。没有这种子树时返回原引用。读内存的子树不在这里管：调用方自己按
    /// 「定义到使用之间有没有写内存的语句」判过才抄。
    pub fn relocalize(
        folded: &Arc<SemanticExpression>,
        holders: &IndexMap<usize, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        if holders.is_empty() {
            return folded.clone();
        }

        use khymics_core::ir::SemanticExpressionRewrite;
        SemanticExpressionRewrite::expression(
            folded.clone(),
            &|node: Arc<SemanticExpression>| {
                let key = Arc::as_ptr(&node) as usize;
                if holders.contains_key(&key) && Self::may_have_side_effect(&node) {
                    holders[&key].clone()
                } else {
                    node
                }
            },
            false,
        )
    }

    /// 求值时读可能被别处改写的内存：堆上的字段、数组元素、内存读、内联访问器读。数组 / 字符串的长度建好就不变，不算；
    /// 值类型局部 / 按值形参上的字段投影是这一颗值自己的，调用改不了它，也不算。
    /// 值取决于在哪儿读，抄到别处之前要证明中间没有改写它的语句。
    pub fn reads_memory(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| Self::is_memory_read(node) && !Self::is_value_projection(node))
    }

    /// 值类型局部 / 按值形参上一路取字段，或在它上面按常数位移直接读。
    /// 读的都是那颗值自己的字节，不经内存。
    fn is_value_projection(node: &Arc<SemanticExpression>) -> bool {
        if Self::is_value_offset_load(node) {
            return true;
        }

        let mut current: &SemanticExpression = node;
        let mut peeled = false;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => {
                    peeled = true;
                    current = receiver;
                }
                _ => break,
            }
        }

        peeled
            && matches!(
                current.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
            && matches!(current.ty, TypeConstraint::ManagedValue { .. })
    }

    /// `load.unknown / load.compound(v, 常数)`：v 是值类型局部或按值形参（那颗值自己，不是指针）。
    pub fn is_value_offset_load(node: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &node.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") {
            return false;
        }
        let Some((root, rest)) = arguments.split_first() else {
            return false;
        };
        matches!(root.ty, TypeConstraint::ManagedValue { .. })
            && matches!(
                root.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
            && rest
                .iter()
                .all(|argument| SemanticConstants::try_int64(argument).is_some())
    }

    /// 这个节点自己（不看子树）读内存。
    pub fn is_memory_read(node: &Arc<SemanticExpression>) -> bool {
        // `Length` 字段读（数组/字符串）不算内存读：先把 owner 取出来，
        // 守卫里绑定的名字在 `matches!` 之外不可见。
        let length_owner: Option<&khymics_core::model::TypeKey> = match &node.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } if key.name.as_ref() == "Length" => match &receiver.ty {
                TypeConstraint::ManagedReference {
                    ty: Some(owner), ..
                } => Some(owner),
                _ => None,
            },
            _ => None,
        };
        match &node.kind {
            SemanticExpressionKind::Field { .. }
                if length_owner.is_some_and(|owner| {
                    ManagedArrayType::is_array_key(owner)
                        || (owner.namespace.as_ref() == "System" && owner.name.as_ref() == "String")
                }) =>
            {
                false
            }
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. } => {
                true
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(
                    name.as_ref(),
                    "load.unknown" | "load.compound" | "load.writeback"
                ) =>
            {
                true
            }
            SemanticExpressionKind::Call { .. } => {
                InlinedAccessorPurity::is_pure_load(node)
                    || InlinedAccessorPurity::is_pure_static_load(node)
            }
            _ => false,
        }
    }

    /// 抄一份就会多执行一次的节点：调用、分配、await、未定名的 `call.*`。
    pub fn may_have_side_effect(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. } => !InlinedAccessorPurity::is_pure_load(node),
                SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::Await { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("call."),
                _ => false,
            })
    }

    /// 在 `expression` 及其经由局部定义能看到的子树里，找定义式（剥掉一元转换后）
    /// 恰好就是 `resolved` 这个节点的局部。
    fn holding_local(
        expression: &Arc<SemanticExpression>,
        resolved: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
        visited: &mut HashSet<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > MAX_DEPTH {
            return None;
        }

        for node in SemanticExpressionWalk::all(Some(expression)) {
            let SemanticExpressionKind::Local { id, .. } = &node.kind else {
                continue;
            };
            if !visited.insert(*id) {
                continue;
            }
            let Some(definition) = definitions.get(id) else {
                continue;
            };

            let mut current: Arc<SemanticExpression> = definition.clone();
            loop {
                if Arc::ptr_eq(&current, resolved) {
                    return Some(node.clone());
                }

                match &current.kind {
                    SemanticExpressionKind::Unary { operand, .. } => {
                        current = operand.clone();
                    }
                    _ => break,
                }
            }

            if let Some(nested) =
                Self::holding_local(definition, resolved, definitions, depth + 1, visited)
            {
                return Some(nested);
            }
        }

        None
    }
}
