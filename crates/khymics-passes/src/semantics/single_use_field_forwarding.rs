//! Port of `Khymics.Decompiler/Semantics/SingleUseFieldForwarding.cs` (667 lines).
//!
//! 把「值类型局部上只读一次的字段 / 纯 getter 投影」代回使用点。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ByRefDirection, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_reachability::SemanticReachability;
use super::semantic_substitution::SemanticSubstitution;

#[derive(Debug)]
pub struct SingleUseFieldForwardingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct SingleUseFieldForwarding;

impl SingleUseFieldForwarding {
    pub fn apply(method: SemanticMethod) -> SingleUseFieldForwardingResult {
        let forwards = Self::collect(&method);
        if forwards.is_empty() {
            return SingleUseFieldForwardingResult { method, folded: 0 };
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && forwards.contains_key(id)
                {
                    folded += 1;
                    changed = true;
                    continue;
                }
                let next = Self::rewrite(statement, &forwards);
                changed |= next != *statement;
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 && rewritten.is_empty() {
            SingleUseFieldForwardingResult { method, folded: 0 }
        } else {
            SingleUseFieldForwardingResult {
                method: if rewritten.is_empty() {
                    method
                } else {
                    SemanticReachability::keep_reachable(&method, &rewritten)
                },
                folded,
            }
        }
    }

    fn collect(method: &SemanticMethod) -> HashMap<i32, Arc<SemanticExpression>> {
        let mut defs: HashMap<i32, i32> = HashMap::new();
        let mut values: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut defined_at: HashMap<i32, (i32, i32)> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                *defs.entry(*id).or_default() += 1;
                values.insert(*id, value.clone());
                defined_at.insert(*id, (block.id, index as i32));
            }
        }

        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        let mut by_ref_arguments: HashSet<i32> = HashSet::new();
        let mut mutated_locals: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            SemanticSubstitution::count_uses_statement(statement, &mut uses);
            Self::collect_in_place_mutated_locals(statement, &mut mutated_locals);
            for root in SemanticExpressionWalk::roots(statement) {
                by_ref_arguments.extend(Self::by_ref_passed_locals(&root, false));
            }
        }

        let mutations = Mutations::new(method);
        let mut forwards: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (id, value) in &values {
            if defs.get(id).copied().unwrap_or(0) != 1
                || uses.get(id).copied().unwrap_or(0) != 1
                || by_ref_arguments.contains(id)
                || mutated_locals.contains(id)
                || !Self::is_stable_projection(value, &defs)
                || mutations.between(*id, value, defined_at[id])
            {
                continue;
            }
            forwards.insert(*id, value.clone());
        }

        Self::drop_cycles(&mut forwards);
        forwards
    }

    /// 收集一切被原地改写或取址的局部。
    fn collect_in_place_mutated_locals(statement: &SemanticStatement, mutated: &mut HashSet<i32>) {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Field { .. })
            && let Some((false, local_id)) = Self::root_key(target)
        {
            mutated.insert(local_id);
        } else if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            for argument in arguments.iter() {
                for node in SemanticExpressionWalk::all(Some(&Arc::new(argument.clone()))) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        mutated.insert(*id);
                    }
                }
            }
        }

        for root in SemanticExpressionWalk::roots(statement) {
            for node in SemanticExpressionWalk::all(Some(&root)) {
                match &node.kind {
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(Self::root_key(target), Some((false, _))) =>
                    {
                        if let Some((false, addr_local)) = Self::root_key(target) {
                            mutated.insert(addr_local);
                        }
                    }
                    SemanticExpressionKind::Call {
                        receiver: Some(receiver),
                        ..
                    } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                        && !Self::is_pure_getter(&node)
                        && matches!(Self::root_key(receiver), Some((false, _))) =>
                    {
                        if let Some((false, recv_local)) = Self::root_key(receiver) {
                            mutated.insert(recv_local);
                        }
                    }
                    SemanticExpressionKind::Call {
                        structure_return: Some(sret),
                        ..
                    } => {
                        if let Some((false, sret_local)) = Self::root_key(sret) {
                            mutated.insert(sret_local);
                        }
                    }
                    SemanticExpressionKind::Lambda { .. } => {
                        for inner in node.body_statements() {
                            Self::collect_in_place_mutated_locals(inner, mutated);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// 转发值里提到别的被转发局部时要接着展开；成环的局部都不转发。
    fn drop_cycles(forwards: &mut HashMap<i32, Arc<SemanticExpression>>) {
        fn visit(
            id: i32,
            path: &mut Vec<i32>,
            state: &mut HashMap<i32, bool>,
            cyclic: &mut HashSet<i32>,
            forwards: &HashMap<i32, Arc<SemanticExpression>>,
        ) {
            if let Some(done) = state.get(&id) {
                if !done {
                    let start = path.iter().position(|item| *item == id).unwrap_or(0);
                    cyclic.extend(path[start..].iter().copied());
                }
                return;
            }
            state.insert(id, false);
            path.push(id);
            if let Some(value) = forwards.get(&id) {
                for mentioned in SemanticExpressionWalk::all(Some(value)) {
                    if let SemanticExpressionKind::Local {
                        id: mentioned_id, ..
                    } = &mentioned.kind
                        && forwards.contains_key(mentioned_id)
                    {
                        visit(*mentioned_id, path, state, cyclic, forwards);
                    }
                }
            }
            path.pop();
            state.insert(id, true);
        }

        let mut state: HashMap<i32, bool> = HashMap::new();
        let mut cyclic: HashSet<i32> = HashSet::new();
        let ids: Vec<i32> = forwards.keys().copied().collect();
        for id in ids {
            visit(id, &mut Vec::new(), &mut state, &mut cyclic, forwards);
        }
        for id in cyclic {
            forwards.remove(&id);
        }
    }

    fn is_stable_projection(expression: &SemanticExpression, defs: &HashMap<i32, i32>) -> bool {
        let Some(root) = Self::try_root(expression) else {
            return false;
        };
        if !Self::is_stable_value(&root.ty) {
            return false;
        }
        match &root.kind {
            SemanticExpressionKind::Local { id, .. } => defs.get(id).copied().unwrap_or(0) <= 1,
            _ => true,
        }
    }

    /// 字段链的根局部 / 形参：(是否形参, id)。
    fn root_key(expression: &SemanticExpression) -> Option<(bool, i32)> {
        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::root_key(receiver),
            SemanticExpressionKind::Local { id, .. } => Some((false, *id)),
            SemanticExpressionKind::Parameter { index, .. } => Some((true, *index)),
            _ => None,
        }
    }

    /// 字段链的根；静态具名常量值类型也算（见 IsNamedConstantOfItsType）。
    fn try_root(expression: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => {
                    current = (**receiver).clone();
                }
                SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } if Self::is_pure_getter(&current) => {
                    current = (**receiver).clone();
                }
                SemanticExpressionKind::Call { receiver: None, .. }
                    if Self::is_pure_getter(&current) =>
                {
                    return if Self::is_named_constant_of_its_type(&current) {
                        Some(current)
                    } else {
                        None
                    };
                }
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                    return Some(current);
                }
                _ => return None,
            }
        }
    }

    /// 静态 getter 返回的正是声明它的值类型（具名常量）；DateTime 类随时间变，不算。
    fn is_named_constant_of_its_type(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call { method, .. } = &call.kind else {
            return false;
        };
        let Some(method) = method else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: returned, .. } = &call.ty else {
            return false;
        };
        let owner = &method.declaring_type;
        TypeKey::same_definition(owner, returned)
            && !(owner.namespace.as_ref() == "System"
                && matches!(owner.name.as_ref(), "DateTime" | "DateTimeOffset"))
    }

    fn is_pure_getter(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            inlined_accessor,
            ..
        } = &call.kind
        else {
            return false;
        };
        if *inlined_accessor == InlinedAccessorKind::Getter {
            return true;
        }
        if !arguments.is_empty() {
            return false;
        }
        if !Self::starts_with_get(display_name)
            && !method
                .as_ref()
                .is_some_and(|m| Self::starts_with_get(&m.name))
        {
            return false;
        }
        if matches!(
            receiver.as_deref().map(|r| &r.ty),
            Some(TypeConstraint::ManagedValue { .. })
        ) {
            return true;
        }
        let Some(owner) = method.as_ref().map(|m| &m.declaring_type) else {
            return false;
        };
        matches!(
            owner.namespace.as_ref(),
            "UnityEngine"
                | "UnityEngine.UI"
                | "System"
                | "System.Numerics"
                | "System.Collections.Generic"
        ) && (matches!(
            owner.name.as_ref(),
            "Vector2"
                | "Vector3"
                | "Vector4"
                | "Vector2Int"
                | "Vector3Int"
                | "Quaternion"
                | "Color"
                | "Color32"
                | "Rect"
                | "RectInt"
                | "Bounds"
                | "BoundsInt"
                | "Matrix4x4"
                | "Ray"
                | "Ray2D"
                | "Plane"
                | "Transform"
                | "RectTransform"
                | "Component"
                | "GameObject"
                | "String"
                | "Array"
                | "TimeSpan"
                | "DateTime"
        ) || owner.name.starts_with("List`")
            || owner.name.starts_with("Nullable`")
            || owner.name.starts_with("KeyValuePair`")
            || owner.name.starts_with("ValueTuple`"))
    }

    fn starts_with_get(name: &str) -> bool {
        name.starts_with("get_")
    }

    fn by_ref_passed_locals(
        expression: &SemanticExpression,
        include_unknown_signature_value_types: bool,
    ) -> Vec<i32> {
        let mut result = Vec::new();
        for item in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
            match &item.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (index, argument) in arguments.iter().enumerate() {
                        let SemanticExpressionKind::Local { id, .. } = &argument.kind else {
                            continue;
                        };
                        let has_param =
                            !parameter_types.is_empty() && index < parameter_types.len();
                        if has_param {
                            if matches!(
                                &parameter_types[index],
                                TypeConstraint::ManagedByRef { direction, .. } if *direction != ByRefDirection::In
                            ) {
                                result.push(*id);
                            }
                        } else if matches!(argument.ty, TypeConstraint::ManagedByRef { .. })
                            || include_unknown_signature_value_types
                                && matches!(
                                    argument.ty,
                                    TypeConstraint::ManagedValue { .. }
                                        | TypeConstraint::Unknown { .. }
                                        | TypeConstraint::NativePointer { .. }
                                )
                        {
                            result.push(*id);
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (index, argument) in arguments.iter().enumerate() {
                        let SemanticExpressionKind::Local { id, .. } = &argument.kind else {
                            continue;
                        };
                        let has_param =
                            !parameter_types.is_empty() && index < parameter_types.len();
                        if has_param {
                            if matches!(
                                &parameter_types[index],
                                TypeConstraint::ManagedByRef { direction, .. } if *direction != ByRefDirection::In
                            ) {
                                result.push(*id);
                            }
                        } else if matches!(argument.ty, TypeConstraint::ManagedByRef { .. })
                            || include_unknown_signature_value_types
                                && matches!(
                                    argument.ty,
                                    TypeConstraint::ManagedValue { .. }
                                        | TypeConstraint::Unknown { .. }
                                        | TypeConstraint::NativePointer { .. }
                                )
                        {
                            result.push(*id);
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.starts_with("call.") => {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                            result.push(*id);
                        }
                    }
                }
                _ => {}
            }
        }
        result
    }

    fn is_stable_value(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
        )
    }

    /// 被转发的局部换成它的投影（含链上单用投影的同一趟展开）。
    fn rewrite(
        statement: &SemanticStatement,
        forwards: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> SemanticStatement {
        let mentions = SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if forwards.contains_key(id))
            });
        if !mentions {
            return statement.clone();
        }
        SemanticExpressionMap::map_reads_without_written(statement, &|expression| {
            Self::replace(expression, forwards)
        })
    }

    fn replace(
        expression: Arc<SemanticExpression>,
        forwards: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(replacement) = forwards.get(id)
        {
            let replacement = replacement.clone();
            return SemanticExpressionMap::map(replacement, &|inner: Arc<SemanticExpression>| {
                Self::replace(inner, forwards)
            });
        }
        expression
    }
}

/// 原地改值类型根的地方：定义到使用之间的路上会不会改到它的根。
struct Mutations<'a> {
    method: &'a SemanticMethod,
    sites: HashMap<(bool, i32), Vec<(i32, i32)>>,
    anytime: HashSet<(bool, i32)>,
    opaque: bool,
    previous: RefCell<Option<HashMap<(i32, i32), Vec<(i32, i32)>>>>,
}

impl<'a> Mutations<'a> {
    fn new(method: &'a SemanticMethod) -> Self {
        let mut sites: HashMap<(bool, i32), Vec<(i32, i32)>> = HashMap::new();
        let mut anytime: HashSet<(bool, i32)> = HashSet::new();
        let mut opaque = false;
        let add = |sites: &mut HashMap<(bool, i32), Vec<(i32, i32)>>,
                   key: (bool, i32),
                   site: (i32, i32)| {
            sites.entry(key).or_default().push(site);
        };
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let site = (block.id, index as i32);
                opaque |= matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. });
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && !matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && let Some(stored) = SingleUseFieldForwarding::root_key(target)
                {
                    add(&mut sites, stored, site);
                } else if let SemanticStatementKind::StoreIntrinsic { arguments, .. } =
                    &statement.kind
                {
                    for argument in arguments.iter() {
                        for node in SemanticExpressionWalk::all(Some(&Arc::new(argument.clone()))) {
                            if let Some(stored_key) = SingleUseFieldForwarding::root_key(&node) {
                                add(&mut sites, stored_key, site);
                            }
                        }
                    }
                }

                for root in SemanticExpressionWalk::roots(statement) {
                    for node in SemanticExpressionWalk::all(Some(&root)) {
                        match &node.kind {
                            SemanticExpressionKind::AddressOf { target }
                                if SingleUseFieldForwarding::root_key(target).is_some() =>
                            {
                                add(
                                    &mut sites,
                                    SingleUseFieldForwarding::root_key(target).unwrap(),
                                    site,
                                );
                            }
                            SemanticExpressionKind::Call {
                                receiver: Some(receiver),
                                ..
                            } if !SingleUseFieldForwarding::is_pure_getter(&node)
                                && SingleUseFieldForwarding::root_key(receiver).is_some() =>
                            {
                                add(
                                    &mut sites,
                                    SingleUseFieldForwarding::root_key(receiver).unwrap(),
                                    site,
                                );
                            }
                            SemanticExpressionKind::Lambda { .. } => {
                                for inner in node.body_statements() {
                                    let mut collect_inner = |key: (bool, i32)| {
                                        anytime.insert(key);
                                    };
                                    if let SemanticStatementKind::Assign { target, .. } =
                                        &inner.kind
                                        && let Some(written) =
                                            SingleUseFieldForwarding::root_key(target)
                                    {
                                        collect_inner(written);
                                    } else if let SemanticStatementKind::StoreIntrinsic {
                                        arguments,
                                        ..
                                    } = &inner.kind
                                    {
                                        for argument in arguments.iter() {
                                            for inner_node in SemanticExpressionWalk::all(Some(
                                                &Arc::new(argument.clone()),
                                            )) {
                                                if let Some(written_store) =
                                                    SingleUseFieldForwarding::root_key(&inner_node)
                                                {
                                                    collect_inner(written_store);
                                                }
                                            }
                                        }
                                    }
                                    for inner_root in SemanticExpressionWalk::roots(inner) {
                                        for inner_node in
                                            SemanticExpressionWalk::all(Some(&inner_root))
                                        {
                                            match &inner_node.kind {
                                                SemanticExpressionKind::AddressOf { target }
                                                    if SingleUseFieldForwarding::root_key(
                                                        target,
                                                    )
                                                    .is_some() =>
                                                {
                                                    collect_inner(
                                                        SingleUseFieldForwarding::root_key(target)
                                                            .unwrap(),
                                                    );
                                                }
                                                SemanticExpressionKind::Call {
                                                    receiver: Some(inner_recv),
                                                    ..
                                                } if !SingleUseFieldForwarding::is_pure_getter(
                                                    &inner_node,
                                                ) && SingleUseFieldForwarding::root_key(
                                                    inner_recv,
                                                )
                                                .is_some() =>
                                                {
                                                    collect_inner(
                                                        SingleUseFieldForwarding::root_key(
                                                            inner_recv,
                                                        )
                                                        .unwrap(),
                                                    );
                                                }
                                                _ => {}
                                            }
                                        }
                                        for by_ref_id in
                                            SingleUseFieldForwarding::by_ref_passed_locals(
                                                &inner_root,
                                                true,
                                            )
                                        {
                                            collect_inner((false, by_ref_id));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    for id in SingleUseFieldForwarding::by_ref_passed_locals(&root, true) {
                        add(&mut sites, (false, id), site);
                    }
                }
            }
        }

        Self {
            method,
            sites,
            anytime,
            opaque,
            previous: RefCell::new(None),
        }
    }

    /// 把 `id` 的定义 `value` 挪到唯一使用点，路上会不会改到它的根。
    fn between(&self, id: i32, value: &SemanticExpression, definition: (i32, i32)) -> bool {
        let Some(root) = SingleUseFieldForwarding::try_root(value) else {
            return false;
        };
        let Some(key) = SingleUseFieldForwarding::root_key(&root) else {
            return false;
        };
        if self.anytime.contains(&key) {
            return true;
        }
        let Some(sites) = self.sites.get(&key) else {
            return false;
        };
        let Some((use_point, in_lambda)) = self.use_of(id) else {
            return true;
        };
        if in_lambda || self.opaque {
            return true;
        }
        if sites.contains(&use_point) {
            return true;
        }

        // 唯一的定义支配唯一的使用：从使用往回走、走到定义就停。
        let previous = self.previous();
        let mut seen: HashSet<(i32, i32)> = HashSet::new();
        let mut pending: Vec<(i32, i32)> = previous.get(&use_point).cloned().unwrap_or_default();
        while let Some(point) = pending.pop() {
            if point == definition || !seen.insert(point) {
                continue;
            }
            if sites.contains(&point) {
                return true;
            }
            pending.extend(previous.get(&point).cloned().unwrap_or_default());
        }
        false
    }

    fn use_of(&self, id: i32) -> Option<((i32, i32), bool)> {
        for block in self.method.blocks.iter() {
            for (index, statement) in block.statements.iter().enumerate() {
                let is_definition = matches!(
                    &statement.kind,
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: t, .. } if *t == id)
                );
                if is_definition {
                    continue;
                }
                let mentioned = SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id: l, .. } if *l == id)
                    });
                if !mentioned {
                    continue;
                }
                let in_lambda = SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|node| {
                        matches!(node.kind, SemanticExpressionKind::Lambda { .. })
                            && node.body_statements().iter().any(|inner| {
                                SemanticExpressionWalk::all_statement(inner).iter().any(|n| {
                                    matches!(&n.kind, SemanticExpressionKind::Local { id: l, .. } if *l == id)
                                })
                            })
                    });
                return Some(((block.id, index as i32), in_lambda));
            }
        }
        None
    }

    /// 每一句的前驱句：块内顺次，块尾接后继块第一句，异常后继接处理块第一句。
    fn previous(&self) -> HashMap<(i32, i32), Vec<(i32, i32)>> {
        if let Some(known) = self.previous.borrow().as_ref() {
            return known.clone();
        }
        let mut previous: HashMap<(i32, i32), Vec<(i32, i32)>> = HashMap::new();
        for block in &self.method.blocks {
            for index in 0..block.statements.len() {
                let next_points: Vec<(i32, i32)> = if index + 1 < block.statements.len() {
                    vec![(block.id, index as i32 + 1)]
                } else {
                    SemanticReachability::statement_successors(block)
                        .into_iter()
                        .map(|target| (target, 0))
                        .collect()
                };
                for point in next_points.into_iter().chain(
                    block
                        .exception_successors
                        .iter()
                        .map(|handler| (*handler, 0)),
                ) {
                    previous
                        .entry(point)
                        .or_default()
                        .push((block.id, index as i32));
                }
            }
        }
        *self.previous.borrow_mut() = Some(previous.clone());
        previous
    }
}
