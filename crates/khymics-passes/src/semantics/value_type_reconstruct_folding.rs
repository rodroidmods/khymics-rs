//! Port of `Khymics.Decompiler/Semantics/ValueTypeReconstructFolding.cs`.
//!
//! 把「default(T) 再按字段从同一颗 src 填回去」收成 `src`。
//! AAPCS64 用 x0/x1 返回 9–16 字节值类型时，clang 拆成 lane，折叠层先写成
//! `T tmp = default; tmp.a = src.a; tmp.b = src.b; return tmp;`。源码就是 `return src`。
//! 字段表对不上、只填了部分字段、或各字段来自不同接收者，就原样保留。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, IValueTypePartLookup};

#[derive(Clone, Debug)]
pub struct ValueTypeReconstructFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl ValueTypeReconstructFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

pub struct ValueTypeReconstructFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

struct CapturedLocal {
    local: Arc<SemanticExpression>,
    source: Arc<SemanticExpression>,
    drop_default: bool,
}

impl ValueTypeReconstructFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> ValueTypeReconstructFoldingResult {
        // C# `lookup is IValueTypePartLookup parts`：Rust 侧以双 trait 传入走 `apply_with_parts`；
        // 单参版本按同一适配器同时实现两 trait 委托。
        match lookup {
            Some(lookup) => Self::apply_with_parts(method, &PartsShim(lookup)),
            None => ValueTypeReconstructFoldingResult::new(method, 0),
        }
    }

    pub fn apply_with_parts(
        method: SemanticMethod,
        parts: &dyn IValueTypePartLookup,
    ) -> ValueTypeReconstructFoldingResult {
        let (replacements, captured_locals) = Self::collect_replacements(&method, parts);
        // `new S(src.a, src.b, ...)` covering every field of S is `src` as
        // well; it is rewritten in the same walk below.
        let constructions = Self::has_whole_construction(&method);
        if replacements.is_empty() && captured_locals.is_empty() && !constructions {
            return ValueTypeReconstructFoldingResult::new(method, 0);
        }
        let definitions = SemanticDefinitions::collect(&method);
        let context = method.method.declaring_type.clone();

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let folded = Cell::new(0i32);
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            let mut emitted_in_place: HashSet<i32> = HashSet::new();
            for statement in block.statements.iter() {
                if Self::is_reconstruction_assign(statement, &replacements) {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                // 被 lambda 捕获的局部不能整颗删掉再代进外层使用点：把逐字段写就地收成 `local = source`，保留变量定义。
                if let Some(in_place) = Self::try_rewrite_captured_reconstruction(
                    statement,
                    &captured_locals,
                    &mut emitted_in_place,
                ) {
                    folded.set(folded.get() + 1);
                    changed = true;
                    if let Some(in_place) = in_place {
                        statements.push(in_place);
                    }
                    continue;
                }

                let next = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression| {
                        if let Some(whole) = Self::try_whole_construction(
                            &expression,
                            &context,
                            parts,
                            &definitions,
                        ) {
                            folded.set(folded.get() + 1);
                            return whole;
                        }
                        Self::replace(expression, &replacements, &folded)
                    },
                    false,
                );
                changed |= next != *statement;
                statements.push(next);
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            ValueTypeReconstructFoldingResult::new(method, 0)
        } else {
            ValueTypeReconstructFoldingResult::new(
                SemanticReachability::keep_reachable(&method, &rewritten),
                folded.get(),
            )
        }
    }

    pub fn same_member_name(left: Option<&str>, right: Option<&str>) -> bool {
        let (Some(left), Some(right)) = (
            left.filter(|s| !s.is_empty()),
            right.filter(|s| !s.is_empty()),
        ) else {
            return false;
        };
        Self::member_stem(left).eq_ignore_ascii_case(&Self::member_stem(right))
    }

    fn member_stem(name: &str) -> String {
        let mut current = name;
        if let Some(rest) = current
            .strip_prefix("get_")
            .or_else(|| current.strip_prefix("set_"))
        {
            current = rest;
        }
        if let Some(rest) = current.strip_prefix("m_") {
            current = rest;
        } else if let Some(rest) = current.strip_prefix('_') {
            current = rest;
        }
        current.to_string()
    }

    fn collect_replacements(
        method: &SemanticMethod,
        parts: &dyn IValueTypePartLookup,
    ) -> (
        IndexMap<i32, Arc<SemanticExpression>>,
        HashMap<i32, CapturedLocal>,
    ) {
        let mut captured_locals: HashMap<i32, CapturedLocal> = HashMap::new();
        let mut captured: HashSet<i32> = HashSet::new();
        let mut defaults: HashMap<i32, (TypeKey, i32, Arc<SemanticExpression>)> = HashMap::new();
        let mut writes: HashMap<i32, Vec<(String, Arc<SemanticExpression>, i32)>> = HashMap::new();
        let mut other_writes: HashSet<i32> = HashSet::new();

        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if matches!(expr.kind, SemanticExpressionKind::Lambda { .. }) {
                        for local in SemanticExpressionWalk::all(Some(&expr)) {
                            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                                captured.insert(*id);
                            }
                        }
                    }
                }

                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };

                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    let default_type = if Self::is_default_value(value) {
                        match &value.ty {
                            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                            _ => match &target.ty {
                                TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                                _ => None,
                            },
                        }
                    } else {
                        None
                    };
                    if let Some(ty) = default_type {
                        defaults.insert(*id, (ty, block.id, target.clone()));
                        continue;
                    }
                    other_writes.insert(*id);
                    continue;
                }

                if let SemanticExpressionKind::Field {
                    key: field_key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &target.kind
                    && let SemanticExpressionKind::Local {
                        id: receiver_id, ..
                    } = &receiver.kind
                {
                    writes.entry(*receiver_id).or_default().push((
                        field_key.name.to_string(),
                        value.clone(),
                        block.id,
                    ));
                }
            }
        }

        let definitions = SemanticDefinitions::collect(method);
        let mut replacements: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for (id, (ty, default_block, target)) in &defaults {
            if other_writes.contains(id) {
                continue;
            }
            let Some(assigned) = writes.get(id) else {
                continue;
            };
            let assigned_pairs: Vec<(String, Arc<SemanticExpression>)> = assigned
                .iter()
                .map(|(name, source, _)| (name.clone(), source.clone()))
                .collect();
            if !Self::try_whole_copy(
                &assigned_pairs,
                ty,
                Some(&method.method.declaring_type),
                parts,
                &definitions,
            )
            .is_some()
            {
                continue;
            }
            let source = Self::try_whole_copy(
                &assigned_pairs,
                ty,
                Some(&method.method.declaring_type),
                parts,
                &definitions,
            )
            .unwrap();

            if captured.contains(id) {
                let mut write_blocks: Vec<i32> = Vec::new();
                for item in assigned {
                    if !write_blocks.contains(&item.2) {
                        write_blocks.push(item.2);
                    }
                }
                if write_blocks.len() == 1 {
                    captured_locals.insert(
                        *id,
                        CapturedLocal {
                            local: target.clone(),
                            source,
                            drop_default: write_blocks[0] == *default_block,
                        },
                    );
                }
                continue;
            }

            replacements.insert(*id, source);
        }

        (replacements, captured_locals)
    }

    fn try_rewrite_captured_reconstruction(
        statement: &SemanticStatement,
        captured_locals: &HashMap<i32, CapturedLocal>,
        emitted_in_place: &mut HashSet<i32>,
    ) -> Option<Option<SemanticStatement>> {
        let SemanticStatementKind::Assign { target, value: _ } = &statement.kind else {
            return None;
        };

        if let SemanticExpressionKind::Local { id, .. } = &target.kind
            && let Some(info) = captured_locals.get(id)
            && info.drop_default
        {
            return Some(None);
        }

        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &target.kind
            && let SemanticExpressionKind::Local {
                id: receiver_id, ..
            } = &receiver.kind
            && let Some(info) = captured_locals.get(receiver_id)
        {
            let replacement = if emitted_in_place.insert(*receiver_id) {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: info.local.clone(),
                        value: info.source.clone(),
                    },
                    evidence: statement.evidence.clone(),
                })
            } else {
                None
            };
            return Some(replacement);
        }

        None
    }

    fn try_whole_copy(
        assigned: &[(String, Arc<SemanticExpression>)],
        owner: &TypeKey,
        context: Option<&TypeKey>,
        parts: &dyn IValueTypePartLookup,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let required = Self::required_members(owner, context, parts);
        if required.is_empty() || assigned.len() < required.len() {
            return None;
        }

        let mut receiver: Option<Arc<SemanticExpression>> = None;
        let mut seen: HashSet<String> = HashSet::new();
        for (name, value) in assigned {
            let stem = Self::member_stem(name);
            let field_receiver = Self::try_source_member(value, name, definitions)?;
            if !required.iter().any(|r| r.eq_ignore_ascii_case(&stem))
                || !Self::holds_owner(&Self::element_of(&field_receiver, definitions).ty, owner)
            {
                return None;
            }

            match &receiver {
                None => receiver = Some(field_receiver),
                Some(existing) => {
                    if !Self::same_receiver(
                        &Self::element_of(existing, definitions),
                        &Self::element_of(&field_receiver, definitions),
                    ) {
                        return None;
                    }
                }
            }
            seen.insert(stem.to_ascii_lowercase());
        }

        if receiver.is_none() || seen.len() != required.len() {
            return None;
        }
        receiver
    }

    /// 字段是从同一种值类型的一颗值（或指向它的引用）上读的。只看成员名不够：闭包类的 `idfa` / `adTrackingEnabled`
    /// 与 `AdvertisingStatus` 的 `Idfa` / `AdTrackingEnabled` 只差大小写，按名字认成整颗拷贝就把闭包对象交给了 `SetResult`。
    fn holds_owner(ty: &TypeConstraint, owner: &TypeKey) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: held, .. } => TypeKey::same_definition(held, owner),
            TypeConstraint::ManagedByRef { ty: Some(held), .. } => {
                TypeKey::same_definition(held, owner)
            }
            _ => false,
        }
    }

    fn required_members(
        owner: &TypeKey,
        context: Option<&TypeKey>,
        parts: &dyn IValueTypePartLookup,
    ) -> HashSet<String> {
        let mut names: HashSet<String> = HashSet::new();
        for index in 0..32 {
            let Some(field) = parts.find_instance_field_by_layout_index(owner, index, context)
            else {
                break;
            };
            names.insert(Self::member_stem(&field.key.name).to_ascii_lowercase());
        }
        names
    }

    fn try_source_member(
        value: &Arc<SemanticExpression>,
        field_name: &str,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(value, definitions);
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(field_receiver),
            is_static: false,
        } = &current.kind
            && Self::same_member_name(Some(&key.name), Some(field_name))
        {
            return Some(field_receiver.clone());
        }

        if let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(call_receiver),
            arguments,
            ..
        } = &current.kind
            && arguments.is_empty()
        {
            let call_name = method
                .as_ref()
                .map(|m| m.name.clone())
                .unwrap_or_else(|| display_name.clone());
            if Self::same_member_name(Some(&call_name), Some(field_name)) {
                return Some(call_receiver.clone());
            }
        }

        None
    }

    fn is_reconstruction_assign(
        statement: &SemanticStatement,
        replacements: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => replacements.contains_key(id),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => {
                matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if replacements.contains_key(id))
            }
            _ => false,
        }
    }

    fn replace(
        expression: Arc<SemanticExpression>,
        replacements: &IndexMap<i32, Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(source) = replacements.get(id)
        {
            folded.set(folded.get() + 1);
            return source.clone();
        }
        expression
    }

    fn is_default_value(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if (name.as_ref() == "Default" || name.as_ref() == "Uninitialized") && arguments.is_empty()
        )
    }

    /// 元素整颗读进了局部（`load_result = a[i, j]`）：经它读的字段和直接读 `a[i, j].x` 的是同一颗。
    fn element_of(
        receiver: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && let Some(definition) = definitions.get(id)
            && matches!(definition.kind, SemanticExpressionKind::ArrayElement { .. })
        {
            return definition.clone();
        }
        receiver.clone()
    }

    fn same_receiver(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::ArrayElement {
                    array: left_array,
                    index: left_index,
                    second: left_second,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: right_array,
                    index: right_index,
                    second: right_second,
                    ..
                },
            ) => {
                Self::same_receiver(left_array, right_array)
                    && Self::same_receiver(left_index, right_index)
                    && match (left_second, right_second) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_receiver(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Local { id: left_id, .. },
                SemanticExpressionKind::Local { id: right_id, .. },
            ) => left_id == right_id,
            (
                SemanticExpressionKind::Field {
                    key: left_key,
                    receiver: left_receiver,
                    is_static: left_static,
                },
                SemanticExpressionKind::Field {
                    key: right_key,
                    receiver: right_receiver,
                    is_static: right_static,
                },
            ) => {
                left_key == right_key
                    && left_static == right_static
                    && match (left_receiver, right_receiver) {
                        (Some(a), Some(b)) => Self::same_receiver(a, b),
                        (None, None) => true,
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Parameter {
                    index: left_index, ..
                },
                SemanticExpressionKind::Parameter {
                    index: right_index, ..
                },
            ) => left_index == right_index,
            _ => false,
        }
    }

    /// Any statement holds `new S(...)` for a managed value type: the walk
    /// below may have work even when no reconstruction assignment exists.
    fn has_whole_construction(method: &SemanticMethod) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::NewObject { .. })
                    && matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
            })
    }

    /// `new S(src.a, src.b, ...)` where the arguments are exactly S's fields,
    /// each read from the same receiver: the construction is `src`.
    ///
    /// The arguments are matched to fields by name (not position), so a
    /// reordered constructor cannot be mistaken for a whole copy, and every
    /// field must be covered exactly once.
    fn try_whole_construction(
        expression: &Arc<SemanticExpression>,
        context: &TypeKey,
        parts: &dyn IValueTypePartLookup,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            collection_items,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !members.is_empty() || !collection_items.is_empty() {
            return None;
        }
        if !matches!(&expression.ty,
            TypeConstraint::ManagedValue { ty, .. } if TypeKey::same_definition(ty, object_type))
        {
            return None;
        }
        let required = Self::required_members(object_type, Some(context), parts);
        if required.is_empty() || required.len() != arguments.len() {
            return None;
        }

        let mut receiver: Option<Arc<SemanticExpression>> = None;
        let mut seen: HashSet<String> = HashSet::new();
        for argument in arguments.iter() {
            // `new V(v.value__)` for a single-field V is `v`: peel it before
            // asking which member this argument reads.
            let peeled =
                Self::peel_single_field_construction(argument, context, parts, definitions, 0);
            let effective = peeled.as_deref().unwrap_or(argument);
            let (name, field_receiver) = Self::source_member(effective, definitions)?;
            let stem = Self::member_stem(&name).to_ascii_lowercase();
            if !required.contains(&stem) || !seen.insert(stem) {
                return None;
            }
            if !Self::holds_owner(&field_receiver.ty, object_type) {
                return None;
            }
            match &receiver {
                None => receiver = Some(field_receiver),
                Some(existing) => {
                    if !Self::same_receiver_normalized(
                        existing,
                        &field_receiver,
                        definitions,
                        0,
                    ) {
                        return None;
                    }
                }
            }
        }
        if seen.len() != required.len() {
            return None;
        }
        receiver
    }

    /// `new V(v.soleField)` where V has exactly one instance field is `v`:
    /// the construction only re-wraps the field it was read from.
    fn peel_single_field_construction(
        value: &SemanticExpression,
        context: &TypeKey,
        parts: &dyn IValueTypePartLookup,
        definitions: &Definitions,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 4 {
            return None;
        }
        let mut current = value;
        let mut derefs = 0;
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            let Some(defined) = definitions.get(id) else {
                break;
            };
            current = defined;
            derefs += 1;
            if derefs > 8 {
                break;
            }
        }
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            collection_items,
            ..
        } = &current.kind
        else {
            return None;
        };
        if !members.is_empty() || !collection_items.is_empty() || arguments.len() != 1 {
            return None;
        }
        let field = parts.find_instance_field_by_layout_index(object_type, 0, Some(context))?;
        if parts
            .find_instance_field_by_layout_index(object_type, 1, Some(context))
            .is_some()
        {
            return None;
        }
        let (name, receiver) = Self::source_member(&arguments[0], definitions)?;
        if !Self::same_member_name(Some(&name), Some(&field.key.name))
            || !Self::holds_owner(&receiver.ty, object_type)
        {
            return None;
        }
        Some(
            Self::peel_single_field_construction(&receiver, context, parts, definitions, depth + 1)
                .unwrap_or(receiver),
        )
    }

    /// The member read by `value` (after local definitions): its name and the
    /// receiver it is read from.
    fn source_member(
        value: &SemanticExpression,
        definitions: &Definitions,
    ) -> Option<(String, Arc<SemanticExpression>)> {
        let mut current = value;
        let mut depth = 0;
        loop {
            depth += 1;
            if depth > 12 {
                break;
            }
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => match definitions.get(id) {
                    Some(defined) => current = defined,
                    None => break,
                },
                // A cast in front of a member read does not change which
                // member was read.
                SemanticExpressionKind::Unary { operator, operand }
                    if operator.as_ref() == "cast" =>
                {
                    current = operand;
                }
                _ => break,
            }
        }
        match &current.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => Some((key.name.to_string(), receiver.clone())),
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver: Some(receiver),
                arguments,
                ..
            } if arguments.is_empty() => {
                let name = method
                    .as_ref()
                    .map(|method| method.name.clone())
                    .unwrap_or_else(|| display_name.clone());
                Some((name.to_string(), receiver.clone()))
            }
            _ => None,
        }
    }

    /// Follow local definitions and drop redundant casts so two spellings of
    /// the same receiver (`load_result` vs the accessor chain it was loaded
    /// from, `cast(t)` vs `t`) compare equal.
    fn normalize_receiver(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        depth: i32,
    ) -> Arc<SemanticExpression> {
        if depth > 8 {
            return expression.clone();
        }
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "cast" =>
            {
                Self::normalize_receiver(operand, definitions, depth + 1)
            }
            SemanticExpressionKind::Local { id, .. } => match definitions.get(id) {
                Some(defined) => Self::normalize_receiver(defined, definitions, depth + 1),
                None => expression.clone(),
            },
            _ => expression.clone(),
        }
    }

    fn same_receiver_normalized(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
        depth: i32,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        let left = Self::normalize_receiver(left, definitions, depth);
        let right = Self::normalize_receiver(right, definitions, depth);
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    is_static: sa,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    is_static: sb,
                },
            ) => {
                ka.name == kb.name
                    && sa == sb
                    && match (ra, rb) {
                        (Some(a), Some(b)) => {
                            Self::same_receiver_normalized(a, b, definitions, depth + 1)
                        }
                        (None, None) => true,
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Call {
                    display_name: a,
                    receiver: ra,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: b,
                    receiver: rb,
                    arguments: ab,
                    ..
                },
            ) => {
                a == b
                    && aa.is_empty()
                    && ab.is_empty()
                    && match (ra, rb) {
                        (Some(a), Some(b)) => {
                            Self::same_receiver_normalized(a, b, definitions, depth + 1)
                        }
                        (None, None) => true,
                        _ => false,
                    }
            }
            _ => false,
        }
    }
}

/// 同一适配器同时实现两 trait 时的委托（C# `lookup is IValueTypePartLookup` 在 Rust 侧的承担）。
#[allow(dead_code)]
struct PartsShim<'a>(&'a dyn IInstanceFieldLookup);

impl IValueTypePartLookup for PartsShim<'_> {
    fn find_instance_field_by_layout_index(
        &self,
        owner: &TypeKey,
        index: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<super::semantic_resolvers::InstanceFieldBinding> {
        // IInstanceFieldLookup 无布局序号入口；按 C# 适配器实现同源——委托到字段表顺序无法得时返回空，
        // 调用方应走 `apply_with_parts` 传入真正的部件表适配器。
        let _ = (owner, index, context_declaring_type);
        None
    }
}
