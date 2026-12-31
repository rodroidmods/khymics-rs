//! Port of `Khymics.Decompiler/Semantics/StaticStorageFolding.cs` (528 lines).
//!
//! 静态存储基址（`klass->static_fields`）与字串字面量槽解引用的折叠。
//! 将 `load.unknown(typeof(T), static_fields)` 在值位置收成 0 号静态字段、在
//! `this`/`ref` 位置按常量偏移收成第 k 号静态字段，同时保护所有被用作读/写/
//! 地址运算基址的静态存储指针。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::instance_offset_fields::InstanceOffsetFields;
use super::runtime_structure_queries::RuntimeStructureQueries;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, IStaticFieldLookup};
use super::unknown_store_folding::UnknownStoreFolding;
use super::writeback_folding::{ADDRESS_WRITEBACK, STORE_WRITEBACK};

/// 静态存储折叠趟（C# `StaticStorageFolding`）。
pub struct StaticStorageFolding;

/// `System.String` 的引用类型（带指定证据）。
fn string_type(evidence: khymics_core::evidence::EvidenceSet) -> TypeConstraint {
    TypeConstraint::ManagedReference {
        ty: Some(TypeKey::new("System.Private.CoreLib", "System", "String")),
        evidence,
    }
}

/// 是不是字面量字符串常量（`Constant { Value: string, Type: System.String }`）。
fn is_string_constant(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return false;
    };
    matches!(value, ConstValue::Str(_))
        && matches!(
            &expression.ty,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.name.as_ref() == "String" && key.namespace.as_ref() == "System"
        )
}

impl StaticStorageFolding {
    /// 字串字面量的 usage 槽经 GOT 取地址时，降级已把"槽地址"直接写成了字串常量；
    /// 紧跟的 `ldr x1, [x8]`（读槽内容）就成了 `load.unknown(x8)`。两条路各取一个
    /// 字面量再在汇合点统一读时，所有定义都是字串常量的局部，读它就是它自己。
    /// C# `FoldStringSlotDerefs` (StaticStorageFolding.cs:20-129)。
    pub fn fold_string_slot_derefs(method: &SemanticMethod, folded: &mut i32) -> SemanticMethod {
        let mut string_locals: HashMap<i32, bool> = HashMap::new();
        let mut has_inline_string_load = false;
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                let is_string = is_string_constant(value);
                let entry = string_locals.entry(*id).or_insert(is_string);
                *entry = *entry && is_string;
            }

            if !has_inline_string_load {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && name.as_ref() == "load.unknown"
                        && arguments.first().is_some_and(is_string_constant)
                    {
                        has_inline_string_load = true;
                        break;
                    }
                }
            }
        }

        if !string_locals.values().any(|v| *v) && !has_inline_string_load {
            return method.clone();
        }

        let count = std::cell::Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let next = SemanticExpressionRewrite::statement(
                    &statements[index],
                    &|expression: Arc<SemanticExpression>| {
                        Self::rewrite_string_slot(&expression, &string_locals, &count)
                    },
                    false,
                );
                if next == statements[index] {
                    continue;
                }
                let next = if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(value.kind, SemanticExpressionKind::Local { .. })
                {
                    let new_target = Arc::new(SemanticExpression {
                        kind: target.kind.clone(),
                        ty: string_type(target.evidence.clone()),
                        evidence: target.evidence.clone(),
                    });
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: new_target,
                            value: value.clone(),
                        },
                        evidence: next.evidence.clone(),
                    }
                } else {
                    next
                };
                statements[index] = next;
                changed = true;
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

        *folded += count.get();
        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn rewrite_string_slot(
        expression: &Arc<SemanticExpression>,
        string_locals: &HashMap<i32, bool>,
        count: &std::cell::Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() {
            return expression.clone();
        }

        // 字面量直接当基址：读槽内容就是字面量本身。
        if is_string_constant(&arguments[0])
            && arguments.len() <= 2
            && (arguments.len() == 1 || SemanticConstants::try_int64(&arguments[1]) == Some(0))
        {
            count.set(count.get() + 1);
            return Arc::new(arguments[0].clone());
        }

        let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
            return expression.clone();
        };
        if arguments.len() > 2
            || string_locals.get(id).copied() != Some(true)
            || (arguments.len() == 2 && SemanticConstants::try_int64(&arguments[1]) != Some(0))
        {
            return expression.clone();
        }

        count.set(count.get() + 1);
        Arc::new(SemanticExpression {
            kind: arguments[0].kind.clone(),
            ty: string_type(expression.evidence.clone()),
            evidence: arguments[0].evidence.clone(),
        })
    }

    /// `load.unknown(typeof(T), static_fields)` 当值用：源码是 T 的 0 号静态字段
    /// （`string.Empty`、`Vector3.zero`）。位移来自画像。这个指针若还被
    /// `load.*(p, N)` / `load.compound(p, N)` 当基址，不能收——N 是
    /// static_fields 内偏移。
    /// C# `FoldBareStaticStorageValues` (136-244)。
    ///
    /// NOTE(port): C# 签名是单个 `IInstanceFieldLookup?` 并以 `is IStaticFieldLookup`
    /// 向下转型取静态面；Rust trait 对象无法向下转型，故拆成两个形参
    /// （`lookup` + `statics`），调用方把同一适配器的两个面分开传（与
    /// `unknown_load_folding` 的既有口径一致）。任一为 None 即不动方法。
    pub fn fold_bare_static_storage_values(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        statics: Option<&dyn IStaticFieldLookup>,
        folded: &mut i32,
    ) -> SemanticMethod {
        let (Some(lookup), Some(statics)) = (lookup, statics) else {
            return method.clone();
        };
        let Some(static_fields) = statics.static_fields_displacement() else {
            return method.clone();
        };

        let definitions = SemanticDefinitions::collect(method);
        let address_definitions: std::cell::RefCell<
            Option<IndexMap<i32, Arc<SemanticExpression>>>,
        > = std::cell::RefCell::new(None);
        let (bases, blocked_owners) =
            Self::collect_static_storage_guards(method, &definitions, static_fields);
        let context = &method.method.declaring_type;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let added = std::cell::Cell::new(0i32);
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                // 保护：给基址局部赋值的那句不动。
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && bases.contains(id)
                {
                    statements.push(statement.clone());
                    continue;
                }

                // 值类型方法的 this / 按 ref 交出的实参是 k 号静态字段的地址
                // `ptr + k`：先于裸值折叠处理。
                let receivers = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::rewrite_call_receivers(
                            &expression,
                            &definitions,
                            &address_definitions,
                            method,
                            lookup,
                            statics,
                            static_fields,
                            context,
                            &added,
                        )
                    },
                    false,
                );
                let address_operands = Self::address_operands(&receivers);
                let next = SemanticExpressionRewrite::statement(
                    &receivers,
                    &|expression: Arc<SemanticExpression>| {
                        // NOTE(port): C# 按引用相等认地址操作数；Rust 改写时拿到的是
                        // 遍历中重建的 Arc，身份不可靠，按结构相等认（与本仓既有口径一致）。
                        if address_operands
                            .iter()
                            .any(|operand| **operand == *expression)
                        {
                            return expression;
                        }
                        match Self::try_bare_static_storage_value(
                            &expression,
                            &definitions,
                            lookup,
                            statics,
                            static_fields,
                            &blocked_owners,
                            Some(context),
                            0,
                        ) {
                            Some(field) => {
                                added.set(added.get() + 1);
                                field
                            }
                            None => expression,
                        }
                    },
                    false,
                );
                if next != *statement {
                    changed = true;
                }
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

        *folded += added.get();
        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    /// Call 的 receiver 与 by-ref 实参收成静态字段（C# 169-201 的内联 lambda）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_call_receivers(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        address_definitions: &std::cell::RefCell<Option<IndexMap<i32, Arc<SemanticExpression>>>>,
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        statics: &dyn IStaticFieldLookup,
        static_fields: i64,
        context: &TypeKey,
        added: &std::cell::Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            parameter_types,
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };

        let new_receiver = receiver.as_ref().and_then(|address| {
            Self::try_displaced_static_storage_value(
                address,
                definitions,
                lookup,
                statics,
                static_fields,
                Some(context),
            )
        });
        let mut new_arguments: Option<Arc<[SemanticExpression]>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            if index < parameter_types.len()
                && matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
            {
                let mut by_ref_defs = address_definitions.borrow_mut();
                let by_ref_defs =
                    by_ref_defs.get_or_insert_with(|| Self::pointer_single_assignments(method));
                if let Some(by_ref) = Self::try_displaced_static_storage_value(
                    &Arc::new(argument.clone()),
                    by_ref_defs,
                    lookup,
                    statics,
                    static_fields,
                    Some(context),
                ) {
                    let current = new_arguments
                        .get_or_insert_with(|| arguments.clone())
                        .to_vec();
                    let mut current = current;
                    current[index] = (*by_ref).clone();
                    new_arguments = Some(Arc::from(current));
                }
            }
        }

        if new_receiver.is_none() && new_arguments.is_none() {
            return expression.clone();
        }

        added.set(added.get() + 1);
        let mut kind = expression.kind.clone();
        if let SemanticExpressionKind::Call {
            receiver: kind_receiver,
            arguments: kind_arguments,
            ..
        } = &mut kind
        {
            if let Some(new_receiver) = new_receiver {
                *kind_receiver = Some(new_receiver);
            }
            if let Some(new_arguments) = new_arguments {
                *kind_arguments = new_arguments;
            }
        }
        Arc::new(SemanticExpression {
            kind,
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn pointer_single_assignments(
        method: &SemanticMethod,
    ) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        let mut singles: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            *counts.entry(*id).or_default() += 1;
            singles.insert(*id, value.clone());
        }
        let mut assigned: IndexMap<i32, Arc<SemanticExpression>> = singles
            .into_iter()
            .filter(|(id, value)| {
                counts.get(id).copied().unwrap_or(0) == 1
                    && (matches!(
                        &value.kind,
                        SemanticExpressionKind::Binary { operator, .. }
                            if operator.as_ref() == "+" || operator.as_ref() == "-"
                    ) || matches!(
                        &value.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if matches!(name.as_ref(), "ptr.add" | STORE_WRITEBACK | ADDRESS_WRITEBACK)
                    ))
            })
            .collect();
        for (id, value) in SemanticDefinitions::collect(method) {
            assigned.entry(id).or_insert(value);
        }
        assigned
    }

    /// 这一句里当地址用的表达式节点：读的基址、写的基址，以及地址运算里加上
    /// 非零位移的那一个。C# `AddressOperands` (269-312)。
    fn address_operands(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        let mut operands: Vec<Arc<SemanticExpression>> = Vec::new();
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && RuntimeStructureQueries::is_load(name)
                && let Some(address) = arguments.first()
            {
                operands.push(Arc::new(address.clone()));
            }

            if let Some((left, right)) = Self::address_pair(&expression) {
                if let Some(offset) = RuntimeStructureQueries::try_constant(&right)
                    && offset != 0
                {
                    operands.push(left.clone());
                }
                if let Some(offset) = RuntimeStructureQueries::try_constant(&left)
                    && offset != 0
                {
                    operands.push(right);
                }
            }
        }

        // NOTE(port): C# 用 `store.KnownAddressStart ?? (args >= 2 ? 1 : -1)`；
        // Rust 的 StoreIntrinsic 无此字段，按无已知起点走回退分支。
        if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            let start = if arguments.len() >= 2 { 1 } else { -1 };
            if start >= 0 && (start as usize) < arguments.len() {
                operands.push(Arc::new(arguments[start as usize].clone()));
            }
        }

        operands
    }

    /// 地址二元运算的 (left, right)：`+`/`-` 二元式或 writeback/ptr.add 内联。
    fn address_pair(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" || operator.as_ref() == "-" => {
                Some((left.clone(), right.clone()))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                STORE_WRITEBACK | ADDRESS_WRITEBACK | "ptr.add"
            ) && arguments.len() == 2 =>
            {
                Some((
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                ))
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_bare_static_storage_value(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        statics: &dyn IStaticFieldLookup,
        static_fields: i64,
        blocked_owners: &HashSet<TypeKey>,
        context: Option<&TypeKey>,
        field_offset: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown"
            || arguments.len() < 2
            || RuntimeStructureQueries::try_constant(&arguments[1]) != Some(static_fields)
            || !RuntimeStructureQueries::is_type_info_operand(&arguments[0], definitions)
        {
            return None;
        }
        let owner = RuntimeStructureQueries::type_info_owner(&arguments[0], definitions)?;
        if blocked_owners.contains(&owner) {
            return None;
        }
        InstanceOffsetFields::resolve_static(
            statics,
            lookup,
            &owner,
            field_offset,
            context,
            &expression.evidence,
            None,
        )
        .map(Arc::new)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_displaced_static_storage_value(
        address: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        statics: &dyn IStaticFieldLookup,
        static_fields: i64,
        context: Option<&TypeKey>,
    ) -> Option<Arc<SemanticExpression>> {
        let derefed = SemanticDefinitions::deref(address, definitions);
        // 只有 `+`（C# 只匹配 Binary "+"，writeback 三名不查符号）。
        let pair = match &derefed.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => Some((left.clone(), right.clone())),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                STORE_WRITEBACK | ADDRESS_WRITEBACK | "ptr.add"
            ) && arguments.len() == 2 =>
            {
                Some((
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                ))
            }
            _ => None,
        }?;
        for (pointer, displacement) in [(pair.0.clone(), pair.1.clone()), (pair.1, pair.0)] {
            let Some(field_offset) = RuntimeStructureQueries::try_constant(&displacement) else {
                continue;
            };
            if field_offset > 0 {
                let pointer = SemanticDefinitions::deref(&pointer, definitions);
                if let Some(field) = Self::try_bare_static_storage_value(
                    &pointer,
                    definitions,
                    lookup,
                    statics,
                    static_fields,
                    &HashSet::new(),
                    context,
                    field_offset,
                ) {
                    return Some(field);
                }
            }
        }
        None
    }

    /// 单趟扫描收集所有仍被当地址使用的静态存储基址局部，以及带有非零偏移
    /// 读/写的静态宿主。C# `CollectStaticStorageGuards` (393-526)。
    fn collect_static_storage_guards(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        static_fields: i64,
    ) -> (HashSet<i32>, HashSet<TypeKey>) {
        let mut bases: HashSet<i32> = HashSet::new();
        let mut blocked: HashSet<TypeKey> = HashSet::new();
        let mut loaded_single_arg_locals: HashSet<i32> = HashSet::new();
        let mut assigns_by_target: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();

        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigns_by_target
                    .entry(*id)
                    .or_default()
                    .push(value.clone());
            } else if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                && let Some((_, _, destination, _)) =
                    UnknownStoreFolding::try_parse_store(statement)
                && RuntimeStructureQueries::is_static_fields_pointer(
                    &SemanticDefinitions::deref(&Arc::new(destination.clone()), definitions),
                    static_fields,
                    definitions,
                )
            {
                if let SemanticExpressionKind::Local { id, .. } = &destination.kind {
                    bases.insert(*id);
                }
                let pointer =
                    SemanticDefinitions::deref(&Arc::new(destination.clone()), definitions);
                // C# `pointer is RuntimeIntrinsic { Arguments: [klass, ..] } ? klass : pointer`
                let owner_source = match &pointer.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                        arguments.first().cloned()
                    }
                    _ => None,
                };
                let owner = RuntimeStructureQueries::type_info_owner(
                    owner_source.as_ref().unwrap_or(&pointer),
                    definitions,
                );
                if let Some(owner) = owner {
                    blocked.insert(owner);
                }
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && RuntimeStructureQueries::is_load(name)
                {
                    if arguments.len() == 1
                        && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                    {
                        loaded_single_arg_locals.insert(*id);
                    }

                    if !arguments.is_empty() {
                        let chosen = SemanticDefinitions::deref(
                            &Arc::new(arguments[0].clone()),
                            definitions,
                        );
                        if matches!(
                            &chosen.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                                if matches!(name.as_ref(), "ssa.select" | "cselect")
                        ) {
                            for local in SemanticExpressionWalk::all(Some(&chosen))
                                .into_iter()
                                .filter(|e| matches!(e.kind, SemanticExpressionKind::Local { .. }))
                            {
                                if RuntimeStructureQueries::is_static_fields_pointer(
                                    &SemanticDefinitions::deref(&local, definitions),
                                    static_fields,
                                    definitions,
                                ) && let SemanticExpressionKind::Local { id, .. } = &local.kind
                                {
                                    bases.insert(*id);
                                }
                            }
                        }
                    }

                    if arguments.len() >= 2
                        && let Some(displacement) =
                            RuntimeStructureQueries::try_constant(&arguments[1])
                        && displacement != 0
                    {
                        let pointer = SemanticDefinitions::deref(
                            &Arc::new(arguments[0].clone()),
                            definitions,
                        );
                        if RuntimeStructureQueries::is_static_fields_pointer(
                            &pointer,
                            static_fields,
                            definitions,
                        ) {
                            if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                                bases.insert(*id);
                            }
                            let owner_source = match &pointer.kind {
                                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                                    arguments.first().cloned()
                                }
                                _ => None,
                            };
                            if let Some(owner) = RuntimeStructureQueries::type_info_owner(
                                owner_source.as_ref().unwrap_or(&pointer),
                                definitions,
                            ) {
                                blocked.insert(owner);
                            }
                        }
                    }
                }

                if let Some((left, right)) = Self::address_pair(&expression) {
                    if let Some(right_offset) = RuntimeStructureQueries::try_constant(&right)
                        && right_offset != 0
                        && matches!(left.kind, SemanticExpressionKind::Local { .. })
                        && RuntimeStructureQueries::is_static_fields_pointer(
                            &SemanticDefinitions::deref(&left, definitions),
                            static_fields,
                            definitions,
                        )
                        && let SemanticExpressionKind::Local { id, .. } = &left.kind
                    {
                        bases.insert(*id);
                    }
                    if let Some(left_offset) = RuntimeStructureQueries::try_constant(&left)
                        && left_offset != 0
                        && matches!(right.kind, SemanticExpressionKind::Local { .. })
                        && RuntimeStructureQueries::is_static_fields_pointer(
                            &SemanticDefinitions::deref(&right, definitions),
                            static_fields,
                            definitions,
                        )
                        && let SemanticExpressionKind::Local { id, .. } = &right.kind
                    {
                        bases.insert(*id);
                    }
                }
            }
        }

        // φ 的一路是静态存储基址、汇合后读：这一路赋的是地址。
        for id in &loaded_single_arg_locals {
            if let Some(values) = assigns_by_target.get(id)
                && values.len() > 1
                && values.iter().any(|value| {
                    RuntimeStructureQueries::is_static_fields_pointer(
                        value,
                        static_fields,
                        definitions,
                    )
                })
                && !values
                    .iter()
                    .any(|value| matches!(value.kind, SemanticExpressionKind::Constant { .. }))
            {
                bases.insert(*id);
            }
        }

        (bases, blocked)
    }
}
