//! Port of `Khymics.Decompiler/Semantics/WholeValueZeroing.cs`.
//!
//! 一颗值类型的值每个字段字节都是零，这颗值就是 `default(T)`。所以把一处值类型存储的全部字段字节都写成零的一组写——
//! 不管编译器把这次清零拆成几句、按什么顺序写、每句写多宽（逐字段、内嵌的值类型整颗写 default）、中间夹了哪些不相干的语句——
//! 说的都是一句 `存储 = default(T)`。
//!
//! NOTE(port): C# does `lookup as ITrivialConstructorLookup` (the FactDb
//! adapter implements both traits); Rust has no downcast, so `apply` takes
//! `constructors` as a separate parameter. `AccessPathResolver::extent_of` /
//! `pieces_in_span` are still stubs in F1, so this pass is inert until they
//! land — the logic below is ported faithfully regardless.

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_resolver::AccessPathResolver;
use super::managed_aliasing::{ManagedAliasing, ReadLocations, WrittenLocation};
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::{IInstanceFieldLookup, ITrivialConstructorLookup};
use super::semantic_value_stability::SemanticValueStability;

/// 布局按字节摊开来算；大过这个数的（fixed 缓冲之类）不看。
const MAX_SIZE: i32 = 1024;

/// C# `record WholeValueZeroingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct WholeValueZeroingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct WholeValueZeroing;

impl WholeValueZeroing {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
        constructors: Option<&dyn ITrivialConstructorLookup>,
    ) -> WholeValueZeroingResult {
        let Some(lookup) = lookup else {
            return WholeValueZeroingResult { method, folded: 0 };
        };
        let trace = crate::cached_env!("IL2CPP_TRACE_ZEROED") == Some("1");
        let started = std::time::Instant::now();
        let self_type = method.method.declaring_type.clone();
        let mut resolver = AccessPathResolver::new(lookup, Some(self_type.clone()));
        let mut folded = 0i32;
        let mut occupied_cache: std::collections::HashMap<TypeKey, Option<Vec<bool>>> =
            std::collections::HashMap::new();
        let mut blocks: Vec<Option<Vec<SemanticStatement>>> = Vec::with_capacity(method.blocks.len());
        let mut timers: [u128; 5] = [0; 5];
        for block in &method.blocks {
            let block_started = std::time::Instant::now();
            let folded_block = Self::fold_block(
                block,
                &mut resolver,
                constructors,
                &self_type,
                &mut folded,
                &mut occupied_cache,
                &mut timers,
            );
            if trace && block_started.elapsed().as_millis() > 20 {
                eprintln!(
                    "[zeroed block {}] {}ms statements={}",
                    block.id,
                    block_started.elapsed().as_millis(),
                    block.statements.len()
                );
            }
            blocks.push(folded_block);
        }
        if trace {
            let statements: usize = method.blocks.iter().map(|b| b.statements.len()).sum();
            eprintln!(
                "[zeroed] {} blocks={} statements={} folded={} {}ms (zero={:.1} facts={:.1} interferes={:.1} chain={:.1} same={:.1})",
                method.method,
                method.blocks.len(),
                statements,
                folded,
                started.elapsed().as_millis(),
                timers[0] as f64 / 1000.0,
                timers[1] as f64 / 1000.0,
                timers[2] as f64 / 1000.0,
                timers[3] as f64 / 1000.0,
                timers[4] as f64 / 1000.0,
            );
        }
        if folded == 0 {
            return WholeValueZeroingResult { method, folded: 0 };
        }
        let mut rewritten = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        rewritten.entry_block_id = method.entry_block_id;
        for (block, folded_block) in method.blocks.iter().zip(blocks) {
            let block = match folded_block {
                Some(statements) => SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
                None => block.clone(),
            };
            rewritten.add_block(block);
        }
        rewritten.copy_metadata_from(&method, true);
        WholeValueZeroingResult {
            method: rewritten,
            folded,
        }
    }

    /// 按位是零的值：null、false、整数 0、+0.0、default；值类型的构造全是零实参——对象初始化器（值类型不调构造器，从零开始写成员）
    /// 或平凡构造器（实参原样写进字段）。引用类型的 new 是一个新对象，不是零。
    pub fn is_zero(
        value: &SemanticExpression,
        constructors: Option<&dyn ITrivialConstructorLookup>,
    ) -> bool {
        match &value.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            } => true,
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(false),
                ..
            } => true,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(single),
                ..
            } => single.to_bits() == 0,
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(wide),
                ..
            } => wide.to_bits() == 0,
            SemanticExpressionKind::Constant { value, .. } => {
                // C# `Value: not (string or bool)` 再 TryInt64。
                !matches!(value, ConstValue::Str(_) | ConstValue::Bool(_))
                    && SemanticConstants::try_int64_value(value).is_some_and(|bits| bits == 0)
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() == "Default",
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } if matches!(&value.ty, TypeConstraint::ManagedValue { .. }) => {
                arguments.iter().all(|a| Self::is_zero(a, constructors))
                    && (!members.is_empty()
                        || constructors.is_some_and(|c| {
                            c.trivial_constructor_fields(object_type, arguments.len() as i32)
                                .is_some()
                        }))
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_block(
        block: &SemanticBlock,
        resolver: &mut AccessPathResolver,
        constructors: Option<&dyn ITrivialConstructorLookup>,
        self_type: &TypeKey,
        folded: &mut i32,
        occupied_cache: &mut std::collections::HashMap<TypeKey, Option<Vec<bool>>>,
        timers: &mut [u128; 5],
    ) -> Option<Vec<SemanticStatement>> {
        let source = &block.statements;
        let trace = crate::cached_env!("IL2CPP_TRACE_ZEROED") == Some("1");
        let mut statements: Option<Vec<Option<SemanticStatement>>> = None;
        let mut groups: Vec<Group> = Vec::new();
        for index in 0..source.len() {
            let statement = &source[index];
            let t0 = std::time::Instant::now();
            let written = Self::zero_written(statement, constructors);
            let t1 = std::time::Instant::now();
            timers[0] += t1.duration_since(t0).as_micros();
            if !groups.is_empty() {
                let needs_reads = groups.iter().any(|group| group.root.is_none());
                let facts = Self::statement_facts(statement, written.is_some(), needs_reads);
                let t_facts = std::time::Instant::now();
                timers[1] += t_facts.duration_since(t1).as_micros();
                groups.retain(|group| !Self::interferes(&facts, group));
                timers[2] += t_facts.elapsed().as_micros();
            }
            let t2 = std::time::Instant::now();
            if trace && t2.duration_since(t0).as_millis() > 20 {
                eprintln!(
                    "[zeroed stmt B{}[{}]] zero={}ms facts+interferes={}ms groups={}",
                    block.id,
                    index,
                    t1.duration_since(t0).as_millis(),
                    t2.duration_since(t1).as_millis(),
                    groups.len()
                );
            }
            let Some(written) = written else {
                continue;
            };
            let t_chain = std::time::Instant::now();

            // 这句把 written 整个写成零：落在它里面的那些组先前写的零都被这一句盖住了。
            for i in (0..groups.len()).rev() {
                let covered = Self::same(&groups[i].container, &written)
                    || Self::inside(&groups[i].container, &written);
                if !covered {
                    continue;
                }
                let group = groups.remove(i);
                let slots =
                    statements.get_or_insert_with(|| source.iter().cloned().map(Some).collect());
                for member in &group.members {
                    slots[*member] = None;
                }
            }

            let mut complete: Option<usize> = None;
            let mut offset: i64 = 0;
            let mut width: Option<i32> = None;
            let mut current = written.clone();
            let chain_started = std::time::Instant::now();
            loop {
                let SemanticExpressionKind::Field {
                    key: field_key,
                    receiver: Some(container),
                    is_static: false,
                } = &current.kind
                else {
                    break;
                };
                let TypeConstraint::ManagedValue { ty: owner, .. } = &container.ty else {
                    break;
                };
                if !Self::is_storage(container) {
                    break;
                }
                let Some((extent_offset, extent_width)) =
                    resolver.extent_of(owner, &field_key.name)
                else {
                    break;
                };
                offset += extent_offset;
                let width_value = *width.get_or_insert(extent_width);
                let group_index = groups
                    .iter()
                    .position(|open| Self::same(&open.container, container));
                let group_index = match group_index {
                    Some(i) => Some(i),
                    None => {
                        if TypeKey::same_definition(owner, self_type) {
                            None
                        } else if let Some(occupied) =
                            Self::occupied_cached(resolver, owner, occupied_cache)
                        {
                            groups.push(Group::new(container.clone(), occupied));
                            Some(groups.len() - 1)
                        } else {
                            None
                        }
                    }
                };
                if let Some(i) = group_index {
                    groups[i].cover(offset, width_value, index);
                    if groups[i].remaining == 0 {
                        complete = Some(i);
                    }
                }
                current = container.clone();
            }
            timers[3] += t_chain.elapsed().as_micros();
            if trace && chain_started.elapsed().as_millis() > 20 {
                eprintln!(
                    "[zeroed chain B{}[{}]] {}ms groups={}",
                    block.id,
                    index,
                    chain_started.elapsed().as_millis(),
                    groups.len()
                );
            }

            let Some(complete_index) = complete else {
                continue;
            };
            let complete_members = groups[complete_index].members.clone();
            let complete_container = groups[complete_index].container.clone();
            let slots =
                statements.get_or_insert_with(|| source.iter().cloned().map(Some).collect());
            for member in &complete_members {
                slots[*member] = None;
            }
            slots[index] = Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: complete_container.clone(),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("Default"),
                            arguments: Arc::from(Vec::<SemanticExpression>::new()),
                            access: None,
                            is_slot_address: false,
                            access_width: 0,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        ty: complete_container.ty.clone(),
                        evidence: statement.evidence.clone(),
                    }),
                },
                evidence: statement.evidence.clone(),
            });
            *folded += 1;
            // 里面各层的组记的是同一批写，已经并掉；外面各层照旧记着这一句的位置。
            groups.retain(|group| {
                !Arc::ptr_eq(&group.container, &complete_container)
                    && !Self::inside(&group.container, &complete_container)
            });
            // C# `RemoveAll(group => ReferenceEquals(group, complete) || Inside(...))`：
            // 同一容器对象（结构相同但非同一引用）的组按上面 Inside 的 walk 也覆盖不到
            // complete 本身（Inside 要求严格在里面），故再按 Same 删掉 complete 自己。
            groups.retain(|group| !Self::same(&group.container, &complete_container));
        }

        statements.map(|slots| slots.into_iter().flatten().collect())
    }

    /// 这句把哪处存储整个写成零：字段、数组元素，或一颗值类型的局部。不是零值写为 null。
    fn zero_written(
        statement: &SemanticStatement,
        constructors: Option<&dyn ITrivialConstructorLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        if !Self::is_zero(value, constructors) {
            return None;
        }
        let target_ok = match &target.kind {
            SemanticExpressionKind::Field {
                is_static: false, ..
            } => true,
            SemanticExpressionKind::ArrayElement { .. } => {
                matches!(&target.ty, TypeConstraint::ManagedValue { .. })
            }
            SemanticExpressionKind::Local { .. } => {
                matches!(&target.ty, TypeConstraint::ManagedValue { .. })
            }
            _ => false,
        };
        target_ok.then(|| target.clone())
    }

    fn occupied_cached(
        resolver: &mut AccessPathResolver,
        owner: &TypeKey,
        cache: &mut std::collections::HashMap<TypeKey, Option<Vec<bool>>>,
    ) -> Option<Vec<bool>> {
        if let Some(cached) = cache.get(owner) {
            return cached.clone();
        }
        let computed = Self::occupied(resolver, owner, 0);
        cache.insert(owner.clone(), computed.clone());
        computed
    }

    /// 容器里叶子字段实际占着的字节（未装箱坐标，递归剔除内嵌值类型的内部与尾部填充）；布局说不清为 null。
    fn occupied(
        resolver: &mut AccessPathResolver,
        owner: &TypeKey,
        depth: i32,
    ) -> Option<Vec<bool>> {
        if depth > 6 {
            return None;
        }
        let size = resolver.value_size(owner)?;
        if size <= 0 || size > MAX_SIZE {
            return None;
        }
        let pieces = resolver.pieces_in_span(owner, 0, size, 0)?;
        if pieces.is_empty() {
            return None;
        }
        let mut occupied = vec![false; size as usize];
        for piece in &pieces {
            if let Some(leaf) = piece.path.last()
                && let TypeConstraint::ManagedValue { ty: nested, .. } = &leaf.ty
                && !TypeKey::same_definition(nested, owner)
                && let Some(nested_occupied) = Self::occupied(resolver, nested, depth + 1)
            {
                for (i, taken) in nested_occupied.iter().enumerate() {
                    if *taken && (piece.offset as usize + i) < size as usize {
                        occupied[piece.offset as usize + i] = true;
                    }
                }
                continue;
            }
            for at in piece.offset..piece.offset + piece.width as i64 {
                if at >= 0 && (at as usize) < size as usize {
                    occupied[at as usize] = true;
                }
            }
        }
        Some(occupied)
    }

    /// 一处存储：局部、按值形参、数组元素、静态字段、引用上的字段，以及这些里面逐层的值类型字段。值类型方法的 `this` 上的字段也是
    /// （调用方那颗值里的一处）；调用结果这类临时值上的字段不是。
    fn is_storage(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::ArrayElement { .. } => {
                true
            }
            SemanticExpressionKind::Parameter { index, .. } => *index >= 0,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static,
                ..
            } => {
                if *is_static {
                    return true;
                }
                if matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0)
                {
                    return true;
                }
                if matches!(&receiver.ty, TypeConstraint::ManagedValue { .. }) {
                    return Self::is_storage(receiver);
                }
                true
            }
            SemanticExpressionKind::Field {
                is_static: true, ..
            } => true,
            _ => false,
        }
    }

    fn same(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        SemanticDefinitions::structurally_equal_ref(left, right)
    }

    /// `inner` 是 `outer` 这颗值里面（逐层值类型字段）的一处。
    fn inside(inner: &SemanticExpression, outer: &SemanticExpression) -> bool {
        let mut current = inner;
        loop {
            let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } = &current.kind
            else {
                return false;
            };
            if !matches!(&receiver.ty, TypeConstraint::ManagedValue { .. }) {
                return false;
            }
            if Self::same(receiver, outer) {
                return true;
            }
            current = receiver;
        }
    }

    /// 容器最底下是栈上的一颗值（值类型局部 / 按值形参）时返回它；堆上的位置为 null。
    fn stack_root(container: &SemanticExpression) -> Option<&SemanticExpression> {
        let mut current = container;
        loop {
            let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } = &current.kind
            else {
                break;
            };
            if !matches!(&receiver.ty, TypeConstraint::ManagedValue { .. }) {
                break;
            }
            current = receiver.as_ref();
        }
        match &current.kind {
            SemanticExpressionKind::Local { .. } => Some(current),
            SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => Some(current),
            _ => None,
        }
    }

    /// 这句会不会让「容器已经写成零的那几片」变得说不准：读到、写到与容器重叠的存储，有调用 / 未建模的读写，或给容器路径上的局部另赋。
    /// 零值写本身不改「是零」，只看它算地址读了什么。
    ///
    /// 与容器无关的部分（表达式里有没有写内存的节点、有没有 load 内建、提到了哪些局部 / 形参）
    /// 每句只算一次，不再对每个打开的组重走整棵表达式树。
    fn interferes(facts: &StatementFacts<'_>, group: &Group) -> bool {
        match facts {
            StatementFacts::StoreIntrinsic => true,
            StatementFacts::Assign {
                zero_write,
                target_is_var,
                parts,
                parts_reads,
                value,
                value_expr,
                target,
                target_expr,
            } => {
                let parts_touch = parts.writes_memory
                    || match group.root {
                        Some((is_local, id)) => {
                            parts.has_load || parts.mentions_var(is_local, id)
                        }
                        None => parts_reads.iter().any(|reads| {
                            ManagedAliasing::may_change_located(group.written.as_ref(), reads)
                        }),
                    };
                if *zero_write {
                    return parts_touch
                        || (*target_is_var
                            && group.mentions_target(target_expr)
                            && !Self::same(&group.container, target_expr)
                            && !Self::inside(&group.container, target_expr));
                }
                if *target_is_var {
                    return group.mentions_target(target_expr)
                        || Self::touches(value, value_expr, group);
                }
                let overwrites = match group.root {
                    Some((is_local, id)) => target.mentions_var(is_local, id),
                    None => ManagedAliasing::may_change_located(
                        ManagedAliasing::locate(target_expr).as_ref(),
                        &group.reads,
                    ),
                };
                parts_touch || overwrites || Self::touches(value, value_expr, group)
            }
            StatementFacts::Other { roots, root_reads } => {
                roots.writes_memory
                    || match group.root {
                        Some((is_local, id)) => {
                            roots.has_load || roots.mentions_var(is_local, id)
                        }
                        None => root_reads.iter().any(|reads| {
                            ManagedAliasing::may_change_located(group.written.as_ref(), reads)
                        }),
                    }
            }
        }
    }

    /// 求这个表达式的值会不会碰到容器：有副作用（调用、分配、未建模的内建），或读到与容器重叠的存储。
    fn touches(facts: &ExprFacts, expression: &SemanticExpression, group: &Group) -> bool {
        let _ = expression;
        facts.writes_memory
            || match group.root {
                Some((is_local, id)) => facts.has_load || facts.mentions_var(is_local, id),
                None => ManagedAliasing::may_change_located(group.written.as_ref(), &facts.reads),
            }
    }

    fn statement_facts<'a>(
        statement: &'a SemanticStatement,
        zero_write: bool,
        needs_reads: bool,
    ) -> StatementFacts<'a> {
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { .. } => StatementFacts::StoreIntrinsic,
            SemanticStatementKind::Assign { target, value } => {
                let target_is_var = matches!(
                    &target.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                );
                let parts_exprs = Self::address_parts(target);
                let mut parts = ExprFacts::default();
                let mut parts_reads: Vec<ReadLocations> = Vec::new();
                if needs_reads {
                    parts_reads.reserve(parts_exprs.len());
                }
                for part in &parts_exprs {
                    parts.add(part, false);
                    if needs_reads {
                        parts_reads.push(ManagedAliasing::read_locations(part));
                    }
                }
                let mut value_facts = ExprFacts::default();
                value_facts.add(value, needs_reads);
                let mut target_facts = ExprFacts::default();
                target_facts.add(target, false);
                StatementFacts::Assign {
                    zero_write,
                    target_is_var,
                    parts,
                    parts_reads,
                    value: value_facts,
                    value_expr: value,
                    target: target_facts,
                    target_expr: target,
                }
            }
            _ => {
                let root_exprs = SemanticExpressionWalk::roots(statement);
                let mut roots = ExprFacts::default();
                let mut root_reads: Vec<ReadLocations> = Vec::new();
                if needs_reads {
                    root_reads.reserve(root_exprs.len());
                }
                for root in &root_exprs {
                    roots.add(root, false);
                    if needs_reads {
                        root_reads.push(ManagedAliasing::read_locations(root));
                    }
                }
                StatementFacts::Other { roots, root_reads }
            }
        }
    }

    /// 找到赋值目标那处存储要先求值的东西：引用类型的接收者、数组与下标（值类型的中间层只是位移）。
    fn address_parts<'a>(target: &'a SemanticExpression) -> Vec<&'a SemanticExpression> {
        let mut parts = Vec::new();
        let mut current = target;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } if matches!(&receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                    if matches!(
                        &receiver.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    ) {
                        current = receiver.as_ref();
                        continue;
                    }
                    if matches!(
                        &receiver.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) {
                        break;
                    }
                    // unreachable in C# ordering (receiver ManagedValue + Field/ArrayElement/Local/Parameter covered);
                    // anything else falls to the generic receiver case below.
                    parts.push(receiver.as_ref());
                    break;
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } => {
                    parts.push(receiver.as_ref());
                    break;
                }
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    ..
                } => {
                    parts.push(array.as_ref());
                    parts.push(index.as_ref());
                    if let Some(second) = second {
                        parts.push(second.as_ref());
                    }
                    break;
                }
                _ => break,
            }
        }
        parts
    }
}

#[derive(Default)]
struct ExprFacts {
    writes_memory: bool,
    has_load: bool,
    locals: Vec<i32>,
    params: Vec<i32>,
    reads: ReadLocations,
}

impl ExprFacts {
    fn add(&mut self, expression: &SemanticExpression, reads: bool) {
        if reads {
            self.reads = ManagedAliasing::read_locations(expression);
        }
        SemanticExpressionWalk::for_each_ref(expression, &mut |node| {
            if !self.writes_memory
                && !matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
                && SemanticValueStability::evaluation_writes_memory(node)
            {
                self.writes_memory = true;
            }
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    self.locals.push(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    self.params.push(*index);
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("load.") || name.starts_with("truncateload.") =>
                {
                    self.has_load = true;
                }
                _ => {}
            }
        });
    }

    fn mentions_var(&self, is_local: bool, id: i32) -> bool {
        if is_local {
            self.locals.contains(&id)
        } else {
            self.params.contains(&id)
        }
    }
}

enum StatementFacts<'a> {
    StoreIntrinsic,
    Assign {
        zero_write: bool,
        target_is_var: bool,
        parts: ExprFacts,
        parts_reads: Vec<ReadLocations>,
        value: ExprFacts,
        value_expr: &'a SemanticExpression,
        target: ExprFacts,
        target_expr: &'a SemanticExpression,
    },
    Other {
        roots: ExprFacts,
        root_reads: Vec<ReadLocations>,
    },
}

#[derive(Clone)]
struct Group {
    container: Arc<SemanticExpression>,
    written: Option<WrittenLocation>,
    reads: ReadLocations,
    pending: Vec<bool>,
    remaining: i32,
    members: Vec<usize>,
    root: Option<(bool, i32)>,
    locals: Vec<i32>,
    params: Vec<i32>,
}

impl Group {
    fn new(container: Arc<SemanticExpression>, occupied: Vec<bool>) -> Self {
        let remaining = occupied.iter().filter(|t| **t).count() as i32;
        let root = WholeValueZeroing::stack_root(&container).and_then(|root| match &root.kind {
            SemanticExpressionKind::Local { id, .. } => Some((true, *id)),
            SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => Some((false, *index)),
            _ => None,
        });
        let mut locals: Vec<i32> = Vec::new();
        let mut params: Vec<i32> = Vec::new();
        SemanticExpressionWalk::for_each_ref(&container, &mut |node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => {
                locals.push(*id);
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                params.push(*index);
            }
            _ => {}
        });
        let written = ManagedAliasing::locate(&container);
        let reads = ManagedAliasing::read_locations(&container);
        Self {
            container,
            written,
            reads,
            pending: occupied,
            remaining,
            members: Vec::new(),
            root,
            locals,
            params,
        }
    }

    fn mentions_target(&self, target: &SemanticExpression) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => self.locals.contains(id),
            SemanticExpressionKind::Parameter { index, .. } => self.params.contains(index),
            _ => false,
        }
    }

    /// 字段占着、还没被零盖住的字节数（`remaining`）；`cover` 把一段标为已盖。
    fn cover(&mut self, start: i64, width: i32, statement: usize) {
        let end = start + width as i64;
        let mut at = start.max(0);
        while at < end && (at as usize) < self.pending.len() {
            if self.pending[at as usize] {
                self.pending[at as usize] = false;
                self.remaining -= 1;
            }
            at += 1;
        }
        self.members.push(statement);
    }
}
