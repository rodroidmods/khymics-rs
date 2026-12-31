//! Port of `Khymics.Decompiler/Semantics/ByRefFieldAddressFolding.cs` (1027 lines).
//!
//! 把 byref 实参上的 `obj + field_offset` 收成字段。
//!
//! `Mathf.SmoothDamp(..., ref this.scrapeVolumeVel, ...)` 在 ARM64 上是把字段地址放进寄存器。源码里是
//! `ref` 字段，不是 `this + 84`。只在形参已标成 `ManagedByRef`、且偏移能唯一对上实例字段时才折。
//!
//! 按引用返回的方法（签名的返回类型带 byref，`ref T NextNode => ref nextNode`）的返回值是同一种位置：
//! `add x0, x0, #0x10; ret` 返回的是那个字段的地址。IR 里按引用的位置上放的是存储本身（字段、数组元素），发射层写 `ref`。
//!
//! `ElementField`（C# 838–852 行）经 `lookup.self_arc()` 取同一适配器的共享句柄
//! 构造 `AccessPathResolver`，与 C# 直接传同一个 lookup 对象等价。
//! NOTE(port): `ArrayAddressing::try_slot` 的 Rust 签名只接受具体的 `&IndexMap<…>`，故每处调用前把
//! `BlockDefinitionOverlay` 物化成一张快照表（语义等价于 C# 把 overlay 当 `IReadOnlyDictionary` 传）；
//! overlay 本身的增量失效逻辑照原式保留。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ops::Index;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::array_addressing::{ArrayAddressing, ArrayByteCursor};
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::writeback_folding::{ADDRESS_WRITEBACK, STORE_WRITEBACK};

/// C# `record ByRefFieldAddressFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct ByRefFieldAddressFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct ByRefFieldAddressFolding;

/// 定义视图：全局定义表与同块 overlay 共用同一套查询（C# 里都是 `IReadOnlyDictionary<int, SemanticExpression>`）。
trait DefinitionView {
    fn get_def(&self, id: i32) -> Option<Arc<SemanticExpression>>;

    /// 顺着定义把局部换成它记的那个表达式（C# `SemanticDefinitions.Deref`）。
    fn deref_expr(&self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        let mut visited: HashSet<i32> = HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !visited.insert(*id) {
                break;
            }
            let Some(definition) = self.get_def(*id) else {
                break;
            };
            current = definition;
        }
        current
    }

    fn snapshot(&self) -> IndexMap<i32, Arc<SemanticExpression>>;
}

impl DefinitionView for IndexMap<i32, Arc<SemanticExpression>> {
    fn get_def(&self, id: i32) -> Option<Arc<SemanticExpression>> {
        self.get(&id).cloned()
    }

    fn snapshot(&self) -> IndexMap<i32, Arc<SemanticExpression>> {
        self.clone()
    }
}

fn field_expr(
    key: FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Field {
            key,
            receiver,
            is_static: false,
        },
        ty,
        evidence,
    )
}

fn array_element_expr(
    array: SemanticExpression,
    index: SemanticExpression,
    element_type: TypeConstraint,
    evidence: EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::ArrayElement {
            array: Arc::new(array),
            index: Arc::new(index),
            second: None,
            extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
        },
        element_type,
        evidence,
    )
}

fn deref_owned(
    expression: &SemanticExpression,
    definitions: &dyn DefinitionView,
) -> SemanticExpression {
    (*definitions.deref_expr(&Arc::new(expression.clone()))).clone()
}

fn try_slot_expr(
    address: &SemanticExpression,
    definitions: &dyn DefinitionView,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    cursors: Option<&HashMap<i32, ArrayByteCursor>>,
) -> Option<(SemanticExpression, SemanticExpression, i64, TypeConstraint)> {
    let snapshot = definitions.snapshot();
    ArrayAddressing::try_slot(address, 0, &snapshot, Some(lookup), Some(context), cursors)
}

impl ByRefFieldAddressFolding {
    /// 按 .NET 的通用约定不改 this 的实例方法：属性取值、ToString / Equals / GetHashCode / CompareTo / GetValueOrDefault。
    /// C# `IsReadOnlyInstanceMethod(SemanticExpression.Call)` 原式。
    /// (Rust adaptation: 参数是整颗表达式，非 Call 时返回 false。)
    pub fn is_read_only_instance_method(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &expression.kind
        else {
            return false;
        };
        let name: &str = match method {
            Some(method) => &method.name,
            None => display_name,
        };
        if name.is_empty() {
            return false;
        }
        let member = match name.rfind('.') {
            Some(dot) => &name[dot + 1..],
            None => name,
        };
        member.starts_with("get_")
            || matches!(
                member,
                "GetValueOrDefault" | "Equals" | "GetHashCode" | "ToString" | "CompareTo"
            )
    }

    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> ByRefFieldAddressFoldingResult {
        let Some(lookup) = lookup else {
            return ByRefFieldAddressFoldingResult { method, folded: 0 };
        };
        let context = method.method.declaring_type.clone();
        let return_type = method.return_type.clone();
        let definitions = SemanticDefinitions::collect(&method);
        let global_dependents = Self::build_global_dependents(&definitions);
        let cursors = ArrayAddressing::collect_byte_cursors(&method);
        let read_only_address_locals =
            Self::value_field_address_locals(&method, &context, &definitions, lookup);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut retyped_locals: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
        let mut folded = 0i32;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            // 同块到达定义：尾部拆开后的多赋值局部（如各臂各自 `x3 = ptr.add(off, this); SetProperty(..., x3, ...)`）
            // 不在全局单定义表里，但调用前就在本块刚赋值，按同块到达定义可精确解回 ref 字段。
            // 用轻量叠加视图共享全局 definitions，避免在万块巨型方法上逐块克隆整张表并 O(N²) 扫描失效项。
            let mut block_definitions =
                BlockDefinitionOverlay::new(&definitions, &global_dependents);
            for statement in block.statements.iter() {
                let mut next = Self::rewrite(
                    statement,
                    &context,
                    &block_definitions,
                    lookup,
                    Some(&cursors),
                    &mut folded,
                );
                if let TypeConstraint::ManagedByRef {
                    ty: Some(returned_referent),
                    ..
                } = &return_type
                    && let SemanticStatementKind::Return {
                        value: Some(address),
                    } = &next.kind
                    && let Some(storage) = Self::referenced_storage(
                        address,
                        returned_referent,
                        &context,
                        &block_definitions,
                        lookup,
                        Some(&cursors),
                    )
                {
                    next = SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(Arc::new(storage)),
                        },
                        evidence: next.evidence.clone(),
                    };
                    folded += 1;
                }

                let before_value_address = next.clone();
                next = Self::rewrite_value_field_address(
                    &next,
                    &context,
                    &definitions,
                    lookup,
                    &read_only_address_locals,
                    &mut folded,
                );
                if next != before_value_address
                    && let SemanticStatementKind::Assign { target, .. } = &next.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                {
                    let target_id = *target_id;
                    let target_ty = target.ty.clone();
                    match retyped_locals.get(&target_id) {
                        None => {
                            retyped_locals.insert(target_id, Some(target_ty));
                        }
                        Some(existing_type) => {
                            let already_same_value = matches!(
                                (existing_type, &target_ty),
                                (
                                    Some(TypeConstraint::ManagedValue { ty: consensual_a, .. }),
                                    TypeConstraint::ManagedValue { ty: consensual_b, .. },
                                ) if TypeKey::same_definition(consensual_a, consensual_b)
                            );
                            if existing_type.is_some() && !already_same_value {
                                retyped_locals.insert(target_id, None);
                            }
                        }
                    }
                }

                block_definitions.update(&next);
                changed |= next != *statement;
                statements.push(next);
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded == 0 {
            return ByRefFieldAddressFoldingResult { method, folded: 0 };
        }

        let mut updated = SemanticReachability::keep_reachable(&method, &rewritten);
        let consistent_retpes: HashMap<i32, TypeConstraint> = retyped_locals
            .iter()
            .filter_map(|(id, ty)| ty.as_ref().map(|ty| (*id, ty.clone())))
            .collect();
        if !consistent_retpes.is_empty() {
            // 把已从「对象内部指针（ref Owner）」改写成「值类型字段拷贝（val FieldType）」的局部在所有使用点同步更新类型，
            // 避免后续按使用点类型查布局的引擎（如 AccessPathFolding）误把 `val FieldType` 上的偏移解成 `ref Owner` 的字段。
            let mut retyped_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in &updated.blocks {
                let mut statements: Vec<SemanticStatement> = Vec::new();
                let mut block_changed = false;
                for statement in block.statements.iter() {
                    let synced = SemanticExpressionRewrite::statement(
                        statement,
                        &|expr: Arc<SemanticExpression>| {
                            if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                                && let Some(new_type) = consistent_retpes.get(id)
                            {
                                let mut rewritten = (*expr).clone();
                                rewritten.ty = new_type.clone();
                                Arc::new(rewritten)
                            } else {
                                expr
                            }
                        },
                        false,
                    );
                    block_changed |= synced != *statement;
                    statements.push(synced);
                }

                if block_changed {
                    retyped_blocks.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            statements,
                            block.exception_successors.clone(),
                        ),
                    );
                }
            }

            if !retyped_blocks.is_empty() {
                updated = SemanticReachability::keep_reachable(&updated, &retyped_blocks);
            }
        }

        ByRefFieldAddressFoldingResult {
            method: updated,
            folded,
        }
    }

    fn build_global_dependents(
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashMap<i32, Vec<i32>> {
        let mut dependents: HashMap<i32, Vec<i32>> = HashMap::new();
        for (key, expr) in definitions.iter() {
            for node in SemanticExpressionWalk::all(Some(expr)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && id != key
                {
                    dependents.entry(*id).or_default().push(*key);
                }
            }
        }
        dependents
    }

    fn uses_local(expression: &Arc<SemanticExpression>, local_id: i32) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            })
    }

    fn rewrite_value_field_address(
        statement: &SemanticStatement,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        read_only_address_locals: &HashSet<i32>,
        folded: &mut i32,
    ) -> SemanticStatement {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return statement.clone();
        };
        let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
            return statement.clone();
        };
        if !read_only_address_locals.contains(local_id)
            || !Self::is_address_form(value)
            || !matches!(
                Self::try_field(value, context, definitions, lookup, None),
                Some(ref field)
                    if matches!(
                        &field.ty,
                        TypeConstraint::ManagedValue { ty: field_type, .. }
                            if !field_type.name.is_empty()
                    )
            )
        {
            return statement.clone();
        }
        let field =
            Self::try_field(value, context, definitions, lookup, None).expect("checked above");
        *folded += 1;
        let mut new_target = (**target).clone();
        new_target.ty = field.ty.clone();
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(new_target),
                value: Arc::new(field),
            },
            evidence: statement.evidence.clone(),
        }
    }

    fn is_address_form(expression: &SemanticExpression) -> bool {
        let peeled = Self::peel(expression);
        match &peeled.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                matches!(name.as_ref(), "ptr.add" | "arm64.add" | ADDRESS_WRITEBACK)
            }
            SemanticExpressionKind::Binary { operator, .. } => {
                operator.as_ref() == "+" || operator.as_ref() == "add"
            }
            _ => false,
        }
    }

    /// 每次赋值都是"值类型字段的地址"、其余出现全是 load 基址或字段接收者的局部。出现在 store 的地址位、
    /// 调用实参、返回值、别的赋值右边或算术里的，都算外传/写穿，不在集合里。同一局部在 if/else 两臂各取一次
    /// 地址（两个 `is` 分支各读一次 `Revenue`）是常态，所以不要求单赋值，只要求每次赋值都合格。
    fn value_field_address_locals(
        method: &SemanticMethod,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> HashSet<i32> {
        let mut disqualified: HashSet<i32> = HashSet::new();
        let mut escaped: HashSet<i32> = HashSet::new();
        let mut read_through: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                            let qualifies = Self::is_address_form(value)
                                && matches!(
                                    Self::try_field(value, context, definitions, lookup, None),
                                    Some(ref field)
                                        if matches!(
                                            &field.ty,
                                            TypeConstraint::ManagedValue { ty: field_type, .. }
                                                if !field_type.name.is_empty()
                                        )
                                );
                            if !qualifies {
                                disqualified.insert(*target_id);
                            }
                            // 右边本身若是裸局部（`b = a`）就是外传；否则按表达式树分类。
                            let peeled = Self::peel(value);
                            if let SemanticExpressionKind::Local { id: copied_id, .. } =
                                &peeled.kind
                            {
                                escaped.insert(*copied_id);
                            } else {
                                Self::classify(value, false, &mut escaped, &mut read_through);
                            }
                        } else {
                            Self::classify(target, false, &mut escaped, &mut read_through);
                            Self::classify(value, false, &mut escaped, &mut read_through);
                        }
                    }
                    SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                        for argument in arguments.iter() {
                            Self::classify(argument, false, &mut escaped, &mut read_through);
                        }
                    }
                    _ => {
                        for expression in SemanticExpressionWalk::all_statement(statement)
                            .into_iter()
                            .take(1)
                        {
                            Self::classify(&expression, false, &mut escaped, &mut read_through);
                        }
                    }
                }
            }
        }

        // 读穿到字段外面（`x23 = &this._min; ldr d3, [x23, #0x10]` 读的是后面的 _max）：这颗局部是对象里的一个内部指针，不是这个字段的拷贝。
        // 16 字节的余量是从字段里面起读、多带出的尾巴（`ldr q` 读 12 字节的 Vector3，第 4 条 lane 没人用）；起点就在字段外面的读是读兄弟字段
        // （DOTween Vector2Plugin.SetRelativeEndValue：`x8 = &t.startValue; ldp d1, d0, [x8]` 拆成两次读，第二次在 +8，是 t.endValue）。
        let loads: Vec<Arc<SemanticExpression>> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter(|node| matches!(node.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }))
            .collect();
        for load in &loads {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &load.kind
            else {
                continue;
            };
            if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() != 2 {
                continue;
            }
            let SemanticExpressionKind::Local { id: address_id, .. } = &arguments[0].kind else {
                continue;
            };
            let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
                continue;
            };
            let Some(defined) = definitions.get(address_id) else {
                continue;
            };
            let Some(field) = Self::try_field(defined, context, definitions, lookup, None) else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty: field_type, .. } = &field.ty else {
                continue;
            };
            let Some(size) = lookup.unboxed_instance_size(field_type, Some(context)) else {
                continue;
            };
            if offset < 0
                || offset >= i64::from(size)
                || offset + i64::from((*access_width).max(1)) > i64::from(size.max(16))
            {
                disqualified.insert(*address_id);
            }
        }

        read_through
            .into_iter()
            .filter(|id| !escaped.contains(id) && !disqualified.contains(id))
            .collect()
    }

    fn classify(
        expression: &SemanticExpression,
        is_base: bool,
        escaped: &mut HashSet<i32>,
        read_through: &mut HashSet<i32>,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if is_base {
                    read_through.insert(*id);
                } else {
                    escaped.insert(*id);
                }
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::classify(operand, is_base, escaped, read_through);
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                if let Some(receiver) = receiver {
                    Self::classify(receiver, true, escaped, read_through);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.") && !arguments.is_empty() => {
                Self::classify(&arguments[0], true, escaped, read_through);
                for argument in arguments.iter().skip(1) {
                    Self::classify(argument, false, escaped, read_through);
                }
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::classify(left, false, escaped, read_through);
                Self::classify(right, false, escaped, read_through);
            }
            // 值类型上的只读实例方法（`x.get_Value()` / `x.GetValueOrDefault()`）以 ref this 传地址，
            // 但不改写 this，对副本调用结果一样。别的实例方法可能改写 this，算外传。
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } if Self::is_read_only_instance_method(expression) => {
                Self::classify(receiver, true, escaped, read_through);
                if let SemanticExpressionKind::Call { arguments, .. } = &expression.kind {
                    for argument in arguments.iter() {
                        Self::classify(argument, false, escaped, read_through);
                    }
                }
            }
            _ => {
                // 调用实参 / 接收者、非 load 的 intrinsic、分配实参、lambda 体：局部一律算外传。
                let whole = Arc::new(expression.clone());
                for child in SemanticExpressionWalk::all(Some(&whole))
                    .into_iter()
                    .skip(1)
                {
                    if let SemanticExpressionKind::Local { id, .. } = &child.kind {
                        escaped.insert(*id);
                    }
                }
            }
        }
    }

    /// 整棵表达式自底向上逐个看：实参里套着的调用（`Foo(Bar(ref x))`）、构造（`new ConfinerOven(in m_OriginalPath, …)`）、
    /// lambda 体里的都算。以前只看语句顶层就是调用的那一种，构造与嵌套调用的 `this + 8` 一直留成 `Binary("+", this, 8)`。
    fn rewrite(
        statement: &SemanticStatement,
        context: &TypeKey,
        definitions: &dyn DefinitionView,
        lookup: &dyn IInstanceFieldLookup,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
        folded: &mut i32,
    ) -> SemanticStatement {
        let eligible = matches!(
            statement.kind,
            SemanticStatementKind::Assign { .. }
                | SemanticStatementKind::Expression { .. }
                | SemanticStatementKind::Return { value: Some(_) }
        );
        if !eligible {
            return statement.clone();
        }

        let count = Cell::new(0i32);
        let next = SemanticExpressionMap::map_reads_without_written(statement, &|node: Arc<
            SemanticExpression,
        >| {
            match &node.kind {
                SemanticExpressionKind::Call { .. } => {
                    Self::rewrite_call(&node, context, definitions, lookup, cursors, &count)
                }
                SemanticExpressionKind::NewObject {
                    parameter_types,
                    members,
                    ..
                } if !parameter_types.is_empty() && members.is_empty() => {
                    Self::rewrite_construction(&node, context, definitions, lookup, cursors, &count)
                }
                _ => node,
            }
        });
        let added = count.get();
        *folded += added;
        if added == 0 { statement.clone() } else { next }
    }

    /// 构造的实参与调用同一套：形参是 byref、实参是字段 / 元素的地址时就是那个存储。
    fn rewrite_construction(
        created: &Arc<SemanticExpression>,
        context: &TypeKey,
        definitions: &dyn DefinitionView,
        lookup: &dyn IInstanceFieldLookup,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let mut owned = (**created).clone();
        let (arguments, parameter_types, evidence) = match &owned.kind {
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => (
                arguments.clone(),
                parameter_types.clone(),
                owned.evidence.clone(),
            ),
            _ => return created.clone(),
        };
        let (new_arguments, new_types, changed) = Self::rewrite_arguments(
            &arguments,
            &parameter_types,
            &evidence,
            context,
            definitions,
            lookup,
            cursors,
            folded,
        );
        if !changed {
            return created.clone();
        }
        if let SemanticExpressionKind::NewObject {
            arguments,
            parameter_types,
            ..
        } = &mut owned.kind
        {
            *arguments = new_arguments;
            *parameter_types = new_types;
        }
        Arc::new(owned)
    }

    fn rewrite_call(
        call: &Arc<SemanticExpression>,
        context: &TypeKey,
        definitions: &dyn DefinitionView,
        lookup: &dyn IInstanceFieldLookup,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let mut owned = (**call).clone();
        let (receiver, method) = match &owned.kind {
            SemanticExpressionKind::Call {
                receiver, method, ..
            } => (receiver.clone(), method.clone()),
            _ => return call.clone(),
        };

        // 值类型实例方法的 this 是指针：`bytes[i].ToString("x2")` 编成 ldelema + call，clang 直接把元素地址
        // （il2cpp_array_addr：arr + 32 + i × 元素宽）交过去。接收者是数组元素地址、元素就是方法的声明类型时，
        // 它就是那个元素——C# 的 arr[i].M() 本来就原地作用于元素，可变的方法也一样。
        let mut handled_receiver = false;
        if let (Some(receiver_expr), Some(method_key)) = (&receiver, &method)
            && let Some((array, slot, field_offset, element)) =
                try_slot_expr(receiver_expr, definitions, lookup, context, cursors)
            && field_offset == 0
            && let Some(element_key) = ArrayAddressing::element_key(&element)
            && TypeKey::same_definition(&element_key, &method_key.declaring_type)
        {
            folded.set(folded.get() + 1);
            let element_expr =
                array_element_expr(array, slot, element, receiver_expr.evidence.clone());
            if let SemanticExpressionKind::Call {
                receiver: slot_receiver,
                ..
            } = &mut owned.kind
            {
                *slot_receiver = Some(Arc::new(element_expr));
            }
            handled_receiver = true;
        }
        // 同理，交过去的 this 是值类型字段的地址（`value.resource.IsAllocated`：栈上 StyleValue 的 +8 是 GCHandle resource，
        // 曾写成 `CallUnknown("get_IsAllocated", (long)value + 8)`）：接收者就是那个字段，类型要正好是方法的声明类型。
        if !handled_receiver
            && let (Some(field_receiver), Some(method_key)) = (&receiver, &method)
            && Self::is_address_form(field_receiver)
            && lookup.is_value_type(&method_key.declaring_type, Some(context)) == Some(true)
            && let Some(storage) = Self::referenced_storage(
                field_receiver,
                &method_key.declaring_type,
                context,
                definitions,
                lookup,
                cursors,
            )
        {
            folded.set(folded.get() + 1);
            if let SemanticExpressionKind::Call {
                receiver: slot_receiver,
                ..
            } = &mut owned.kind
            {
                *slot_receiver = Some(Arc::new(storage));
            }
        }

        let (arguments, parameter_types, evidence) = match &owned.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => (
                arguments.clone(),
                parameter_types.clone(),
                owned.evidence.clone(),
            ),
            _ => return Arc::new(owned),
        };
        if arguments.is_empty() {
            return Arc::new(owned);
        }
        let (new_arguments, new_types, rewrote) = Self::rewrite_arguments(
            &arguments,
            &parameter_types,
            &evidence,
            context,
            definitions,
            lookup,
            cursors,
            folded,
        );
        if rewrote
            && let SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } = &mut owned.kind
        {
            *arguments = new_arguments;
            *parameter_types = new_types;
        }
        Arc::new(owned)
    }

    fn rewrite_arguments(
        arguments: &Arc<[SemanticExpression]>,
        parameter_types: &Arc<[TypeConstraint]>,
        evidence: &EvidenceSet,
        context: &TypeKey,
        definitions: &dyn DefinitionView,
        lookup: &dyn IInstanceFieldLookup,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
        folded: &Cell<i32>,
    ) -> (Arc<[SemanticExpression]>, Arc<[TypeConstraint]>, bool) {
        let mut builder: Vec<SemanticExpression> = arguments.to_vec();
        let mut types: Vec<TypeConstraint> = parameter_types.to_vec();
        let mut changed = false;
        for index in 0..builder.len() {
            let declared: Option<TypeConstraint> = types.get(index).cloned();
            let already_by_ref = matches!(declared, Some(TypeConstraint::ManagedByRef { .. }));
            if !already_by_ref && !Self::can_pass_field_address(declared.as_ref()) {
                continue;
            }

            // `ref arr[i]`：形参已是 byref、实参是数组元素地址（arr + 32 + i × 元素宽，元素类型与形参引的同一个），
            // 源码就是那个元素（SplinePoint.AreDifferent(ref a, ref spline.points[index])、Make2D(ref points[i])）。
            if already_by_ref
                && let Some(TypeConstraint::ManagedByRef {
                    ty: Some(referent), ..
                }) = &declared
                && let Some((element_array, element_index, element_offset, element_type)) =
                    try_slot_expr(&builder[index], definitions, lookup, context, cursors)
                && element_offset == 0
                && let Some(referenced_element) = ArrayAddressing::element_key(&element_type)
                && TypeKey::same_definition(&referenced_element, referent)
            {
                let evidence_here = builder[index].evidence.clone();
                builder[index] =
                    array_element_expr(element_array, element_index, element_type, evidence_here);
                folded.set(folded.get() + 1);
                changed = true;
                continue;
            }

            // `ref arr[i].f`：值类型元素里某个字段的地址（arr + 32 + i × 元素宽 + 字段偏移），形参引的就是那个字段的类型
            // （iTween.ColorUpdate 的 `Mathf.SmoothDamp(…, ref colors[2].r, …)` 是 `add x0, arr, #0x40`，.g / .b / .a 再各加 4；
            // 以前写成 `ref (float)ToPointer(Binary<Color[]>("+", array, 64))`）。字段可以嵌几层，只认位移上正好一个、类型对得上的那个。
            if already_by_ref
                && let Some(TypeConstraint::ManagedByRef {
                    ty: Some(field_referent),
                    ..
                }) = &declared
                && let Some((owner_array, owner_index, within_element, owner_element)) =
                    try_slot_expr(&builder[index], definitions, lookup, context, cursors)
                && let Some(owner_key) = ArrayAddressing::element_key(&owner_element)
                && lookup.is_value_type(&owner_key, Some(context)) == Some(true)
                && let Some(element_field) = Self::element_field(
                    &array_element_expr(
                        owner_array,
                        owner_index,
                        owner_element.clone(),
                        builder[index].evidence.clone(),
                    ),
                    &owner_key,
                    within_element,
                    field_referent,
                    lookup,
                    context,
                )
            {
                builder[index] = element_field;
                folded.set(folded.get() + 1);
                changed = true;
                continue;
            }

            // `ref v.x`：形参引的是 T，实参却是一颗结构体 S 本身——S 的地址就是它偏移 0 那个字段的地址，S 的首字段链上有 T 时
            // 交的就是那个字段（trench LeanSmooth.damp(Vector3 …, ref Vector3 currentVelocity, …) 逐分量调 float 版，
            // .y、.z 是 +4、+8 已经收成字段，.x 没有位移，写成了 `ref (float)currentVelocity`）。
            if already_by_ref
                && let Some(TypeConstraint::ManagedByRef {
                    ty: Some(wanted), ..
                }) = &declared
                && let Some(leading) =
                    Self::leading_field_of_referent(&builder[index], wanted, context, lookup)
            {
                builder[index] = leading;
                folded.set(folded.get() + 1);
                changed = true;
                continue;
            }

            let Some(field) = Self::try_field(&builder[index], context, definitions, lookup, None)
            else {
                continue;
            };
            builder[index] = field.clone();
            if !already_by_ref {
                while types.len() < builder.len() {
                    types.push(TypeConstraint::unknown(evidence.clone()));
                }
                types[index] = TypeConstraint::ManagedByRef {
                    ty: Self::referent_of_field(&field),
                    evidence: evidence.clone(),
                    direction: ByRefDirection::Ref,
                    erased_reference: false,
                };
            }

            folded.set(folded.get() + 1);
            changed = true;
        }

        (Arc::from(builder), Arc::from(types), changed)
    }

    /// 形参还没标成 byref，但实参是 `obj + fieldOff` 且结果类型仍是对象本身。
    /// 那是字段地址，不是另一个对象。`Array.Resize(ref slot, n)` 就是这个形状。
    /// 已经是数值形参的不改，避免把算出来的整数收成引用。
    fn can_pass_field_address(declared: Option<&TypeConstraint>) -> bool {
        match declared {
            None => true,
            Some(TypeConstraint::Unknown { .. })
            | Some(TypeConstraint::ManagedReference { .. })
            | Some(TypeConstraint::NativePointer { .. })
            | Some(TypeConstraint::Integer { .. }) => true,
            _ => false,
        }
    }

    /// 沿 `argument` 的结构体类型偏移 0 的字段往里走，走到类型恰是 `wanted` 的那一层；走不到为 null。
    fn leading_field_of_referent(
        argument: &SemanticExpression,
        wanted: &TypeKey,
        context: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<SemanticExpression> {
        // 值类型实例方法的 this 是指向这颗值的指针（ECMA-335 I.8.6.1.5：值类型方法的 this 是托管指针）。
        let start: Option<TypeKey> = if matches!(
            &argument.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) && !context.name.is_empty()
            && lookup.is_value_type(context, Some(context)) == Some(true)
        {
            Some(context.clone())
        } else {
            match &argument.ty {
                TypeConstraint::ManagedValue { ty: value, .. } => Some(value.clone()),
                TypeConstraint::ManagedByRef {
                    ty: Some(referenced),
                    ..
                } => Some(referenced.clone()),
                _ => None,
            }
        };
        let mut owner = start?;
        if TypeKey::same_definition(&owner, wanted) {
            return None;
        }

        let mut current = argument.clone();
        for _depth in 0..4 {
            let binding = lookup.find_instance_field(&owner, 0, Some(context))?;
            let field = field_expr(
                binding.key.clone(),
                Some(Arc::new(current.clone())),
                binding.ty.clone(),
                argument.evidence.clone(),
            );
            if Self::is_referent(&binding.ty, wanted) {
                return Some(field);
            }

            let TypeConstraint::ManagedValue { ty: inner, .. } = &binding.ty else {
                return None;
            };
            owner = inner.clone();
            current = field;
        }

        None
    }

    /// 按引用的位置（`ref` 返回值）上的地址说的是哪处存储，引的类型是 `referent`：数组元素、值类型元素里的字段、
    /// 对象 / 结构体里位移正好对上的字段（落在内嵌结构体的起点时沿首字段走到类型对得上的那一层）。`ref` 要求类型完全一致，
    /// 类型对不上的不认（null，地址照旧留着）。
    fn referenced_storage(
        address: &SemanticExpression,
        referent: &TypeKey,
        context: &TypeKey,
        definitions: &dyn DefinitionView,
        lookup: &dyn IInstanceFieldLookup,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> Option<SemanticExpression> {
        // 返回位上的值套着一层按签名定型的 abi.return_cast：按引用返回时里面就是那枚地址。
        let mut current = address.clone();
        while matches!(
            &current.kind,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1
        ) {
            let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &current.kind else {
                break;
            };
            current = arguments[0].clone();
        }

        if matches!(
            current.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return None;
        }

        if let Some((array, index, within, element_type)) =
            try_slot_expr(&current, definitions, lookup, context, cursors)
            && let Some(element_key) = ArrayAddressing::element_key(&element_type)
        {
            let element = array_element_expr(array, index, element_type, current.evidence.clone());
            if within == 0 && TypeKey::same_definition(&element_key, referent) {
                return Some(element);
            }

            return if lookup.is_value_type(&element_key, Some(context)) == Some(true) {
                Self::element_field(&element, &element_key, within, referent, lookup, context)
            } else {
                None
            };
        }

        if let Some(leading) = Self::leading_field_of_referent(&current, referent, context, lookup)
        {
            return Some(leading);
        }

        let field = Self::try_field(&current, context, definitions, lookup, Some(referent))?;
        if Self::is_referent(&field.ty, referent) {
            Some(field.clone())
        } else {
            Self::leading_field_of_referent(&field, referent, context, lookup)
        }
    }

    /// 字段的类型恰是 ref 引的那个类型（ref 要求类型完全一致：值类型 / 引用 / 枚举比类型定义，基元按 ECMA-335 的元素类型比宽度和有无符号）。
    fn is_referent(ty: &TypeConstraint, wanted: &TypeKey) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => TypeKey::same_definition(key, wanted),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                TypeKey::same_definition(key, wanted)
            }
            TypeConstraint::Enum { ty: key, .. } => TypeKey::same_definition(key, wanted),
            TypeConstraint::Float { width: 32, .. } => {
                wanted.namespace.as_ref() == "System" && wanted.name.as_ref() == "Single"
            }
            TypeConstraint::Float { width: 64, .. } => {
                wanted.namespace.as_ref() == "System" && wanted.name.as_ref() == "Double"
            }
            TypeConstraint::Integer { width: 1, .. } => {
                wanted.namespace.as_ref() == "System" && wanted.name.as_ref() == "Boolean"
            }
            TypeConstraint::Integer {
                is_character: true, ..
            } => wanted.namespace.as_ref() == "System" && wanted.name.as_ref() == "Char",
            TypeConstraint::Integer {
                width: bits,
                signedness: sign,
                ..
            } => {
                wanted.namespace.as_ref() == "System"
                    && match (*bits, wanted.name.as_ref()) {
                        (8, "SByte") | (16, "Int16") | (32, "Int32") | (64, "Int64" | "IntPtr") => {
                            *sign != Signedness::Unsigned
                        }
                        (8, "Byte")
                        | (16, "UInt16")
                        | (32, "UInt32")
                        | (64, "UInt64" | "UIntPtr") => *sign != Signedness::Signed,
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// 值类型元素 `element` 里位移 `within` 处、类型正是 `referent` 的那个字段（可以嵌几层：`arr[i].f`、`arr[i].a.b`）。
    /// 整颗落在 `[within, within + 体积)` 里的字段原样给出，所以引的是结构体时停在那一层。
    ///
    /// C# `new AccessPathResolver(lookup, context).PiecesInSpan(...)`。
    fn element_field(
        element: &SemanticExpression,
        element_type: &TypeKey,
        within: i64,
        referent: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        if within < 0 {
            return None;
        }
        let width = lookup.unboxed_instance_size(referent, Some(context))?;
        if width <= 0 {
            return None;
        }
        let lookup_arc = lookup.self_arc()?;
        let mut resolver = super::access_path_resolver::AccessPathResolver::new(
            lookup_arc,
            Some(context.clone()),
        );
        let pieces = resolver.pieces_in_span(element_type, within, width, 0)?;
        if pieces.len() != 1 {
            return None;
        }
        let piece = &pieces[0];
        if piece.path.is_empty()
            || piece.offset != within
            || !Self::is_referent_sized(
                &piece.path.last()?.ty,
                referent,
                width,
            )
        {
            return None;
        }

        let mut current = element.clone();
        for step in &piece.path {
            current = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: step.key.clone(),
                    receiver: Some(Arc::new(current)),
                    is_static: false,
                },
                ty: step.ty.clone(),
                evidence: element.evidence.clone(),
            };
        }
        Some(current)
    }

    /// 字段的类型就是形参引的那个：值 / 引用 / 枚举类型按定义比，基元按宽度和种类比（float 是 Single、int 是 Int32……）。
    fn is_referent_sized(
        field_type: &TypeConstraint,
        referent: &TypeKey,
        referent_bytes: i32,
    ) -> bool {
        match field_type {
            TypeConstraint::ManagedValue { ty: key, .. } => TypeKey::same_definition(key, referent),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                TypeKey::same_definition(key, referent)
            }
            TypeConstraint::Enum { ty: key, .. } => TypeKey::same_definition(key, referent),
            TypeConstraint::Float { width: bits, .. } => {
                referent.namespace.as_ref() == "System"
                    && matches!(referent.name.as_ref(), "Single" | "Double")
                    && *bits == referent_bytes * 8
            }
            TypeConstraint::Integer { width: 1, .. } => {
                referent.namespace.as_ref() == "System" && referent.name.as_ref() == "Boolean"
            }
            TypeConstraint::Integer { width: bits, .. } => {
                referent.namespace.as_ref() == "System"
                    && !matches!(referent.name.as_ref(), "Single" | "Double" | "Boolean")
                    && *bits == referent_bytes * 8
            }
            _ => false,
        }
    }

    fn referent_of_field(field: &SemanticExpression) -> Option<TypeKey> {
        match &field.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }

    fn try_field(
        argument: &SemanticExpression,
        context: &TypeKey,
        definitions: &dyn DefinitionView,
        lookup: &dyn IInstanceFieldLookup,
        referent: Option<&TypeKey>,
    ) -> Option<SemanticExpression> {
        let mut current = Self::peel(argument);
        let mut offset = 0i64;
        // 结构化后的局部不是 SSA：`a = b + 8; b = a - 8` 顺着定义会绕回来。
        let mut visited: HashSet<i32> = HashSet::new();
        loop {
            // C# while 条件第一项：局部已见过就停。
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && !visited.insert(*id)
            {
                break;
            }
            let peeled = Self::try_peel_offset(&current).or_else(|| {
                let derefed = deref_owned(&current, definitions);
                Self::try_peel_offset(&derefed)
            });
            let Some((inner, extra)) = peeled else {
                break;
            };
            current = inner;
            offset += extra;
        }

        let resolved = Self::peel(&deref_owned(&current, definitions));
        // 对象的字段在对象头之后；值类型（值类型方法的 this、按引用拿着的结构体）没有头，字段从 0 起——位移 0 是这颗值自己的地址，
        // 引的是它还是它的首字段要看引的类型（LeadingFieldOfReferent），这里只认正的位移。
        let owner = Self::owner_type(&resolved, definitions, Some(context))?;
        let threshold = if lookup.is_value_type(&owner, Some(context)) == Some(true) {
            1
        } else {
            16
        };
        if offset < threshold {
            return None;
        }

        // 接收者只在定义是"透明"的（形参 / 字段 / 局部拷贝）时才用定义本身；定义是 new T() / 调用时保留局部，
        // 否则每处 `&display.hit` 都会复制一次分配。
        let receiver = if matches!(
            resolved.kind,
            SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Local { .. }
        ) {
            resolved.clone()
        } else {
            Self::peel(&current)
        };
        Self::field_at(
            &owner,
            offset,
            receiver,
            lookup,
            context,
            &argument.evidence,
            0,
            referent,
        )
    }

    /// 位移正好是某个字段的起点：宿主自己的字段，或者落在内嵌值类型字段里面、正好是里层某个字段的起点
    /// （Cinemachine ConfinerOven 的 `Execute(ref m_Cache.maxCandidate, …)`：this + 144 在结构体字段 m_Cache 里面）。
    /// 以前只查顶层，按引用交出的这种地址留成写回残留、发射成 `ref (List<…>)obj`（CS1510）。
    /// 同一位移上几层都起于此时给最外层，按引用的位置再按被引用类型往里挑。
    fn field_at(
        owner: &TypeKey,
        offset: i64,
        receiver: SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        depth: i32,
        referent: Option<&TypeKey>,
    ) -> Option<SemanticExpression> {
        if let Some(binding) = lookup.find_instance_field(owner, offset, Some(context)) {
            return Some(field_expr(
                binding.key.clone(),
                Some(Arc::new(receiver)),
                binding.ty.clone(),
                evidence.clone(),
            ));
        }

        // 显式布局的联合：同一位移上几个重叠成员（UIElements StyleValue 的 number / length / color / resource 都在 +8）。按引用的位置知道引的是什么类型，
        // 类型正好对得上的唯一那个就是它（`value.resource.IsAllocated`）。
        if let Some(wanted) = referent {
            let overlapping = lookup.instance_fields_at(owner, offset, Some(context));
            if overlapping.len() >= 2 {
                let chosen: Vec<_> = overlapping
                    .iter()
                    .filter(|member| Self::is_referent(&member.ty, wanted))
                    .collect();
                if let [chosen] = chosen.as_slice() {
                    return Some(field_expr(
                        chosen.key.clone(),
                        Some(Arc::new(receiver)),
                        chosen.ty.clone(),
                        evidence.clone(),
                    ));
                }
            }
        }

        // 值类型字段里层的位移按未装箱布局（从这颗值的起点算）。
        if depth < 4
            && let Some((enclosing, start)) =
                lookup.find_enclosing_value_field(owner, offset, Some(context))
            && offset > start
            && let TypeConstraint::ManagedValue { ty: nested, .. } = &enclosing.ty
        {
            let nested_key = nested.clone();
            let outer = field_expr(
                enclosing.key.clone(),
                Some(Arc::new(receiver)),
                enclosing.ty.clone(),
                evidence.clone(),
            );
            return Self::field_at(
                &nested_key,
                offset - start,
                outer,
                lookup,
                context,
                evidence,
                depth + 1,
                referent,
            );
        }

        None
    }

    fn peel(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        for _depth in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = (**operand).clone();
                }
                _ => break,
            }
        }
        current
    }

    fn try_peel_offset(expression: &SemanticExpression) -> Option<(SemanticExpression, i64)> {
        let peeled = Self::peel(expression);
        match &peeled.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" || operator.as_ref() == "add" => {
                if let Some(offset) = SemanticConstants::try_int64(right) {
                    Some(((**left).clone(), offset))
                } else {
                    SemanticConstants::try_int64(left).map(|offset| ((**right).clone(), offset))
                }
            }
            // `ldrb w8, [x19, #136]!` 的写回基址就是 x19 + 136：读 Nullable<T> 的 hasValue 顺手把字段地址留在寄存器里。
            // 写也一样（`str x0, [x19, #80]!` 写完 _anchors，`Array.Resize(ref _anchors, n)` 接着用这个地址）。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | ADDRESS_WRITEBACK | STORE_WRITEBACK
            ) && arguments.len() >= 2 =>
            {
                SemanticConstants::try_int64(&arguments[1])
                    .map(|offset| (arguments[0].clone(), offset))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() >= 2 => {
                SemanticConstants::try_int64(&arguments[0])
                    .map(|offset| (arguments[1].clone(), offset))
            }
            _ => None,
        }
    }

    fn owner_type(
        expression: &SemanticExpression,
        definitions: &dyn DefinitionView,
        context: Option<&TypeKey>,
    ) -> Option<TypeKey> {
        let current = deref_owned(expression, definitions);
        if let SemanticExpressionKind::Parameter { index: -1, .. } = &current.kind
            && let Some(context_key) = context
            && !context_key.name.is_empty()
        {
            return Some(context_key.clone());
        }
        match &current.ty {
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => {
                if let Some(context_key) = context
                    && !context_key.name.is_empty()
                    && matches!(
                        &current.kind,
                        SemanticExpressionKind::Parameter { index: -1, .. }
                    )
                {
                    Some(context_key.clone())
                } else {
                    None
                }
            }
        }
    }
}

/// C# `private sealed class BlockDefinitionOverlay : IReadOnlyDictionary<int, SemanticExpression>`：
/// 全局单定义表之上叠加同块到达定义，失效靠「谁依赖谁」反查表摊还，不逐块克隆整表。
struct BlockDefinitionOverlay<'a> {
    global_definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
    global_dependents: &'a HashMap<i32, Vec<i32>>,
    overrides: HashMap<i32, Arc<SemanticExpression>>,
    invalidated: HashSet<i32>,
    local_dependents: HashMap<i32, HashSet<i32>>,
    local_deps_of: HashMap<i32, Vec<i32>>,
}

impl<'a> BlockDefinitionOverlay<'a> {
    fn new(
        global_definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
        global_dependents: &'a HashMap<i32, Vec<i32>>,
    ) -> Self {
        Self {
            global_definitions,
            global_dependents,
            overrides: HashMap::new(),
            invalidated: HashSet::new(),
            local_dependents: HashMap::new(),
            local_deps_of: HashMap::new(),
        }
    }

    /// C# `Update`：一句 `local = value` 到达后，只失效依赖它的既有映射。
    pub fn update(&mut self, statement: &SemanticStatement) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            return;
        };
        let target_id = *target_id;

        // 仅失效依赖 target.Id 的既有映射，保持与全量扫描严格等价但摊还 O(1)。
        let global_dependents = self.global_dependents;
        if let Some(g_deps) = global_dependents.get(&target_id) {
            for key in g_deps.iter().copied() {
                if key != target_id && !self.overrides.contains_key(&key) {
                    self.invalidated.insert(key);
                }
            }
        }

        let local_deps: Vec<i32> = self
            .local_dependents
            .get(&target_id)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();
        for key in local_deps {
            if key != target_id {
                self.remove_override(key);
                self.invalidated.insert(key);
            }
        }

        self.remove_override(target_id);
        if ByRefFieldAddressFolding::uses_local(value, target_id) {
            self.invalidated.insert(target_id);
            return;
        }

        self.invalidated.remove(&target_id);
        self.overrides.insert(target_id, value.clone());
        let mut used: Vec<i32> = Vec::new();
        for node in SemanticExpressionWalk::all(Some(value)) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && *id != target_id
            {
                used.push(*id);
                self.local_dependents
                    .entry(*id)
                    .or_default()
                    .insert(target_id);
            }
        }

        if !used.is_empty() {
            self.local_deps_of.insert(target_id, used);
        }
    }

    fn remove_override(&mut self, key: i32) {
        if self.overrides.remove(&key).is_none() {
            return;
        }

        if let Some(used) = self.local_deps_of.remove(&key) {
            for dep in used {
                if let Some(set) = self.local_dependents.get_mut(&dep) {
                    set.remove(&key);
                }
            }
        }
    }

    /// C# `TryGetValue`。
    pub fn try_get_value(&self, key: i32) -> Option<Arc<SemanticExpression>> {
        if let Some(value) = self.overrides.get(&key) {
            return Some(value.clone());
        }
        if self.invalidated.contains(&key) {
            return None;
        }
        self.global_definitions.get(&key).cloned()
    }

    /// C# `ContainsKey`。
    #[allow(dead_code)]
    pub fn contains_key(&self, key: i32) -> bool {
        self.overrides.contains_key(&key)
            || (!self.invalidated.contains(&key) && self.global_definitions.contains_key(&key))
    }

    /// C# `Keys`（overlay 的键在先，全局未被遮蔽/失效的键在后）。
    pub fn keys(&self) -> Vec<i32> {
        let mut result: Vec<i32> = self.overrides.keys().copied().collect();
        result.extend(
            self.global_definitions
                .keys()
                .copied()
                .filter(|k| !self.overrides.contains_key(k) && !self.invalidated.contains(k)),
        );
        result
    }

    /// C# `Values`。
    #[allow(dead_code)]
    pub fn values(&self) -> Vec<Arc<SemanticExpression>> {
        self.keys().iter().map(|k| self[*k].clone()).collect()
    }

    /// C# `Count`。
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.overrides.len()
            + self
                .global_definitions
                .keys()
                .filter(|k| !self.overrides.contains_key(*k) && !self.invalidated.contains(*k))
                .count()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// C# `GetEnumerator`（Rust 惯例：返回一次快照迭代的键值对集）。
    pub fn iter(&self) -> Vec<(i32, Arc<SemanticExpression>)> {
        self.keys()
            .into_iter()
            .map(|k| (k, self[k].clone()))
            .collect()
    }
}

/// C# 索引器 `this[int key]`：找不到时抛 `KeyNotFoundException`，此处 panic 同义。
impl Index<i32> for BlockDefinitionOverlay<'_> {
    type Output = Arc<SemanticExpression>;

    fn index(&self, key: i32) -> &Self::Output {
        if let Some(value) = self.overrides.get(&key) {
            return value;
        }
        if self.invalidated.contains(&key) {
            panic!("key not found in BlockDefinitionOverlay: {key}");
        }
        match self.global_definitions.get(&key) {
            Some(value) => value,
            None => panic!("key not found in BlockDefinitionOverlay: {key}"),
        }
    }
}

impl DefinitionView for BlockDefinitionOverlay<'_> {
    fn get_def(&self, id: i32) -> Option<Arc<SemanticExpression>> {
        self.try_get_value(id)
    }

    fn snapshot(&self) -> IndexMap<i32, Arc<SemanticExpression>> {
        self.iter().into_iter().collect()
    }
}
