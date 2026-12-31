//! Port of `Khymics.Decompiler/Semantics/CalleeOutlining.Constructors.cs` (partial).
//!
//! NOTE(port): 本文件是 `CalleeOutliningFolding` 的 partial 续篇（中心文件在
//! `callee_outlining.rs`，F3）。`CtorlessAllocations` / `ConstructionTriggers`（含其
//! 辅助 `TryLocalBlockAllocation`）/ `ArgumentlessNewObjects` /
//! `InaccessibleWritesToNewObject` / `BaseConstructorTriggers` 等 Trigger 收集，
//! 与 `CallsConstructorOf` / `EmptyParameterlessConstructor` / `IsEffectFree` /
//! `TryEmptyConstructors` 都落地于此。Rust 里 RuntimeIntrinsic 没有 `operation`
//! 字段，`Operation: RuntimeOperation.ObjectNew` 按名字 `object_new` 认（见
//! semantic_ir TODO(port)）；`CtorlessAllocations` 里 `call.*` 的
//! `Operation is not (ObjectNew|WriteBarrier|MemoryBarrier|ClassInit|MetadataInit)`
//! 排除臂按规范名/原始名降级。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::allocation_ctor_folding::AllocationCtorFolding;
use super::callee_outlining::{CalleeOutliningFolding, Trigger};
use super::callee_outlining_facts::{ICalleeOutliningFacts, OutliningCandidate};
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::is_primitive_value_type;

impl CalleeOutliningFolding {
    /// 分配之后没有构造调用的对象：局部 → 分配的类型。局部的每次赋值都是同一 T 的分配、或拷贝同组的局部
    /// （clang 把几处分配的同一段构造尾巴合并时，φ 汇合的那颗值）。方法里出现 T 的 `.ctor` 调用，或这组局部
    /// 被交给没解析出目标的调用（可能就是那次构造），这个类型整组都不算。
    pub(crate) fn ctorless_allocations(method: &SemanticMethod) -> IndexMap<i32, TypeKey> {
        let mut assignments: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            assignments.entry(*id).or_default().push(value.clone());
        }

        let definitions = SemanticDefinitions::collect(method);
        let mut types: IndexMap<i32, TypeKey> = IndexMap::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (id, values) in &assignments {
                let id = *id;
                if types.contains_key(&id) {
                    continue;
                }

                let mut common: Option<TypeKey> = None;
                for value in values {
                    let known: Option<TypeKey> = match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.as_ref() == "object_new"
                                && matches!(
                                    &value.ty,
                                    TypeConstraint::ManagedReference { ty: Some(_), .. }
                                ) =>
                        {
                            match &value.ty {
                                TypeConstraint::ManagedReference {
                                    ty: Some(allocated),
                                    ..
                                } => Some(allocated.clone()),
                                _ => None,
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "object_new" && !arguments.is_empty() => {
                            // 类型在 klass 那一颗实参上（共享泛型里嵌套类型的分配，g4 BigoBaseAd<T>.GetBid：结果局部的类型这时还是整数）。
                            AllocationCtorFolding::type_of_unknown_new(value, &definitions, false)
                        }
                        SemanticExpressionKind::Local { id: source, .. } => {
                            types.get(source).cloned()
                        }
                        _ => None,
                    };
                    let Some(known) = known else {
                        common = None;
                        break;
                    };
                    if let Some(seen) = &common
                        && !TypeKey::same_definition(seen, &known)
                    {
                        common = None;
                        break;
                    }
                    common = Some(known);
                }

                if let Some(found) = common {
                    types.insert(id, found);
                    changed = true;
                }
            }
        }

        if types.is_empty() {
            return types;
        }

        let mut constructed: Vec<TypeKey> = Vec::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            match &node.kind {
                SemanticExpressionKind::Call {
                    method: Some(constructor),
                    ..
                } if constructor.name.as_ref() == ".ctor" => {
                    constructed.push(constructor.declaring_type.clone());
                }
                // NOTE(port): C# 的
                // `Operation is not (ObjectNew|WriteBarrier|MemoryBarrier|ClassInit|MetadataInit)`
                // 排除臂无 IR 字段，按规范名/原始名降级（`call.*` 本身不含这些规范名）。
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref().starts_with("call.")
                    && !matches!(
                        name.as_ref(),
                        "object_new"
                            | "il2cpp.object_new"
                            | "call.object_new"
                            | "write_barrier"
                            | "il2cpp.write_barrier"
                            | "call.write_barrier"
                            | "memory_barrier"
                            | "il2cpp.memory_barrier"
                            | "call.memory_barrier"
                            | "class_init"
                            | "il2cpp.class_init"
                            | "call.class_init"
                            | "metadata_init"
                            | "il2cpp.metadata_init"
                            | "call.metadata_init"
                    ) =>
                {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && let Some(passed) = types.get(id)
                        {
                            constructed.push(passed.clone());
                        }
                    }
                }
                _ => {}
            }
        }

        for id in types.keys().copied().collect::<Vec<_>>() {
            if constructed
                .iter()
                .any(|ty| TypeKey::same_definition(ty, &types[&id]))
            {
                types.shift_remove(&id);
            }
        }

        types
    }

    /// 分配之后对新对象的字段写：内联构造的触发点，候选取分配类型的实例构造函数。构造体的第一步也可以是对新对象的一次直接调用
    /// （MaxMediationAdapter 的 `new MaxAdInfo(adInfo)`，构造体就是 `Update(maxNativeInfo)`），那次调用同样是触发点。
    pub(crate) fn construction_triggers(
        block: &SemanticBlock,
        index: usize,
        constructions: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Vec<Trigger> {
        let mut result = Vec::new();
        let statement = &block.statements[index];

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } = &target.kind
            && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
        {
            let ty = constructions
                .get(id)
                .cloned()
                .or_else(|| Self::try_local_block_allocation(block, index, *id, definitions));
            if let Some(ty) = ty
                && let Some(member) = facts.resolve_field(key)
            {
                result.push(Trigger {
                    member,
                    receiver: Some(receiver.clone()),
                    constructing: Some(ty),
                    base_constructor: None,
                });
            }
        }

        let called: Option<&Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Assign { value, .. }
                if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                Some(value)
            }
            _ => None,
        };
        // 构造体里调虚方法（`AsInt = aData`）或直接基类构造（`GameAction..ctor`）也是这样：新对象的类型是确定的。
        if let Some(called) = called
            && let SemanticExpressionKind::Call {
                method: Some(target),
                receiver: Some(callee),
                ..
            } = &called.kind
            && let SemanticExpressionKind::Local { id: callee_id, .. } = &callee.kind
        {
            let ty = constructions.get(callee_id).cloned().or_else(|| {
                Self::try_local_block_allocation(block, index, *callee_id, definitions)
            });
            if let Some(ty) = ty
                && let Some(member) = facts.resolve_method(target)
            {
                result.push(Trigger {
                    member,
                    receiver: Some(callee.clone()),
                    constructing: Some(ty),
                    base_constructor: None,
                });
            }
        }

        result
    }

    /// 同一局部在不同分支里分配不同派生类（如工厂方法多分支均写入 `x21 = object_new(SubClass_k); x21..ctor(baseArgs)`）：
    /// 全方法口径的 `CtorlessAllocations` 因多类型合并为空，但本块内紧邻分配处的对象类型完全确定。
    fn try_local_block_allocation(
        block: &SemanticBlock,
        before_index: usize,
        local_id: i32,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<TypeKey> {
        for j in (0..before_index).rev() {
            let prev = &block.statements[j];
            let SemanticStatementKind::Assign { target, value } = &prev.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: assigned, .. } = &target.kind else {
                continue;
            };
            if *assigned != local_id {
                continue;
            }

            let found: Option<TypeKey> = match &value.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "object_new"
                        && matches!(
                            &value.ty,
                            TypeConstraint::ManagedReference { ty: Some(_), .. }
                        ) =>
                {
                    match &value.ty {
                        TypeConstraint::ManagedReference {
                            ty: Some(known), ..
                        } => Some(known.clone()),
                        _ => None,
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "object_new" =>
                {
                    AllocationCtorFolding::type_of_unknown_new(value, definitions, false)
                }
                _ => None,
            };
            let found = match found {
                Some(found) if !found.name.is_empty() => found,
                _ => return None,
            };

            // 若本块分配与当前触发点之间已经调过该类型自己的构造函数，则不算未构造分配。
            for k in (j + 1)..before_index {
                if SemanticExpressionWalk::all_statement(&block.statements[k])
                    .iter()
                    .any(|node| {
                        matches!(
                            &node.kind,
                            SemanticExpressionKind::Call {
                                method: Some(constructor),
                                ..
                            } if constructor.name.as_ref() == ".ctor"
                                && TypeKey::same_definition(
                                    &constructor.declaring_type,
                                    &found
                                )
                        )
                    })
                {
                    return None;
                }
            }

            return Some(found);
        }

        None
    }

    /// 已经写成 `x = new T()` 的分配（基类构造还是一次调用，分配和它已经折在一起）：之后写 x 上从这里访问不到的成员，
    /// 源码写不出这句，只能是 T 的带参构造被内联了（`new SkillAction(data)` 里 `SkillData = data`）。局部 → T，局部只赋值这一次。
    pub(crate) fn argumentless_new_objects(method: &SemanticMethod) -> IndexMap<i32, TypeKey> {
        let mut result: IndexMap<i32, TypeKey> = IndexMap::new();
        let mut writes: IndexMap<i32, i32> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            *writes.entry(*id).or_insert(0) += 1;
            if let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } = &value.kind
                && arguments.is_empty()
                && members.is_empty()
                && matches!(value.ty, TypeConstraint::ManagedReference { .. })
            {
                result.insert(*id, object_type.clone());
            }
        }

        for (id, count) in &writes {
            if *count != 1 {
                result.shift_remove(id);
            }
        }

        result
    }

    pub(crate) fn inaccessible_writes_to_new_object(
        statement: &SemanticStatement,
        allocated: &IndexMap<i32, TypeKey>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Vec<Trigger> {
        let mut result = Vec::new();
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return result;
        };
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &target.kind
        else {
            return result;
        };
        let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
            return result;
        };

        let mut constructed: Option<TypeKey> = allocated.get(id).cloned();
        if constructed.is_none()
            && let TypeConstraint::ManagedValue { ty: value_type, .. } = &receiver.ty
            && !is_primitive_value_type(value_type)
        {
            // 只读/私有字段落在值类型局部上（如 readonly struct UniTask.Awaiter 的 `awaiter.task = task`）：
            // C# 源码里写不出对只读/私有结构体字段的直接赋值（CS0191 / CS0122），它来自内联的值类型构造函数。
            constructed = Some(value_type.clone());
        }

        if let Some(ty) = constructed
            && let Some(member) = facts.resolve_field(key)
            && facts.is_writable(caller, &member) == Some(false)
        {
            result.push(Trigger {
                member,
                receiver: Some(receiver.clone()),
                constructing: Some(ty),
                base_constructor: None,
            });
        }

        result
    }

    /// 派生类构造里被内联的直接基类构造。C# 的构造一定先调直接基类的某个构造（ECMA-334 §15.11），体里却看不到时就是内联了：
    /// - this 上的构造调用落在更上面的类型（`BulletNormal() : base(UnitType.Bullet)`，UnitType 其实是 BulletBase() 传给 UnitBase 的）；
    /// - 直接基类没有可访问的无参构造（隐式的 `: base()` 编不过）、体里在写 this 的字段（`HpRecoverSkillAction(SkillData data) : base(data)`）。
    ///
    /// 候选取直接基类的实例构造函数，写回之后发射成 `: base(args)`。
    pub(crate) fn base_constructor_triggers(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Vec<Trigger> {
        let mut result = Vec::new();
        if method.is_static || method.method.name.as_ref() != ".ctor" {
            return result;
        }
        let Some(direct) = facts.base_type(&method.method.declaring_type) else {
            return result;
        };
        if Self::calls_constructor_of(method, &direct) {
            return result;
        }

        if let SemanticStatementKind::Expression { value } = &statement.kind
            && let SemanticExpressionKind::Call {
                method: Some(constructor),
                receiver: Some(receiver),
                ..
            } = &value.kind
            && constructor.name.as_ref() == ".ctor"
            && matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index, .. } if *index < 0
            )
            && !TypeKey::same_definition(&constructor.declaring_type, &method.method.declaring_type)
            && let Some(called) = facts.resolve_method(constructor)
        {
            result.push(Trigger {
                member: called,
                receiver: Some(receiver.clone()),
                constructing: None,
                base_constructor: Some(direct.clone()),
            });
        }

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Field {
                key,
                receiver: Some(written),
                ..
            } = &target.kind
            && matches!(
                &written.kind,
                SemanticExpressionKind::Parameter { index, .. } if *index < 0
            )
            && let Some(field) = facts.resolve_field(key)
        {
            let has_parameterless =
                facts
                    .constructors(&method.method, &direct)
                    .iter()
                    .any(|candidate| {
                        facts.body(candidate).is_some_and(|body| {
                            body.parameters.iter().all(|parameter| {
                                matches!(
                                    &parameter.kind,
                                    SemanticExpressionKind::Parameter { index, .. } if *index < 0
                                )
                            })
                        })
                    });
            if !has_parameterless {
                result.push(Trigger {
                    member: field,
                    receiver: Some(written.clone()),
                    constructing: None,
                    base_constructor: Some(direct.clone()),
                });
            }
        }

        result
    }

    pub(crate) fn calls_constructor_of(method: &SemanticMethod, ty: &TypeKey) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::roots)
            .flat_map(|root| SemanticExpressionWalk::all(Some(&root)))
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Call { method: Some(constructor), receiver: Some(receiver), .. }
                    if constructor.name.as_ref() == ".ctor"
                        && matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0)
                        && TypeKey::same_definition(&constructor.declaring_type, ty))
            })
    }

    /// 构造效果没有对上任何带参构造的分配：T 有可访问、体里没有任何效果的无参构造时，就是 `new T()`。
    pub(crate) fn try_empty_constructors(
        method: &SemanticMethod,
        constructions: &IndexMap<i32, TypeKey>,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<SemanticMethod> {
        if constructions.is_empty() {
            return None;
        }
        let mut empty: IndexMap<TypeKey, Option<(OutliningCandidate, SemanticMethod)>> =
            IndexMap::new();
        let mut inserted = 0;
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some(builder) = statements.as_mut() {
                    builder.push(statement.clone());
                }
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                if !matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "object_new")
                {
                    continue;
                }
                let Some(ty) = constructions.get(id) else {
                    continue;
                };
                let constructor = empty
                    .entry(ty.clone())
                    .or_insert_with(|| {
                        Self::empty_parameterless_constructor(&method.method, ty, facts)
                    })
                    .clone();
                let Some(_found) = constructor else {
                    continue;
                };
                let builder = statements.get_or_insert_with(|| block.statements[..=index].to_vec());
                let last = builder.len() - 1;
                builder[last] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::NewObject {
                                object_type: ty.clone(),
                                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                                members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                                collection_items: Arc::from(Vec::<
                                    khymics_core::ir::CollectionInitializerItem,
                                >::new(
                                )),
                            },
                            ty: TypeConstraint::ManagedReference {
                                ty: Some(ty.clone()),
                                evidence: statement.evidence.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        }),
                    },
                    evidence: statement.evidence.clone(),
                };
                inserted += 1;
            }
            blocks.push(match statements {
                None => block.clone(),
                Some(statements) => SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            });
        }

        if inserted == 0 {
            None
        } else {
            Some(super::access_path_folding::AccessPathFolding::with_blocks(
                method, blocks,
            ))
        }
    }

    pub(crate) fn empty_parameterless_constructor(
        caller: &MethodKey,
        ty: &TypeKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<(OutliningCandidate, SemanticMethod)> {
        for candidate in facts.constructors(caller, ty) {
            if let Some(template) = facts.body(&candidate)
                && template
                    .parameters
                    .iter()
                    .all(|parameter| matches!(&parameter.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0))
                && Self::is_effect_free(&template, facts)
            {
                return Some((candidate, template));
            }
        }
        None
    }

    /// 体里没有任何效果：只有返回、跳转，和纯读取器的调用（空的基类构造）。
    pub(crate) fn is_effect_free(
        template: &SemanticMethod,
        facts: &dyn ICalleeOutliningFacts,
    ) -> bool {
        template
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .all(|statement| match &statement.kind {
                SemanticStatementKind::Return { value: None } => true,
                SemanticStatementKind::Branch { .. } => true,
                SemanticStatementKind::Expression { value }
                    if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
                {
                    facts
                        .pure_reads(value)
                        .is_some_and(|reads| reads.is_empty())
                }
                _ => false,
            })
    }
}
