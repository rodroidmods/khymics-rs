//! Port of `Khymics.Decompiler/Semantics/LeftoverAllocationFolding.cs` (255 lines).
//!
//! 分配之后构造被内联、又没能按构造体比回去的对象：`Object::New(klass)` 后面只剩字段写。
//! T 没有无参构造时写不成 `new T()`。这段代码的语义就是「一个未初始化的 T，再写这几个字段」，
//! C# 里正好有这个 API（`RuntimeHelpers.GetUninitializedObject`）。
//!
//! `SinkClassChoices`（几个类共用一段构造尾巴时各条路 sink 成一次 `new T(args)`）
//! 与 `Rewrite`（`object_new` → `GetUninitializedObject` / select 两边各一个 `new`）均已落地。
//! NOTE(port): C# 按 `RuntimeOperation.ObjectNew` 认分配；Rust RuntimeIntrinsic 无 operation
//! 字段，按名字 `object_new` 认（见 semantic_ir TODO(port)）。
//! Rust trait 对象无法同时实现两个 trait 后再 cast，故 `IConstructorSignatureLookup`
//! 作为独立参数传入（C# 里是 `lookup as IConstructorSignatureLookup`）。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticMethod, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{SemanticExpressionWalk, SemanticStatement};

use super::allocation_ctor_folding::AllocationCtorFolding;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IConstructorSignatureLookup, IInstanceFieldLookup};

pub const UNINITIALIZED_NAME: &str = "GetUninitializedObject";

fn uninitialized_method() -> MethodKey {
    MethodKey::new(
        TypeKey::new(
            "mscorlib.dll",
            "System.Runtime.CompilerServices",
            "RuntimeHelpers",
        ),
        UNINITIALIZED_NAME,
    )
}

pub struct LeftoverAllocationFolding;

impl LeftoverAllocationFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        constructors: Option<&dyn IConstructorSignatureLookup>,
    ) -> SemanticMethod {
        let method = Self::sink_class_choices(method, lookup, constructors);
        let definitions = SemanticDefinitions::collect(&method);
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        let mut changed = false;
        for block in &method.blocks {
            let mut statements: Vec<khymics_core::ir::SemanticStatement> = Vec::new();
            let mut block_changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::rewrite(&expression, &definitions, constructors)
                    },
                    true,
                );
                block_changed |= next != *statement;
                statements.push(next);
            }
            changed |= block_changed;
            blocks.push(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }
        if !changed {
            return method;
        }
        super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks)
    }

    /// 几个类共用一段构造尾巴：各条路只装 klass（`x8 = BulletNormal` / `x8 = BulletSky`），
    /// 汇合处 `x0 = object_new(x8); x0..ctor(args)`。每条路就是一次 `new T(args)`。
    fn sink_class_choices(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        constructors: Option<&dyn IConstructorSignatureLookup>,
    ) -> SemanticMethod {
        let mut blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::statement_successors(block) {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }

        let mut reads: IndexMap<i32, i32> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let target_local = match &statement.kind {
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    Some(target.clone())
                }
                _ => None,
            };
            for local in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &local.kind
                    && !target_local
                        .as_ref()
                        .is_some_and(|target| Arc::ptr_eq(target, &local))
                {
                    *reads.entry(*id).or_insert(0) += 1;
                }
            }
        }

        let mut changed = false;
        let join_blocks: Vec<SemanticBlock> = method.blocks.clone();
        for join in &join_blocks {
            let Some((result, chooser, constructor, arguments, at, constructed)) =
                Self::allocation(&blocks[&join.id], &blocks, &predecessors)
            else {
                continue;
            };
            let chooser_id = match &chooser.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => continue,
            };
            let result_id = match &result.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => continue,
            };
            if reads.get(&chooser_id).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(arms) = predecessors.get(&join.id).filter(|arms| arms.len() >= 2) else {
                continue;
            };
            let arms: Vec<i32> = arms.clone();

            // 实参得在各条路上就算好了，不能用到汇合块里新算的值。
            let mut local_in_join: IndexSet<i32> = IndexSet::new();
            for statement in blocks[&join.id].statements[..at].iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    local_in_join.insert(*id);
                }
            }
            let arguments_use_join_local = arguments.iter().any(|argument| {
                SemanticExpressionWalk::all(Some(&Arc::new(argument.clone())))
                    .iter()
                    .any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. }
                            if local_in_join.contains(id))
                    })
            });
            if arguments_use_join_local {
                continue;
            }

            let constructor_method = match &constructor.kind {
                SemanticExpressionKind::Call { method, .. } => method.clone(),
                _ => continue,
            };
            let mut plans: Vec<(i32, usize, TypeKey)> = Vec::new();
            let mut plan_ok = true;
            for arm in &arms {
                let arm_block = &blocks[arm];
                let mut index = arm_block.statements.len() as i32 - 1;
                while index >= 0 {
                    let statement = &arm_block.statements[index as usize];
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == chooser_id)
                    {
                        break;
                    }
                    index -= 1;
                }
                if index < 0 {
                    plan_ok = false;
                    break;
                }
                let successors: IndexSet<i32> =
                    SemanticReachability::statement_successors(arm_block)
                        .into_iter()
                        .collect();
                if successors.len() != 1 {
                    plan_ok = false;
                    break;
                }
                let SemanticStatementKind::Assign { value: klass, .. } =
                    &arm_block.statements[index as usize].kind
                else {
                    plan_ok = false;
                    break;
                };
                let empty: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
                let probe = Self::object_new_probe(klass);
                let Some(ty) = AllocationCtorFolding::type_of_unknown_new(&probe, &empty, false)
                else {
                    plan_ok = false;
                    break;
                };
                if let Some(owner) = constructor_method.as_ref().map(|m| &m.declaring_type)
                    && lookup.is_some_and(|l| {
                        l.is_assignable_to(&ty, owner, Some(&method.method.declaring_type))
                            == Some(false)
                    })
                {
                    plan_ok = false;
                    break;
                }
                plans.push((*arm, index as usize, ty));
            }
            if !plan_ok || plans.len() != arms.len() {
                continue;
            }

            let arguments_values: Vec<SemanticExpression> = arguments.to_vec();
            let constructor_evidence = constructor.evidence.clone();
            let constructor_parameter_types = match &constructor.kind {
                SemanticExpressionKind::Call {
                    parameter_types, ..
                } => parameter_types.clone(),
                _ => Arc::from(Vec::new()),
            };
            for (arm, index, ty) in &plans {
                let own = AllocationCtorFolding::inlined_parameterless_constructor(
                    ty,
                    constructor_method.as_ref().map(|m| &m.declaring_type),
                    arguments_values.len() as i32,
                    constructors,
                );
                let created = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: ty.clone(),
                        arguments: Arc::from(if own {
                            Vec::new()
                        } else {
                            arguments_values.clone()
                        }),
                        parameter_types: if own {
                            Arc::from(Vec::new())
                        } else {
                            constructor_parameter_types.clone()
                        },
                        members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                        collection_items: Arc::from(Vec::<
                            khymics_core::ir::CollectionInitializerItem,
                        >::new()),
                    },
                    ty: TypeConstraint::ManagedReference {
                        ty: Some(ty.clone()),
                        evidence: constructor_evidence.clone(),
                    },
                    evidence: constructor_evidence.clone(),
                });
                let arm_block = blocks[arm].clone();
                let mut kept: Vec<SemanticStatement> = arm_block.statements.to_vec();
                kept.remove(*index);
                let insert_at = kept.len().saturating_sub(1);
                kept.insert(
                    insert_at,
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: result.clone(),
                            value: created,
                        },
                        evidence: constructor_evidence.clone(),
                    },
                );
                blocks.insert(
                    *arm,
                    SemanticBlock {
                        id: arm_block.id,
                        statements: Arc::from(kept),
                        exception_successors: arm_block.exception_successors.clone(),
                    },
                );
                let _ = result_id;
            }

            let join_block = blocks[&join.id].clone();
            let mut join_statements: Vec<SemanticStatement> = join_block.statements.to_vec();
            join_statements.remove(at);
            blocks.insert(
                join.id,
                SemanticBlock {
                    id: join_block.id,
                    statements: Arc::from(join_statements),
                    exception_successors: join_block.exception_successors.clone(),
                },
            );
            let constructed_at = if constructed == join.id { at } else { 0 };
            let constructed_block = blocks[&constructed].clone();
            let mut constructed_statements: Vec<SemanticStatement> =
                constructed_block.statements.to_vec();
            if constructed_at < constructed_statements.len() {
                constructed_statements.remove(constructed_at);
            }
            blocks.insert(
                constructed,
                SemanticBlock {
                    id: constructed_block.id,
                    statements: Arc::from(constructed_statements),
                    exception_successors: constructed_block.exception_successors.clone(),
                },
            );
            changed = true;
        }

        if changed {
            let ordered: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| blocks[&block.id].clone())
                .collect();
            super::access_path_folding::AccessPathFolding::with_blocks(&method, ordered)
        } else {
            method
        }
    }

    fn object_new_probe(klass: &SemanticExpression) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("object_new"),
                arguments: Arc::from(vec![klass.clone()]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: klass.ty.clone(),
            evidence: klass.evidence.clone(),
        })
    }

    /// 分配和紧跟着的构造：调用切块时构造可能在唯一后继的开头。
    /// 返回 (result 局部, chooser 局部, .ctor 调用结点, 其实参, 分配语句下标, 构造所在块)。
    fn allocation(
        block: &SemanticBlock,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Vec<SemanticExpression>,
        usize,
        i32,
    )> {
        for index in 0..block.statements.len() {
            let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind
            else {
                continue;
            };
            let SemanticExpressionKind::Local { id: result_id, .. } = &target.kind else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                continue;
            };
            if name.as_ref() != "object_new" || arguments.is_empty() {
                continue;
            }
            let SemanticExpressionKind::Local { .. } = &arguments[0].kind else {
                continue;
            };
            let chooser = Arc::new(arguments[0].clone());
            let result = target.clone();

            let (next_stmt, owner_block): (Option<SemanticStatement>, i32) = if index + 1
                < block.statements.len()
                && !matches!(
                    block.statements[index + 1].kind,
                    SemanticStatementKind::Branch { .. }
                ) {
                (Some(block.statements[index + 1].clone()), block.id)
            } else if index + 1 < block.statements.len()
                && let SemanticStatementKind::Branch { target_block } =
                    &block.statements[index + 1].kind
                && predecessors
                    .get(target_block)
                    .is_some_and(|from| from.len() == 1)
                && blocks
                    .get(target_block)
                    .is_some_and(|target| !target.statements.is_empty())
            {
                (
                    Some(blocks[target_block].statements[0].clone()),
                    *target_block,
                )
            } else {
                (None, -1)
            };
            let Some(next_stmt) = next_stmt else {
                continue;
            };
            if let SemanticStatementKind::Expression { value: call } = &next_stmt.kind
                && let SemanticExpressionKind::Call {
                    method: Some(call_method),
                    receiver: Some(receiver),
                    arguments: call_arguments,
                    ..
                } = &call.kind
                && call_method.name.as_ref() == ".ctor"
                && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == *result_id)
            {
                return Some((
                    result,
                    chooser,
                    call.clone(),
                    call_arguments.to_vec(),
                    index,
                    owner_block,
                ));
            }
        }
        None
    }

    fn rewrite(
        expression: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        constructors: Option<&dyn IConstructorSignatureLookup>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
            name,
            arguments,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
        } = &expression.kind
        else {
            return expression.clone();
        };
        let _ = (
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
        );
        if name.as_ref() != "object_new" || arguments.is_empty() {
            return expression.clone();
        }
        let klass = &arguments[0];
        let evidence = &expression.evidence;
        let derefed_klass = SemanticDefinitions::deref(&Arc::new(klass.clone()), definitions);

        // 尾巴合并把两次 new 收成一次，klass 是选择（`object_new(c ? A : B)`）：每边一个 new。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: select_name,
            arguments: select_args,
            ..
        } = &derefed_klass.kind
            && select_name.as_ref() == "ssa.select"
            && select_args.len() == 3
            && let Some(yes) = Self::new_of_class(&select_args[1], definitions, constructors)
            && let Some(no) = Self::new_of_class(&select_args[2], definitions, constructors)
        {
            let mut new_args: Vec<SemanticExpression> = select_args.to_vec();
            new_args[1] = yes;
            new_args[2] = no;
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: select_name.clone(),
                    arguments: Arc::from(new_args),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: TypeConstraint::Unknown {
                    evidence: evidence.clone(),
                },
                evidence: expression.evidence.clone(),
            });
        }

        let object_type = TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
            evidence: evidence.clone(),
        };
        let type_argument = TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("mscorlib.dll", "System", "Type")),
            evidence: evidence.clone(),
        };
        let created = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(uninitialized_method()),
                display_name: Arc::from(UNINITIALIZED_NAME),
                receiver: None,
                arguments: Arc::from(vec![(*derefed_klass).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![type_argument]),
                structure_return: None,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            ty: object_type,
            evidence: evidence.clone(),
        });

        // 转成分配的那个类（类字面量自己的类型是 System.Type，不能拿它当目标）。
        let object_new_probe = |klass_expr: &SemanticExpression| -> SemanticExpression {
            SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("object_new"),
                    arguments: Arc::from(vec![klass_expr.clone()]),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: klass_expr.ty.clone(),
                evidence: klass_expr.evidence.clone(),
            }
        };
        let probe = Arc::new(object_new_probe(&derefed_klass));
        let empty: indexmap::IndexMap<i32, Arc<SemanticExpression>> = indexmap::IndexMap::new();
        if let Some(allocated) = AllocationCtorFolding::type_of_unknown_new(&probe, &empty, false) {
            return Self::cast(
                created,
                TypeConstraint::ManagedReference {
                    ty: Some(allocated),
                    evidence: evidence.clone(),
                },
                evidence,
            );
        }
        if matches!(&expression.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if !(key.namespace.as_ref() == "System" && key.name.as_ref() == "Type"))
        {
            return Self::cast(created, expression.ty.clone(), evidence);
        }
        created
    }

    fn cast(
        value: Arc<SemanticExpression>,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: value,
            },
            ty,
            evidence: evidence.clone(),
        })
    }

    fn new_of_class(
        klass: &SemanticExpression,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        constructors: Option<&dyn IConstructorSignatureLookup>,
    ) -> Option<SemanticExpression> {
        let derefed = SemanticDefinitions::deref(&Arc::new(klass.clone()), definitions);
        let probe = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("object_new"),
                arguments: Arc::from(vec![(*derefed).clone()]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: derefed.ty.clone(),
            evidence: derefed.evidence.clone(),
        });
        let empty: indexmap::IndexMap<i32, Arc<SemanticExpression>> = indexmap::IndexMap::new();
        let allocated = AllocationCtorFolding::type_of_unknown_new(&probe, &empty, false)?;
        if constructors.is_some_and(|c| c.has_instance_constructor(&allocated, 0) == Some(true)) {
            Some(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: allocated.clone(),
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
                    parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                    members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                    collection_items: Arc::from(
                        Vec::<khymics_core::ir::CollectionInitializerItem>::new(),
                    ),
                },
                ty: TypeConstraint::ManagedReference {
                    ty: Some(allocated),
                    evidence: klass.evidence.clone(),
                },
                evidence: klass.evidence.clone(),
            })
        } else {
            None
        }
    }
}
