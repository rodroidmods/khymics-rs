//! Port of `Khymics.Decompiler/Semantics/FirstFieldProjectionFolding.cs` (1974 lines).
//!
//! 一颗小结构体装在一枚寄存器里（8 字节的 `{ enum SymbolType; float TargetXRotation; }` 就是一条 `ldr x8`），
//! 编译器拿同一枚寄存器既当整颗结构体（写进捕获字段），又当它的第一个字段（`CurrentSymbol = x8` 取低 32 位）。
//! 语义层把寄存器定成结构体之后，后一种用法就成了「把结构体赋给枚举字段」。按值类型的布局把它改成 `x8.SymbolType`：
//! 目标类型与结构体 0 号字段同型时才改。
//!
//! 反过来：非 HFA 大结构体（`Matrix4x4` 64 字节、16 个 float，AAPCS64 走内存聚合）的
//! 基址就是 0 号字段的地址。clang 把 `&m` 定成 `m.m00` 之后，
//! `FromPointer<T>(m.m00)` / `store.unknown(m.m30, v, 12)` 都是同一颗结构体。
//! 标量字段不能当指针，唯一说得通的基址是接收者；0 号字段与整颗结构体同址。
//! 不绑字段名、类型名或 Unity 版本。
//!
//! C# 里同一个适配器对象同时实现 `IValueTypePartLookup`、`IInstanceFieldLookup`、
//! `IMethodReturnTypeLookup`、`IOperatorDeclarationLookup`，调用方用 `is`/`as` 在几张脸上切换。
//! Rust 的 trait object 无法向下转型，本文件按借用面取回同一对象
//! （`instance_fields_lookup` / `method_return_type_lookup` / `operator_declarations_lookup`）：
//! `apply(method, parts)`、`apply_pointer_bases`、`apply_value_lifts` 都经借用面拿到
//! fields / supertypes 面，`apply_with_fields` / `apply_with_supertypes` 仍可显式覆盖。
//! `Lift` 的单字段 `op_Implicit` 拦截支已接线。`InstanceOffsetFields.Resolve` 在 Rust 侧
//! 多一个 `used_as` 形参，传 None。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::instance_offset_fields::InstanceOffsetFields;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    IInstanceFieldLookup, IMethodReturnTypeLookup, IValueTypePartLookup, InstanceFieldBinding,
};
use super::shared_generic_use_folding::SharedGenericUseFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

/// C# `record FirstFieldProjectionFoldingResult(SemanticMethod Method, int Folded)`。
#[derive(Debug)]
pub struct FirstFieldProjectionFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl FirstFieldProjectionFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

pub struct FirstFieldProjectionFolding;

/// C# `readonly record struct HeadUse(TypeKey Struct, InstanceFieldBinding Head, TypeKey Referent)`。
#[derive(Clone)]
struct HeadUse {
    struct_key: TypeKey,
    head: InstanceFieldBinding,
    referent: TypeKey,
}

impl FirstFieldProjectionFolding {
    /// C# `Apply`（仅 parts 面；fields 面缺席）。
    pub fn apply(
        method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        Self::apply_with_fields(method, parts, None)
    }

    /// C# `Apply` 的双面形态（`parts is IInstanceFieldLookup fields` 时多跑
    /// `RetargetMistypedStructHeads` 一趟）。
    pub fn apply_with_fields(
        method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        Self::apply_inner(method, parts, fields, None)
    }

    /// 再加 `IMethodReturnTypeLookup` 面（`parts as IMethodReturnTypeLookup`）。
    pub fn apply_with_supertypes(
        method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
        supertypes: Option<&dyn IMethodReturnTypeLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        Self::apply_inner(method, parts, fields, supertypes)
    }

    fn apply_inner(
        mut method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
        supertypes: Option<&dyn IMethodReturnTypeLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        let Some(parts) = parts else {
            return FirstFieldProjectionFoldingResult::new(method, 0);
        };
        // C# 同一适配器对象兼实现多张脸（`parts is IInstanceFieldLookup` /
        // `parts as IMethodReturnTypeLookup`）：显式参未给时经借用面取回。
        let fields = fields.or_else(|| {
            parts
                .instance_fields_lookup()
                .map(|lookup| lookup as &dyn IInstanceFieldLookup)
        });
        let supertypes = supertypes.or_else(|| {
            parts
                .method_return_type_lookup()
                .map(|lookup| lookup as &dyn IMethodReturnTypeLookup)
        });
        let context = method.method.declaring_type.clone();
        // 仍有高 lane 读取的局部绝不能在赋值点投影到首字段。
        let lane_active_locals = Self::collect_high_lane_locals(&method);
        // 已经按非值类型标量定型的局部：使用点绝不可二次投影成 `.Item1.Item1`。
        let mut scalar_defined_locals = Self::collect_scalar_defined_locals(&method);
        // 分两趟，消除块排列顺序对双投影的影响。
        let folded = Cell::new(0i32);
        let mut pass1_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            let mut changed = false;
            for index in 0..block.statements.len() {
                let original = &block.statements[index];
                let statement = original.clone();
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    // Return 一支不在 Assign 模式内处理（照 C# 的独立 if）。
                    if let SemanticStatementKind::Return {
                        value: Some(returned),
                    } = &statement.kind
                        && let Some(lifted_return) =
                            Self::lift(returned, &method.return_type, parts, fields, &context)
                    {
                        let out = statements.get_or_insert_with(|| {
                            let mut prefix = Vec::with_capacity(block.statements.len());
                            prefix.extend(block.statements[..index].iter().cloned());
                            prefix
                        });
                        out.push(SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: Some(Arc::new(lifted_return)),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        changed = true;
                        folded.set(folded.get() + 1);
                    } else if let Some(out) = statements.as_mut() {
                        out.push(original.clone());
                    }
                    continue;
                };
                if let Some(field) =
                    Self::reference_store_target(target, value, parts, fields, &context)
                {
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    out.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: field,
                            value: value.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    folded.set(folded.get() + 1);
                    continue;
                }

                let projected = Self::lift(value, &target.ty, parts, fields, &context).or_else(|| {
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if lane_active_locals.contains(id))
                    {
                        None
                    } else {
                        Self::project(value, &target.ty, parts, fields, &context)
                    }
                });
                if let Some(projected) = projected {
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. })
                        && !matches!(projected.ty, TypeConstraint::ManagedValue { .. })
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        scalar_defined_locals.insert(*id, projected.ty.clone());
                    }
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    out.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(projected),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    folded.set(folded.get() + 1);
                } else if let Some(out) = statements.as_mut() {
                    out.push(original.clone());
                }
            }
            if changed {
                pass1_blocks.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements.unwrap_or_default()),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if !pass1_blocks.is_empty() {
            method = SemanticReachability::keep_reachable(&method, &pass1_blocks);
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            let mut changed = false;
            for index in 0..block.statements.len() {
                let original = &block.statements[index];
                let calls = Cell::new(0i32);
                let mapped = SemanticExpressionMap::map_statement_evaluated(
                    original,
                    &|expression: Arc<SemanticExpression>| {
                        let lifted = Self::lift_call_arguments(
                            expression, parts, fields, supertypes, &context, &calls,
                        );
                        let distributed = Self::distribute_field_over_lanes(lifted, &calls);
                        let lane_projected = Self::project_lane_arguments(
                            distributed,
                            parts,
                            fields,
                            &context,
                            &calls,
                        );
                        Self::project_struct_operands(
                            lane_projected,
                            parts,
                            fields,
                            &context,
                            &scalar_defined_locals,
                            &calls,
                        )
                    },
                );
                if calls.get() > 0 {
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    out.push(mapped);
                    changed = true;
                    folded.set(folded.get() + calls.get());
                } else if let Some(out) = statements.as_mut() {
                    out.push(original.clone());
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements.unwrap_or_default()),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if !rewritten.is_empty() {
            method = SemanticReachability::keep_reachable(&method, &rewritten);
        }

        let projected = Self::project_pointer_bases(&method, parts, fields, &context, &folded);
        method = projected;
        if let Some(fields) = fields {
            method =
                Self::retarget_mistyped_struct_heads(&method, parts, fields, &context, &folded);
        }

        if folded.get() == 0 {
            FirstFieldProjectionFoldingResult::new(method, 0)
        } else {
            FirstFieldProjectionFoldingResult::new(method, folded.get())
        }
    }

    /// C# `ApplyMistypedStructHeads`（213–232，双面形态）。
    pub fn apply_mistyped_struct_heads(
        method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        let (Some(parts), Some(fields)) = (parts, fields) else {
            return FirstFieldProjectionFoldingResult::new(method, 0);
        };
        let folded = Cell::new(0i32);
        let context = method.method.declaring_type.clone();
        let rewritten =
            Self::retarget_mistyped_struct_heads(&method, parts, fields, &context, &folded);
        FirstFieldProjectionFoldingResult::new(rewritten, folded.get())
    }

    /// C# `ApplyValueArguments`（238–250）。
    pub fn apply_value_arguments(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        let Some(fields) = fields else {
            return FirstFieldProjectionFoldingResult::new(method, 0);
        };
        let folded = Cell::new(0i32);
        let context = method.method.declaring_type.clone();
        let projected = SemanticExpressionMap::map_method(&method, &|expression| {
            Self::project_value_arguments(expression, fields, &context, &folded)
        });
        if folded.get() == 0 {
            FirstFieldProjectionFoldingResult::new(method, 0)
        } else {
            FirstFieldProjectionFoldingResult::new(projected, folded.get())
        }
    }

    /// C# `ApplyPointerBases`（253–264）。
    pub fn apply_pointer_bases(
        method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        let Some(parts) = parts else {
            return FirstFieldProjectionFoldingResult::new(method, 0);
        };
        let folded = Cell::new(0i32);
        let context = method.method.declaring_type.clone();
        // C# `parts is IInstanceFieldLookup`：经借用面取回。
        let fields = parts
            .instance_fields_lookup()
            .map(|lookup| lookup as &dyn IInstanceFieldLookup);
        let projected = Self::project_pointer_bases(&method, parts, fields, &context, &folded);
        FirstFieldProjectionFoldingResult::new(projected, folded.get())
    }

    /// C# `ApplyValueLifts`（270–305）。
    pub fn apply_value_lifts(
        method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        Self::apply_value_lifts_inner(method, parts, None)
    }

    /// 同上双面形态（fields 面参与 `Lift` 的 layoutOwner 判定中的 CompleteUnboxedInstanceFields 无关支）。
    pub fn apply_value_lifts_with_fields(
        method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        Self::apply_value_lifts_inner(method, parts, fields)
    }

    fn apply_value_lifts_inner(
        method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> FirstFieldProjectionFoldingResult {
        let Some(parts) = parts else {
            return FirstFieldProjectionFoldingResult::new(method, 0);
        };
        // C# `parts is IInstanceFieldLookup`：显式参未给时经借用面取回。
        let fields = fields.or_else(|| {
            parts
                .instance_fields_lookup()
                .map(|lookup| lookup as &dyn IInstanceFieldLookup)
        });
        let context = method.method.declaring_type.clone();
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let statement = statements[index].clone();
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                if let Some(lifted) = Self::lift(value, &target.ty, parts, fields, &context) {
                    statements[index] = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(lifted),
                        },
                        evidence: statement.evidence.clone(),
                    };
                    changed = true;
                    folded.set(folded.get() + 1);
                }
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

        if folded.get() == 0 {
            FirstFieldProjectionFoldingResult::new(method, 0)
        } else {
            FirstFieldProjectionFoldingResult::new(
                SemanticReachability::keep_reachable(&method, &rewritten),
                folded.get(),
            )
        }
    }

    /// C# `CollectScalarDefinedLocals`（146–185）。
    fn collect_scalar_defined_locals(method: &SemanticMethod) -> HashMap<i32, TypeConstraint> {
        let mut result: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut conflicted: HashSet<i32> = HashSet::new();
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
            if matches!(
                target.ty,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::Unknown { .. }
            ) || matches!(value.ty, TypeConstraint::ManagedValue { .. })
            {
                conflicted.insert(*id);
                result.remove(id);
                continue;
            }
            if conflicted.contains(id) {
                continue;
            }
            if let Some(existing) = result.get(id).cloned() {
                if !TypeConstraintShape::same(Some(&existing), Some(&target.ty)) {
                    conflicted.insert(*id);
                    result.remove(id);
                }
            } else {
                result.insert(*id, target.ty.clone());
            }
        }
        result
    }

    /// C# `CollectHighLaneLocals`（187–207）。
    fn collect_high_lane_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut active: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            SemanticExpressionWalk::for_each_statement(statement, &mut |expr| {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expr.kind
                    && name.as_ref() == "load.compound_part"
                    && arguments.len() == 2
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                    && (SemanticConstants::try_int64(&arguments[1]).is_none()
                        || SemanticConstants::try_int64(&arguments[1]) != Some(0))
                {
                    active.insert(*id);
                }
            });
        }
        active
    }

    /// C# `ProjectPointerBases`（314–528）。
    fn project_pointer_bases(
        method: &SemanticMethod,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let count = Cell::new(0i32);
        let cache: std::cell::RefCell<HashMap<TypeKey, Option<InstanceFieldBinding>>> =
            std::cell::RefCell::new(HashMap::new());
        let storage = Self::storage_locals(method);

        // 闭包等价物（Rust 侧用显式函数参数传递 cache/storage）。
        let mut changed_blocks: IndexMap<i32, Vec<SemanticStatement>> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let before = count.get();
                let mut mapped = SemanticExpressionMap::map_statement_evaluated(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::project_pointer_base_expr(
                            expression, parts, fields, context, &storage, &cache, &count,
                        )
                    },
                );
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    value_count,
                    zero_from,
                } = &mapped.kind
                    && let Some(dest_index) = Self::try_store_destination_index(name, arguments)
                {
                    let dest_index_usize = dest_index as usize;
                    if dest_index_usize + 1 < arguments.len()
                        && let Some(store_off) =
                            SemanticConstants::try_int64(&arguments[dest_index_usize + 1])
                        && let Some((lifted_owner, field_shift)) =
                            Self::try_lift_field_base_with_offset(
                                &arguments[dest_index_usize],
                                parts,
                                fields,
                                context,
                            )
                    {
                        count.set(count.get() + 1);
                        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                        new_arguments[dest_index_usize] = lifted_owner;
                        new_arguments[dest_index_usize + 1] = SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(store_off + field_shift),
                                written_to_register: false,
                            },
                            ty: arguments[dest_index_usize + 1].ty.clone(),
                            evidence: arguments[dest_index_usize + 1].evidence.clone(),
                        };
                        mapped = SemanticStatement {
                            kind: SemanticStatementKind::StoreIntrinsic {
                                name: name.clone(),
                                arguments: Arc::from(new_arguments),
                                access_width: *access_width,
                                value_count: *value_count,
                                zero_from: *zero_from,
                            },
                            evidence: mapped.evidence.clone(),
                        };
                    } else if let Some(store_base) = Self::try_pointer_base(
                        &arguments[dest_index_usize],
                        parts,
                        fields,
                        context,
                        &storage,
                        &cache,
                        &count,
                    ) {
                        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                        new_arguments[dest_index_usize] = store_base;
                        mapped = SemanticStatement {
                            kind: SemanticStatementKind::StoreIntrinsic {
                                name: name.clone(),
                                arguments: Arc::from(new_arguments),
                                access_width: *access_width,
                                value_count: *value_count,
                                zero_from: *zero_from,
                            },
                            evidence: mapped.evidence.clone(),
                        };
                    }
                }
                if count.get() != before {
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    out.push(mapped);
                } else if let Some(out) = statements.as_mut() {
                    out.push(statement.clone());
                }
            }
            if let Some(statements) = statements {
                changed_blocks.insert(block.id, statements);
            }
        }

        if count.get() == 0 {
            return method.clone();
        }
        folded.set(folded.get() + count.get());
        let mut rebuilt = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        rebuilt.entry_block_id = method.entry_block_id;
        rebuilt.locals = method.locals.clone();
        rebuilt.landing_pads = method.landing_pads.clone();
        for block in &method.blocks {
            let statements = changed_blocks
                .get(&block.id)
                .cloned()
                .unwrap_or_else(|| block.statements.to_vec());
            rebuilt.add_block(SemanticBlock::with_exception_successors(
                block.id,
                Arc::from(statements),
                block.exception_successors.clone(),
            ));
        }
        rebuilt
    }

    /// `ProjectPointerBases` 内 `Map` 回调（424–487）。
    fn project_pointer_base_expr(
        expression: Arc<SemanticExpression>,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        storage: &HashSet<i32>,
        cache: &std::cell::RefCell<HashMap<TypeKey, Option<InstanceFieldBinding>>>,
        count: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() <= 2
                && (arguments.len() == 1
                    || matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })) =>
            {
                let load_off: i64 = if arguments.len() == 2 {
                    SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                } else {
                    0
                };
                if let Some((lifted_owner, field_shift)) =
                    Self::try_lift_field_base_with_offset(&arguments[0], parts, fields, context)
                {
                    count.set(count.get() + 1);
                    let total_off = load_off + field_shift;
                    let new_arguments: Arc<[SemanticExpression]> =
                        if total_off == 0 && arguments.len() == 1 {
                            Arc::from(vec![lifted_owner])
                        } else {
                            Arc::from(vec![
                                lifted_owner,
                                SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::I64(total_off),
                                        written_to_register: false,
                                    },
                                    ty: TypeConstraint::Integer {
                                        width: 64,
                                        signedness: Signedness::Signed,
                                        evidence: expression.evidence.clone(),
                                        is_character: false,
                                        is_zero_literal: false,
                                    },
                                    evidence: expression.evidence.clone(),
                                },
                            ])
                        };
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: new_arguments,
                            access: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic { access, .. } => {
                                    access.clone()
                                }
                                _ => unreachable!(),
                            },
                            is_slot_address: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    is_slot_address,
                                    ..
                                } => *is_slot_address,
                                _ => unreachable!(),
                            },
                            access_width: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    access_width, ..
                                } => *access_width,
                                _ => unreachable!(),
                            },
                            structure_return: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    structure_return,
                                    ..
                                } => structure_return.clone(),
                                _ => unreachable!(),
                            },
                            calls_resolved_method: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    calls_resolved_method,
                                    ..
                                } => *calls_resolved_method,
                                _ => unreachable!(),
                            },
                            float_registers: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    float_registers,
                                    ..
                                } => float_registers.clone(),
                                _ => unreachable!(),
                            },
                            argument_registers: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    argument_registers,
                                    ..
                                } => argument_registers.clone(),
                                _ => unreachable!(),
                            },
                            usage_method: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    usage_method, ..
                                } => usage_method.clone(),
                                _ => unreachable!(),
                            },
                            usage_field: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    usage_field, ..
                                } => usage_field.clone(),
                                _ => unreachable!(),
                            },
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
                if let Some(load_base) = Self::try_load_pointer_base(
                    &arguments[0],
                    Some(load_off),
                    parts,
                    fields,
                    context,
                    storage,
                    cache,
                    count,
                ) {
                    let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                    new_arguments[0] = load_base;
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: Arc::from(new_arguments),
                            access: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic { access, .. } => {
                                    access.clone()
                                }
                                _ => unreachable!(),
                            },
                            is_slot_address: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    is_slot_address,
                                    ..
                                } => *is_slot_address,
                                _ => unreachable!(),
                            },
                            access_width: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    access_width, ..
                                } => *access_width,
                                _ => unreachable!(),
                            },
                            structure_return: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    structure_return,
                                    ..
                                } => structure_return.clone(),
                                _ => unreachable!(),
                            },
                            calls_resolved_method: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    calls_resolved_method,
                                    ..
                                } => *calls_resolved_method,
                                _ => unreachable!(),
                            },
                            float_registers: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    float_registers,
                                    ..
                                } => float_registers.clone(),
                                _ => unreachable!(),
                            },
                            argument_registers: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    argument_registers,
                                    ..
                                } => argument_registers.clone(),
                                _ => unreachable!(),
                            },
                            usage_method: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    usage_method, ..
                                } => usage_method.clone(),
                                _ => unreachable!(),
                            },
                            usage_field: match &expression.kind {
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    usage_field, ..
                                } => usage_field.clone(),
                                _ => unreachable!(),
                            },
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
                expression
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let Some(projected_array) =
                    Self::try_pointer_base(array, parts, fields, context, storage, cache, count)
                else {
                    return expression;
                };
                // 基线在守卫与分支体各调一次，folded 计数也加了两次；保持计数一致。
                count.set(count.get() + 1);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: Arc::new(projected_array),
                        index: index.clone(),
                        second: second.clone(),
                        extra_indices: extra_indices.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.add" | "ptr.add") && arguments.len() >= 2 => {
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                let mut changed = false;
                for index in 0..2 {
                    if let Some(operand) = Self::try_pointer_base(
                        &arguments[index],
                        parts,
                        fields,
                        context,
                        storage,
                        cache,
                        count,
                    ) {
                        new_arguments[index] = operand;
                        changed = true;
                    }
                }
                if !changed {
                    return expression;
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: Arc::from(new_arguments),
                        access: match &expression.kind {
                            SemanticExpressionKind::RuntimeIntrinsic { access, .. } => {
                                access.clone()
                            }
                            _ => unreachable!(),
                        },
                        is_slot_address: match &expression.kind {
                            SemanticExpressionKind::RuntimeIntrinsic {
                                is_slot_address, ..
                            } => *is_slot_address,
                            _ => unreachable!(),
                        },
                        access_width: match &expression.kind {
                            SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => {
                                *access_width
                            }
                            _ => unreachable!(),
                        },
                        structure_return: match &expression.kind {
                            SemanticExpressionKind::RuntimeIntrinsic {
                                structure_return, ..
                            } => structure_return.clone(),
                            _ => unreachable!(),
                        },
                        calls_resolved_method: match &expression.kind {
                            SemanticExpressionKind::RuntimeIntrinsic {
                                calls_resolved_method,
                                ..
                            } => *calls_resolved_method,
                            _ => unreachable!(),
                        },
                        float_registers: match &expression.kind {
                            SemanticExpressionKind::RuntimeIntrinsic {
                                float_registers, ..
                            } => float_registers.clone(),
                            _ => unreachable!(),
                        },
                        argument_registers: match &expression.kind {
                            SemanticExpressionKind::RuntimeIntrinsic {
                                argument_registers, ..
                            } => argument_registers.clone(),
                            _ => unreachable!(),
                        },
                        usage_method: match &expression.kind {
                            SemanticExpressionKind::RuntimeIntrinsic { usage_method, .. } => {
                                usage_method.clone()
                            }
                            _ => unreachable!(),
                        },
                        usage_field: match &expression.kind {
                            SemanticExpressionKind::RuntimeIntrinsic { usage_field, .. } => {
                                usage_field.clone()
                            }
                            _ => unreachable!(),
                        },
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                let projected_left =
                    Self::try_pointer_base(left, parts, fields, context, storage, cache, count);
                let projected_right =
                    Self::try_pointer_base(right, parts, fields, context, storage, cache, count);
                if projected_left.is_none() && projected_right.is_none() {
                    return expression;
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: Arc::new(projected_left.unwrap_or_else(|| (**left).clone())),
                        right: Arc::new(projected_right.unwrap_or_else(|| (**right).clone())),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            _ => expression,
        }
    }

    /// C# `ReferenceFirstField`（327–346）。
    fn reference_first_field(
        ty: &TypeConstraint,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
        cache: &std::cell::RefCell<HashMap<TypeKey, Option<InstanceFieldBinding>>>,
    ) -> Option<InstanceFieldBinding> {
        let TypeConstraint::ManagedValue { ty: owner, .. } = ty else {
            return None;
        };
        if let Some(cached) = cache.borrow().get(owner) {
            return cached.clone();
        }
        let mut first = parts.find_instance_field_by_layout_index(owner, 0, Some(context));
        if !matches!(
            first.as_ref().map(|binding| &binding.ty),
            Some(TypeConstraint::ManagedReference { .. })
        ) {
            first = None;
        }
        cache.borrow_mut().insert(owner.clone(), first.clone());
        first
    }

    /// C# `FitsInOneRegister`（350–360）。
    /// NOTE(port): `parts is IInstanceFieldLookup` 的尺寸门在 fields 面缺席时跳过
    /// （C# 在拿不到字段表时返回 true，与此处一致）。
    fn fits_in_one_register(
        ty: &TypeConstraint,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> bool {
        let TypeConstraint::ManagedValue { ty: owner, .. } = ty else {
            return true;
        };
        let Some(fields) = fields else {
            return true;
        };
        let Some(size) = fields.unboxed_instance_size(owner, Some(context)) else {
            return true;
        };
        size <= 8
    }

    /// C# `TryBase`（362–376）+ `TryPointerBase`（378–387）合一：
    /// 返回投影后的表达式（`None` = 未投影）。
    fn try_pointer_base(
        expression: &SemanticExpression,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        storage: &HashSet<i32>,
        cache: &std::cell::RefCell<HashMap<TypeKey, Option<InstanceFieldBinding>>>,
        count: &Cell<i32>,
    ) -> Option<SemanticExpression> {
        if let Some(projected) = Self::try_lift_field_base(expression, parts, fields, context) {
            count.set(count.get() + 1);
            return Some(projected);
        }
        Self::try_base(expression, parts, fields, context, storage, cache, count)
    }

    fn try_base(
        expression: &SemanticExpression,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        storage: &HashSet<i32>,
        cache: &std::cell::RefCell<HashMap<TypeKey, Option<InstanceFieldBinding>>>,
        count: &Cell<i32>,
    ) -> Option<SemanticExpression> {
        if matches!(expression.kind, SemanticExpressionKind::Constant { .. })
            || (matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if storage.contains(id)))
            || !Self::fits_in_one_register(&expression.ty, fields, context)
        {
            return None;
        }
        let first = Self::reference_first_field(&expression.ty, parts, context, cache)?;
        count.set(count.get() + 1);
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(Arc::new(expression.clone())),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    /// C# `TryLoadPointerBase`（389–416）。
    #[allow(clippy::too_many_arguments)]
    fn try_load_pointer_base(
        expression: &SemanticExpression,
        offset: Option<i64>,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        storage: &HashSet<i32>,
        cache: &std::cell::RefCell<HashMap<TypeKey, Option<InstanceFieldBinding>>>,
        count: &Cell<i32>,
    ) -> Option<SemanticExpression> {
        if let Some(projected) =
            Self::try_pointer_base(expression, parts, fields, context, storage, cache, count)
        {
            return Some(projected);
        }
        let Some(disp) = offset else {
            return None;
        };
        if disp < 0
            || matches!(expression.kind, SemanticExpressionKind::Constant { .. })
            || matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if storage.contains(id))
        {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &expression.ty else {
            return None;
        };
        let fields = fields?;
        let size = fields.unboxed_instance_size(owner, Some(context))?;
        if size <= 8 || disp < size as i64 {
            return None;
        }
        let first = Self::reference_first_field(&expression.ty, parts, context, cache)?;
        let TypeConstraint::ManagedReference {
            ty: Some(referent), ..
        } = &first.ty
        else {
            return None;
        };
        if InstanceOffsetFields::resolve(
            referent,
            disp,
            expression,
            fields,
            Some(context),
            &expression.evidence,
            None,
        )
        .is_none()
        {
            return None;
        }
        count.set(count.get() + 1);
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(Arc::new(expression.clone())),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    /// C# `StorageLocals`（534–559）。
    fn storage_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut storage: HashSet<i32> = HashSet::new();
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
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
            {
                storage.insert(*id);
            } else {
                storage.remove(id);
            }
        }
        storage
    }

    /// C# `RetargetMistypedStructHeads`（569–682）。
    fn retarget_mistyped_struct_heads(
        method: &SemanticMethod,
        parts: &dyn IValueTypePartLookup,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(method);
        let mut heads: HashMap<i32, HeadUse> = HashMap::new();
        let mut roots: Vec<(SemanticExpression, HeadUse)> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                match &expression.kind {
                    SemanticExpressionKind::Call {
                        receiver: Some(receiver),
                        method: Some(called),
                        ..
                    } => {
                        Self::note_head(
                            receiver,
                            Some(&called.declaring_type),
                            parts,
                            &definitions,
                            &mut heads,
                            &mut roots,
                        );
                    }
                    SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } if matches!(operator.as_ref(), "==" | "!=") => {
                        if let Some(compared) = Self::null_side(left, right) {
                            Self::note_head(
                                compared,
                                None,
                                parts,
                                &definitions,
                                &mut heads,
                                &mut roots,
                            );
                        }
                    }
                    _ => {}
                }
            });
        }

        let pointer_reads = Self::pointer_read_locals(method);
        if heads.is_empty() && roots.is_empty() && pointer_reads.is_empty() {
            return method.clone();
        }

        let offsets: std::cell::RefCell<HashMap<(TypeKey, String), Option<i64>>> =
            std::cell::RefCell::new(HashMap::new());
        let count = Cell::new(0i32);
        let rewritten = SemanticExpressionMap::map_method(method, &|expression| {
            Self::retarget_mistyped_expr(
                expression,
                parts,
                fields,
                context,
                &definitions,
                &heads,
                &roots,
                &pointer_reads,
                &offsets,
                &count,
            )
        });

        if count.get() == 0 {
            return rewritten;
        }
        folded.set(folded.get() + count.get());
        rewritten
    }

    /// `RetargetMistypedStructHeads` 内 `Map` 回调的三支（608–673）。
    #[allow(clippy::too_many_arguments)]
    fn retarget_mistyped_expr(
        expression: Arc<SemanticExpression>,
        _parts: &dyn IValueTypePartLookup,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &Definitions,
        heads: &HashMap<i32, HeadUse>,
        roots: &[(SemanticExpression, HeadUse)],
        pointer_reads: &HashSet<i32>,
        offsets: &std::cell::RefCell<HashMap<(TypeKey, String), Option<i64>>>,
        count: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let receiver_local_id: Option<i32> = match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(rec),
                ..
            } => match &rec.kind {
                SemanticExpressionKind::Local {
                    preferred_name: Some(_),
                    id,
                    ..
                } => Some(*id),
                _ => None,
            },
            _ => None,
        };
        match &expression.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } if receiver_local_id.is_some_and(|lid| {
                heads.get(&lid).is_some_and(|head| {
                    TypeKey::same_definition(&key.declaring_type, &head.struct_key)
                }) && Self::offset_of(&heads[&lid].struct_key, &key.name, fields, context, offsets)
                    .is_some_and(|offset| {
                        fields
                            .find_instance_field(&heads[&lid].referent, offset, Some(context))
                            .is_some()
                    })
            }) =>
            {
                let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
                    unreachable!()
                };
                let head = heads[id].clone();
                let offset = Self::offset_of(&head.struct_key, &key.name, fields, context, offsets)
                    .expect("checked above");
                let rebound = fields
                    .find_instance_field(&head.referent, offset, Some(context))
                    .expect("checked above");
                count.set(count.get() + 1);
                let inner = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: head.head.key.clone(),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    ty: head.head.ty.clone(),
                    evidence: expression.evidence.clone(),
                };
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: rebound.key.clone(),
                        receiver: Some(Arc::new(inner)),
                        is_static: false,
                    },
                    ty: rebound.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                method,
                ..
            } if method.as_ref().is_some_and(|called| {
                Self::head_of(
                    receiver,
                    Some(&called.declaring_type),
                    _parts,
                    definitions,
                    heads,
                    roots,
                )
                .is_some()
            }) =>
            {
                let called_head = Self::head_of(
                    receiver,
                    method.as_ref().map(|called| &called.declaring_type),
                    _parts,
                    definitions,
                    heads,
                    roots,
                )
                .expect("checked above");
                count.set(count.get() + 1);
                let new_receiver = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: called_head.head.key.clone(),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    ty: called_head.head.ty.clone(),
                    evidence: expression.evidence.clone(),
                };
                Arc::new(SemanticExpression {
                    kind: match &expression.kind {
                        SemanticExpressionKind::Call {
                            method: call_method,
                            display_name,
                            arguments,
                            dispatch,
                            parameter_types,
                            structure_return,
                            inlined_accessor,
                            inlined_field,
                            hidden_method_info,
                            runtime_method_stack_offset,
                            generic_arguments_proven,
                            instance_value_return,
                            usage_instance,
                            receiver_read,
                            limited_argument,
                            is_fully_shared_callee,
                            shared_generic_pointer_param_mask,
                            ..
                        } => SemanticExpressionKind::Call {
                            method: call_method.clone(),
                            display_name: display_name.clone(),
                            receiver: Some(Arc::new(new_receiver)),
                            arguments: arguments.clone(),
                            dispatch: *dispatch,
                            parameter_types: parameter_types.clone(),
                            structure_return: structure_return.clone(),
                            inlined_accessor: *inlined_accessor,
                            inlined_field: inlined_field.clone(),
                            hidden_method_info: hidden_method_info.clone(),
                            runtime_method_stack_offset: *runtime_method_stack_offset,
                            generic_arguments_proven: *generic_arguments_proven,
                            instance_value_return: instance_value_return.clone(),
                            usage_instance: usage_instance.clone(),
                            receiver_read: *receiver_read,
                            limited_argument: *limited_argument,
                            is_fully_shared_callee: *is_fully_shared_callee,
                            shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                        },
                        _ => unreachable!(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(field_receiver),
                ..
            } if !matches!(
                &field_receiver.kind,
                SemanticExpressionKind::Local {
                    preferred_name: None,
                    ..
                }
            ) && !matches!(expression.ty, TypeConstraint::ManagedReference { .. })
                && Self::could_hold_pointer(&expression.ty, fields, context)
                && Self::pointer_read_source(&expression, pointer_reads, definitions)
                && Self::head_of(field_receiver, None, _parts, definitions, heads, roots)
                    .is_some_and(|read_head| {
                        TypeKey::same_definition(&key.declaring_type, &read_head.struct_key)
                    })
                && Self::head_of(field_receiver, None, _parts, definitions, heads, roots)
                    .and_then(|read_head| {
                        Self::offset_of(&read_head.struct_key, &key.name, fields, context, offsets)
                    })
                    .is_some_and(|read_offset| {
                        let read_head =
                            Self::head_of(field_receiver, None, _parts, definitions, heads, roots)
                                .expect("checked above");
                        matches!(
                            fields
                                .find_instance_field(
                                    &read_head.referent,
                                    read_offset,
                                    Some(context)
                                )
                                .map(|binding| binding.ty),
                            Some(TypeConstraint::ManagedReference { .. })
                        )
                    }) =>
            {
                let read_head =
                    Self::head_of(field_receiver, None, _parts, definitions, heads, roots)
                        .expect("checked above");
                let read_offset =
                    Self::offset_of(&read_head.struct_key, &key.name, fields, context, offsets)
                        .expect("checked above");
                let read_rebound = fields
                    .find_instance_field(&read_head.referent, read_offset, Some(context))
                    .expect("checked above");
                count.set(count.get() + 1);
                let inner = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: read_head.head.key.clone(),
                        receiver: Some(field_receiver.clone()),
                        is_static: false,
                    },
                    ty: read_head.head.ty.clone(),
                    evidence: expression.evidence.clone(),
                };
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: read_rebound.key.clone(),
                        receiver: Some(Arc::new(inner)),
                        is_static: false,
                    },
                    ty: read_rebound.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            _ => expression,
        }
    }

    /// C# `CouldHoldPointer`（689–695）。
    fn could_hold_pointer(
        ty: &TypeConstraint,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        match ty {
            TypeConstraint::Float { .. } => false,
            TypeConstraint::ManagedValue { ty: value, .. } => {
                !matches!(fields.unboxed_instance_size(value, Some(context)), Some(size) if size > 8)
            }
            _ => true,
        }
    }

    /// C# `NoteHead`（699–735）。
    fn note_head(
        receiver: &SemanticExpression,
        required: Option<&TypeKey>,
        parts: &dyn IValueTypePartLookup,
        definitions: &Definitions,
        heads: &mut HashMap<i32, HeadUse>,
        roots: &mut Vec<(SemanticExpression, HeadUse)>,
    ) {
        let Some(use_head) = Self::head_of(receiver, required, parts, definitions, heads, roots)
        else {
            return;
        };
        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
            heads.insert(*id, use_head.clone());
        }
        let root = SemanticDefinitions::deref(&Arc::new(receiver.clone()), definitions);
        if matches!(root.kind, SemanticExpressionKind::Field { .. }) {
            roots.push(((*root).clone(), use_head.clone()));
        }
        let basis = if matches!(root.kind, SemanticExpressionKind::Field { .. }) {
            (*root).clone()
        } else {
            receiver.clone()
        };
        for (id, value) in definitions.iter() {
            if heads.contains_key(id) {
                continue;
            }
            if Self::same_struct_root(value, &basis) {
                heads.insert(*id, use_head.clone());
            }
        }
    }

    /// C# `HeadOf`（737–788）。
    fn head_of(
        receiver: &SemanticExpression,
        required: Option<&TypeKey>,
        parts: &dyn IValueTypePartLookup,
        definitions: &Definitions,
        heads: &HashMap<i32, HeadUse>,
        roots: &[(SemanticExpression, HeadUse)],
    ) -> Option<HeadUse> {
        let current = SemanticDefinitions::deref(&Arc::new(receiver.clone()), definitions);
        // 源定义本身已经是 0 号引用字段值时，局部里装的本来就是那个引用，
        // 不再额外套一层。必须在查 heads 之前判定。
        if let TypeConstraint::ManagedReference {
            ty: Some(current_ref),
            ..
        } = &current.ty
            && let TypeConstraint::ManagedValue { ty: raw_struct, .. } = &receiver.ty
            && let Some(raw_head) =
                parts.find_instance_field_by_layout_index(raw_struct, 0, Some(raw_struct))
            && let TypeConstraint::ManagedReference {
                ty: Some(raw_head_ref),
                ..
            } = &raw_head.ty
            && TypeKey::same_definition(current_ref, raw_head_ref)
        {
            return None;
        }
        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && let Some(known) = heads.get(id)
        {
            if let Some(known_required) = required
                && !TypeKey::same_definition(known_required, &known.referent)
            {
                return None;
            }
            return Some(known.clone());
        }
        let typed = if matches!(current.ty, TypeConstraint::ManagedValue { .. }) {
            &*current
        } else {
            receiver
        };
        let TypeConstraint::ManagedValue {
            ty: struct_type, ..
        } = &typed.ty
        else {
            return None;
        };
        let head = parts.find_instance_field_by_layout_index(struct_type, 0, Some(struct_type))?;
        let TypeConstraint::ManagedReference {
            ty: Some(referent), ..
        } = &head.ty
        else {
            return None;
        };
        let referent = referent.clone();
        if let Some(declared) = required
            && !TypeKey::same_definition(declared, &referent)
        {
            return None;
        }
        for (root, use_head) in roots {
            if Self::same_struct_root(&current, root) || Self::same_struct_root(receiver, root) {
                return Some(use_head.clone());
            }
        }
        Some(HeadUse {
            struct_key: struct_type.clone(),
            head,
            referent: referent.clone(),
        })
    }

    /// C# `SameStructRoot`（790–811）。
    fn same_struct_root(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Field {
                    key: left_key,
                    receiver: left_receiver,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: right_key,
                    receiver: right_receiver,
                    ..
                },
            ) => {
                left_key == right_key
                    && match (left_receiver, right_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_struct_root(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    /// C# `PointerReadLocals`（813–840）。
    fn pointer_read_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut ids: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                        && matches!(
                            &arguments.first().map(|arg| &arg.kind),
                            Some(SemanticExpressionKind::Local { .. })
                        ) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                            ids.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } if matches!(operator.as_ref(), "+" | "add" | "<<") => {
                        Self::note_local(left, &mut ids);
                        Self::note_local(right, &mut ids);
                    }
                    SemanticExpressionKind::Call { arguments, .. } => {
                        for argument in arguments.iter() {
                            Self::note_local(argument, &mut ids);
                        }
                    }
                    _ => {}
                }
            }
        }
        ids
    }

    /// C# `NoteLocal`（842–849）。
    fn note_local(expression: &SemanticExpression, ids: &mut HashSet<i32>) {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && !matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width < 64)
        {
            ids.insert(*id);
        }
    }

    /// C# `PointerReadSource`（851–872）。
    fn pointer_read_source(
        field: &SemanticExpression,
        pointer_reads: &HashSet<i32>,
        definitions: &Definitions,
    ) -> bool {
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: field_receiver,
            ..
        } = &field.kind
        else {
            return false;
        };
        for (id, value) in definitions.iter() {
            if !pointer_reads.contains(id) {
                continue;
            }
            if let SemanticExpressionKind::Field {
                key: read_key,
                receiver: read_receiver,
                ..
            } = &value.kind
                && read_key == field_key
            {
                let read_basis = read_receiver.as_deref().unwrap_or(value);
                let field_basis = field_receiver.as_deref().unwrap_or(field);
                if Self::same_struct_root(read_basis, field_basis) {
                    return true;
                }
            }
        }
        false
    }

    /// C# `NullSide`（874–882）。
    fn null_side<'a>(
        left: &'a SemanticExpression,
        right: &'a SemanticExpression,
    ) -> Option<&'a SemanticExpression> {
        if Self::is_null_constant(right) {
            return Some(left);
        }
        if Self::is_null_constant(left) {
            Some(right)
        } else {
            None
        }
    }

    /// C# `IsNullConstant`（884–885）。
    fn is_null_constant(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::Null | ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U64(0)))
    }

    /// C# `OffsetOf`（887–915）。
    fn offset_of(
        owner: &TypeKey,
        name: &str,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cache: &std::cell::RefCell<HashMap<(TypeKey, String), Option<i64>>>,
    ) -> Option<i64> {
        let key = (owner.clone(), name.to_string());
        if let Some(cached) = cache.borrow().get(&key) {
            return *cached;
        }
        let limit = fields
            .unboxed_instance_size(owner, Some(context))
            .unwrap_or(256) as i64;
        let mut found: Option<i64> = None;
        for offset in 0..=limit {
            if let Some(field) = fields.find_instance_field(owner, offset, Some(context))
                && field.key.name.as_ref() == name
                && TypeKey::same_definition(&field.key.declaring_type, owner)
            {
                found = Some(offset);
                break;
            }
        }
        cache.borrow_mut().insert(key, found);
        found
    }

    /// C# `IsConstant`（917）。
    fn is_constant(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Constant { .. })
    }

    /// C# `TryStoreDestinationIndex`（923–945）。
    fn try_store_destination_index(name: &str, arguments: &[SemanticExpression]) -> Option<i32> {
        match (name, arguments.len()) {
            ("store.unknown", len) if len >= 2 => Some(1),
            ("store.compound", 4) => Some(2),
            ("store.compound", 3)
                if Self::is_constant(&arguments[2]) && !Self::is_constant(&arguments[1]) =>
            {
                Some(1)
            }
            ("store.compound", 3) => Some(2),
            _ => None,
        }
    }

    /// C# `TryLiftFieldBase`（951–975）。
    fn try_lift_field_base(
        expression: &SemanticExpression,
        parts: &dyn IValueTypePartLookup,
        _fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
            return None;
        };
        if !TypeKey::same_definition(&key.declaring_type, owner) {
            return None;
        }
        if matches!(expression.ty, TypeConstraint::Float { .. })
            && Self::is_first_instance_field(expression, owner, parts, context)
        {
            return Some((**receiver).clone());
        }
        None
    }

    /// C# `TryLiftFieldBaseWithOffset`（981–1015）。
    /// `parts is IInstanceFieldLookup` 的非零偏移分支在 fields 面缺席时跳过，只走首字段分支。
    fn try_lift_field_base_with_offset(
        expression: &SemanticExpression,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<(SemanticExpression, i64)> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(expression.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
            return None;
        };
        if !TypeKey::same_definition(&key.declaring_type, owner) {
            return None;
        }
        if Self::is_first_instance_field(expression, owner, parts, context) {
            return Some(((**receiver).clone(), 0));
        }
        if let Some(fields) = fields
            && let Some(offset) = Self::value_field_offset(owner, key, fields, context)
            && offset > 0
        {
            return Some(((**receiver).clone(), offset));
        }
        None
    }

    /// C# `ValueFieldOffset`（1017–1037）。
    fn value_field_offset(
        owner: &TypeKey,
        field: &FieldKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i64> {
        let size = lookup.unboxed_instance_size(owner, Some(context))?;
        if size <= 0 {
            return None;
        }
        for offset in 0..size as i64 {
            if let Some(found) = lookup.find_instance_field(owner, offset, Some(context))
                && &found.key == field
            {
                return Some(offset);
            }
        }
        None
    }

    /// C# `ReferenceStoreTarget`（1047–1087）。
    /// NOTE(port): `parts is IInstanceFieldLookup` 分支在 fields 面缺席时跳过，
    /// 与 C# 的 `parts is not IInstanceFieldLookup lookup` 早退一致。
    fn reference_store_target(
        target: &SemanticExpression,
        value: &SemanticExpression,
        _parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let fields = fields?;
        if !matches!(target.kind, SemanticExpressionKind::Field { .. })
            || !matches!(target.ty, TypeConstraint::ManagedValue { .. })
        {
            return None;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(stored), ..
        } = &value.ty
        else {
            return None;
        };
        let stored = stored.clone();
        let mut current = target.clone();
        for _depth in 0..6 {
            let TypeConstraint::ManagedValue { ty: owner, .. } = &current.ty else {
                return None;
            };
            if fields.is_value_type(owner, Some(context)) != Some(true) {
                return None;
            }
            let fields_list = fields.complete_unboxed_instance_fields(owner, Some(context))?;
            if fields_list.is_empty() {
                return None;
            }
            let first = fields_list
                .iter()
                .find(|(offset, _)| *offset == 0)
                .map(|(_, binding)| binding.clone())?;
            current = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(Arc::new(current.clone())),
                    is_static: false,
                },
                ty: first.ty.clone(),
                evidence: target.evidence.clone(),
            };
            match &first.ty {
                TypeConstraint::ManagedReference {
                    ty: Some(declared), ..
                } => {
                    return if TypeKey::same_definition(declared, &stored)
                        || fields.is_assignable_to(&stored, declared, Some(context)) == Some(true)
                    {
                        Some(Arc::new(current))
                    } else {
                        None
                    };
                }
                TypeConstraint::ManagedValue { .. } => continue,
                _ => return None,
            }
        }
        None
    }

    /// C# `IsFirstInstanceField`（1089–1096）。
    fn is_first_instance_field(
        field: &SemanticExpression,
        owner: &TypeKey,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
    ) -> bool {
        let SemanticExpressionKind::Field { key, .. } = &field.kind else {
            return false;
        };
        parts
            .find_instance_field_by_layout_index(owner, 0, Some(context))
            .is_some_and(|first| {
                first.key.name == key.name
                    && TypeKey::same_definition(&first.key.declaring_type, &key.declaring_type)
            })
    }

    /// C# `LiftCallArguments`（1102–1134）。
    fn lift_call_arguments(
        expression: Arc<SemanticExpression>,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        supertypes: Option<&dyn IMethodReturnTypeLookup>,
        context: &TypeKey,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
        } = &expression.kind
        else {
            return expression;
        };
        if arguments.is_empty() || parameter_types.is_empty() {
            return expression;
        }
        let mut new_arguments: Option<Vec<SemanticExpression>> = None;
        let mut changed = false;
        for index in 0..arguments.len().min(parameter_types.len()) {
            let parameter = &parameter_types[index];
            let argument = &arguments[index];
            let lifted = Self::lift(argument, parameter, parts, fields, context)
                .or_else(|| {
                    Self::unpack_register_struct(argument, parameter, parts, fields, context)
                })
                .or_else(|| {
                    if Self::is_whole_value_of_the_receivers_type_argument(
                        &expression,
                        parameter,
                        argument,
                        supertypes,
                    ) {
                        None
                    } else {
                        Self::project_reference_argument(
                            argument,
                            Self::reference_parameter_of(
                                &expression,
                                parameter,
                                parts,
                                fields,
                                context,
                                supertypes,
                            )
                            .as_ref(),
                            parts,
                            fields,
                            context,
                        )
                    }
                });
            if let Some(lifted) = lifted {
                new_arguments
                    .get_or_insert_with(|| arguments.to_vec())[index] = lifted;
                folded.set(folded.get() + 1);
                changed = true;
            }
        }
        if !changed {
            return expression;
        }
        let new_arguments = new_arguments.unwrap_or_default();
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: Arc::from(new_arguments),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    /// C# `IsWholeValueOfTheReceiversTypeArgument`（1148–1165）。
    fn is_whole_value_of_the_receivers_type_argument(
        call: &SemanticExpression,
        parameter: &TypeConstraint,
        argument: &SemanticExpression,
        supertypes: Option<&dyn IMethodReturnTypeLookup>,
    ) -> bool {
        let TypeConstraint::ManagedReference {
            ty: Some(placeholder),
            ..
        } = parameter
        else {
            return false;
        };
        if !SharedGenericUseFolding::is_type_parameter(placeholder) {
            return false;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &argument.ty else {
            return false;
        };
        let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            ..
        } = &call.kind
        else {
            return false;
        };
        let receiver_key = match &receiver.ty {
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        };
        let Some(receiver_key) = receiver_key else {
            return false;
        };
        let instance = Self::declaring_instance(call, &receiver_key, supertypes);
        let Some(position) = Self::try_placeholder_position(&placeholder.name) else {
            return false;
        };
        position < instance.generic_arguments.len()
            && Self::same_value_type(&instance.generic_arguments[position], owner)
    }

    /// C# `TryPlaceholderPosition`（1167–1176）。
    fn try_placeholder_position(name: &str) -> Option<usize> {
        if name.len() == 1 {
            return Some(0);
        }
        name.get(1..)?.parse::<usize>().ok()
    }

    /// C# `ReferenceParameterOf`（1184–1201）。
    /// `parts as IMethodReturnTypeLookup` / `parts is IInstanceFieldLookup` 经借用面取回；
    /// supertypes/fields 面缺席时按 C# 的 `parameter` 原样返回。
    fn reference_parameter_of(
        call: &SemanticExpression,
        parameter: &TypeConstraint,
        _parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        _context: &TypeKey,
        supertypes: Option<&dyn IMethodReturnTypeLookup>,
    ) -> Option<TypeConstraint> {
        let TypeConstraint::ManagedReference {
            ty: Some(placeholder),
            evidence,
        } = parameter
        else {
            return Some(parameter.clone());
        };
        if !SharedGenericUseFolding::is_type_parameter(placeholder) {
            return Some(parameter.clone());
        }
        let Some(instantiated) = Self::instantiated_placeholder(call, placeholder, supertypes)
        else {
            return Some(parameter.clone());
        };
        if SharedGenericUseFolding::is_type_parameter(&instantiated) {
            return Some(parameter.clone());
        }
        let Some(fields) = fields else {
            return Some(parameter.clone());
        };
        match fields.is_value_type(&instantiated, None) {
            Some(true) => None,
            Some(false) => Some(TypeConstraint::ManagedReference {
                ty: Some(instantiated),
                evidence: evidence.clone(),
            }),
            None => Some(parameter.clone()),
        }
    }

    /// C# `InstantiatedPlaceholder`（1208–1235）。
    fn instantiated_placeholder(
        call: &SemanticExpression,
        placeholder: &TypeKey,
        supertypes: Option<&dyn IMethodReturnTypeLookup>,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver,
            ..
        } = &call.kind
        else {
            return None;
        };
        let position = Self::try_placeholder_position(&placeholder.name)?;
        if method.generic_arity > 0 && method.declaring_type.arity() == 0 {
            return method.generic_arguments.get(position).cloned();
        }
        if method.generic_arity == 0
            && method.declaring_type.arity() > 0
            && let Some(receiver_expr) = receiver
        {
            let receiver_key = match &receiver_expr.ty {
                TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
                TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
                _ => None,
            }?;
            let instance = Self::declaring_instance(call, &receiver_key, supertypes);
            return instance.generic_arguments.get(position).cloned();
        }
        None
    }

    /// C# `DeclaringInstance`（1238–1244）。
    fn declaring_instance(
        call: &SemanticExpression,
        receiver: &TypeKey,
        supertypes: Option<&dyn IMethodReturnTypeLookup>,
    ) -> TypeKey {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
        else {
            return receiver.clone();
        };
        let declaring = &method.declaring_type;
        if declaring.arity() > 0
            && !TypeKey::same_definition(declaring, receiver)
            && let Some(supertypes) = supertypes
            && let Some(inherited) = supertypes.closed_supertype(receiver, &declaring.definition())
        {
            return inherited;
        }
        receiver.clone()
    }

    /// C# `ProjectValueArguments`（1253–1317）。
    fn project_value_arguments(
        expression: Arc<SemanticExpression>,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        if let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            method: Some(method),
            ..
        } = &expression.kind
            && let Some(projected_receiver) =
                Self::project_value_receiver(receiver, &method.declaring_type, fields, context, 0)
        {
            folded.set(folded.get() + 1);
            let mut rebuilt = (*current).clone();
            if let SemanticExpressionKind::Call {
                receiver: out_receiver,
                ..
            } = &mut rebuilt.kind
            {
                *out_receiver = Some(Arc::new(projected_receiver));
            }
            current = Arc::new(rebuilt);
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(
                name.as_ref(),
                "arm64.frintm"
                    | "arm64.frintp"
                    | "arm64.frintn"
                    | "arm64.frintz"
                    | "arm64.frinta"
                    | "arm64.fcvtms"
                    | "arm64.fcvtps"
                    | "arm64.fcvtns"
                    | "arm64.fcvtzs"
                    | "arm64.fcvtas"
                    | "arm64.fcvtmu"
                    | "arm64.fcvtpu"
                    | "arm64.fcvtnu"
                    | "arm64.fcvtzu"
                    | "arm64.fcvtau"
                    | "arm64.fsqrt"
                    | "arm64.fabs"
            )
            && arguments.len() == 1
            && !matches!(&current.ty, TypeConstraint::Float { width, .. } if *width >= 128)
        {
            let float_target = match &current.ty {
                TypeConstraint::Float { .. } => current.ty.clone(),
                _ => TypeConstraint::Float {
                    width: 64,
                    evidence: current.evidence.clone(),
                },
            };
            if let Some(projected_arg) =
                Self::project_value_argument(&arguments[0], &float_target, fields, context)
            {
                folded.set(folded.get() + 1);
                let mut rebuilt = (*current).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: out_args,
                    ..
                } = &mut rebuilt.kind
                {
                    *out_args = Arc::from(vec![projected_arg]);
                }
                return Arc::new(rebuilt);
            }
        }

        let (arguments, parameters): (Vec<SemanticExpression>, Vec<TypeConstraint>) =
            match &current.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => (arguments.to_vec(), parameter_types.to_vec()),
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => (arguments.to_vec(), parameter_types.to_vec()),
                _ => return current,
            };
        if arguments.is_empty() || parameters.is_empty() {
            return current;
        }
        let mut rewritten: Vec<SemanticExpression> = arguments.clone();
        let mut any = false;
        for index in 0..arguments.len().min(parameters.len()) {
            if let Some(projected) =
                Self::project_value_argument(&arguments[index], &parameters[index], fields, context)
            {
                rewritten[index] = projected;
                folded.set(folded.get() + 1);
                any = true;
            }
        }
        if !any {
            return current;
        }
        let mut rebuilt = (*current).clone();
        match &mut rebuilt.kind {
            SemanticExpressionKind::Call {
                arguments: out_args,
                ..
            } => {
                *out_args = Arc::from(rewritten);
            }
            SemanticExpressionKind::NewObject {
                arguments: out_args,
                ..
            } => {
                *out_args = Arc::from(rewritten);
            }
            _ => {}
        }
        Arc::new(rebuilt)
    }

    /// C# `ProjectValueReceiver`（1324–1384）。
    fn project_value_receiver(
        receiver: &SemanticExpression,
        declaring: &TypeKey,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        depth: i32,
    ) -> Option<SemanticExpression> {
        if depth >= 4
            || !matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
            || matches!(receiver.kind, SemanticExpressionKind::Constant { .. })
            || matches!(&receiver.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
            || (declaring.namespace.as_ref() == "System"
                && matches!(declaring.name.as_ref(), "Object" | "ValueType" | "Enum"))
        {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
            return None;
        };
        if Self::same_value_type(owner, declaring)
            || fields.is_assignable_to(owner, declaring, Some(context)) == Some(true)
        {
            return None;
        }
        let at_zero = fields.instance_fields_at(owner, 0, Some(context));
        let candidates: Vec<InstanceFieldBinding> = if !at_zero.is_empty() {
            at_zero
        } else if let Some(single) = fields.find_instance_field(owner, 0, Some(context)) {
            vec![single]
        } else {
            Vec::new()
        };
        if candidates.is_empty() {
            return None;
        }
        let mut matched: Option<InstanceFieldBinding> = None;
        for candidate in &candidates {
            if Self::matches_declaring_value_type(&candidate.ty, declaring) {
                if matched.is_some() {
                    return None;
                }
                matched = Some(candidate.clone());
            }
        }
        if let Some(matched) = matched {
            return Some(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: matched.key.clone(),
                    receiver: Some(Arc::new(receiver.clone())),
                    is_static: false,
                },
                ty: matched.ty.clone(),
                evidence: receiver.evidence.clone(),
            });
        }
        for candidate in &candidates {
            if matches!(candidate.ty, TypeConstraint::ManagedValue { .. }) {
                let nested = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: candidate.key.clone(),
                        receiver: Some(Arc::new(receiver.clone())),
                        is_static: false,
                    },
                    ty: candidate.ty.clone(),
                    evidence: receiver.evidence.clone(),
                };
                if let Some(deeper) =
                    Self::project_value_receiver(&nested, declaring, fields, context, depth + 1)
                {
                    return Some(deeper);
                }
            }
        }
        None
    }

    /// C# `MatchesDeclaringValueType`（1386–1403）。
    fn matches_declaring_value_type(field_type: &TypeConstraint, declaring: &TypeKey) -> bool {
        let full_name = declaring.full_name();
        match field_type {
            TypeConstraint::ManagedValue { ty: key, .. } => Self::same_value_type(key, declaring),
            TypeConstraint::Enum { ty: key, .. } => Self::same_value_type(key, declaring),
            TypeConstraint::Integer { width: 1, .. } => full_name == "System.Boolean",
            TypeConstraint::Integer {
                width: 8,
                signedness: Signedness::Unsigned,
                ..
            } => full_name == "System.Byte",
            TypeConstraint::Integer {
                width: 8,
                signedness: Signedness::Signed,
                ..
            } => full_name == "System.SByte",
            TypeConstraint::Integer {
                width: 16,
                is_character: true,
                ..
            } => full_name == "System.Char",
            TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Signed,
                ..
            } => full_name == "System.Int16",
            TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Unsigned,
                ..
            } => full_name == "System.UInt16",
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                ..
            } => full_name == "System.Int32",
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Unsigned,
                ..
            } => full_name == "System.UInt32",
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                ..
            } => full_name == "System.Int64",
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Unsigned,
                ..
            } => full_name == "System.UInt64",
            TypeConstraint::Float { width: 32, .. } => full_name == "System.Single",
            TypeConstraint::Float { width: 64, .. } => full_name == "System.Double",
            _ => false,
        }
    }

    /// C# `ProjectValueArgument`（1405–1461）。
    fn project_value_argument(
        value: &SemanticExpression,
        parameter: &TypeConstraint,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
            && matches!(operator.as_ref(), "float_convert" | "cast")
            && matches!(parameter, TypeConstraint::Float { .. })
            && let Some(projected_inner) =
                Self::project_value_argument(operand, parameter, fields, context)
        {
            return Some(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(projected_inner),
                },
                ty: value.ty.clone(),
                evidence: value.evidence.clone(),
            });
        }

        let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty else {
            return None;
        };
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
            || SharedGenericUseFolding::may_hold_shared_argument(parameter)
        {
            return None;
        }

        if let TypeConstraint::Float {
            width: param_bits, ..
        } = parameter
            && let Some(owner_fields) = fields.value_type_instance_fields(owner, Some(context))
            && owner_fields.len() >= 2
            && owner_fields[0].offset == 0
            && let TypeConstraint::Float {
                width: field_bits, ..
            } = &owner_fields[0].ty
            && *field_bits <= *param_bits
        {
            return Some(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: owner_fields[0].key.clone(),
                    receiver: Some(Arc::new(value.clone())),
                    is_static: false,
                },
                ty: owner_fields[0].ty.clone(),
                evidence: value.evidence.clone(),
            });
        }

        let TypeConstraint::ManagedValue { ty: wanted, .. } = parameter else {
            return None;
        };
        if Self::same_value_type(owner, wanted) {
            return None;
        }
        let mut current = value.clone();
        let mut current_owner = owner.clone();
        for _depth in 0..4 {
            let Some(leading) = fields.find_instance_field(&current_owner, 0, Some(context)) else {
                return None;
            };
            let TypeConstraint::ManagedValue { ty: inner, .. } = &leading.ty else {
                return None;
            };
            let inner = inner.clone();
            current = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: leading.key.clone(),
                    receiver: Some(Arc::new(current)),
                    is_static: false,
                },
                ty: leading.ty.clone(),
                evidence: value.evidence.clone(),
            };
            if Self::same_value_type(&inner, wanted) {
                return Some(current);
            }
            current_owner = inner;
        }
        None
    }

    /// C# `SameValueType`（1464–1465）。
    fn same_value_type(left: &TypeKey, right: &TypeKey) -> bool {
        TypeKey::same_definition(left, right)
            && (!left.is_constructed() || !right.is_constructed() || left == right)
    }

    /// C# `ProjectReferenceArgument`（1472–1494）。
    fn project_reference_argument(
        value: &SemanticExpression,
        parameter: Option<&TypeConstraint>,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty else {
            return None;
        };
        if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let Some(parameter) = parameter else {
            return None;
        };
        let TypeConstraint::ManagedReference {
            ty: Some(target), ..
        } = parameter
        else {
            return None;
        };
        if target.namespace.as_ref() == "System"
            && matches!(target.name.as_ref(), "Object" | "ValueType" | "Enum")
        {
            return None;
        }
        let fields = fields?;
        if fields.is_assignable_to(owner, target, Some(context)) == Some(true) {
            return None;
        }
        let first = parts.find_instance_field_by_layout_index(owner, 0, Some(context))?;
        let TypeConstraint::ManagedReference {
            ty: Some(first_type),
            ..
        } = &first.ty
        else {
            return None;
        };
        if !TypeKey::same_definition(first_type, target)
            && fields.is_assignable_to(first_type, target, Some(context)) != Some(true)
        {
            return None;
        }
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(Arc::new(value.clone())),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: value.evidence.clone(),
        })
    }

    /// C# `UnpackRegisterStruct`（1502–1562）。
    fn unpack_register_struct(
        value: &SemanticExpression,
        target_type: &TypeConstraint,
        _parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        let fields = fields?;
        let SemanticExpressionKind::Constant { .. } = &value.kind else {
            return None;
        };
        let TypeConstraint::ManagedValue {
            ty: struct_type, ..
        } = target_type
        else {
            return None;
        };
        let size = fields.unboxed_instance_size(struct_type, Some(context))?;
        if !(1..=8).contains(&size) {
            return None;
        }
        let known = Self::scalar_bytes(&value.ty)?;
        if size > known {
            return None;
        }
        let bits = Self::try_bits(value)?;
        let used: u64 = if size == 8 {
            u64::MAX
        } else {
            (1u64 << (size * 8)) - 1
        };
        if bits & !used != 0 {
            return None;
        }
        let mut arguments: Vec<SemanticExpression> = Vec::new();
        let mut cursor: i32 = 0;
        while cursor < size {
            let Some(field) = fields.find_instance_field(struct_type, cursor as i64, Some(context))
            else {
                if (bits >> (cursor * 8)) & 0xff != 0 {
                    return None;
                }
                cursor += 1;
                continue;
            };
            let width = Self::scalar_bytes(&field.ty)?;
            if cursor + width > size {
                return None;
            }
            let literal = Self::slice(bits, cursor, width, &field.ty, &value.evidence)?;
            arguments.push(literal);
            cursor += width;
        }
        if arguments.is_empty() {
            return None;
        }
        Some(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: struct_type.clone(),
                arguments: Arc::from(arguments),
                parameter_types: Arc::from(vec![target_type.clone()]),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            ty: target_type.clone(),
            evidence: value.evidence.clone(),
        })
    }

    /// C# `Slice`（1564–1601）。
    fn slice(
        bits: u64,
        byte_offset: i32,
        byte_count: i32,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let slice_bits: u64 = if byte_count >= 8 {
            bits
        } else {
            (bits >> (byte_offset * 8)) & ((1u64 << (byte_count * 8)) - 1)
        };
        match ty {
            TypeConstraint::Integer { .. } => Self::slice_integer(slice_bits, ty, ty, evidence),
            TypeConstraint::Float { width: 32, .. } => Some(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F32(f32::from_bits(slice_bits as u32)),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            }),
            TypeConstraint::Float { width: 64, .. } => Some(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F64(f64::from_bits(slice_bits)),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            }),
            TypeConstraint::Enum { underlying, .. } => {
                Self::slice_integer(slice_bits, underlying, ty, evidence)
            }
            _ => None,
        }
    }

    /// C# `SliceInteger`（1603–1632）。
    fn slice_integer(
        slice_bits: u64,
        integer: &TypeConstraint,
        target_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let TypeConstraint::Integer {
            width, signedness, ..
        } = integer
        else {
            return None;
        };
        let unsigned = *signedness == Signedness::Unsigned;
        let value = match *width {
            1 => {
                if slice_bits > 1 {
                    return None;
                }
                ConstValue::I32(if slice_bits == 0 { 0 } else { 1 })
            }
            w if w <= 8 => {
                if unsigned {
                    ConstValue::U8(slice_bits as u8)
                } else {
                    ConstValue::I8(slice_bits as i8)
                }
            }
            w if w <= 16 => {
                if unsigned {
                    ConstValue::U16(slice_bits as u16)
                } else {
                    ConstValue::I16(slice_bits as i16)
                }
            }
            w if w <= 32 => {
                if unsigned {
                    ConstValue::U32(slice_bits as u32)
                } else {
                    ConstValue::I32(slice_bits as i32)
                }
            }
            _ => {
                if unsigned {
                    ConstValue::U64(slice_bits)
                } else {
                    ConstValue::I64(slice_bits as i64)
                }
            }
        };
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value,
                written_to_register: false,
            },
            ty: target_type.clone(),
            evidence: evidence.clone(),
        })
    }

    /// C# `ScalarBytes`（1634–1641）。
    fn scalar_bytes(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 && *width <= 8 => Some(1),
            TypeConstraint::Integer { width, .. } if *width > 8 => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => Self::scalar_bytes(underlying),
            TypeConstraint::Float { width, .. } if *width > 0 => Some(width / 8),
            _ => None,
        }
    }

    /// C# `TryBits`（1643–1675）。
    fn try_bits(expression: &SemanticExpression) -> Option<u64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::U8(v) => Some(*v as u64),
            ConstValue::I8(v) => Some(*v as u8 as u64),
            ConstValue::I16(v) => Some(*v as u16 as u64),
            ConstValue::U16(v) => Some(*v as u64),
            ConstValue::I32(v) => Some(*v as u32 as u64),
            ConstValue::U32(v) => Some(*v as u64),
            ConstValue::I64(v) => Some(*v as u64),
            ConstValue::U64(v) => Some(*v),
            _ => None,
        }
    }

    /// C# `Lift`（1677–1728）。
    fn lift(
        value: &SemanticExpression,
        target_type: &TypeConstraint,
        parts: &dyn IValueTypePartLookup,
        _fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &value.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: target, .. } = target_type else {
            return None;
        };
        // 值类型实例方法里的 this 在 IR 中常按 ManagedReference / ManagedByRef 定型。
        let owner: Option<TypeKey> = match &receiver.ty {
            TypeConstraint::ManagedValue {
                ty: value_owner, ..
            } => Some(value_owner.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(ref_owner),
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0) => {
                Some(ref_owner.clone())
            }
            TypeConstraint::ManagedByRef {
                ty: Some(by_ref_owner),
                ..
            } => Some(by_ref_owner.clone()),
            _ => None,
        };
        let owner_key = owner?;
        if !TypeKey::same_definition(&owner_key, target) {
            return None;
        }
        let layout_owner = if owner_key.is_constructed() {
            owner_key.clone()
        } else {
            target.clone()
        };
        if !Self::is_first_instance_field(value, &layout_owner, parts, context) {
            return None;
        }
        // 多字段结构体把同型值的 0 号字段赋回整颗同型目标只能是整颗结构体。
        if !matches!(value.ty, TypeConstraint::Float { .. }) {
            if !matches!(
                value.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedReference { .. }
            ) {
                return None;
            }
            let has_second_field = parts
                .find_instance_field_by_layout_index(&layout_owner, 1, Some(context))
                .is_some();
            // 单字段包装结构体声明了 `op_Implicit` 时，`this._id` 交给期望该包装类型的形参
            // 是隐式转换，不是按值读整颗，故不拦截。
            if !has_second_field
                && parts.operator_declarations_lookup().is_some_and(|operators| {
                    operators.declares_operator(&layout_owner, "op_Implicit", &[None])
                })
            {
                return None;
            }
        }
        Some((**receiver).clone())
    }

    /// C# `ProjectStructOperands`（1735–1803）。
    fn project_struct_operands(
        expression: Arc<SemanticExpression>,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        scalar_defined_locals: &HashMap<i32, TypeConstraint>,
        count: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return expression;
        };
        if !matches!(
            operator.as_ref(),
            "<" | "<=" | ">" | ">=" | "==" | "!=" | "+f" | "-f" | "*f" | "/f"
        ) {
            return expression;
        }
        if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
            && matches!(expression.ty, TypeConstraint::ManagedValue { .. })
        {
            return expression;
        }
        let rebuild = |new_left: Arc<SemanticExpression>, new_right: Arc<SemanticExpression>| {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: new_left,
                    right: new_right,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            })
        };
        if let SemanticExpressionKind::Local { id, .. } = &left.kind
            && matches!(left.ty, TypeConstraint::ManagedValue { .. })
            && let Some(left_scalar) = scalar_defined_locals.get(id)
        {
            count.set(count.get() + 1);
            let retyped = SemanticExpression {
                kind: left.kind.clone(),
                ty: left_scalar.clone(),
                evidence: left.evidence.clone(),
            };
            return rebuild(Arc::new(retyped), right.clone());
        }
        if let SemanticExpressionKind::Local { id, .. } = &right.kind
            && matches!(right.ty, TypeConstraint::ManagedValue { .. })
            && let Some(right_scalar) = scalar_defined_locals.get(id)
        {
            count.set(count.get() + 1);
            let retyped = SemanticExpression {
                kind: right.kind.clone(),
                ty: right_scalar.clone(),
                evidence: right.evidence.clone(),
            };
            return rebuild(left.clone(), Arc::new(retyped));
        }
        if matches!(
            right.ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        ) && let Some(projected) = Self::project(left, &right.ty, parts, fields, context)
        {
            count.set(count.get() + 1);
            return rebuild(Arc::new(projected), right.clone());
        }
        if matches!(
            left.ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        ) && let Some(projected) = Self::project(right, &left.ty, parts, fields, context)
        {
            count.set(count.get() + 1);
            return rebuild(left.clone(), Arc::new(projected));
        }
        if matches!(operator.as_ref(), "==" | "!=") {
            if matches!(right.ty, TypeConstraint::ManagedReference { .. })
                && let Some(left_ref) =
                    Self::project_first_reference_field(left, &right.ty, parts, fields, context)
            {
                count.set(count.get() + 1);
                return rebuild(Arc::new(left_ref), right.clone());
            }
            if matches!(left.ty, TypeConstraint::ManagedReference { .. })
                && let Some(right_ref) =
                    Self::project_first_reference_field(right, &left.ty, parts, fields, context)
            {
                count.set(count.get() + 1);
                return rebuild(left.clone(), Arc::new(right_ref));
            }
        }
        expression
    }

    /// C# `ProjectFirstReferenceField`（1809–1829）。
    fn project_first_reference_field(
        value: &SemanticExpression,
        target_type: &TypeConstraint,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty else {
            return None;
        };
        if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(target_ref),
            ..
        } = target_type
        else {
            return None;
        };
        let first = parts.find_instance_field_by_layout_index(owner, 0, Some(context))?;
        let TypeConstraint::ManagedReference {
            ty: Some(first_ref),
            ..
        } = &first.ty
        else {
            return None;
        };
        if parts
            .find_instance_field_by_layout_index(owner, 1, Some(context))
            .is_none()
        {
            return None;
        }
        let hierarchy_ok = fields.is_some_and(|hierarchy| {
            hierarchy.is_assignable_to(first_ref, target_ref, Some(context)) == Some(true)
                || hierarchy.is_assignable_to(target_ref, first_ref, Some(context)) == Some(true)
        });
        if !(TypeKey::same_definition(first_ref, target_ref) || hierarchy_ok) {
            return None;
        }
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(Arc::new(value.clone())),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: value.evidence.clone(),
        })
    }

    /// C# `Project`（1831–1852）。
    fn project(
        value: &SemanticExpression,
        target_type: &TypeConstraint,
        parts: &dyn IValueTypePartLookup,
        _fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty else {
            return None;
        };
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || matches!(
                target_type,
                TypeConstraint::Unknown { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
            )
            || (matches!(target_type, TypeConstraint::ManagedValue { ty: target_key, .. } if TypeKey::same_definition(target_key, owner)))
        {
            return None;
        }
        let first = parts.find_instance_field_by_layout_index(owner, 0, Some(context))?;
        if !Self::same_shape(&first.ty, target_type) {
            return None;
        }
        if parts
            .find_instance_field_by_layout_index(owner, 1, Some(context))
            .is_none()
        {
            return None;
        }
        if let SemanticExpressionKind::Binary { .. } = &value.kind
            && let Some(lane) = Self::distribute_lane(value, &first.key, &first.ty)
        {
            return Some(lane);
        }
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(Arc::new(value.clone())),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: value.evidence.clone(),
        })
    }

    /// C# `DistributeLane`（1859–1879）。
    fn distribute_lane(
        binary: &SemanticExpression,
        field: &FieldKey,
        field_type: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &binary.ty else {
            return None;
        };
        let side = |side: &SemanticExpression| -> Option<SemanticExpression> {
            match &side.ty {
                TypeConstraint::ManagedValue { ty: side_type, .. }
                    if TypeKey::same_definition(side_type, owner) =>
                {
                    if let SemanticExpressionKind::Binary { .. } = &side.kind
                        && let Some(nested) = Self::distribute_lane(side, field, field_type)
                    {
                        Some(nested)
                    } else {
                        Some(SemanticExpression {
                            kind: SemanticExpressionKind::Field {
                                key: field.clone(),
                                receiver: Some(Arc::new(side.clone())),
                                is_static: false,
                            },
                            ty: field_type.clone(),
                            evidence: side.evidence.clone(),
                        })
                    }
                }
                TypeConstraint::Float { .. } | TypeConstraint::Integer { .. } => Some(side.clone()),
                _ => None,
            }
        };
        let new_left = side(left)?;
        let new_right = side(right)?;
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: Arc::new(new_left),
                right: Arc::new(new_right),
            },
            ty: field_type.clone(),
            evidence: binary.evidence.clone(),
        })
    }

    /// C# `FieldwiseParameters`（1881–1902）。返回空 = C# 的 `default`。
    fn fieldwise_parameters(
        created: &SemanticExpression,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
    ) -> Vec<TypeConstraint> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            ..
        } = &created.kind
        else {
            return Vec::new();
        };
        if arguments.is_empty()
            || !members.is_empty()
            || parts
                .find_instance_field_by_layout_index(
                    object_type,
                    arguments.len() as i32,
                    Some(context),
                )
                .is_some()
        {
            return Vec::new();
        }
        let mut types: Vec<TypeConstraint> = Vec::with_capacity(arguments.len());
        for index in 0..arguments.len() as i32 {
            let Some(field) =
                parts.find_instance_field_by_layout_index(object_type, index, Some(context))
            else {
                return Vec::new();
            };
            types.push(field.ty);
        }
        types
    }

    /// C# `DistributeFieldOverLanes`（1905–1915）。
    fn distribute_field_over_lanes(
        expression: Arc<SemanticExpression>,
        count: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
            && matches!(&receiver.kind, SemanticExpressionKind::Binary { .. })
            && let Some(distributed) = Self::distribute_lane(receiver, key, &expression.ty)
        {
            count.set(count.get() + 1);
            return Arc::new(distributed);
        }
        expression
    }

    /// C# `ProjectLaneArguments`（1921–1960）。
    fn project_lane_arguments(
        expression: Arc<SemanticExpression>,
        parts: &dyn IValueTypePartLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        count: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let fieldwise_owned;
        let (arguments, parameters): (&[SemanticExpression], &[TypeConstraint]) =
            match &expression.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => (arguments, parameter_types),
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } if !parameter_types.is_empty() => (arguments, parameter_types),
                SemanticExpressionKind::NewObject { arguments, .. } => {
                    fieldwise_owned = Self::fieldwise_parameters(&expression, parts, context);
                    (arguments, &fieldwise_owned)
                }
                _ => return expression,
            };
        if arguments.is_empty() || parameters.is_empty() {
            return expression;
        }
        let mut rewritten: Option<Vec<SemanticExpression>> = None;
        let mut changed = false;
        for index in 0..arguments.len().min(parameters.len()) {
            let argument = &arguments[index];
            let parameter = &parameters[index];
            if matches!(&argument.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f"))
                && matches!(argument.ty, TypeConstraint::ManagedValue { .. })
                && matches!(
                    parameter,
                    TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
                )
                && let Some(projected) = Self::project(argument, parameter, parts, fields, context)
            {
                rewritten
                    .get_or_insert_with(|| arguments.to_vec())[index] = projected;
                count.set(count.get() + 1);
                changed = true;
            }
        }
        if !changed {
            return expression;
        }
        let rewritten = rewritten.unwrap_or_default();
        let mut rebuilt = (*expression).clone();
        match &mut rebuilt.kind {
            SemanticExpressionKind::Call {
                arguments: out_args,
                ..
            } => {
                *out_args = Arc::from(rewritten);
            }
            SemanticExpressionKind::NewObject {
                arguments: out_args,
                ..
            } => {
                *out_args = Arc::from(rewritten);
            }
            _ => {}
        }
        Arc::new(rebuilt)
    }

    /// C# `SameShape`（1962–1972）。
    fn same_shape(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: b, .. },
            ) => TypeKey::same_definition(a, b),
            (TypeConstraint::Enum { ty: a, .. }, TypeConstraint::Enum { ty: b, .. }) => {
                TypeKey::same_definition(a, b)
            }
            (TypeConstraint::ManagedValue { ty: a, .. }, TypeConstraint::Enum { ty: b, .. }) => {
                TypeKey::same_definition(a, b)
            }
            (TypeConstraint::Enum { ty: a, .. }, TypeConstraint::ManagedValue { ty: b, .. }) => {
                TypeKey::same_definition(a, b)
            }
            (
                TypeConstraint::Integer { width: a, .. },
                TypeConstraint::Integer { width: b, .. },
            ) => a == b,
            (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) => {
                a == b
            }
            _ => false,
        }
    }
}
