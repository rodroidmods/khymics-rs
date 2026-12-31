//! Port of `Khymics.Decompiler/Semantics/FirstRegisterWordFolding.cs`
//! (2372 lines).
//!
//! 9–16 字节的非 HFA 值类型按 AAPCS64 放在相邻两个通用寄存器 x(n):x(n+1)，HFA 放在 v(n)..v(n+k)，IR 用第一个寄存器代表整颗值；
//! 第二个寄存器在降层已按 [8,16) 落成字段（<c>item.Value</c>）。第一个寄存器单独出现在只收一个寄存器的位置上——
//! 形参、方法 / lambda 的返回、字段 / 数组元素、局部的类型是引用、指针、标量——那里读到的只是值的开头：
//! 偏移 0 上类型对得上的那个字段（<c>kvp.Key</c>、<c>v.x</c>），不是整颗值（发射层只能写成 <c>(string)(object)kvp</c>、<c>(float)v</c>）。
//! 值类型形参 / 返回本身（两格都传）不动；对不上字段时保持原样。
//! 期望 object / 接口时也是读第一个字：真装箱是 <c>Box(klass, &slot)</c>，`ValueBoxFolding` 已标成 `Unary("box")`，这里摘掉标记交给 C# 的隐式装箱。
//!
//! C# 里的 `lookup as IOperatorDeclarationLookup`（`DeclaresOperator`，`ScalarArithmeticInto`
//! 与 `Wrapped` 里用到）经 `IInstanceFieldLookup::operator_declarations_lookup` 借用面取回同一对象。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, CallDispatch, ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::aapcs64_models::Aapcs64Type;

use super::arm64_bitfield_semantics::Arm64BitfieldSemantics;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, IInstanceFieldLookup, InstanceFieldBinding, ValueTypeField,
};

/// C# `record FirstRegisterWordFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FirstRegisterWordFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct FirstRegisterWordFolding;

fn system_object_key() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Object")
}

/// `Metadata.ValueTypeAbiLayout.IsSingleRegisterInteger`。
fn is_single_register_integer(ty: Option<&Aapcs64Type>) -> bool {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::value_type_abi_layout::is_single_register_integer(ty)
}

/// `Metadata.ValueTypeAbiLayout.IsIndirectStructureReturn`。
fn is_indirect_structure_return(ty: Option<&Aapcs64Type>) -> bool {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::value_type_abi_layout::is_indirect_structure_return(ty)
}

/// `Metadata.ValueTypeAbiLayout.IsTwoRegisterAggregate`。
fn is_two_register_aggregate(ty: Option<&Aapcs64Type>) -> bool {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::value_type_abi_layout::is_two_register_aggregate(ty)
}

impl FirstRegisterWordFolding {
    /// C# `Apply`。
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> FirstRegisterWordFoldingResult {
        let Some(lookup) = lookup else {
            return FirstRegisterWordFoldingResult { method, folded: 0 };
        };
        let context = method.method.declaring_type.clone();
        let mut folding = Folding::new(lookup, context.clone());
        let (scalarized, mut scalarized_count) =
            scalarize_first_field_only_phi_locals(&method, lookup, &context);
        let scalarized =
            retype_sole_head_ref_alias_locals(scalarized, lookup, &context, &mut scalarized_count);
        let rewritten = folding.rewrite(&scalarized, &scalarized.return_type.clone(), true);
        let total_folded = folding.folded + scalarized_count;
        if total_folded == 0 {
            FirstRegisterWordFoldingResult { method, folded: 0 }
        } else {
            FirstRegisterWordFoldingResult {
                method: rewritten,
                folded: total_folded,
            }
        }
    }
}

/// 标量替换单引用字段值类型（例如值类型显示类 `<>c__DisplayClass` 展开后，残留
/// `x21:val S = builder:ref AndroidJavaObject`）：若值类型局部 `L : val S` 的全部赋值右值都已经是
/// 其 0 号引用字段 `f0 : ref R` 的同型引用，从未被赋以整颗 `val S` 或写入字段，则 `L` 本身承载的就是
/// `ref R`；直接将其重定型为 `ref R`，避免后续 `ReceiverMember` 错误补出一层 `builder.builder`。
fn retype_sole_head_ref_alias_locals(
    method: SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    folded: &mut i32,
) -> SemanticMethod {
    let mut retyped: HashMap<i32, TypeConstraint> = HashMap::new();
    let mut disqualified: HashSet<i32> = HashSet::new();
    for statement in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
    {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
        {
            let rhs_type = &value.ty;
            let handled = (|| -> Option<()> {
                let TypeConstraint::ManagedValue { ty: owner, .. } = &target.ty else {
                    return None;
                };
                if disqualified.contains(target_id) {
                    return None;
                }
                let TypeConstraint::ManagedReference {
                    ty: Some(rhs_ref), ..
                } = rhs_type
                else {
                    return None;
                };
                let head = lookup.find_instance_field(owner, 0, Some(context))?;
                let TypeConstraint::ManagedReference {
                    ty: Some(head_ref), ..
                } = &head.ty
                else {
                    return None;
                };
                if !(TypeKey::same_definition(rhs_ref, head_ref)
                    || lookup.is_assignable_to(rhs_ref, head_ref, Some(context)) == Some(true))
                {
                    return None;
                }
                match retyped.get(target_id) {
                    None => {
                        retyped.insert(*target_id, rhs_type.clone());
                    }
                    Some(existing) => {
                        if let TypeConstraint::ManagedReference {
                            ty: Some(existing_key),
                            ..
                        } = existing
                            && !TypeKey::same_definition(existing_key, rhs_ref)
                        {
                            disqualified.insert(*target_id);
                        }
                    }
                }
                Some(())
            })()
            .is_some();
            if !handled {
                disqualified.insert(*target_id);
            }
        } else if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            for loc in SemanticExpressionWalk::all(Some(target)) {
                if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                    disqualified.insert(*id);
                }
            }
        } else if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            for argument in arguments.iter() {
                let argument_arc = Arc::new(argument.clone());
                for loc in SemanticExpressionWalk::all(Some(&argument_arc)) {
                    if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                        disqualified.insert(*id);
                    }
                }
            }
        }
    }

    for id in &disqualified {
        retyped.remove(id);
    }

    if retyped.is_empty() {
        return method;
    }

    // 若局部作为字段访问接收者访问了 S 自身的字段（如 L.builder），说明调用点已显式解过字段，不改动。
    let mut to_remove: Vec<i32> = Vec::new();
    for field in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
    {
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &field.kind
            && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && retyped.contains_key(id)
        {
            to_remove.push(*id);
        }
    }
    for id in to_remove {
        retyped.remove(&id);
    }

    if retyped.is_empty() {
        return method;
    }

    *folded += retyped.len() as i32;
    SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(ref_type) = retyped.get(id)
        {
            return Arc::new(SemanticExpression {
                kind: expression.kind.clone(),
                ty: ref_type.clone(),
                evidence: expression.evidence.clone(),
            });
        }
        expression
    })
}

/// 混合结构体/标量汇合局部的首字段标量化（AAPCS64 HFA 通道 0 标量汇合）：
/// 当某个值类型局部 `L : S`（如 `Vector3`）在一条路径上接 `transform.forward`、另一条路径上接标量浮点（`f32`/`f64`），
/// 且全方法内从未被取址、按 ref/out 传参、部分写字段或按整颗使用，唯一读法是读其 0 号标量字段 `L.f0`（如 `L.x`）时，
/// 寄存器真正承载的是标量 `f0` 而非整颗 `S`。将其重定型为 `f0` 的类型，结构体赋值改写为 `L = rhs.f0`，所有 `L.f0` 读改写为 `L`。
fn scalarize_first_field_only_phi_locals(
    method: &SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> (SemanticMethod, i32) {
    let mut folded = 0i32;
    // id -> (owner, first field binding)
    let mut struct_locals: HashMap<i32, (TypeKey, InstanceFieldBinding)> = HashMap::new();
    let mut has_struct_def: HashSet<i32> = HashSet::new();
    let mut has_scalar_def: HashSet<i32> = HashSet::new();
    let mut disqualified: HashSet<i32> = HashSet::new();
    let mut has_first_field_read: HashSet<i32> = HashSet::new();

    for statement in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
    {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
        {
            let TypeConstraint::ManagedValue { ty: owner, .. } = &target.ty else {
                disqualified.insert(*target_id);
                continue;
            };
            if disqualified.contains(target_id) {
                continue;
            }
            if !struct_locals.contains_key(target_id) {
                let size_ok = lookup
                    .unboxed_instance_size(owner, Some(context))
                    .is_some_and(|size| size > 4);
                let first = lookup.find_instance_field(owner, 0, Some(context));
                let candidate_ok = size_ok
                    && matches!(
                        first.as_ref().map(|binding| &binding.ty),
                        Some(
                            TypeConstraint::Float { .. }
                                | TypeConstraint::Integer { .. }
                                | TypeConstraint::Enum { .. }
                        )
                    )
                    && first
                        .as_ref()
                        .is_some_and(|binding| binding.key.name.as_ref() != "value__");
                if candidate_ok {
                    let first = first.expect("candidate checked");
                    struct_locals.insert(*target_id, (owner.clone(), first));
                } else {
                    disqualified.insert(*target_id);
                    continue;
                }
            } else if let Some((info_owner, _)) = struct_locals.get(target_id)
                && !TypeKey::same_definition(info_owner, owner)
            {
                disqualified.insert(*target_id);
                continue;
            }
            if disqualified.contains(target_id) {
                continue;
            }
            let Some((info_owner, first_field)) = struct_locals.get(target_id) else {
                continue;
            };
            if let TypeConstraint::ManagedValue { ty: rhs_owner, .. } = &value.ty
                && TypeKey::same_definition(rhs_owner, info_owner)
            {
                has_struct_def.insert(*target_id);
            } else if is_compatible_scalar_for_first_field(&value.ty, &first_field.ty) {
                has_scalar_def.insert(*target_id);
            } else {
                disqualified.insert(*target_id);
            }
        } else if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            for loc in SemanticExpressionWalk::all(Some(target)) {
                if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                    disqualified.insert(*id);
                }
            }
        } else if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            for argument in arguments.iter() {
                let argument_arc = Arc::new(argument.clone());
                for loc in SemanticExpressionWalk::all(Some(&argument_arc)) {
                    if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                        disqualified.insert(*id);
                    }
                }
            }
        }
    }

    if struct_locals.is_empty() {
        return (method.clone(), folded);
    }

    // 检查全部读点：候选局部只允许作为 `Field(f0, L)` 的接收者出现，绝不允许以整颗值、其它字段、取址或传参方式出现。
    fn check_reads(
        expression: &Arc<SemanticExpression>,
        parent: Option<&Arc<SemanticExpression>>,
        struct_locals: &HashMap<i32, (TypeKey, InstanceFieldBinding)>,
        disqualified: &mut HashSet<i32>,
        has_first_field_read: &mut HashSet<i32>,
    ) {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some((_, info)) = struct_locals.get(id)
        {
            let allowed = match parent.map(|parent| &parent.kind) {
                Some(SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                }) => {
                    Arc::ptr_eq(receiver, expression)
                        && key.name == info.key.name
                        && TypeKey::same_definition(&key.declaring_type, &info.key.declaring_type)
                }
                _ => false,
            };
            if allowed {
                has_first_field_read.insert(*id);
            } else {
                disqualified.insert(*id);
            }
            return;
        }
        for child in SemanticExpressionWalk::children(expression) {
            check_reads(
                &child,
                Some(expression),
                struct_locals,
                disqualified,
                has_first_field_read,
            );
        }
    }

    for statement in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
    {
        let roots: Vec<Arc<SemanticExpression>> =
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { .. })
            {
                vec![value.clone()]
            } else {
                SemanticExpressionWalk::roots(statement)
            };
        for root in &roots {
            check_reads(
                root,
                None,
                &struct_locals,
                &mut disqualified,
                &mut has_first_field_read,
            );
        }
    }

    let winners: HashMap<i32, (TypeKey, InstanceFieldBinding)> = struct_locals
        .into_iter()
        .filter(|(id, _)| {
            !disqualified.contains(id)
                && has_struct_def.contains(id)
                && has_scalar_def.contains(id)
                && has_first_field_read.contains(id)
        })
        .collect();

    if winners.is_empty() {
        return (method.clone(), folded);
    }

    let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut changed = false;
        for index in 0..statements.len() {
            let stmt = &statements[index];
            let next: SemanticStatement = if let SemanticStatementKind::Assign { target, value } =
                &stmt.kind
                && let SemanticExpressionKind::Local { .. } = &target.kind
                && let Some(target_id) = match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                }
                && let Some((info_owner, first_field)) = winners.get(&target_id)
            {
                let mut mapped_rhs = rewrite_first_field_reads(value.clone(), &winners);
                if let TypeConstraint::ManagedValue { ty: rhs_owner, .. } = &mapped_rhs.ty
                    && TypeKey::same_definition(rhs_owner, info_owner)
                {
                    let receiver = mapped_rhs.clone();
                    mapped_rhs = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: first_field.key.clone(),
                            receiver: Some(receiver.clone()),
                            is_static: false,
                        },
                        ty: first_field.ty.clone(),
                        evidence: receiver.evidence.clone(),
                    });
                } else if let TypeConstraint::Float { width: 32, .. } = &first_field.ty
                    && matches!(&mapped_rhs.ty, TypeConstraint::Float { width: 64, .. })
                {
                    let f32_type = first_field.ty.clone();
                    mapped_rhs = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("cast"),
                            operand: mapped_rhs.clone(),
                        },
                        ty: f32_type,
                        evidence: mapped_rhs.evidence.clone(),
                    });
                }
                folded += 1;
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(SemanticExpression {
                            kind: target.kind.clone(),
                            ty: first_field.ty.clone(),
                            evidence: target.evidence.clone(),
                        }),
                        value: mapped_rhs,
                    },
                    evidence: stmt.evidence.clone(),
                }
            } else {
                SemanticExpressionRewrite::statement(
                    stmt,
                    &|expr| rewrite_first_field_reads(expr, &winners),
                    false,
                )
            };
            if !Arc::ptr_eq(
                &match &next.kind {
                    SemanticStatementKind::Assign { target, .. } => target.clone(),
                    _ => Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unknown {
                            reason: Arc::from(""),
                            address: None,
                        },
                        ty: TypeConstraint::unknown(EvidenceSet::empty()),
                        evidence: EvidenceSet::empty(),
                    }),
                },
                &match &stmt.kind {
                    SemanticStatementKind::Assign { target, .. } => target.clone(),
                    _ => Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unknown {
                            reason: Arc::from(""),
                            address: None,
                        },
                        ty: TypeConstraint::unknown(EvidenceSet::empty()),
                        evidence: EvidenceSet::empty(),
                    }),
                },
            ) || next != *stmt
            {
                statements[index] = next;
                changed = true;
            }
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

    if rewritten.is_empty() {
        (method.clone(), folded)
    } else {
        (
            SemanticReachability::keep_reachable(method, &rewritten),
            folded,
        )
    }
}

fn rewrite_first_field_reads(
    expression: Arc<SemanticExpression>,
    winners: &HashMap<i32, (TypeKey, InstanceFieldBinding)>,
) -> Arc<SemanticExpression> {
    SemanticExpressionRewrite::expression(
        expression,
        &|expr: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } = &expr.kind
                && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                && let Some((_, info)) = winners.get(id)
                && key.name == info.key.name
                && TypeKey::same_definition(&key.declaring_type, &info.key.declaring_type)
            {
                return Arc::new(SemanticExpression {
                    kind: receiver.kind.clone(),
                    ty: info.ty.clone(),
                    evidence: receiver.evidence.clone(),
                });
            }
            expr
        },
        false,
    )
}

fn is_compatible_scalar_for_first_field(
    value_type: &TypeConstraint,
    field_type: &TypeConstraint,
) -> bool {
    matches!(
        (value_type, field_type),
        (TypeConstraint::Float { .. }, TypeConstraint::Float { .. })
            | (
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. },
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
            )
    )
}

/// C# 内嵌 `Folding` 类。
struct Folding<'a> {
    lookup: &'a dyn IInstanceFieldLookup,
    context: TypeKey,
    folded: i32,
    /// 声明成结构体值的局部（赋值目标的类型）：比较里那次出现常被定成寄存器宽的整数，读的仍是这颗结构体。
    struct_locals: HashMap<i32, TypeKey>,
    /// 当前方法体（或当前多语句 lambda 图）的单定义局部映射，供表达式内联前的跨语句识别（合并判空、高位乘法移位、子字覆盖）使用。
    definitions: indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    /// 死了的高位（64 - size*8）只填了低位的局部（id -> 结构体类型）。
    dead_high_bit_locals: HashMap<i32, TypeKey>,
}

impl<'a> Folding<'a> {
    fn new(lookup: &'a dyn IInstanceFieldLookup, context: TypeKey) -> Self {
        Self {
            lookup,
            context,
            folded: 0,
            struct_locals: HashMap::new(),
            definitions: indexmap::IndexMap::new(),
            dead_high_bit_locals: HashMap::new(),
        }
    }

    fn abi(&self) -> &dyn AbiLayoutClassifier {
        self.lookup
    }

    fn find_instance_field(&self, owner: &TypeKey, offset: i64) -> Option<InstanceFieldBinding> {
        self.lookup
            .find_instance_field(owner, offset, Some(&self.context))
    }

    fn find_instance_field_by_name(
        &self,
        owner: &TypeKey,
        name: &str,
    ) -> Option<InstanceFieldBinding> {
        self.lookup
            .find_instance_field_by_name(owner, name, Some(&self.context))
    }

    fn is_value_type(&self, ty: &TypeKey) -> Option<bool> {
        self.lookup.is_value_type(ty, Some(&self.context))
    }

    fn is_assignable_to(&self, ty: &TypeKey, target: &TypeKey) -> Option<bool> {
        self.lookup
            .is_assignable_to(ty, target, Some(&self.context))
    }

    fn unboxed_instance_size(&self, owner: &TypeKey) -> Option<i32> {
        self.lookup
            .unboxed_instance_size(owner, Some(&self.context))
    }

    fn value_type_instance_fields(&self, owner: &TypeKey) -> Option<Arc<[ValueTypeField]>> {
        self.lookup
            .value_type_instance_fields(owner, Some(&self.context))
    }

    fn rewrite(
        &mut self,
        method: &SemanticMethod,
        return_type: &TypeConstraint,
        map_expressions: bool,
    ) -> SemanticMethod {
        let previous_definitions =
            std::mem::replace(&mut self.definitions, SemanticDefinitions::collect(method));
        let previous_dead_high_bit_locals = std::mem::take(&mut self.dead_high_bit_locals);
        let mut assignments: HashMap<i32, i32> = HashMap::new();
        let mut vector_struct_locals: HashMap<i32, TypeConstraint> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *assignments.entry(*id).or_insert(0) += 1;
                if matches!(target.ty, TypeConstraint::ManagedValue { .. })
                    && let Some(declared) = self.struct_of(target)
                {
                    self.struct_locals.entry(*id).or_insert(declared);
                }
            }
        }

        self.dead_high_bit_locals = self.collect_dead_high_bit_locals(method, return_type);
        let dead_entries: Vec<(i32, TypeKey)> = self
            .dead_high_bit_locals
            .iter()
            .map(|(id, ty)| (*id, ty.clone()))
            .collect();
        for (dead_id, dead_type) in dead_entries {
            self.struct_locals.entry(dead_id).or_insert(dead_type);
        }

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && matches!(target.ty, TypeConstraint::Integer { width: 128, .. })
                && let SemanticExpressionKind::Binary { operator, .. } = &value.kind
                && matches!(operator.as_ref(), "+" | "-" | "&" | "|" | "^")
                && matches!(value.ty, TypeConstraint::Integer { width: 128, .. })
                && assignments.get(id).copied().unwrap_or(0) == 1
                && let Some(vec_owner) = self.try_vector_struct_owner(value)
            {
                vector_struct_locals.insert(
                    *id,
                    TypeConstraint::ManagedValue {
                        ty: vec_owner.clone(),
                        evidence: target.evidence.clone(),
                    },
                );
                self.struct_locals.entry(*id).or_insert(vec_owner);
            }
        }

        let mut rebuilt = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        rebuilt.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| {
                    let mut prepared = if vector_struct_locals.is_empty() {
                        statement.clone()
                    } else {
                        SemanticExpressionMap::map_statement(statement, &|expr| {
                            if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                                && matches!(expr.ty, TypeConstraint::Integer { width: 128, .. })
                                && let Some(resolved) = vector_struct_locals.get(id)
                            {
                                return Arc::new(SemanticExpression {
                                    kind: expr.kind.clone(),
                                    ty: resolved.clone(),
                                    evidence: expr.evidence.clone(),
                                });
                            }
                            expr
                        })
                    };
                    if !self.dead_high_bit_locals.is_empty() {
                        prepared = self.retype_dead_high_bit_statement(&prepared);
                    }
                    // CONVENTION: `expression()` 需要 `&mut self`（Folded 计数与表更新），
                    // 而 `SemanticExpressionMap::map_statement` 只接受 `Fn` 闭包。
                    // 把 Folding 的可变状态拆成共享计数 + 只读借用桥接是这里的既定写法
                    // （见 float_clamp_folding.rs 的 RefCell/Cell 用法）——但本结构的方法
                    // 签名众多，直接用 RefCell<Folding> 包裹 self 并在闭包里 borrow_mut。
                    let prepared = if map_expressions {
                        let prepared_arc = prepared.clone();
                        let saved_lookup = self.lookup;
                        let saved_context = self.context.clone();
                        let cell = std::cell::RefCell::new(std::mem::replace(
                            &mut *self,
                            Folding {
                                lookup: saved_lookup,
                                context: saved_context,
                                folded: 0,
                                struct_locals: HashMap::new(),
                                definitions: indexmap::IndexMap::new(),
                                dead_high_bit_locals: HashMap::new(),
                            },
                        ));
                        let mapped = SemanticExpressionMap::map_statement(&prepared_arc, &|expr| {
                            cell.borrow_mut().expression(expr)
                        });
                        let restored = cell.into_inner();
                        self.folded = restored.folded;
                        self.struct_locals = restored.struct_locals;
                        self.definitions = restored.definitions;
                        self.dead_high_bit_locals = restored.dead_high_bit_locals;
                        mapped
                    } else {
                        prepared
                    };
                    self.statement(&prepared, return_type)
                })
                .collect();
            rebuilt.add_block(SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }
        rebuilt.diagnostics.extend_from(&method.diagnostics);
        self.definitions = previous_definitions;
        self.dead_high_bit_locals = previous_dead_high_bit_locals;
        rebuilt
    }

    fn statement(
        &mut self,
        statement: &SemanticStatement,
        return_type: &TypeConstraint,
    ) -> SemanticStatement {
        // `Assign { Target: Parameter{Index<0} | Field | ArrayElement }` + WrapperField
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            let target_is_wrapper_slot = matches!(
                &target.kind,
                SemanticExpressionKind::Parameter { index, .. } if *index < 0
            ) || matches!(
                &target.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            );
            if target_is_wrapper_slot && let Some(member) = self.wrapper_field(target, value) {
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(member),
                        value: value.clone(),
                    },
                    evidence: statement.evidence.clone(),
                };
            }
        }
        if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind {
            let word = self.word(value, return_type);
            if !Arc::ptr_eq(&word, value) {
                return SemanticStatement {
                    kind: SemanticStatementKind::Return { value: Some(word) },
                    evidence: statement.evidence.clone(),
                };
            }
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(
                &target.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            )
        {
            let word = self.word(value, &target.ty);
            if !Arc::ptr_eq(&word, value) {
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: word,
                    },
                    evidence: statement.evidence.clone(),
                };
            }
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { .. })
            && let Some((member, literal)) =
                self.constant_member(target, value).map(|(m, l)| (m, l))
        {
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(member),
                    value: Arc::new(literal),
                },
                evidence: statement.evidence.clone(),
            };
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { .. })
            && let SemanticExpressionKind::Binary { operator, .. } = &value.kind
            && matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
            && let Some((member, computed)) = self.scalar_arithmetic_into(target, value)
        {
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(member),
                    value: Arc::new(computed),
                },
                evidence: statement.evidence.clone(),
            };
        }
        // object 局部不摘
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { .. })
            && !is_object(&target.ty)
        {
            let word = self.word(value, &target.ty);
            if !Arc::ptr_eq(&word, value) {
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: word,
                    },
                    evidence: statement.evidence.clone(),
                };
            }
        }
        statement.clone()
    }

    fn expression(&mut self, expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        // Call with receiver -> ReceiverMember
        if let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            method: Some(method_key),
            dispatch,
            arguments,
            parameter_types,
            ..
        } = &expression.kind
        {
            let declaring = method_key.declaring_type.clone();
            if let Some(first) = self.receiver_member(receiver, &declaring) {
                let new_arguments = if parameter_types.is_empty() {
                    arguments.clone()
                } else {
                    self.arguments(arguments, parameter_types)
                };
                let new_dispatch = if *dispatch == CallDispatch::Base {
                    CallDispatch::Direct
                } else {
                    *dispatch
                };
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: Some(method_key.clone()),
                        display_name: match &expression.kind {
                            SemanticExpressionKind::Call { display_name, .. } => {
                                display_name.clone()
                            }
                            _ => unreachable!(),
                        },
                        receiver: Some(Arc::new(first)),
                        arguments: new_arguments,
                        dispatch: new_dispatch,
                        parameter_types: parameter_types.clone(),
                        structure_return: match &expression.kind {
                            SemanticExpressionKind::Call {
                                structure_return, ..
                            } => structure_return.clone(),
                            _ => None,
                        },
                        inlined_accessor: match &expression.kind {
                            SemanticExpressionKind::Call {
                                inlined_accessor, ..
                            } => *inlined_accessor,
                            _ => unreachable!(),
                        },
                        inlined_field: match &expression.kind {
                            SemanticExpressionKind::Call { inlined_field, .. } => {
                                inlined_field.clone()
                            }
                            _ => None,
                        },
                        hidden_method_info: match &expression.kind {
                            SemanticExpressionKind::Call {
                                hidden_method_info, ..
                            } => hidden_method_info.clone(),
                            _ => None,
                        },
                        runtime_method_stack_offset: match &expression.kind {
                            SemanticExpressionKind::Call {
                                runtime_method_stack_offset,
                                ..
                            } => *runtime_method_stack_offset,
                            _ => None,
                        },
                        generic_arguments_proven: match &expression.kind {
                            SemanticExpressionKind::Call {
                                generic_arguments_proven,
                                ..
                            } => *generic_arguments_proven,
                            _ => false,
                        },
                        instance_value_return: match &expression.kind {
                            SemanticExpressionKind::Call {
                                instance_value_return,
                                ..
                            } => instance_value_return.clone(),
                            _ => None,
                        },
                        usage_instance: match &expression.kind {
                            SemanticExpressionKind::Call { usage_instance, .. } => {
                                usage_instance.clone()
                            }
                            _ => None,
                        },
                        receiver_read: match &expression.kind {
                            SemanticExpressionKind::Call { receiver_read, .. } => *receiver_read,
                            _ => None,
                        },
                        limited_argument: match &expression.kind {
                            SemanticExpressionKind::Call {
                                limited_argument, ..
                            } => *limited_argument,
                            _ => None,
                        },
                        is_fully_shared_callee: match &expression.kind {
                            SemanticExpressionKind::Call {
                                is_fully_shared_callee,
                                ..
                            } => *is_fully_shared_callee,
                            _ => false,
                        },
                        shared_generic_pointer_param_mask: match &expression.kind {
                            SemanticExpressionKind::Call {
                                shared_generic_pointer_param_mask,
                                ..
                            } => *shared_generic_pointer_param_mask,
                            _ => 0,
                        },
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        if let SemanticExpressionKind::Call {
            parameter_types,
            arguments,
            ..
        } = &expression.kind
            && !parameter_types.is_empty()
        {
            let new_arguments = self.arguments(arguments, parameter_types);
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: match &expression.kind {
                        SemanticExpressionKind::Call { method, .. } => method.clone(),
                        _ => None,
                    },
                    display_name: match &expression.kind {
                        SemanticExpressionKind::Call { display_name, .. } => display_name.clone(),
                        _ => unreachable!(),
                    },
                    receiver: match &expression.kind {
                        SemanticExpressionKind::Call { receiver, .. } => receiver.clone(),
                        _ => None,
                    },
                    arguments: new_arguments,
                    dispatch: match &expression.kind {
                        SemanticExpressionKind::Call { dispatch, .. } => *dispatch,
                        _ => CallDispatch::Direct,
                    },
                    parameter_types: parameter_types.clone(),
                    structure_return: match &expression.kind {
                        SemanticExpressionKind::Call {
                            structure_return, ..
                        } => structure_return.clone(),
                        _ => None,
                    },
                    inlined_accessor: match &expression.kind {
                        SemanticExpressionKind::Call {
                            inlined_accessor, ..
                        } => *inlined_accessor,
                        _ => unreachable!(),
                    },
                    inlined_field: match &expression.kind {
                        SemanticExpressionKind::Call { inlined_field, .. } => inlined_field.clone(),
                        _ => None,
                    },
                    hidden_method_info: match &expression.kind {
                        SemanticExpressionKind::Call {
                            hidden_method_info, ..
                        } => hidden_method_info.clone(),
                        _ => None,
                    },
                    runtime_method_stack_offset: match &expression.kind {
                        SemanticExpressionKind::Call {
                            runtime_method_stack_offset,
                            ..
                        } => *runtime_method_stack_offset,
                        _ => None,
                    },
                    generic_arguments_proven: match &expression.kind {
                        SemanticExpressionKind::Call {
                            generic_arguments_proven,
                            ..
                        } => *generic_arguments_proven,
                        _ => false,
                    },
                    instance_value_return: match &expression.kind {
                        SemanticExpressionKind::Call {
                            instance_value_return,
                            ..
                        } => instance_value_return.clone(),
                        _ => None,
                    },
                    usage_instance: match &expression.kind {
                        SemanticExpressionKind::Call { usage_instance, .. } => {
                            usage_instance.clone()
                        }
                        _ => None,
                    },
                    receiver_read: match &expression.kind {
                        SemanticExpressionKind::Call { receiver_read, .. } => *receiver_read,
                        _ => None,
                    },
                    limited_argument: match &expression.kind {
                        SemanticExpressionKind::Call {
                            limited_argument, ..
                        } => *limited_argument,
                        _ => None,
                    },
                    is_fully_shared_callee: match &expression.kind {
                        SemanticExpressionKind::Call {
                            is_fully_shared_callee,
                            ..
                        } => *is_fully_shared_callee,
                        _ => false,
                    },
                    shared_generic_pointer_param_mask: match &expression.kind {
                        SemanticExpressionKind::Call {
                            shared_generic_pointer_param_mask,
                            ..
                        } => *shared_generic_pointer_param_mask,
                        _ => 0,
                    },
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }
        if let SemanticExpressionKind::NewObject {
            parameter_types, ..
        } = &expression.kind
            && !parameter_types.is_empty()
        {
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                collection_items,
                ..
            } = &expression.kind
            else {
                unreachable!()
            };
            let new_arguments = self.arguments(arguments, parameter_types);
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: new_arguments,
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }
        if let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            ..
        } = &expression.kind
            && members.is_empty()
            && parameter_types.is_empty()
            && matches!(&expression.ty, TypeConstraint::ManagedValue { ty: created_type, .. } if TypeKey::same_definition(created_type, object_type))
        {
            let SemanticExpressionKind::NewObject {
                object_type: ot,
                members: mb,
                collection_items: ci,
                ..
            } = &expression.kind
            else {
                unreachable!()
            };
            if let Some(field_types) = self.value_field_types(object_type, arguments.len())
                && !field_types.is_empty()
            {
                let rewritten_args = self.arguments(arguments, &field_types);
                if rewritten_args[..] != arguments[..] {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: ot.clone(),
                            arguments: rewritten_args,
                            parameter_types: parameter_types.clone(),
                            members: mb.clone(),
                            collection_items: ci.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }
        }
        if let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } = &expression.kind
        {
            let member = self.scalar(index, 32);
            let other = second
                .as_ref()
                .and_then(|trailing| self.scalar(trailing, 32));
            if member.is_some() || other.is_some() {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: array.clone(),
                        index: Arc::new(member.unwrap_or_else(|| (**index).clone())),
                        second: Some(match other {
                            Some(other) => Arc::new(other),
                            None => second.clone().unwrap(),
                        }),
                        extra_indices: extra_indices.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(operator.as_ref(), "as" | "is")
        {
            let expected = TypeConstraint::ManagedReference {
                ty: Some(system_object_key()),
                evidence: expression.evidence.clone(),
            };
            let checked_word = self.word(operand, &expected);
            if !Arc::ptr_eq(&checked_word, operand) {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: checked_word,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(
                operator.as_ref(),
                "cast" | "int_convert" | "truncate" | "sign_extend" | "zero_extend"
            )
            && let TypeConstraint::Integer { width, .. } = &expression.ty
        {
            let width = *width;
            if let Some(member) = self.scalar(operand, width) {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: Arc::new(member),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "float_convert"
            && matches!(&expression.ty, TypeConstraint::Float { .. })
        {
            if let Some(float_member) = self.first_scalar(operand) {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: Arc::new(float_member),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
            && let TypeConstraint::Float {
                width: scalar_bits, ..
            } = &expression.ty
        {
            let scalar_bits = *scalar_bits;
            let left_lane = self.lane_zero(left, scalar_bits);
            let right_lane = self.lane_zero(right, scalar_bits);
            if !(Arc::ptr_eq(&left_lane, left) && Arc::ptr_eq(&right_lane, right)) {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: left_lane,
                        right: right_lane,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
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
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
            && matches!(&expression.ty, TypeConstraint::Float { .. })
        {
            let selected_bits = match &expression.ty {
                TypeConstraint::Float { width, .. } => *width,
                _ => unreachable!(),
            };
            let condition = Arc::new(arguments[0].clone());
            let true_lane = self.lane_zero(&Arc::new(arguments[1].clone()), selected_bits);
            let false_lane = self.lane_zero(&Arc::new(arguments[2].clone()), selected_bits);
            if !(Arc::ptr_eq(&true_lane, &Arc::new(arguments[1].clone()))
                && Arc::ptr_eq(&false_lane, &Arc::new(arguments[2].clone())))
            {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: Arc::from(vec![
                            (*condition).clone(),
                            (*true_lane).clone(),
                            (*false_lane).clone(),
                        ]),
                        access: access.clone(),
                        is_slot_address: *is_slot_address,
                        access_width: *access_width,
                        structure_return: structure_return.clone(),
                        calls_resolved_method: *calls_resolved_method,
                        float_registers: float_registers.clone(),
                        argument_registers: argument_registers.clone(),
                        usage_method: usage_method.clone(),
                        usage_field: usage_field.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        if let SemanticExpressionKind::Binary { operator, .. } = &expression.kind
            && matches!(operator.as_ref(), "+" | "-" | "&" | "|" | "^")
            && matches!(&expression.ty, TypeConstraint::Integer { width: 128, .. })
            && let Some(constructed) = self.vector_struct_binary(&expression)
        {
            return Arc::new(constructed);
        }
        if let SemanticExpressionKind::Binary { .. } = &expression.kind
            && !matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
            && !matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width > 64)
            && let Some(high_member) = self.high_member_test(&expression)
        {
            return Arc::new(high_member);
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && matches!(name.as_ref(), "arm64.bfxil" | "arm64.ubfx")
            && let Some(rewritten) = self.bitfield_struct_member(&expression)
        {
            return rewritten;
        }
        if let SemanticExpressionKind::Binary { operator, .. } = &expression.kind
            && matches!(operator.as_ref(), "==" | "!=")
            && let Some(combined) = self.try_combined_reference_null_check(&expression)
        {
            return Arc::new(combined);
        }
        if let SemanticExpressionKind::Binary { operator, .. } = &expression.kind
            && operator.as_ref() == "|"
            && let Some(overwritten) = self.try_sub_word_overwrite(&expression)
        {
            return Arc::new(overwritten);
        }
        if let SemanticExpressionKind::Binary { operator, .. } = &expression.kind
            && matches!(operator.as_ref(), "&" | ">>u" | ">>")
            && !matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
            && !matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width > 64)
            && let Some(shifted_member) = self.shifted_member(&expression)
        {
            return Arc::new(shifted_member);
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left: _,
            right: _,
        } = &expression.kind
            && !matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
            && !matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width > 64)
            && let Some((new_left, new_right)) = self.scalar_operands(&expression)
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(new_left),
                    right: Arc::new(new_right),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
            && matches!(
                expression.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
            )
        {
            let field_expr = SemanticExpression {
                kind: expression.kind.clone(),
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            };
            if let Some(narrowed) = self.narrowed_read(&field_expr) {
                return Arc::new(narrowed);
            }
            let declaring = key.declaring_type.clone();
            if let Some(member) = self.receiver_member(receiver, &declaring) {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: Some(Arc::new(member)),
                        is_static: false,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }
        if let SemanticExpressionKind::Lambda { .. } = &expression.kind {
            if let Some(rewritten) = self.rewrite_lambda(&expression) {
                return rewritten;
            }
        }
        expression
    }

    /// C# `ReceiverMember`。
    fn receiver_member(
        &mut self,
        receiver: &Arc<SemanticExpression>,
        declaring: &TypeKey,
    ) -> Option<SemanticExpression> {
        let mut owner = match &receiver.ty {
            TypeConstraint::ManagedValue { ty: value, .. } => value.clone(),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => reference.clone(),
            _ => return None,
        };
        if TypeKey::same_definition(&owner, declaring) || self.is_value_type(&owner) != Some(true) {
            return None;
        }
        let mut path = (**receiver).clone();
        for _depth in 0..4 {
            let field = self.find_instance_field(&owner, 0)?;
            let field_ty = field.ty.clone();
            let field_key = field.key.clone();
            path = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field_key,
                    receiver: Some(Arc::new(path)),
                    is_static: false,
                },
                ty: field_ty.clone(),
                evidence: receiver.evidence.clone(),
            };
            match &field_ty {
                TypeConstraint::ManagedValue { ty: inner, .. }
                    if TypeKey::same_definition(inner, declaring) =>
                {
                    self.folded += 1;
                    return Some(path);
                }
                TypeConstraint::ManagedValue { ty: inner, .. } => {
                    owner = inner.clone();
                }
                TypeConstraint::Integer {
                    width: bits,
                    signedness,
                    ..
                } if declaring.namespace.as_ref() == "System"
                    && is_primitive_of(&declaring.name, *bits, *signedness) =>
                {
                    self.folded += 1;
                    return Some(path);
                }
                TypeConstraint::Float {
                    width: float_bits, ..
                } if declaring.namespace.as_ref() == "System"
                    && matches!(declaring.name.as_ref(), "Single" | "Double")
                    && declaring.name.as_ref()
                        == if *float_bits == 64 {
                            "Double"
                        } else {
                            "Single"
                        } =>
                {
                    self.folded += 1;
                    return Some(path);
                }
                TypeConstraint::ManagedReference { ty: Some(held), .. }
                    if TypeKey::same_definition(held, declaring)
                        || self.is_assignable_to(held, declaring) == Some(true) =>
                {
                    self.folded += 1;
                    return Some(path);
                }
                _ => return None,
            }
        }
        None
    }

    /// C# `NarrowedRead`。
    fn narrowed_read(&mut self, field: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static,
        } = &field.kind
        else {
            return None;
        };
        if *is_static {
            return None;
        }
        let binding = self.find_instance_field_by_name(&key.declaring_type, &key.name)?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = &binding.ty else {
            return None;
        };
        if is_primitive(owner)
            || self.narrow_bits(&binding.ty).is_some()
            || self.is_value_type(owner) != Some(true)
        {
            return None;
        }
        let declared_field = SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: key.clone(),
                receiver: Some(receiver.clone()),
                is_static: false,
            },
            ty: binding.ty.clone(),
            evidence: field.evidence.clone(),
        };
        let first = self.first_member(&declared_field, owner)?;
        let first_bits = scalar_bits(&first.ty).or_else(|| self.narrow_bits(&first.ty));
        if first_bits != scalar_bits(&field.ty) {
            return None;
        }
        self.folded += 1;
        Some(first)
    }

    /// C# `LaneZero`。
    fn lane_zero(
        &mut self,
        operand: &Arc<SemanticExpression>,
        bits: i32,
    ) -> Arc<SemanticExpression> {
        let Some(field) = (|| -> Option<SemanticExpression> {
            let SemanticExpressionKind::Field {
                key: field_key,
                receiver: Some(receiver),
                is_static: false,
            } = &operand.kind
            else {
                return None;
            };
            let TypeConstraint::Float { width, .. } = &operand.ty else {
                return None;
            };
            if *width <= bits {
                return None;
            }
            let binding =
                self.find_instance_field_by_name(&field_key.declaring_type, &field_key.name)?;
            let TypeConstraint::ManagedValue { ty: owner, .. } = &binding.ty else {
                return None;
            };
            if is_primitive(owner) {
                return None;
            }
            let declared_field = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field_key.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                ty: binding.ty.clone(),
                evidence: operand.evidence.clone(),
            };
            let first = self.first_member(&declared_field, owner)?;
            let TypeConstraint::Float {
                width: member_bits, ..
            } = &first.ty
            else {
                return None;
            };
            if member_bits != &bits {
                return None;
            }
            Some(first)
        })() else {
            return operand.clone();
        };
        self.folded += 1;
        Arc::new(field)
    }

    fn is_plain_read(value: &SemanticExpression) -> bool {
        matches!(
            value.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        )
    }

    /// C# `StructOf`。
    fn struct_of(&self, value: &SemanticExpression) -> Option<TypeKey> {
        if !Self::is_plain_read(value) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty else {
            return None;
        };
        if is_primitive(owner)
            || self.narrow_bits(&value.ty).is_some()
            || self.is_value_type(owner) != Some(true)
        {
            return None;
        }
        Some(owner.clone())
    }

    /// C# `ScalarArithmeticInto`。
    fn scalar_arithmetic_into(
        &mut self,
        target: &SemanticExpression,
        arithmetic: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let owner = self.struct_of(target)?;
        // C# `lookup is not IOperatorDeclarationLookup operators`：拿不到运算符面就不折叠。
        let operators = self.lookup.operator_declarations_lookup()?;
        let first = self.first_member(target, &owner)?;
        let TypeConstraint::Float { width, .. } = &first.ty else {
            return None;
        };
        let width = *width;
        let scalar = first.ty.clone();
        if operators.declares_operator(&owner, "op_Addition", &[None, None])
            || operators.declares_operator(&owner, "op_Multiply", &[None, Some(scalar.clone())])
            || operators.declares_operator(&owner, "op_Multiply", &[Some(scalar), None])
        {
            return None;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &arithmetic.kind
        else {
            return None;
        };
        self.folded += 1;
        let new_left = self.scalar(left, width).unwrap_or_else(|| (**left).clone());
        let new_right = self
            .scalar(right, width)
            .unwrap_or_else(|| (**right).clone());
        Some((
            first.clone(),
            SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(new_left),
                    right: Arc::new(new_right),
                },
                ty: first.ty.clone(),
                evidence: arithmetic.evidence.clone(),
            },
        ))
    }

    /// C# `Scalar`。
    fn scalar(&mut self, value: &SemanticExpression, bits: i32) -> Option<SemanticExpression> {
        let owner = self.struct_of(value)?;
        let first = self.first_member(value, &owner)?;
        let first_bits = scalar_bits(&first.ty).or_else(|| self.narrow_bits(&first.ty));
        if first_bits != Some(bits) {
            return None;
        }
        self.folded += 1;
        Some(first)
    }

    /// C# `FirstScalar`。
    fn first_scalar(&mut self, value: &SemanticExpression) -> Option<SemanticExpression> {
        let owner = self.struct_of(value)?;
        let first = self.first_member(value, &owner)?;
        if !matches!(
            first.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        ) {
            return None;
        }
        self.folded += 1;
        Some(first)
    }

    fn try_vector_struct_owner(&self, binary: &SemanticExpression) -> Option<TypeKey> {
        self.vector_struct_fields(binary).map(|(owner, _)| owner)
    }

    /// C# `ValueFieldTypes`。
    fn value_field_types(&self, owner: &TypeKey, arity: usize) -> Option<Vec<TypeConstraint>> {
        if arity <= 1 {
            return None;
        }
        let fields = self.value_type_instance_fields(owner)?;
        if fields.len() != arity {
            return None;
        }
        let mut ordered: Vec<ValueTypeField> = fields.iter().cloned().collect();
        ordered.sort_by_key(|field| field.offset);
        Some(ordered.iter().map(|field| field.ty.clone()).collect())
    }

    /// C# `VectorStructFields`（返回 (owner, ordered fields)）。
    fn vector_struct_fields(
        &self,
        binary: &SemanticExpression,
    ) -> Option<(TypeKey, Vec<ValueTypeField>)> {
        let SemanticExpressionKind::Binary { left, right, .. } = &binary.kind else {
            return None;
        };
        let left_owner = self.struct_of(left)?;
        let right_owner = self.struct_of(right)?;
        if !TypeKey::same_definition(&left_owner, &right_owner) {
            return None;
        }
        if self.unboxed_instance_size(&left_owner) != Some(16) {
            return None;
        }
        let raw = self.value_type_instance_fields(&left_owner)?;
        if !(raw.len() == 2 || raw.len() == 4) {
            return None;
        }
        let mut ordered: Vec<ValueTypeField> = raw.iter().cloned().collect();
        ordered.sort_by_key(|field| field.offset);
        let lane_bytes = 16 / ordered.len() as i32;
        let lane_bits = lane_bytes * 8;
        for (index, field) in ordered.iter().enumerate() {
            if field.offset != index as i32 * lane_bytes {
                return None;
            }
            let TypeConstraint::Integer { width: bits, .. } = &field.ty else {
                return None;
            };
            if *bits != lane_bits {
                return None;
            }
        }
        Some((left_owner, ordered))
    }

    /// C# `VectorStructBinary`。
    fn vector_struct_binary(&mut self, binary: &SemanticExpression) -> Option<SemanticExpression> {
        let (owner, fields) = self.vector_struct_fields(binary)?;
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        let mut arguments: Vec<SemanticExpression> = Vec::with_capacity(fields.len());
        let mut param_types: Vec<TypeConstraint> = Vec::with_capacity(fields.len());
        for field in &fields {
            let left_field = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(left.clone()),
                    is_static: false,
                },
                ty: field.ty.clone(),
                evidence: left.evidence.clone(),
            };
            let right_field = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(right.clone()),
                    is_static: false,
                },
                ty: field.ty.clone(),
                evidence: right.evidence.clone(),
            };
            arguments.push(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(left_field),
                    right: Arc::new(right_field),
                },
                ty: field.ty.clone(),
                evidence: binary.evidence.clone(),
            });
            param_types.push(field.ty.clone());
        }
        self.folded += 1;
        Some(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: owner.clone(),
                arguments: Arc::from(arguments),
                parameter_types: Arc::from(param_types),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            ty: TypeConstraint::ManagedValue {
                ty: owner,
                evidence: binary.evidence.clone(),
            },
            evidence: binary.evidence.clone(),
        })
    }

    /// C# `ScalarOperands`。
    fn scalar_operands(
        &mut self,
        binary: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        let left_struct = self.struct_of(left);
        let right_struct = self.struct_of(right);
        if left_struct.is_none() && right_struct.is_none() {
            // `args.Value != 0`：调用直接返回 <=16B 非 HFA 结构体并仅测首字是否为 0 时同样投影。
            if matches!(operator.as_ref(), "==" | "!=") {
                if SemanticConstants::try_int64(right) == Some(0)
                    && let SemanticExpressionKind::Call { .. } = &left.kind
                    && let TypeConstraint::ManagedValue {
                        ty: left_call_type, ..
                    } = &left.ty
                    && !is_primitive(left_call_type)
                    && self.is_value_type(left_call_type) == Some(true)
                    && let Some(left_tested) =
                        self.zero_tested_member(left, Some(left_call_type.clone()))
                {
                    self.folded += 1;
                    return Some((
                        left_tested.clone(),
                        SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(0),
                                written_to_register: false,
                            },
                            ty: left_tested.ty.clone(),
                            evidence: right.evidence.clone(),
                        },
                    ));
                }
                if SemanticConstants::try_int64(left) == Some(0)
                    && let SemanticExpressionKind::Call { .. } = &right.kind
                    && let TypeConstraint::ManagedValue {
                        ty: right_call_type,
                        ..
                    } = &right.ty
                    && !is_primitive(right_call_type)
                    && self.is_value_type(right_call_type) == Some(true)
                    && let Some(right_tested) =
                        self.zero_tested_member(right, Some(right_call_type.clone()))
                {
                    self.folded += 1;
                    return Some((
                        SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(0),
                                written_to_register: false,
                            },
                            ty: right_tested.ty.clone(),
                            evidence: left.evidence.clone(),
                        },
                        right_tested,
                    ));
                }
            }
            return None;
        }

        // 两颗结构体比相等是整颗比（成对读的两个字）。
        if let Some(both) = &left_struct
            && right_struct.is_some()
        {
            if matches!(operator.as_ref(), "==" | "!=") {
                return None;
            }
            let first = self.first_member(left, both)?;
            let width = scalar_bits(&first.ty).or_else(|| self.narrow_bits(&first.ty))?;
            let new_left = self.scalar(left, width)?;
            let new_right = self.scalar(right, width)?;
            return Some((new_left, new_right));
        }

        let (held, other, held_is_left) = if left_struct.is_some() {
            ((**left).clone(), (**right).clone(), true)
        } else {
            ((**right).clone(), (**left).clone(), false)
        };
        // 和 0 比（`cbz` / `cbnz`）测的是装着它的那一个寄存器。
        if matches!(operator.as_ref(), "==" | "!=")
            && SemanticConstants::try_int64(&other) == Some(0)
            && let Some(tested) = self.zero_tested_member(&held, None)
        {
            self.folded += 1;
            let cleared = SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(0),
                    written_to_register: false,
                },
                ty: tested.ty.clone(),
                evidence: other.evidence.clone(),
            };
            return Some(if held_is_left {
                (tested, cleared)
            } else {
                (cleared, tested)
            });
        }

        // 用掩码取开头的位；浮点只认 NaN 测试的那个掩码。
        let mut expected = scalar_bits(&other.ty);
        if operator.as_ref() == "&"
            && let Some(mask) = SemanticConstants::try_int64(&other)
            && let Some(masked_owner) = self.struct_of(&held)
            && let Some(masked) = self.first_member(&held, &masked_owner)
            && let Some(masked_bits) =
                scalar_bits(&masked.ty).or_else(|| self.narrow_bits(&masked.ty))
            && if matches!(masked.ty, TypeConstraint::Float { .. }) {
                mask == if masked_bits == 64 {
                    i64::MAX
                } else {
                    i32::MAX as i64
                }
            } else {
                masked_bits < 64 && mask >= 0 && mask < (1i64 << masked_bits)
            }
        {
            expected = Some(masked_bits);
        }

        let bits = expected?;
        let scalar = self.scalar(&held, bits)?;
        Some(if held_is_left {
            (scalar, (**right).clone())
        } else {
            ((**left).clone(), scalar)
        })
    }

    /// C# `HighMemberTest`。
    fn high_member_test(&mut self, binary: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">" | "<=") {
            return None;
        }
        let unsigned_shape = |ty: &TypeConstraint| -> bool {
            matches!(
                ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            )
        };
        let left_is_cast_unsigned = matches!(
            &left.kind,
            SemanticExpressionKind::Unary { operator: op, .. } if op.as_ref() == "cast"
        ) && unsigned_shape(&left.ty);
        if !unsigned_shape(&left.ty) && !unsigned_shape(&right.ty) && !left_is_cast_unsigned {
            return None;
        }
        let left_operand_owned: SemanticExpression = match &left.kind {
            SemanticExpressionKind::Unary {
                operator: op,
                operand,
            } if op.as_ref() == "cast" => (**operand).clone(),
            _ => (**left).clone(),
        };
        let owner = self
            .struct_of(&left_operand_owned)
            .or_else(|| {
                if let SemanticExpressionKind::Local { id, .. } = &left_operand_owned.kind {
                    self.struct_locals.get(id).cloned()
                } else {
                    None
                }
            })
            .or_else(|| {
                if let SemanticExpressionKind::Call { .. } = &left_operand_owned.kind
                    && let TypeConstraint::ManagedValue { ty: returned, .. } =
                        &left_operand_owned.ty
                    && !is_primitive(returned)
                    && self.is_value_type(returned) == Some(true)
                {
                    Some(returned.clone())
                } else {
                    None
                }
            })?;
        let limit = SemanticConstants::try_int64(right)?;
        if limit <= 0 || ((limit + 1) & limit) != 0 {
            return None;
        }
        let size = self.unboxed_instance_size(&owner)?;
        if size > 8 {
            return None;
        }
        let shift = (limit as u64 + 1).trailing_zeros() as i64;
        if shift % 8 != 0 {
            return None;
        }
        let byte_offset = shift / 8;
        if byte_offset >= size as i64 {
            return None;
        }
        let member = self.find_instance_field(&owner, byte_offset)?;
        if matches!(member.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let bytes = self.member_bytes(&member.ty)?;
        if byte_offset + bytes as i64 != size as i64 {
            return None;
        }
        self.folded += 1;
        let receiver = if matches!(left_operand_owned.ty, TypeConstraint::ManagedValue { .. }) {
            left_operand_owned.clone()
        } else {
            SemanticExpression {
                kind: left_operand_owned.kind.clone(),
                ty: TypeConstraint::ManagedValue {
                    ty: owner.clone(),
                    evidence: left_operand_owned.evidence.clone(),
                },
                evidence: left_operand_owned.evidence.clone(),
            }
        };
        let read = SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: member.key.clone(),
                receiver: Some(Arc::new(receiver)),
                is_static: false,
            },
            ty: member.ty.clone(),
            evidence: binary.evidence.clone(),
        };
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if operator.as_ref() == ">" { "!=" } else { "==" }),
                left: Arc::new(read),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(0),
                        written_to_register: false,
                    },
                    ty: member.ty.clone(),
                    evidence: binary.evidence.clone(),
                }),
            },
            ty: binary.ty.clone(),
            evidence: binary.evidence.clone(),
        })
    }

    /// C# `BitfieldStructMember`。
    fn bitfield_struct_member(
        &mut self,
        bitfield: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &bitfield.kind
        else {
            return None;
        };
        let src_index = if name.as_ref() == "arm64.bfxil" { 1 } else { 0 };
        if arguments.len() <= src_index {
            return None;
        }
        let src = &arguments[src_index];
        let owner = self.struct_of(src).or_else(|| {
            if let SemanticExpressionKind::Local { id, .. } = &src.kind {
                self.struct_locals.get(id).cloned()
            } else {
                None
            }
        })?;
        let _ = owner;
        let lowered = Arm64BitfieldSemantics::lower(bitfield)?;
        let before = self.folded;
        let cell = std::cell::RefCell::new(Folding {
            lookup: self.lookup,
            context: self.context.clone(),
            folded: 0,
            struct_locals: self.struct_locals.clone(),
            definitions: self.definitions.clone(),
            dead_high_bit_locals: self.dead_high_bit_locals.clone(),
        });
        let rewritten = SemanticExpressionRewrite::expression(
            lowered,
            &|node: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Binary { operator, .. } = &node.kind
                    && matches!(operator.as_ref(), "&" | ">>u" | ">>")
                    && !matches!(&node.ty, TypeConstraint::ManagedValue { .. })
                    && !matches!(&node.ty, TypeConstraint::Integer { width, .. } if *width > 64)
                {
                    let mut guard = cell.borrow_mut();
                    if let Some(member) = guard.shifted_member(&node) {
                        return Arc::new(member);
                    }
                }
                node
            },
            false,
        );
        let folded_here = cell.borrow().folded;
        self.folded += folded_here;
        if self.folded > before {
            Some(rewritten)
        } else {
            None
        }
    }

    /// C# `ShiftedMember`。
    fn shifted_member(&mut self, binary: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        if operator.as_ref() == "&" {
            let mut shift_expr: Option<SemanticExpression> = None;
            let mut mask: i64 = 0;
            if is_shift_op(left) && SemanticConstants::try_int64(right).is_some() {
                mask = SemanticConstants::try_int64(right).unwrap();
                shift_expr = Some((**left).clone());
            } else if is_shift_op(right) && SemanticConstants::try_int64(left).is_some() {
                mask = SemanticConstants::try_int64(left).unwrap();
                shift_expr = Some((**right).clone());
            }
            let shift_expr = shift_expr?;
            if mask <= 0 {
                return None;
            }
            if let Some((field, field_bytes)) = self.try_extract_shifted_field(&shift_expr, false) {
                let full_mask: u64 = if field_bytes >= 8 {
                    u64::MAX
                } else {
                    (1u64 << (field_bytes * 8)) - 1
                };
                let u_mask = mask as u64;
                if u_mask & !full_mask != 0 {
                    return None;
                }
                self.folded += 1;
                if u_mask == full_mask {
                    return Some(field);
                }
                return Some(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: Arc::new(field),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(mask),
                                written_to_register: false,
                            },
                            ty: right.ty.clone(),
                            evidence: binary.evidence.clone(),
                        }),
                    },
                    ty: binary.ty.clone(),
                    evidence: binary.evidence.clone(),
                });
            }
            if let Some(masked) = self.try_extract_masked_sub_field(binary, &shift_expr, mask) {
                self.folded += 1;
                return Some(masked);
            }
            return None;
        }
        if matches!(operator.as_ref(), ">>u" | ">>")
            && let Some((top_field, _)) = self.try_extract_shifted_field(binary, true)
        {
            self.folded += 1;
            return Some(top_field);
        }
        if matches!(operator.as_ref(), ">>u" | ">>")
            && let Some(product) = self.try_masked_high_word_multiply_shift(binary)
        {
            self.folded += 1;
            return Some(product);
        }
        if matches!(operator.as_ref(), ">>u" | ">>")
            && let Some(shifted) = self.try_extract_sub_field_shift(binary)
        {
            self.folded += 1;
            return Some(shifted);
        }
        None
    }

    /// C# `TryCombinedReferenceNullCheck`。
    fn try_combined_reference_null_check(
        &mut self,
        binary: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let or_expr_owned: SemanticExpression = if SemanticConstants::try_int64(right) == Some(0) {
            (**left).clone()
        } else if SemanticConstants::try_int64(left) == Some(0) {
            (**right).clone()
        } else {
            return None;
        };
        let or_expr = self.unwrap_cast_and_def(&or_expr_owned);
        let SemanticExpressionKind::Binary {
            operator: or_op, ..
        } = &or_expr.kind
        else {
            return None;
        };
        if or_op.as_ref() != "|" {
            return None;
        }
        let mut operands: Vec<SemanticExpression> = Vec::new();
        if !self.collect_managed_reference_or_chain(&or_expr, &mut operands) || operands.len() < 2 {
            return None;
        }
        let compare_op = operator.clone();
        let logic_op: Arc<str> = Arc::from(if compare_op.as_ref() == "==" {
            "&&"
        } else {
            "||"
        });
        let bool_type = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: binary.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let mut combined: Option<SemanticExpression> = None;
        for operand in operands {
            let check = SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: compare_op.clone(),
                    left: Arc::new(operand.clone()),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: operand.ty.clone(),
                        evidence: binary.evidence.clone(),
                    }),
                },
                ty: bool_type.clone(),
                evidence: binary.evidence.clone(),
            };
            combined = Some(match combined {
                None => check,
                Some(prev) => SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: logic_op.clone(),
                        left: Arc::new(prev),
                        right: Arc::new(check),
                    },
                    ty: bool_type.clone(),
                    evidence: binary.evidence.clone(),
                },
            });
        }
        self.folded += 1;
        combined
    }

    /// C# `UnwrapCastAndDef`。
    fn unwrap_cast_and_def(&self, expr: &SemanticExpression) -> SemanticExpression {
        let mut current = expr.clone();
        for _step in 0..6 {
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(operator.as_ref(), "cast" | "zero_extend" | "sign_extend")
            {
                current = (**operand).clone();
                continue;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(def) = self.definitions.get(id)
            {
                current = (**def).clone();
                continue;
            }
            break;
        }
        current
    }

    /// C# `CollectManagedReferenceOrChain`。
    fn collect_managed_reference_or_chain(
        &self,
        expr: &SemanticExpression,
        operands: &mut Vec<SemanticExpression>,
    ) -> bool {
        if operands.len() > 8 {
            return false;
        }
        let node_owned: SemanticExpression = match &expr.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "cast" | "zero_extend") =>
            {
                (**operand).clone()
            }
            _ => expr.clone(),
        };
        if let SemanticExpressionKind::Local { id, .. } = &node_owned.kind
            && let Some(def_expr) = self.definitions.get(id)
            && let SemanticExpressionKind::Binary {
                operator: def_op,
                left: def_left,
                right: def_right,
            } = &def_expr.kind
            && def_op.as_ref() == "|"
        {
            let left = (**def_left).clone();
            let right = (**def_right).clone();
            return self.collect_managed_reference_or_chain(&left, operands)
                && self.collect_managed_reference_or_chain(&right, operands);
        }
        if let SemanticExpressionKind::Binary {
            operator: op,
            left,
            right,
        } = &node_owned.kind
            && op.as_ref() == "|"
        {
            let left = (**left).clone();
            let right = (**right).clone();
            return self.collect_managed_reference_or_chain(&left, operands)
                && self.collect_managed_reference_or_chain(&right, operands);
        }
        if let TypeConstraint::ManagedReference { ty: Some(key), .. } = &node_owned.ty
            && self.is_value_type(key) != Some(true)
        {
            operands.push(node_owned);
            return true;
        }
        false
    }

    /// C# `TrySubWordOverwrite`。
    fn try_sub_word_overwrite(
        &mut self,
        binary: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        if operator.as_ref() != "|" {
            return None;
        }
        if let Some(written) = self.try_match_sub_word_overwrite(left, right) {
            self.folded += 1;
            return Some(written);
        }
        if let Some(written) = self.try_match_sub_word_overwrite(right, left) {
            self.folded += 1;
            return Some(written);
        }
        None
    }

    fn try_match_sub_word_overwrite(
        &self,
        masked_side: &SemanticExpression,
        value_side: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let resolved = self.unwrap_cast_and_def(masked_side);
        let SemanticExpressionKind::Binary {
            operator: m_op,
            left: m_left,
            right: m_right,
        } = &resolved.kind
        else {
            return None;
        };
        if m_op.as_ref() != "&" {
            return None;
        }
        let (prev_owned, mask) = if let Some(m) = SemanticConstants::try_int64(m_right) {
            ((**m_left).clone(), m)
        } else if let Some(m) = SemanticConstants::try_int64(m_left) {
            ((**m_right).clone(), m)
        } else {
            return None;
        };
        let val_owned: SemanticExpression = match &value_side.kind {
            SemanticExpressionKind::Unary {
                operator: op,
                operand,
            } if matches!(op.as_ref(), "cast" | "zero_extend") => (**operand).clone(),
            _ => value_side.clone(),
        };
        let struct_type = self.struct_type_of(&val_owned)?;
        let size = self.unboxed_instance_size(&struct_type)?;
        if size <= 0 || size >= 8 {
            return None;
        }
        let low_mask: i64 = (1i64 << (size * 8)) - 1;
        if mask != !low_mask {
            return None;
        }
        let prev_owner = self.struct_type_of(&prev_owned);
        let same_prev = prev_owner
            .as_ref()
            .is_some_and(|prev_type| TypeKey::same_definition(prev_type, &struct_type));
        if !same_prev {
            let prev_node: SemanticExpression = match &prev_owned.kind {
                SemanticExpressionKind::Unary {
                    operator: op,
                    operand,
                } if matches!(op.as_ref(), "cast" | "zero_extend") => (**operand).clone(),
                _ => prev_owned.clone(),
            };
            let SemanticExpressionKind::Local { id: prev_id, .. } = &prev_node.kind else {
                return None;
            };
            let Some(dead_type) = self.dead_high_bit_locals.get(prev_id) else {
                return None;
            };
            if !TypeKey::same_definition(dead_type, &struct_type) {
                return None;
            }
        }
        if matches!(val_owned.ty, TypeConstraint::ManagedValue { .. }) {
            Some(val_owned)
        } else {
            Some(SemanticExpression {
                kind: val_owned.kind.clone(),
                ty: TypeConstraint::ManagedValue {
                    ty: struct_type,
                    evidence: val_owned.evidence.clone(),
                },
                evidence: val_owned.evidence.clone(),
            })
        }
    }

    /// C# `CollectDeadHighBitLocals`（含嵌套的 MatchCandidate / TrySelfMaskLocal /
    /// VerifyDeadHighBitsGroup / ExpectsStruct / AllReadsConsumeGroupAsStruct）。
    fn collect_dead_high_bit_locals(
        &self,
        method: &SemanticMethod,
        return_type: &TypeConstraint,
    ) -> HashMap<i32, TypeKey> {
        // (target_id, prev_id, struct_type, high_mask)
        let mut seeds: Vec<(i32, i32, TypeKey, i64)> = Vec::new();
        let mut copy_neighbors: HashMap<i32, HashSet<i32>> = HashMap::new();
        let match_candidate = |folding: &Folding<'_>,
                               masked_side: &SemanticExpression,
                               value_side: &SemanticExpression|
         -> Option<(i32, TypeKey, i64)> {
            let resolved = folding.unwrap_cast_and_def(masked_side);
            let SemanticExpressionKind::Binary {
                operator: m_op,
                left: m_left,
                right: m_right,
            } = &resolved.kind
            else {
                return None;
            };
            if m_op.as_ref() != "&" {
                return None;
            }
            let and_expr = SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("&"),
                    left: m_left.clone(),
                    right: m_right.clone(),
                },
                ty: resolved.ty.clone(),
                evidence: resolved.evidence.clone(),
            };
            let (prev_id, mask) = try_self_mask_local(&and_expr)?;
            let val_owned: SemanticExpression = match &value_side.kind {
                SemanticExpressionKind::Unary {
                    operator: op,
                    operand,
                } if matches!(op.as_ref(), "cast" | "zero_extend") => (**operand).clone(),
                _ => value_side.clone(),
            };
            let st = folding.struct_type_of(&val_owned)?;
            let size = folding.unboxed_instance_size(&st)?;
            if size <= 0 || size >= 8 {
                return None;
            }
            let expected_high_mask: i64 = !((1i64 << (size * 8)) - 1);
            if mask != expected_high_mask {
                return None;
            }
            Some((prev_id, st, expected_high_mask))
        };

        for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                && let SemanticExpressionKind::Local { id: dst_id, .. } = &target.kind
                && let SemanticExpressionKind::Local { id: src_id, .. } = &value.kind
                && !matches!(target.ty, TypeConstraint::ManagedValue { .. })
                && !matches!(value.ty, TypeConstraint::ManagedValue { .. })
            {
                copy_neighbors.entry(*dst_id).or_default().insert(*src_id);
                copy_neighbors.entry(*src_id).or_default().insert(*dst_id);
            }
            if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && !matches!(target.ty, TypeConstraint::ManagedValue { .. })
                && let SemanticExpressionKind::Binary {
                    operator: or_op,
                    left: or_left,
                    right: or_right,
                } = &value.kind
                && or_op.as_ref() == "|"
            {
                if let Some((prev_id, struct_type, high_mask)) =
                    match_candidate(self, or_left, or_right)
                        .or_else(|| match_candidate(self, or_right, or_left))
                {
                    seeds.push((*target_id, prev_id, struct_type, high_mask));
                }
            }
        }

        if seeds.is_empty() {
            return HashMap::new();
        }

        let mut verified: HashMap<i32, TypeKey> = HashMap::new();
        let mut visited_seeds: HashSet<i32> = HashSet::new();
        for (target_id, prev_id, struct_type, high_mask) in &seeds {
            if visited_seeds.contains(target_id) {
                continue;
            }
            let mut group: HashSet<i32> = HashSet::from([*target_id, *prev_id]);
            let mut queue: std::collections::VecDeque<i32> =
                std::collections::VecDeque::from_iter(group.iter().copied());
            while !queue.is_empty() && group.len() <= 8 {
                let current = queue.pop_front().unwrap();
                if let Some(nexts) = copy_neighbors.get(&current) {
                    for neighbor in nexts {
                        if group.insert(*neighbor) {
                            queue.push_back(*neighbor);
                        }
                    }
                }
            }
            if group.len() > 8 {
                continue;
            }
            let mut helper_ids: HashSet<i32> = HashSet::new();
            for (helper_id, def) in &self.definitions {
                if let SemanticExpressionKind::Binary {
                    operator: and_op, ..
                } = &def.kind
                    && and_op.as_ref() == "&"
                    && let Some((masked_local, mask_val)) = try_self_mask_local(def)
                    && group.contains(&masked_local)
                    && mask_val == *high_mask
                {
                    helper_ids.insert(*helper_id);
                }
            }
            if self.verify_dead_high_bits_group(
                method,
                return_type,
                &group,
                struct_type,
                *high_mask,
                &helper_ids,
                &match_candidate,
            ) {
                for id in &group {
                    verified.insert(*id, struct_type.clone());
                    visited_seeds.insert(*id);
                }
            }
        }
        verified
    }

    fn verify_dead_high_bits_group(
        &self,
        method: &SemanticMethod,
        return_type: &TypeConstraint,
        group: &HashSet<i32>,
        struct_type: &TypeKey,
        high_mask: i64,
        helper_ids: &HashSet<i32>,
        match_candidate: &dyn Fn(
            &Folding<'_>,
            &SemanticExpression,
            &SemanticExpression,
        ) -> Option<(i32, TypeKey, i64)>,
    ) -> bool {
        for stmt in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            // 辅助局部 t = g & highMask 自身不算外部逃逸，但随后必须核验 t 也只用在 g2 = newVal | t 里。
            if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                && let SemanticExpressionKind::Local { id: helper_id, .. } = &target.kind
                && helper_ids.contains(helper_id)
            {
                continue;
            }
            if let SemanticStatementKind::Assign { target, value: rhs } = &stmt.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && group.contains(target_id)
            {
                if SemanticConstants::try_int64(rhs) == Some(0) {
                    continue;
                }
                if matches!(
                    &rhs.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized")
                ) || matches!(&rhs.kind, SemanticExpressionKind::Unknown { .. })
                {
                    continue;
                }
                if let SemanticExpressionKind::Local { id: rhs_id, .. } = &rhs.kind
                    && group.contains(rhs_id)
                {
                    continue;
                }
                if let Some(rhs_st) = self.struct_type_of(rhs)
                    && TypeKey::same_definition(&rhs_st, struct_type)
                {
                    continue;
                }
                if let SemanticExpressionKind::Binary {
                    operator: or_op,
                    left: or_left,
                    right: or_right,
                } = &rhs.kind
                    && or_op.as_ref() == "|"
                    && ((match_candidate(self, or_left, or_right).is_some_and(
                        |(p_a, st_a, hm_a)| {
                            group.contains(&p_a)
                                && TypeKey::same_definition(&st_a, struct_type)
                                && hm_a == high_mask
                        },
                    )) || (match_candidate(self, or_right, or_left).is_some_and(
                        |(p_b, st_b, hm_b)| {
                            group.contains(&p_b)
                                && TypeKey::same_definition(&st_b, struct_type)
                                && hm_b == high_mask
                        },
                    )))
                {
                    continue;
                }
                return false;
            }
            // 任何针对 helperIds 或组内局部的非预期使用一律否决。
            for node in SemanticExpressionWalk::all_statement(stmt) {
                if let SemanticExpressionKind::AddressOf { target } = &node.kind
                    && let SemanticExpressionKind::Local { id: addr_id, .. } = &target.kind
                    && (group.contains(addr_id) || helper_ids.contains(addr_id))
                {
                    return false;
                }
                if let SemanticExpressionKind::Local { id: used_id, .. } = &node.kind
                    && helper_ids.contains(used_id)
                {
                    return false;
                }
            }
            if !all_reads_consume_group_as_struct(stmt, group, struct_type, return_type) {
                return false;
            }
        }
        true
    }

    /// C# `RetypeDeadHighBitStatement`。
    fn retype_dead_high_bit_statement(
        &mut self,
        statement: &SemanticStatement,
    ) -> SemanticStatement {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
            && let Some(dead_type) = self.dead_high_bit_locals.get(target_id).cloned()
        {
            let typed_target = SemanticExpression {
                kind: target.kind.clone(),
                ty: TypeConstraint::ManagedValue {
                    ty: dead_type.clone(),
                    evidence: target.evidence.clone(),
                },
                evidence: target.evidence.clone(),
            };
            if SemanticConstants::try_int64(value) == Some(0)
                || matches!(&value.kind, SemanticExpressionKind::Unknown { .. })
            {
                self.folded += 1;
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(typed_target.clone()),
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
                            ty: typed_target.ty.clone(),
                            evidence: value.evidence.clone(),
                        }),
                    },
                    evidence: statement.evidence.clone(),
                };
            }
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(typed_target),
                    value: value.clone(),
                },
                evidence: statement.evidence.clone(),
            };
        }
        let dead = self.dead_high_bit_locals.clone();
        SemanticExpressionMap::map_statement(statement, &|expr| {
            if let SemanticExpressionKind::Unary { operator, operand } = &expr.kind
                && matches!(operator.as_ref(), "cast" | "zero_extend")
                && let SemanticExpressionKind::Local { id: cast_id, .. } = &operand.kind
                && let Some(cast_dead_type) = dead.get(cast_id)
            {
                return Arc::new(SemanticExpression {
                    kind: operand.kind.clone(),
                    ty: TypeConstraint::ManagedValue {
                        ty: cast_dead_type.clone(),
                        evidence: operand.evidence.clone(),
                    },
                    evidence: operand.evidence.clone(),
                });
            }
            if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                && let Some(dead_type) = dead.get(id)
            {
                return Arc::new(SemanticExpression {
                    kind: expr.kind.clone(),
                    ty: TypeConstraint::ManagedValue {
                        ty: dead_type.clone(),
                        evidence: expr.evidence.clone(),
                    },
                    evidence: expr.evidence.clone(),
                });
            }
            expr
        })
    }

    /// C# `TryMaskedHighWordMultiplyShift`。
    fn try_masked_high_word_multiply_shift(
        &self,
        shift: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator: shift_op,
            left: shift_left,
            right: shift_right,
        } = &shift.kind
        else {
            return None;
        };
        if SemanticConstants::try_int64(shift_right) != Some(32) {
            return None;
        }
        let resolved_left = self.unwrap_cast_and_def(shift_left);
        let SemanticExpressionKind::Binary {
            operator: mul_op,
            left: mul_left,
            right: mul_right,
        } = &resolved_left.kind
        else {
            return None;
        };
        if mul_op.as_ref() != "*" {
            return None;
        }
        let try_high32_mask =
            |folding: &Folding<'_>, expr: &SemanticExpression| -> Option<SemanticExpression> {
                let node = folding.unwrap_cast_and_def(expr);
                let SemanticExpressionKind::Binary {
                    operator: and_op,
                    left: and_left,
                    right: and_right,
                } = &node.kind
                else {
                    return None;
                };
                if and_op.as_ref() != "&" {
                    return None;
                }
                const HIGH32_MASK: i64 = -4294967296i64;
                let unwrap_inner = |value: &SemanticExpression| -> SemanticExpression {
                    match &value.kind {
                        SemanticExpressionKind::Unary {
                            operator: op,
                            operand,
                        } if matches!(op.as_ref(), "cast" | "zero_extend" | "sign_extend") => {
                            (**operand).clone()
                        }
                        _ => value.clone(),
                    }
                };
                if SemanticConstants::try_int64(and_right) == Some(HIGH32_MASK) {
                    return Some(unwrap_inner(and_left));
                }
                if SemanticConstants::try_int64(and_left) == Some(HIGH32_MASK) {
                    return Some(unwrap_inner(and_right));
                }
                None
            };
        let (struct_expr, factor) = if let Some(masked) = try_high32_mask(self, mul_left) {
            (masked.clone(), (**mul_right).clone())
        } else if let Some(masked) = try_high32_mask(self, mul_right) {
            (masked.clone(), (**mul_left).clone())
        } else {
            return None;
        };
        let struct_type = self.struct_type_of(&struct_expr)?;
        let size = self.unboxed_instance_size(&struct_type)?;
        if size != 8 {
            return None;
        }
        let member = self.find_instance_field(&struct_type, 4)?;
        if matches!(member.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        if self.member_bytes(&member.ty) != Some(4) {
            return None;
        }
        let receiver = if matches!(struct_expr.ty, TypeConstraint::ManagedValue { .. }) {
            struct_expr.clone()
        } else {
            SemanticExpression {
                kind: struct_expr.kind.clone(),
                ty: TypeConstraint::ManagedValue {
                    ty: struct_type,
                    evidence: struct_expr.evidence.clone(),
                },
                evidence: struct_expr.evidence.clone(),
            }
        };
        let field = SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: member.key.clone(),
                receiver: Some(Arc::new(receiver)),
                is_static: false,
            },
            ty: member.ty.clone(),
            evidence: shift.evidence.clone(),
        };
        let product_type = TypeConstraint::Integer {
            width: 32,
            signedness: if shift_op.as_ref() == ">>u" {
                Signedness::Unsigned
            } else {
                Signedness::Signed
            },
            evidence: shift.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("*"),
                left: Arc::new(field),
                right: Arc::new(factor),
            },
            ty: product_type,
            evidence: shift.evidence.clone(),
        })
    }

    /// C# `StructTypeOf`。
    fn struct_type_of(&self, expr: &SemanticExpression) -> Option<TypeKey> {
        if let Some(direct) = self.struct_of(expr) {
            return Some(direct);
        }
        if let SemanticExpressionKind::Local { id, .. } = &expr.kind
            && let Some(declared) = self.struct_locals.get(id)
        {
            return Some(declared.clone());
        }
        if let SemanticExpressionKind::Call { .. } = &expr.kind
            && let TypeConstraint::ManagedValue { ty: returned, .. } = &expr.ty
            && !is_primitive(returned)
            && self.is_value_type(returned) == Some(true)
        {
            return Some(returned.clone());
        }
        if let SemanticExpressionKind::Field { .. } = &expr.kind
            && let TypeConstraint::ManagedValue { ty: field_val, .. } = &expr.ty
            && !is_primitive(field_val)
            && self.is_value_type(field_val) == Some(true)
        {
            return Some(field_val.clone());
        }
        // 字段本身在 metadata 里声明为值类型（如 Nullable<TEnum>），但 ARM64 `ldr x` 降层时把字段读节点标成了 `i64:Unsigned`：
        // 回查字段声明类型，确保 `property.NullValueHandling >>u 32UL` 能按真实布局解成 `.value`。
        if let SemanticExpressionKind::Field {
            key,
            is_static: false,
            ..
        } = &expr.kind
            && let Some(binding) = self.find_instance_field_by_name(&key.declaring_type, &key.name)
            && let TypeConstraint::ManagedValue { ty: meta_val, .. } = &binding.ty
            && !is_primitive(meta_val)
            && self.is_value_type(meta_val) == Some(true)
        {
            return Some(meta_val.clone());
        }
        None
    }

    /// C# `TryExtractMaskedSubField`。
    fn try_extract_masked_sub_field(
        &self,
        outer_and: &SemanticExpression,
        shift: &SemanticExpression,
        mask: i64,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator: shift_op,
            left: shift_left,
            right: shift_right,
        } = &shift.kind
        else {
            return None;
        };
        if shift_op.as_ref() != ">>u" || mask <= 0 {
            return None;
        }
        let bits = SemanticConstants::try_int64(shift_right)?;
        if bits <= 0 {
            return None;
        }
        let struct_type = self.struct_type_of(shift_left)?;
        let size = self.unboxed_instance_size(&struct_type)?;
        if size <= 0 || size > 8 {
            return None;
        }
        let u_mask = mask as u64;
        let mask_bits = 64 - u_mask.leading_zeros() as i64;
        if bits + mask_bits > size as i64 * 8 {
            return None;
        }
        let max_byte_offset = ((bits / 8) as i32).min(size - 1);
        let mut byte_offset = max_byte_offset;
        while byte_offset >= 0 {
            if let Some(member) = self.find_instance_field(&struct_type, byte_offset as i64)
                && !matches!(member.ty, TypeConstraint::Float { .. })
                && let Some(bytes) = self.member_bytes(&member.ty)
                && bytes > 0
            {
                let field_start_bit = byte_offset as i64 * 8;
                let field_end_bit = (byte_offset + bytes) as i64 * 8;
                if bits >= field_start_bit && bits + mask_bits <= field_end_bit {
                    let local_shift = bits - field_start_bit;
                    let is_bool_member =
                        matches!(&member.ty, TypeConstraint::Integer { width: 1, .. });
                    if !(is_bool_member && local_shift > 0) {
                        let receiver =
                            if matches!(shift_left.ty, TypeConstraint::ManagedValue { .. }) {
                                (**shift_left).clone()
                            } else {
                                SemanticExpression {
                                    kind: shift_left.kind.clone(),
                                    ty: TypeConstraint::ManagedValue {
                                        ty: struct_type.clone(),
                                        evidence: shift_left.evidence.clone(),
                                    },
                                    evidence: shift_left.evidence.clone(),
                                }
                            };
                        let field = SemanticExpression {
                            kind: SemanticExpressionKind::Field {
                                key: member.key.clone(),
                                receiver: Some(Arc::new(receiver)),
                                is_static: false,
                            },
                            ty: member.ty.clone(),
                            evidence: shift.evidence.clone(),
                        };
                        let lhs = if local_shift == 0 {
                            let full_mask: u64 = if bytes >= 8 {
                                u64::MAX
                            } else {
                                (1u64 << (bytes * 8)) - 1
                            };
                            if u_mask == full_mask {
                                return Some(field);
                            }
                            field
                        } else {
                            let shift_width = if bytes <= 4 { 32 } else { 64 };
                            SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from(">>u"),
                                    left: Arc::new(field),
                                    right: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Constant {
                                            value: ConstValue::I64(local_shift),
                                            written_to_register: false,
                                        },
                                        ty: TypeConstraint::Integer {
                                            width: 32,
                                            signedness: Signedness::Signed,
                                            evidence: shift.evidence.clone(),
                                            is_character: false,
                                            is_zero_literal: false,
                                        },
                                        evidence: shift.evidence.clone(),
                                    }),
                                },
                                ty: TypeConstraint::Integer {
                                    width: shift_width,
                                    signedness: Signedness::Unsigned,
                                    evidence: shift.evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: shift.evidence.clone(),
                            }
                        };
                        let SemanticExpressionKind::Binary {
                            operator: and_op,
                            right: and_right,
                            ..
                        } = &outer_and.kind
                        else {
                            return None;
                        };
                        return Some(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: and_op.clone(),
                                left: Arc::new(lhs),
                                right: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::I64(mask),
                                        written_to_register: false,
                                    },
                                    ty: and_right.ty.clone(),
                                    evidence: outer_and.evidence.clone(),
                                }),
                            },
                            ty: outer_and.ty.clone(),
                            evidence: outer_and.evidence.clone(),
                        });
                    }
                }
            }
            byte_offset -= 1;
        }
        None
    }

    /// C# `TryExtractSubFieldShift`。
    fn try_extract_sub_field_shift(
        &self,
        shift: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator: shift_op,
            left: shift_left,
            right: shift_right,
        } = &shift.kind
        else {
            return None;
        };
        let bits = SemanticConstants::try_int64(shift_right)?;
        if bits <= 0 {
            return None;
        }
        let struct_type = self.struct_type_of(shift_left)?;
        let size = self.unboxed_instance_size(&struct_type)?;
        if size <= 0 || size > 8 {
            return None;
        }
        let effective_size = if shift_op.as_ref() == ">>u"
            && matches!(&shift.ty, TypeConstraint::Integer { width: 32, .. })
        {
            size.min(4)
        } else {
            size
        };
        if bits >= effective_size as i64 * 8 {
            return None;
        }
        let max_byte_offset = ((bits / 8) as i32).min(effective_size - 1);
        let mut byte_offset = max_byte_offset;
        while byte_offset >= 0 {
            if let Some(member) = self.find_instance_field(&struct_type, byte_offset as i64)
                && !matches!(member.ty, TypeConstraint::Float { .. })
                && let Some(bytes) = self.member_bytes(&member.ty)
                && byte_offset + bytes == effective_size
            {
                let extra_bits = bits - byte_offset as i64 * 8;
                if extra_bits > 0 && extra_bits < bytes as i64 * 8 {
                    let is_unsigned_member = matches!(
                        &member.ty,
                        TypeConstraint::Integer {
                            signedness: Signedness::Unsigned,
                            ..
                        }
                    ) || matches!(
                        &member.ty,
                        TypeConstraint::Enum { underlying, .. }
                            if matches!(
                                &**underlying,
                                TypeConstraint::Integer {
                                    signedness: Signedness::Unsigned,
                                    ..
                                }
                            )
                    );
                    if shift_op.as_ref() == ">>u"
                        && !(bytes == 4 || bytes == 8)
                        && !is_unsigned_member
                    {
                        return None;
                    }
                    if shift_op.as_ref() == ">>" && !(bytes == 4 || bytes == 8) {
                        return None;
                    }
                    let receiver = if matches!(shift_left.ty, TypeConstraint::ManagedValue { .. }) {
                        (**shift_left).clone()
                    } else {
                        SemanticExpression {
                            kind: shift_left.kind.clone(),
                            ty: TypeConstraint::ManagedValue {
                                ty: struct_type.clone(),
                                evidence: shift_left.evidence.clone(),
                            },
                            evidence: shift_left.evidence.clone(),
                        }
                    };
                    let field = SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: member.key.clone(),
                            receiver: Some(Arc::new(receiver)),
                            is_static: false,
                        },
                        ty: member.ty.clone(),
                        evidence: shift.evidence.clone(),
                    };
                    let shift_width = if bytes <= 4 { 32 } else { 64 };
                    let result_type = TypeConstraint::Integer {
                        width: shift_width,
                        signedness: if shift_op.as_ref() == ">>u" {
                            Signedness::Unsigned
                        } else {
                            Signedness::Signed
                        },
                        evidence: shift.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    };
                    return Some(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: shift_op.clone(),
                            left: Arc::new(field),
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(extra_bits),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 32,
                                    signedness: Signedness::Signed,
                                    evidence: shift.evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: shift.evidence.clone(),
                            }),
                        },
                        ty: result_type,
                        evidence: shift.evidence.clone(),
                    });
                }
            }
            byte_offset -= 1;
        }
        None
    }

    /// C# `TryExtractShiftedField`，返回 (field, fieldBytes)。
    fn try_extract_shifted_field(
        &self,
        shift: &SemanticExpression,
        require_top: bool,
    ) -> Option<(SemanticExpression, i32)> {
        let SemanticExpressionKind::Binary {
            operator: shift_op,
            left: shift_left,
            right: shift_right,
        } = &shift.kind
        else {
            return None;
        };
        let bits = SemanticConstants::try_int64(shift_right)?;
        if bits <= 0 || bits % 8 != 0 {
            return None;
        }
        let struct_type = self.struct_type_of(shift_left)?;
        let size = self.unboxed_instance_size(&struct_type)?;
        if size <= 0 || size > 8 {
            return None;
        }
        let byte_offset = (bits / 8) as i32;
        if byte_offset >= size {
            return None;
        }
        let member = self.find_instance_field(&struct_type, byte_offset as i64)?;
        if matches!(member.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let bytes = self.member_bytes(&member.ty)?;
        if byte_offset + bytes > size {
            return None;
        }
        let effective_size = if shift_op.as_ref() == ">>u"
            && matches!(&shift.ty, TypeConstraint::Integer { width: 32, .. })
        {
            size.min(4)
        } else {
            size
        };
        if require_top && byte_offset + bytes != effective_size {
            return None;
        }
        let receiver = if matches!(shift_left.ty, TypeConstraint::ManagedValue { .. }) {
            (**shift_left).clone()
        } else {
            SemanticExpression {
                kind: shift_left.kind.clone(),
                ty: TypeConstraint::ManagedValue {
                    ty: struct_type,
                    evidence: shift_left.evidence.clone(),
                },
                evidence: shift_left.evidence.clone(),
            }
        };
        Some((
            SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: member.key.clone(),
                    receiver: Some(Arc::new(receiver)),
                    is_static: false,
                },
                ty: member.ty.clone(),
                evidence: shift.evidence.clone(),
            },
            bytes,
        ))
    }

    /// C# `ZeroTestedMember`。
    fn zero_tested_member(
        &self,
        held: &SemanticExpression,
        explicit_owner: Option<TypeKey>,
    ) -> Option<SemanticExpression> {
        let owner = explicit_owner.or_else(|| self.struct_of(held))?;
        let size = self.unboxed_instance_size(&owner)?;
        let first = self.first_member(held, &owner)?;
        let bytes = self.member_bytes(&first.ty)?;
        let tested = if size <= 8 {
            size
        } else if size <= 16 {
            let classified = self.abi().classify(&TypeConstraint::ManagedValue {
                ty: owner.clone(),
                evidence: held.evidence.clone(),
            });
            if classified.is_homogeneous_floating_aggregate() {
                0
            } else {
                8
            }
        } else {
            0
        };
        if tested <= 0 {
            return None;
        }
        if bytes == tested {
            return Some(first);
        }
        // 第一个寄存器字内其余字节全是结构体对齐填充时，对首字的零测试测的必然是首字段。
        if bytes < tested
            && let Some(fields) = self.value_type_instance_fields(&owner)
            && !fields.is_empty()
            && !fields
                .iter()
                .any(|field| field.offset > 0 && field.offset < tested)
        {
            return Some(first);
        }
        None
    }

    /// C# `MemberBytes`。
    fn member_bytes(&self, ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } => Some((*width / 8).max(1)),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } => Some((*width / 8).max(1)),
                _ => self.narrow_bits(ty).map(|bits| (bits / 8).max(1)),
            },
            TypeConstraint::ManagedValue { ty: val_key, .. } if is_primitive(val_key) => {
                primitive_bytes(val_key)
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if self.is_value_type(key) == Some(false) =>
            {
                Some(8)
            }
            TypeConstraint::NativePointer { .. } => Some(8),
            _ => self.narrow_bits(ty).map(|bits| (bits / 8).max(1)),
        }
    }

    /// C# `ConstantMember`。
    fn constant_member(
        &mut self,
        target: &SemanticExpression,
        value: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let bits = SemanticConstants::try_int64(value)?;
        if bits == 0 {
            return None;
        }
        let owner = self.struct_of(target)?;
        let first = self.first_member(target, &owner)?;
        let first_bytes = self.member_bytes(&first.ty)?;
        let size = self.unboxed_instance_size(&owner)?;
        if first_bytes < size {
            let has_other_fields = self
                .value_type_instance_fields(&owner)
                .is_some_and(|fields| fields.iter().any(|field| field.offset > 0));
            if has_other_fields || (first_bytes < 8 && ((bits as u64) >> (first_bytes * 8)) != 0) {
                return None;
            }
        }
        match &first.ty {
            TypeConstraint::Float { width: 32, .. }
                if (i32::MIN as i64..=u32::MAX as i64).contains(&bits) =>
            {
                self.folded += 1;
                Some((
                    first.clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::F32(f32::from_bits(bits as i32 as u32)),
                            written_to_register: false,
                        },
                        ty: first.ty.clone(),
                        evidence: value.evidence.clone(),
                    },
                ))
            }
            TypeConstraint::Float { width: 64, .. } => {
                self.folded += 1;
                Some((
                    first.clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::F64(f64::from_bits(bits as u64)),
                            written_to_register: false,
                        },
                        ty: first.ty.clone(),
                        evidence: value.evidence.clone(),
                    },
                ))
            }
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => {
                self.folded += 1;
                Some((first, value.clone()))
            }
            _ => None,
        }
    }

    /// C# `Arguments`。
    fn arguments(
        &mut self,
        arguments: &Arc<[SemanticExpression]>,
        parameters: &[TypeConstraint],
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let mut builder: Vec<SemanticExpression> = arguments.to_vec();
        for index in 0..builder.len().min(parameters.len()) {
            let word = self.word(&builder[index].clone(), &parameters[index]);
            builder[index] = (*word).clone();
        }
        Arc::from(builder)
    }

    /// C# `RewriteLambda`（借用桥接：lambda 体只走 statement()，图走 rewrite()）。
    fn rewrite_lambda(
        &mut self,
        expression: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Lambda {
            delegate_type,
            parameters,
            body,
            graph,
            type_parameters,
            structured_body,
        } = &expression.kind
        else {
            return None;
        };
        let lambda_return =
            self.lambda_return(expression)
                .unwrap_or_else(|| TypeConstraint::Unknown {
                    evidence: expression.evidence.clone(),
                });
        let mut new_body: Arc<[SemanticStatement]> = body.clone();
        let mut body_changed = false;
        if !body.is_empty() {
            let mut builder: Vec<SemanticStatement> = body.to_vec();
            for index in 0..builder.len() {
                let next = self.statement(&builder[index].clone(), &lambda_return);
                if next != builder[index] {
                    builder[index] = next;
                    body_changed = true;
                }
            }
            if body_changed {
                new_body = Arc::from(builder);
            }
        }
        let new_graph: Option<Arc<SemanticMethod>> = match graph {
            Some(existing_graph) => {
                let rewritten = self.rewrite(existing_graph, &lambda_return, true);
                Some(Arc::new(rewritten))
            }
            None => None,
        };
        // `SemanticMethod` has no `PartialEq` (C# compares CFG graphs by
        // reference). `rewrite` above always allocates a fresh `SemanticMethod`,
        // so pointer-inequality alone would always report "changed"; compare
        // the comparable payload field-by-field (`blocks` elements are
        // `PartialEq`) instead. `locals`/`diagnostics`/`landing_pads` are
        // metadata the rewrite does not change here, so they are skipped.
        let graph_changed = match (&new_graph, graph) {
            (Some(new_g), Some(old_g)) => {
                !Arc::ptr_eq(new_g, old_g)
                    && (new_g.blocks != old_g.blocks
                        || new_g.parameters[..] != old_g.parameters[..]
                        || new_g.entry_block_id != old_g.entry_block_id
                        || new_g.return_type != old_g.return_type
                        || new_g.is_static != old_g.is_static)
            }
            (None, None) => false,
            _ => true,
        };
        if !body_changed && !graph_changed {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Lambda {
                delegate_type: delegate_type.clone(),
                parameters: parameters.clone(),
                body: new_body,
                graph: new_graph,
                type_parameters: type_parameters.clone(),
                structured_body: structured_body.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    /// C# `LambdaReturn`。
    fn lambda_return(&self, lambda: &SemanticExpression) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Lambda {
            delegate_type: Some(delegate_type),
            ..
        } = &lambda.kind
        else {
            return None;
        };
        if !delegate_type.name.starts_with("Func`") {
            return None;
        }
        let result = delegate_type.generic_arguments.last()?;
        match self.is_value_type(result) {
            Some(false) => Some(TypeConstraint::ManagedReference {
                ty: Some(result.clone()),
                evidence: lambda.evidence.clone(),
            }),
            Some(true) => Some(TypeConstraint::ManagedValue {
                ty: result.clone(),
                evidence: lambda.evidence.clone(),
            }),
            None => None,
        }
    }
}

/// C# 嵌套 `TrySelfMaskLocal`。
fn try_self_mask_local(and_expr: &SemanticExpression) -> Option<(i32, i64)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &and_expr.kind
    else {
        return None;
    };
    if operator.as_ref() != "&" {
        return None;
    }
    let unwrap_local = |value: &SemanticExpression| -> Option<i32> {
        let node: &SemanticExpression = match &value.kind {
            SemanticExpressionKind::Unary {
                operator: op,
                operand,
            } if matches!(op.as_ref(), "cast" | "zero_extend") => operand,
            _ => value,
        };
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            Some(*id)
        } else {
            None
        }
    };
    if let Some(mask) = SemanticConstants::try_int64(right)
        && let Some(local_id) = unwrap_local(left)
    {
        return Some((local_id, mask));
    }
    if let Some(mask) = SemanticConstants::try_int64(left)
        && let Some(local_id) = unwrap_local(right)
    {
        return Some((local_id, mask));
    }
    None
}

/// C# 嵌套 `ExpectsStruct`。
fn expects_struct(expected: &TypeConstraint, struct_type: &TypeKey) -> bool {
    match expected {
        TypeConstraint::ManagedValue { ty: v, .. } => TypeKey::same_definition(v, struct_type),
        TypeConstraint::ManagedByRef {
            ty: Some(b),
            direction: ByRefDirection::In,
            ..
        } => TypeKey::same_definition(b, struct_type),
        _ => false,
    }
}

/// C# 嵌套 `AllReadsConsumeGroupAsStruct`。
fn all_reads_consume_group_as_struct(
    stmt: &SemanticStatement,
    group: &HashSet<i32>,
    struct_type: &TypeKey,
    current_return: &TypeConstraint,
) -> bool {
    let all = SemanticExpressionWalk::all_statement(stmt);
    let uses = all
        .iter()
        .filter(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if group.contains(id))
        })
        .count();
    if uses == 0 {
        return true;
    }
    let mut accounted = 0usize;
    if let SemanticStatementKind::Return { value: Some(value) } = &stmt.kind
        && let SemanticExpressionKind::Local { id, .. } = &value.kind
        && group.contains(id)
        && expects_struct(current_return, struct_type)
    {
        accounted += 1;
    }
    if let SemanticStatementKind::Assign { target, value } = &stmt.kind
        && let SemanticExpressionKind::Local { id, .. } = &value.kind
        && group.contains(id)
        && expects_struct(&target.ty, struct_type)
    {
        accounted += 1;
    }
    for node in &all {
        let (args, param_types): (&Arc<[SemanticExpression]>, &Arc<[TypeConstraint]>) =
            match &node.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => (arguments, parameter_types),
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => (arguments, parameter_types),
                _ => continue,
            };
        if args.is_empty() || param_types.is_empty() {
            continue;
        }
        for index in 0..args.len().min(param_types.len()) {
            let arg_node_owned: SemanticExpression = match &args[index].kind {
                SemanticExpressionKind::Unary {
                    operator: op,
                    operand,
                } if matches!(op.as_ref(), "cast" | "zero_extend") => (**operand).clone(),
                _ => args[index].clone(),
            };
            if let SemanticExpressionKind::Local { id, .. } = &arg_node_owned.kind
                && group.contains(id)
                && expects_struct(&param_types[index], struct_type)
            {
                accounted += 1;
            }
        }
    }
    accounted == uses
}

/// C# `IsPrimitiveOf`。
fn is_primitive_of(name: &str, bits: i32, signedness: Signedness) -> bool {
    match (name, bits) {
        ("Int32", 32) | ("Int16", 16) | ("Int64", 64) | ("SByte", 8) => {
            signedness != Signedness::Unsigned
        }
        ("UInt32", 32) | ("UInt16", 16) | ("UInt64", 64) | ("Byte", 8) => {
            signedness != Signedness::Signed
        }
        _ => false,
    }
}

/// C# `PrimitiveBytes`。
fn primitive_bytes(ty: &TypeKey) -> Option<i32> {
    match ty.name.as_ref() {
        "Boolean" | "Byte" | "SByte" => Some(1),
        "Char" | "Int16" | "UInt16" => Some(2),
        "Int32" | "UInt32" | "Single" => Some(4),
        "Int64" | "UInt64" | "Double" | "IntPtr" | "UIntPtr" => Some(8),
        _ => None,
    }
}

/// C# `IsPrimitive`。
fn is_primitive(ty: &TypeKey) -> bool {
    ty.namespace.as_ref() == "System"
        && matches!(
            ty.name.as_ref(),
            "Boolean"
                | "Char"
                | "Byte"
                | "SByte"
                | "Int16"
                | "UInt16"
                | "Int32"
                | "UInt32"
                | "Int64"
                | "UInt64"
                | "Single"
                | "Double"
                | "IntPtr"
                | "UIntPtr"
        )
}

/// C# `ScalarBits`。
fn scalar_bits(ty: &TypeConstraint) -> Option<i32> {
    match ty {
        TypeConstraint::Integer { width, .. } => Some(*width),
        TypeConstraint::Float { width, .. } => Some(*width),
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer { width, .. } => Some(*width),
            _ => None,
        },
        _ => None,
    }
}

/// C# `IsWord` belong。
fn is_shift_op(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), ">>u" | ">>")
    )
}

/// C# `Short`（类型名去命名空间/嵌套前缀）。
fn short_name(ty: &TypeKey) -> String {
    let name = &ty.name;
    match name.rfind(['.', '+', '/']) {
        Some(index) => name[index + 1..].to_string(),
        None => name.to_string(),
    }
}

impl<'a> Folding<'a> {
    /// C# `Word`。
    fn word(
        &mut self,
        value: &SemanticExpression,
        expected: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        // abi.return_cast：对两寄存器值就是读它的第一个寄存器字。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && name.as_ref() == "abi.return_cast"
            && arguments.len() == 1
        {
            let returned: &SemanticExpression = &arguments[0];
            let word = self.word(returned, expected);
            if Arc::as_ptr(&word) != std::ptr::from_ref(returned) {
                let _ = value;
                return word;
            }
            // 回落到通用路径（与 C# 一致：when 条件不成立时继续往下走）。
        }
        // 选择的两臂各进这个位置。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && name.as_ref() == "ssa.select"
            && arguments.len() == 3
        {
            let yes = self.word(&arguments[1].clone(), expected);
            let no = self.word(&arguments[2].clone(), expected);
            let when_true: &SemanticExpression = &arguments[1];
            let when_false: &SemanticExpression = &arguments[2];
            if Arc::as_ptr(&yes) == std::ptr::from_ref(when_true)
                && Arc::as_ptr(&no) == std::ptr::from_ref(when_false)
            {
                return Arc::new(value.clone());
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
                ..
            } = &value.kind
            {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: Arc::from(vec![
                            arguments[0].clone(),
                            (*yes).clone(),
                            (*no).clone(),
                        ]),
                        access: access.clone(),
                        is_slot_address: *is_slot_address,
                        access_width: *access_width,
                        structure_return: structure_return.clone(),
                        calls_resolved_method: *calls_resolved_method,
                        float_registers: float_registers.clone(),
                        argument_registers: argument_registers.clone(),
                        usage_method: usage_method.clone(),
                        usage_field: usage_field.clone(),
                    },
                    ty: value.ty.clone(),
                    evidence: value.evidence.clone(),
                });
            }
            return Arc::new(value.clone());
        }
        // 标明了的装箱到引用位置：C# 隐式装箱就是它。
        // 但绝不可剥掉装箱后的整数 0（`il2cpp_value_box(typeof(int), 0)`）：剥掉后 CSharpCoercion 会把裸整数 0 当成空指针改写成 `null`！
        if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
            && operator.as_ref() == "box"
            && matches!(
                operand.ty,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            )
            && matches!(expected, TypeConstraint::ManagedReference { .. })
        {
            let zero_int_blocked = matches!(&operand.kind, SemanticExpressionKind::Constant { .. })
                && matches!(&operand.ty, TypeConstraint::Integer { width, .. } if *width != 1)
                && SemanticConstants::try_int64(operand) == Some(0);
            if !zero_int_blocked {
                self.folded += 1;
                return operand.clone();
            }
        }

        if let Some(wrapped) = self.wrapped(value, expected) {
            self.folded += 1;
            return Arc::new(wrapped);
        }

        let owner_opt: Option<TypeKey> = match &value.ty {
            TypeConstraint::ManagedValue { ty: mv, .. } => Some(mv.clone()),
            // 泛型字典/集合的 `get_Item` 等返回值在低层常保留 `ManagedReference(TValue)` 包装，
            // 元数据确认其为值类型时同样按值类型投影首字段。
            TypeConstraint::ManagedReference { ty: Some(mr), .. }
                if self.is_value_type(mr) == Some(true) =>
            {
                Some(mr.clone())
            }
            _ => None,
        };
        let Some(owner) = owner_opt else {
            return Arc::new(value.clone());
        };
        if !owner.is_constructed() && owner.name.contains('`') {
            return Arc::new(value.clone());
        }

        let value_shape_type = if matches!(value.ty, TypeConstraint::ManagedValue { .. }) {
            value.ty.clone()
        } else {
            TypeConstraint::ManagedValue {
                ty: owner.clone(),
                evidence: value.evidence.clone(),
            }
        };
        let shape = self.abi().try_classify_value_type_return(&value_shape_type);
        if is_single_register_integer(shape.as_ref())
            && let Some(head) = self.find_instance_field(&owner, 0)
        {
            // 打包在一个寄存器里的结构体：若偏移 0 的字段正好与目标枚举/窄整数同型或同宽且总大小大于首字段，直接取该首字段。
            let exact_enum_or_value_match = match (&head.ty, expected) {
                (TypeConstraint::Enum { ty: a, .. }, TypeConstraint::Enum { ty: b, .. }) => {
                    TypeKey::same_definition(a, b)
                }
                (
                    TypeConstraint::Enum { ty: a, .. },
                    TypeConstraint::ManagedValue { ty: b, .. },
                ) => TypeKey::same_definition(a, b),
                (
                    TypeConstraint::ManagedValue { ty: a, .. },
                    TypeConstraint::Enum { ty: b, .. },
                ) => TypeKey::same_definition(a, b),
                (
                    TypeConstraint::ManagedValue { ty: a, .. },
                    TypeConstraint::ManagedValue { ty: b, .. },
                ) => TypeKey::same_definition(a, b),
                _ => false,
            };
            let head_narrow = self.narrow_bits(&head.ty);
            let narrow_ok = self.narrow_bits(expected).is_some_and(|bits| {
                head_narrow == Some(bits)
                    && self
                        .unboxed_instance_size(&owner)
                        .is_some_and(|size| size > bits / 8)
            });
            let size_ok = match self.unboxed_instance_size(&owner) {
                None => true,
                Some(total_size) => {
                    self.unboxed_instance_size(&head.key.declaring_type)
                        .is_none()
                        || total_size > (head_narrow.unwrap_or(32)) / 8
                }
            };
            if (exact_enum_or_value_match || narrow_ok) && size_ok {
                self.folded += 1;
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: head.key.clone(),
                        receiver: Some(Arc::new(value.clone())),
                        is_static: false,
                    },
                    ty: head.ty.clone(),
                    evidence: value.evidence.clone(),
                });
            }
        }

        // 支持 2-寄存器聚合、HFA 以及 >16B 大结构体偏移 0 上的标量/首字段投影。
        let allow_large_struct_head = !is_single_register_integer(shape.as_ref())
            && (is_indirect_structure_return(shape.as_ref())
                || self
                    .unboxed_instance_size(&owner)
                    .is_some_and(|size| size > 16))
            && matches!(
                expected,
                TypeConstraint::Float { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedReference { .. }
            );
        let shape_ok = is_two_register_aggregate(shape.as_ref())
            || shape
                .as_ref()
                .is_some_and(|shape| shape.is_homogeneous_floating_aggregate())
            || allow_large_struct_head;
        if !shape_ok {
            return Arc::new(value.clone());
        }
        let Some(first) = self.first_member(value, &owner) else {
            return Arc::new(value.clone());
        };
        if !self.receives(&first.ty, expected) {
            return Arc::new(value.clone());
        }
        self.folded += 1;
        // 拼成整颗的几条 lane 里只有第一条进这个位置。
        if let SemanticExpressionKind::NewObject { arguments, .. } = &value.kind
            && shape
                .as_ref()
                .is_some_and(|shape| shape.is_homogeneous_floating_aggregate())
            && !arguments.is_empty()
        {
            return Arc::new(arguments[0].clone());
        }
        Arc::new(first)
    }

    /// C# `Wrapped`。
    fn wrapped(
        &self,
        value: &SemanticExpression,
        expected: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let outer: TypeKey = match expected {
            TypeConstraint::ManagedValue { ty: by_value, .. } => by_value.clone(),
            TypeConstraint::ManagedByRef {
                ty: Some(read_only),
                direction: ByRefDirection::In,
                ..
            } => read_only.clone(),
            _ => return None,
        };
        let wrapper = TypeConstraint::ManagedValue {
            ty: outer.clone(),
            evidence: expected.evidence().clone(),
        };

        // ARM64 上 32 位整型寄存器写入架构级零扩展高 32 位：实际传入的是 `new T(value, 0)`。
        let value_is_narrow_int = matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
            || matches!(
                &value.ty,
                TypeConstraint::Enum { underlying, .. }
                    if matches!(&**underlying, TypeConstraint::Integer { width, .. } if *width <= 32)
            );
        if value_is_narrow_int
            && !is_primitive(&outer)
            && self.unboxed_instance_size(&outer) == Some(8)
            && let Some(pair_fields) = self.value_type_instance_fields(&outer)
            && pair_fields.len() == 2
        {
            let mut ordered: Vec<ValueTypeField> = pair_fields.iter().cloned().collect();
            ordered.sort_by_key(|field| field.offset);
            if ordered[0].offset == 0
                && ordered[1].offset == 4
                && self.member_bytes(&ordered[0].ty) == Some(4)
                && self.member_bytes(&ordered[1].ty) == Some(4)
                && matches!(
                    ordered[0].ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                )
                && matches!(
                    ordered[1].ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                )
                && !self
                    .lookup
                    .operator_declarations_lookup()
                    .is_some_and(|ops| ops.declares_operator(&outer, "op_Implicit", &[None]))
            {
                let zero = SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I32(0),
                        written_to_register: false,
                    },
                    ty: ordered[1].ty.clone(),
                    evidence: value.evidence.clone(),
                };
                return Some(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: outer.clone(),
                        arguments: Arc::from(vec![value.clone(), zero]),
                        parameter_types: Arc::from(vec![
                            ordered[0].ty.clone(),
                            ordered[1].ty.clone(),
                        ]),
                        members: Arc::from(Vec::new()),
                        collection_items: Arc::from(Vec::new()),
                    },
                    ty: wrapper,
                    evidence: value.evidence.clone(),
                });
            }
        }

        let TypeConstraint::ManagedValue { ty: inner, .. } = &value.ty else {
            return None;
        };
        if TypeKey::same_definition(&outer, inner) {
            return None;
        }
        let fields = self.value_type_instance_fields(&outer)?;
        if trace_wrapped() {
            let listed = fields
                .iter()
                .map(|field| {
                    format!(
                        "{}@{}:{}",
                        field.key.name,
                        field.offset,
                        field.ty.variant_name()
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            let outer_size = self.unboxed_instance_size(&outer);
            let inner_size = self.unboxed_instance_size(inner);
            eprintln!(
                "[wrapped] 要 {} 给 {}：字段 {} 体积 {:?} / {:?}",
                outer.full_name(),
                inner.full_name(),
                listed,
                outer_size,
                inner_size
            );
        }
        if fields.len() != 1 {
            return None;
        }
        let only = &fields[0];
        if only.offset != 0 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: held, .. } = &only.ty else {
            return None;
        };
        if !TypeKey::same_definition(held, inner) {
            return None;
        }
        let size = self.unboxed_instance_size(&outer)?;
        if self.unboxed_instance_size(inner) != Some(size) {
            return None;
        }
        // 和别处「按字段次序拼成的一颗值」同一种写法（按位置的 NewObject，形参类型是各字段的类型）。
        Some(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: outer.clone(),
                arguments: Arc::from(vec![value.clone()]),
                parameter_types: Arc::from(vec![only.ty.clone()]),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            ty: wrapper,
            evidence: value.evidence.clone(),
        })
    }

    /// C# `WrapperField`。
    fn wrapper_field(
        &mut self,
        target: &SemanticExpression,
        value: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        // 数组元素看数组的类型：这个节点的类型可能是按写进去的值定的。
        let mut target_owned: SemanticExpression = target.clone();
        if let SemanticExpressionKind::ArrayElement {
            array,
            second: None,
            ..
        } = &target.kind
            && let Some(declared_element) = ManagedArrayType::try_element(&array.ty)
        {
            target_owned = SemanticExpression {
                kind: target.kind.clone(),
                ty: declared_element,
                evidence: target.evidence.clone(),
            };
        }
        let outer_type: TypeKey = match &target_owned.ty {
            TypeConstraint::ManagedValue { ty: held, .. } => held.clone(),
            TypeConstraint::ManagedReference {
                ty: Some(referenced),
                ..
            } if self.is_value_type(referenced) == Some(true) => referenced.clone(),
            _ => return None,
        };
        let TypeConstraint::ManagedValue { ty: inner, .. } = &value.ty else {
            return None;
        };
        if TypeKey::same_definition(&outer_type, inner) {
            return None;
        }
        let outer_size = self.unboxed_instance_size(&outer_type);
        let inner_size = self.unboxed_instance_size(inner);
        if let (Some(outer_bytes), Some(inner_bytes)) = (outer_size, inner_size)
            && outer_bytes < inner_bytes
        {
            return None;
        }
        let mut path = target_owned.clone();
        let mut owner = outer_type.clone();
        for _depth in 0..4 {
            let fields = self.value_type_instance_fields(&owner)?;
            if fields.is_empty() {
                return None;
            }
            let mut ordered: Vec<ValueTypeField> = fields.iter().cloned().collect();
            ordered.sort_by_key(|field| field.offset);
            let first_field = &ordered[0];
            let TypeConstraint::ManagedValue { ty: next, .. } = &first_field.ty else {
                return None;
            };
            path = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: first_field.key.clone(),
                    receiver: Some(Arc::new(path)),
                    is_static: false,
                },
                ty: first_field.ty.clone(),
                evidence: value.evidence.clone(),
            };
            // 嵌套类型的键有时只写短名；体积已经对过了。
            if TypeKey::same_definition(next, inner) || short_name(next) == short_name(inner) {
                self.folded += 1;
                return Some(path);
            }
            owner = next.clone();
        }
        None
    }

    /// C# `FirstMember`。
    fn first_member(
        &self,
        value: &SemanticExpression,
        owner: &TypeKey,
    ) -> Option<SemanticExpression> {
        let mut path = value.clone();
        let mut current_owner = owner.clone();
        for _depth in 0..4 {
            let field = self.find_instance_field(&current_owner, 0)?;
            path = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(Arc::new(path)),
                    is_static: false,
                },
                ty: field.ty.clone(),
                evidence: value.evidence.clone(),
            };
            let TypeConstraint::ManagedValue { ty: inner, .. } = &field.ty else {
                return Some(path);
            };
            if self.narrow_bits(&field.ty).is_some() || is_primitive(inner) {
                return Some(path);
            }
            current_owner = inner.clone();
        }
        None
    }

    /// C# `NarrowBits`。
    fn narrow_bits(&self, ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width < 64 => Some(*width),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width < 64 => Some(*width),
                _ => None,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => {
                let head = self.find_instance_field(key, 0)?;
                if head.key.name.as_ref() != "value__" {
                    return None;
                }
                let size = self.unboxed_instance_size(key)?;
                if size < 8 { Some(size * 8) } else { None }
            }
            _ => None,
        }
    }

    /// C# `Receives`。
    fn receives(&self, field: &TypeConstraint, expected: &TypeConstraint) -> bool {
        (is_word(self, expected) && is_word_field(field) && self.fits(field, expected))
            || self
                .narrow_bits(expected)
                .is_some_and(|bits| self.narrow_bits(field) == Some(bits))
            || matches!(
                (field, expected),
                (
                    TypeConstraint::Float { width: from, .. },
                    TypeConstraint::Float { width: to, .. }
                ) if from == to
            )
    }

    /// C# `Fits`。
    fn fits(&self, field: &TypeConstraint, expected: &TypeConstraint) -> bool {
        fits(self, field, expected)
    }
}

fn trace_wrapped() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_WRAPPED") == Some("1"))
}

/// C# `IsObject`。
fn is_object(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if TypeKey::same_definition(key, &system_object_key()))
}

/// C# `IsWord`。
fn is_word(folding: &Folding<'_>, ty: &TypeConstraint) -> bool {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => {
            folding.is_value_type(key) == Some(false)
        }
        TypeConstraint::NativePointer { .. } => true,
        TypeConstraint::Integer { width, .. } => *width == 64,
        _ => false,
    }
}

/// C# `IsWordField`。
fn is_word_field(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::Integer { width: 64, .. }
    )
}

/// C# `Fits`。
fn fits(folding: &Folding<'_>, field: &TypeConstraint, expected: &TypeConstraint) -> bool {
    match (field, expected) {
        (
            TypeConstraint::ManagedReference { ty: Some(from), .. },
            TypeConstraint::ManagedReference { ty: Some(to), .. },
        ) => {
            TypeKey::same_definition(from, to)
                || is_type_parameter(from)
                || TypeKey::same_definition(from, &system_object_key())
                || folding.is_assignable_to(from, to) == Some(true)
        }
        (
            TypeConstraint::ManagedReference { ty: None, .. },
            TypeConstraint::ManagedReference { .. },
        ) => true,
        (TypeConstraint::NativePointer { .. }, TypeConstraint::NativePointer { .. }) => true,
        (TypeConstraint::Integer { width: 64, .. }, TypeConstraint::Integer { width: 64, .. }) => {
            true
        }
        _ => false,
    }
}

/// C# `IsTypeParameter`。
fn is_type_parameter(key: &TypeKey) -> bool {
    key.assembly.is_empty() && key.namespace.is_empty() && !key.is_constructed()
}
