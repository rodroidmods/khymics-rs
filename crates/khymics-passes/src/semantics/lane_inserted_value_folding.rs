//! Port of `Khymics.Decompiler/Semantics/LaneInsertedValueFolding.cs`
//! (all four classes: `LaneInsertedValueFolding`, `LaneBeyondValueFolding`,
//! `BooleanShiftTyping`, `BooleanMaskFolding`).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::wide_access_evidence::WideAccessEvidence;

type Assignments = IndexMap<i32, Vec<Arc<SemanticExpression>>>;

fn collect_assignments(method: &SemanticMethod) -> Assignments {
    let mut map: Assignments = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            map.entry(*id).or_default().push(value.clone());
        }
    }
    map
}

/// q 寄存器里按 lane 拼出来的向量写进一颗 4 字节浮点字段组成的值：`ins v2.s[3], v0.s[0]; str q2, [arr, x9]`，
/// 底是 `pop.position`（Vector3，寄存器里占前 3 条 lane），写到的是 Vector4 元素，源码 `new Vector4(p.x, p.y, p.z, pop.radius)`。
/// 寄存器的定型跟着底走（`val Vector3`），写到的地方才说明这是几条 lane 的什么值。按目标的字段顺序逐条 lane 取：插入过的取插入的值，
/// 其余取底的同序号字段（底是 `new U(…)` 时取实参）。少一条说不清就不动。
pub struct LaneInsertedValueFolding;

impl LaneInsertedValueFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let definitions = SemanticDefinitions::collect(&method);
        let context = method.method.declaring_type.clone();
        let assignments = collect_assignments(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let Some(owner) = Self::value_target(target) else {
                    continue;
                };
                let derefed = SemanticDefinitions::deref(value, &definitions);
                let rebuilt = if matches!(
                    &derefed.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part"
                ) {
                    Self::rebuilt(&derefed, &owner, &statement.evidence, lookup, &context)
                } else if matches!(&value.ty, TypeConstraint::Float { width: 128, .. })
                    && let Some(lane) = Self::splat_lane(value, &assignments, 0)
                {
                    Self::broadcast(&lane, &owner, &statement.evidence, lookup, &context)
                } else {
                    None
                };
                if let Some(rebuilt) = rebuilt {
                    let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                    builder[index] = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: rebuilt,
                        },
                        evidence: statement.evidence.clone(),
                    };
                }
            }
            if let Some(statements) = statements {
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// 写到的地方是哪个值类型：字段 / 局部看自己的类型，数组元素的类型常还没定好，看数组。
    fn value_target(target: &SemanticExpression) -> Option<TypeKey> {
        if let SemanticExpressionKind::ArrayElement { array, .. } = &target.kind
            && let Some(element) = ManagedArrayType::try_element(&array.ty)
        {
            return ManagedArrayType::key_of(&element);
        }
        if let TypeConstraint::ManagedValue { ty, .. } = &target.ty {
            return Some(ty.clone());
        }
        None
    }

    /// 寄存器广播（`fmov v4.4s, #1.0`）经栈格和循环的 φ 拷贝才写到目标：这颗 q 值每条路上都是同一次广播时，给出那条 lane。
    fn splat_lane(
        value: &Arc<SemanticExpression>,
        assignments: &Assignments,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 8 {
            return None;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup")
            && !arguments.is_empty()
            && matches!(&arguments[0].kind, SemanticExpressionKind::Constant { .. })
        {
            return Some(Arc::new(arguments[0].clone()));
        }
        let SemanticExpressionKind::Local { id, .. } = &value.kind else {
            return None;
        };
        let sources: Vec<&Arc<SemanticExpression>> = assignments
            .get(id)
            .map(|list| {
                list.iter()
                    .filter(|source| {
                        !matches!(&source.kind, SemanticExpressionKind::Local { id: copy_id, .. } if copy_id == id)
                    })
                    .collect()
            })
            .unwrap_or_default();
        match sources.as_slice() {
            [only] => Self::splat_lane(only, assignments, depth + 1),
            _ => None,
        }
    }

    /// 目标是几个 4 字节浮点字段拼成的值：每个字段都是那条 lane（`new Color(1f, 1f, 1f, 1f)`）。
    fn broadcast(
        lane: &Arc<SemanticExpression>,
        owner: &TypeKey,
        evidence: &EvidenceSet,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        if lookup.unboxed_instance_size(owner, Some(context)) != Some(16) {
            return None;
        }
        for position in 0..4 {
            let field = lookup.find_instance_field(owner, position * 4, Some(context))?;
            if !matches!(&field.ty, TypeConstraint::Float { width: 32, .. }) {
                return None;
            }
        }
        let f32 = TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: owner.clone(),
                arguments: Arc::from(vec![
                    (**lane).clone(),
                    (**lane).clone(),
                    (**lane).clone(),
                    (**lane).clone(),
                ]),
                parameter_types: Arc::from(vec![f32.clone(), f32.clone(), f32.clone(), f32]),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            ty: TypeConstraint::ManagedValue {
                ty: owner.clone(),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }))
    }

    fn rebuilt(
        packed: &SemanticExpression,
        owner: &TypeKey,
        evidence: &EvidenceSet,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let size = lookup
            .unboxed_instance_size(owner, Some(context))
            .filter(|s| *s > 0)?;
        if size % 4 != 0 {
            return None;
        }
        let mut inserted: HashMap<i64, Arc<SemanticExpression>> = HashMap::new();
        let mut current = Arc::new(packed.clone());
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        {
            if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
                break;
            }
            let position = SemanticConstants::try_int64(&arguments[1])?;
            if !matches!(&arguments[2].ty, TypeConstraint::Float { width: 32, .. }) {
                return None;
            }
            inserted
                .entry(position)
                .or_insert_with(|| Arc::new(arguments[2].clone()));
            current = Arc::new(arguments[0].clone());
        }

        let mut arguments: Vec<SemanticExpression> = Vec::new();
        for position in 0..(size / 4) as i64 {
            let field = lookup.find_instance_field(owner, position * 4, Some(context))?;
            if !matches!(&field.ty, TypeConstraint::Float { width: 32, .. }) {
                return None;
            }
            if let Some(lane) = inserted.get(&position) {
                arguments.push((**lane).clone());
                continue;
            }
            let kept = Self::from_base(&current, position, lookup, context)?;
            arguments.push((*kept).clone());
        }

        let f32 = TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        };
        let count = arguments.len();
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: owner.clone(),
                arguments: Arc::from(arguments),
                parameter_types: Arc::from(vec![f32; count]),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            ty: TypeConstraint::ManagedValue {
                ty: owner.clone(),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }))
    }

    fn from_base(
        basis: &Arc<SemanticExpression>,
        position: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::NewObject {
            arguments, members, ..
        } = &basis.kind
            && members.is_empty()
            && position >= 0
            && (position as usize) < arguments.len()
        {
            return Some(Arc::new(arguments[position as usize].clone()));
        }
        if let TypeConstraint::ManagedValue { ty: type_key, .. } = &basis.ty {
            let field = lookup.find_instance_field(type_key, position * 4, Some(context))?;
            if matches!(&field.ty, TypeConstraint::Float { width: 32, .. }) {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: field.key.clone(),
                        receiver: Some(basis.clone()),
                        is_static: false,
                    },
                    ty: field.ty.clone(),
                    evidence: basis.evidence.clone(),
                }));
            }
        }
        None
    }
}

/// 两条 lane 的 NEON 运算（`fadd v1.2s, …`）写 d 寄存器，上半清零。这颗值打包成 `new Vector2(…)` 之后，
/// 按 3 分量打包时尾巴读的 lane 2 落在值外面（`new Vector3(a, b, load.compound_part(v, 2))`）：读到的就是 0。
pub struct LaneBeyondValueFolding;

impl LaneBeyondValueFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let context = method.method.declaring_type.clone();
        let assignments = collect_assignments(&method);

        // 哪一处定义（顺着局部拷贝）是一次比 size 宽的读：读宽记在降层的证据里。
        fn defined_by_wider_read(
            local_id: i32,
            size: i32,
            seen: &mut HashSet<i32>,
            assignments: &Assignments,
        ) -> bool {
            if !seen.insert(local_id) {
                return false;
            }
            assignments.get(&local_id).is_some_and(|sources| {
                sources.iter().any(|source| {
                    if let SemanticExpressionKind::Local { id: copy_id, .. } = &source.kind {
                        defined_by_wider_read(*copy_id, size, seen, assignments)
                    } else {
                        WideAccessEvidence::read(&source.evidence)
                            .is_some_and(|(width, _)| width > size)
                            || (matches!(&source.kind, SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } if *access_width > size))
                    }
                })
            })
        }

        let beyond = |value: &Arc<SemanticExpression>, position: i64| -> bool {
            let derefed = SemanticDefinitions::deref(value, &definitions);
            if let SemanticExpressionKind::NewObject {
                arguments, members, ..
            } = &derefed.kind
                && members.is_empty()
            {
                return position >= arguments.len() as i64
                    && arguments
                        .iter()
                        .all(|a| matches!(&a.ty, TypeConstraint::Float { width: 32, .. }));
            }
            let SemanticExpressionKind::Local { id, .. } = &value.kind else {
                return false;
            };
            let TypeConstraint::ManagedValue { ty: type_key, .. } = &value.ty else {
                return false;
            };
            let Some(fields) =
                lookup.and_then(|l| l.value_type_instance_fields(type_key, Some(&context)))
            else {
                return false;
            };
            if fields.is_empty() {
                return false;
            }
            position >= fields.len() as i64
                && fields
                    .iter()
                    .all(|f| matches!(&f.ty, TypeConstraint::Float { width: 32, .. }))
                && !defined_by_wider_read(
                    *id,
                    fields.len() as i32 * 4,
                    &mut HashSet::new(),
                    &assignments,
                )
        };

        SemanticExpressionMap::map_method(&method, &|expression| {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let Some(position) = SemanticConstants::try_int64(&arguments[1])
                && beyond(&Arc::new(arguments[0].clone()), position)
            {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::F32(0.0),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Float {
                        width: 32,
                        evidence: expression.evidence.clone(),
                    },
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }
}

/// 移位的结果类型跟着左操作数定成了 bool（`hash * 31 + flag` 编成 `add w12, w12, w21, lsl #5`，w21 是 bool 字段）：
/// 移位算的是 0 / 1 这个整数，结果不是 bool，C# 里 bool 也没有移位。
pub struct BooleanShiftTyping;

impl BooleanShiftTyping {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        SemanticExpressionMap::map_method(&method, &|expression| {
            if let SemanticExpressionKind::Binary { operator, .. } = &expression.kind
                && operator.as_ref() == "<<"
                && matches!(&expression.ty, TypeConstraint::Integer { width: 1, .. })
            {
                return Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: expression.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        })
    }
}

/// 按位与一个 bool（值只有 0、1）：掩码盖住最低位就是它自己；没盖住就是 0。
pub struct BooleanMaskFolding;

impl BooleanMaskFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let method = Self::bit_zero_locals(method);
        let definitions = SemanticDefinitions::collect(&method);

        let is_boolean = |value: &SemanticExpression| -> bool {
            matches!(&value.ty, TypeConstraint::Integer { width: 1, .. })
                || (match &value.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        definitions.get(id).is_some_and(|definition| {
                            matches!(&definition.ty, TypeConstraint::Integer { width: 1, .. })
                        })
                    }
                    _ => false,
                })
        };

        let changed = Cell::new(false);
        let mapped = SemanticExpressionMap::map_method(&method, &|expression| {
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
            else {
                return expression.clone();
            };
            if operator.as_ref() != "&" {
                return expression.clone();
            }
            let (value, bits): (Option<Arc<SemanticExpression>>, i64) =
                if is_boolean(left) && SemanticConstants::try_int64(right).is_some() {
                    (
                        Some(left.clone()),
                        SemanticConstants::try_int64(right).unwrap_or(0),
                    )
                } else if is_boolean(right) && SemanticConstants::try_int64(left).is_some() {
                    (
                        Some(right.clone()),
                        SemanticConstants::try_int64(left).unwrap_or(0),
                    )
                } else {
                    (None, 0)
                };

            if value.is_none() {
                let low_bit = if SemanticConstants::try_int64(right).is_some()
                    && Self::is_bit_operation(left)
                {
                    SemanticConstants::try_int64(right)
                } else if SemanticConstants::try_int64(left).is_some()
                    && Self::is_bit_operation(right)
                {
                    SemanticConstants::try_int64(left)
                } else {
                    None
                };
                if low_bit == Some(1) {
                    let operand = if Self::is_bit_operation(left) {
                        left.clone()
                    } else {
                        right.clone()
                    };
                    if let Some(logical) = Self::bit_zero(&operand) {
                        changed.set(true);
                        return logical;
                    }
                }
            }

            let Some(value) = value else {
                return expression.clone();
            };
            if matches!(&value.kind, SemanticExpressionKind::Constant { .. }) {
                return expression.clone();
            }

            if bits & 1 != 0 {
                changed.set(true);
                // (~x) & 1 取反的是最低位：布尔上就是 !x。按位取反可能在前一句（`mvn w8, w0; and w1, w8, #1`），此时 x 得是这一句还能读到的值。
                let complement = if let SemanticExpressionKind::Local { id, .. } = &value.kind
                    && let Some(defined) = definitions.get(id)
                {
                    defined.clone()
                } else {
                    value.clone()
                };
                return match &complement.kind {
                    SemanticExpressionKind::Unary { operator, operand }
                        if operator.as_ref() == "~"
                            && (Arc::ptr_eq(&complement, &value)
                                || matches!(
                                    &operand.kind,
                                    SemanticExpressionKind::Parameter { .. }
                                )
                                || matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if definitions.contains_key(id))) =>
                    {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unary {
                                operator: Arc::from("!"),
                                operand: operand.clone(),
                            },
                            ty: value.ty.clone(),
                            evidence: expression.evidence.clone(),
                        })
                    }
                    _ => value.clone(),
                };
            }

            if !SemanticExpressionWalk::all(Some(&value))
                .iter()
                .all(|item| {
                    matches!(
                        &item.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
                })
            {
                return expression.clone();
            }
            changed.set(true);
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I32(0),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: expression.evidence.clone(),
            })
        });
        if changed.get() { mapped } else { method }
    }

    fn is_bit_operation(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, .. } => operator.as_ref() == "~",
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "|" | "&" | "^")
            }
            _ => false,
        }
    }

    /// 只读最低位的整数局部（每次读都是 `t & 1`）：定义由布尔值经 `~ | & ^` 拼成时，最低位就是对应的布尔式（`~` 是 `!`）。
    /// 改写定义、把每次 `t & 1` 换成 t，不挪动任何式子。
    fn bit_zero_locals(method: SemanticMethod) -> SemanticMethod {
        let mut assignments: HashMap<i32, Vec<SemanticStatement>> = HashMap::new();
        let mut reads: HashMap<i32, i32> = HashMap::new();
        let mut masked: HashMap<i32, i32> = HashMap::new();
        fn count(
            expression: &Arc<SemanticExpression>,
            reads: &mut HashMap<i32, i32>,
            masked: &mut HashMap<i32, i32>,
        ) {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    *reads.entry(*id).or_insert(0) += 1;
                }
                SemanticExpressionKind::Binary { .. } => {
                    if let Some(local) = BooleanMaskFolding::masked_local(expression) {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                            *masked.entry(*id).or_insert(0) += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. })
                {
                    let target_id = match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!(),
                    };
                    assignments
                        .entry(target_id)
                        .or_default()
                        .push(statement.clone());
                    for expression in SemanticExpressionWalk::all(Some(value)) {
                        count(&expression, &mut reads, &mut masked);
                    }
                    continue;
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    count(&expression, &mut reads, &mut masked);
                }
            }
        }

        let mut rewritten: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (id, count_value) in &masked {
            let only = assignments.get(id).and_then(|list| match list.as_slice() {
                [only] => Some(only),
                _ => None,
            });
            if reads.get(id).copied().unwrap_or(0) == *count_value
                && let Some(only) = only
                && let SemanticStatementKind::Assign { value, .. } = &only.kind
                && Self::is_bit_operation(value)
                && let Some(logical) = Self::bit_zero(value)
            {
                rewritten.insert(*id, logical);
            }
        }
        if rewritten.is_empty() {
            return method;
        }

        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                            && matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. })
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                            && let Some(logical) = rewritten.get(id)
                        {
                            let mut new_target = (**target).clone();
                            new_target.ty = logical.ty.clone();
                            return SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(new_target),
                                    value: logical.clone(),
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                        SemanticExpressionMap::map_statement(statement, &|expression| {
                            if matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "&")
                                && let Some(read) = Self::masked_local(&expression)
                                && let SemanticExpressionKind::Local { id, .. } = &read.kind
                                && let Some(value) = rewritten.get(id)
                            {
                                let mut read = (*read).clone();
                                read.ty = value.ty.clone();
                                return Arc::new(read);
                            }
                            expression
                        })
                    })
                    .collect();
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        AccessPathFolding::with_blocks(&method, blocks)
    }

    /// `t & 1` 里的 t。
    fn masked_local(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        let local_one = |a: &Arc<SemanticExpression>, b: &Arc<SemanticExpression>| {
            if matches!(&a.kind, SemanticExpressionKind::Local { .. })
                && SemanticConstants::try_int64(b) == Some(1)
            {
                Some(a.clone())
            } else {
                None
            }
        };
        local_one(left, right).or_else(|| local_one(right, left))
    }

    /// 第 0 位：布尔叶子（宽 1 的值、关系运算、`!`）是它自己，`~x` 是 `!x`，`| & ^` 是同名的逻辑运算，
    /// 常数取最低位。别的（宽整数的叶子）说不清，返回 null。
    fn bit_zero(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let boolean = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: expression.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "~" => {
                Self::bit_zero(operand).map(|inner| Self::negated(&inner, &boolean))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "|" | "&" | "^") => {
                let left_zero = Self::bit_zero(left)?;
                let right_zero = Self::bit_zero(right)?;
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: left_zero,
                        right: right_zero,
                    },
                    ty: boolean,
                    evidence: expression.evidence.clone(),
                }))
            }
            SemanticExpressionKind::Constant { .. } => {
                let bits = SemanticConstants::try_int64(expression)?;
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::Bool(bits & 1 != 0),
                        written_to_register: false,
                    },
                    ty: boolean,
                    evidence: expression.evidence.clone(),
                }))
            }
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=") =>
            {
                Some(expression.clone())
            }
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!" => {
                Some(expression.clone())
            }
            _ => {
                let is_bool_typed = matches!(
                    &expression.ty,
                    TypeConstraint::Integer { width: 1, .. }
                ) || matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean");
                if is_bool_typed
                    && matches!(
                        &expression.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::Call { .. }
                    )
                {
                    Some(expression.clone())
                } else {
                    None
                }
            }
        }
    }

    fn negated(
        value: &Arc<SemanticExpression>,
        boolean: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
            && operator.as_ref() == "!"
        {
            return operand.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("!"),
                operand: value.clone(),
            },
            ty: boolean.clone(),
            evidence: value.evidence.clone(),
        })
    }
}
