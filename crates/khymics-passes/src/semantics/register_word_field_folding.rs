//! Port of `Khymics.Decompiler/Semantics/RegisterWordFieldFolding.cs`.
//!
//! 寄存器里的小值类型被当成标量读。AAPCS64 把不超过 16 字节的非 HFA 聚合按内存布局装进一或两个通用寄存器：
//! 第 k 个寄存器字的第 b 字节就是值的第 8k+b 字节。于是整颗 `v` 当整数 / 浮点用（首个寄存器字）、
//! `v >>u 32`、`load.register_lane(v, 1)` 以及它们的截断，都是值里某个偏移上的一段字节。
//! 消费处给出要读的宽度和种类——按「字节偏移 + 这个种类」在布局里找字段。
//! 宽读寄存器字（WideWords）：一条 8 字节读落在比它窄的首字段上时，首字段之后的字节是同一次读读到的相邻字段，
//! 经局部用到的切片在那次读的原处补读相邻字段。
//!
//! NOTE(port): `IInlinedAccessorPolicy` has no Rust counterpart yet, so the
//! `MaskedFieldOf` direct-field-access check from C# is dropped (see report).

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::hfa_return_use_folding::HfaReturnUseFolding;
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::reaching_definitions::ReachingDefinitions;
use super::register_lanes::{LOAD, RegisterLanes};
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};
use super::semantic_value_stability::SemanticValueStability;
use super::wide_access_evidence::WideAccessEvidence;
use crate::analysis::origins::origin_scope::OriginScope;

const REGISTER_BYTES: i32 = 8;

/// C# `record RegisterWordFieldFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct RegisterWordFieldFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 一条语句处可用的定义（SemanticValueStability 的稳定视图快照），和宽读寄存器字。
struct Scope<'a> {
    visible: IndexMap<i32, Arc<SemanticExpression>>,
    words: std::rc::Rc<RefCell<WideWords<'a>>>,
    reaching: Option<ReachingDefinitions>,
    site: (i32, i32),
}

/// 宽读寄存器字：`read` 是落在首字段上的那次读，寄存器字是宿主 `owner` 里从 `start` 起的 8 个字节。
#[derive(Clone)]
struct WideWord {
    read: Arc<SemanticExpression>,
    owner: TypeKey,
    start: i64,
    local: Option<i32>,
}

struct WideWords<'a> {
    locals: HashMap<i32, WideWord>,
    reads: HashMap<(i32, FieldKey), Arc<SemanticExpression>>,
    after: HashMap<i32, Vec<SemanticStatement>>,
    next: Option<i32>,
    method: SemanticMethod,
    lookup: &'a dyn IInstanceFieldLookup,
}

impl<'a> WideWords<'a> {
    fn new(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &'a dyn IInstanceFieldLookup,
    ) -> Self {
        let mut words = Self {
            locals: HashMap::new(),
            reads: HashMap::new(),
            after: HashMap::new(),
            next: None,
            method: method.clone(),
            lookup,
        };
        for (id, definition) in definitions {
            if let Some(word) = words.of_field(definition)
                && Self::reevaluable(&word.read_receiver())
            {
                words.locals.insert(
                    *id,
                    WideWord {
                        local: Some(*id),
                        ..word
                    },
                );
            }
        }
        words
    }

    fn of_local(&self, local: &Arc<SemanticExpression>) -> Option<WideWord> {
        match &local.kind {
            SemanticExpressionKind::Local { id, .. } => self.locals.get(id).cloned(),
            _ => None,
        }
    }

    fn of_field(&self, read: &Arc<SemanticExpression>) -> Option<WideWord> {
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &read.kind
        else {
            return None;
        };
        let (width, start) = WideAccessEvidence::read(&read.evidence)?;
        if width != REGISTER_BYTES {
            return None;
        }
        let field_bytes = RegisterWordFieldFolding::field_bytes(&read.ty, &*self.lookup, None)?;
        if field_bytes <= 0 || field_bytes >= REGISTER_BYTES {
            return None;
        }
        let owner = Self::owner_of(&receiver.ty)?;
        Some(WideWord {
            read: read.clone(),
            owner,
            start,
            local: None,
        })
    }

    fn read(
        &mut self,
        word: &WideWord,
        field: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let Some(local) = word.local else {
            return field.clone();
        };
        let SemanticExpressionKind::Field { key, .. } = &field.kind else {
            return field.clone();
        };
        let entry = self.reads.entry((local, key.clone()));
        if let std::collections::hash_map::Entry::Vacant(slot) = entry {
            let next_id = self
                .next
                .unwrap_or_else(|| HfaReturnUseFolding::next_local_id(&self.method));
            self.next = Some(next_id + 1);
            let split = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: next_id,
                    preferred_name: Some(key.name.clone()),
                    ssa_identity: 0,
                },
                ty: field.ty.clone(),
                evidence: field.evidence.clone(),
            });
            slot.insert(split.clone());
            self.after
                .entry(local)
                .or_default()
                .push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: split.clone(),
                        value: field.clone(),
                    },
                    evidence: field.evidence.clone(),
                });
            return split;
        }
        match self.reads.get(&(local, key.clone())) {
            Some(split) => split.clone(),
            None => field.clone(),
        }
    }

    /// 把用上了的补读插在装宽读的那颗局部的每次赋值之后。
    fn insert_reads(&mut self, rewritten: &mut IndexMap<i32, SemanticBlock>) {
        if self.after.is_empty() {
            return;
        }
        let mut used: HashSet<i32> = HashSet::new();
        for block in self.method.blocks.iter() {
            let current = rewritten.get(&block.id).unwrap_or(block);
            for statement in current.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        used.insert(*id);
                    }
                }
            }
        }

        for block in self.method.blocks.clone() {
            let current = rewritten
                .get(&block.id)
                .cloned()
                .unwrap_or_else(|| block.clone());
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in current.statements.iter().enumerate() {
                let live_reads: Vec<SemanticStatement> = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if self.after.contains_key(id)) =>
                    {
                        let target_id = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        self.after[&target_id]
                            .iter()
                            .filter(|read| {
                                matches!(&read.kind, SemanticStatementKind::Assign { target, .. }
                                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if used.contains(id)))
                            })
                            .cloned()
                            .collect()
                    }
                    _ => Vec::new(),
                };
                if !live_reads.is_empty() {
                    let builder = statements.get_or_insert_with(|| current.statements.to_vec());
                    let _ = index;
                    builder.push(statement.clone());
                    builder.extend(live_reads);
                    continue;
                }
                statements
                    .as_mut()
                    .map(|builder| builder.push(statement.clone()));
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
    }

    fn owner_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } if !khymics_core::ir::ManagedArrayType::is_array(ty) => Some(reference.clone()),
            TypeConstraint::ManagedValue { ty, .. }
                if !RegisterWordFieldFolding::is_primitive(ty) =>
            {
                Some(ty.clone())
            }
            _ => None,
        }
    }

    /// 能在读的原处原样再求一次值：局部、形参、常量、字段链、数组元素、内联取值器。
    fn reevaluable(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => receiver
                .as_ref()
                .is_none_or(|receiver| Self::reevaluable(receiver)),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => second.is_none() && Self::reevaluable(array) && Self::reevaluable(index),
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                arguments,
                receiver,
                ..
            } => {
                arguments.is_empty()
                    && receiver
                        .as_ref()
                        .is_none_or(|receiver| Self::reevaluable(receiver))
            }
            _ => false,
        }
    }
}

impl WideWord {
    fn read_receiver(&self) -> Arc<SemanticExpression> {
        match &self.read.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => receiver.clone(),
            _ => self.read.clone(),
        }
    }
}

pub struct RegisterWordFieldFolding;

impl RegisterWordFieldFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> RegisterWordFieldFoldingResult {
        let Some(lookup) = lookup else {
            return RegisterWordFieldFoldingResult { method, folded: 0 };
        };
        let stale = Self::retype_scalar_defined(method.clone(), lookup);
        let mut first = Self::once(stale.method, lookup);
        first.folded += stale.folded;
        // 字段按原位插回折成整颗值之后，读这个寄存器的移位切片才看得出落在哪个字段上。
        let has_bfi = method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                    if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if name.as_ref() == "arm64.bfi"
                            && !arguments.is_empty()
                            && matches!(&arguments[0].ty, TypeConstraint::ManagedValue { .. })))
            })
        });
        if first.folded == 0 || !has_bfi {
            return first;
        }

        let second = Self::once(first.method.clone(), lookup);
        RegisterWordFieldFoldingResult {
            method: second.method,
            folded: first.folded + second.folded,
        }
    }

    /// 定义是一次标量字段读，用处却还按宿主字段定成整颗值类型：改回标量类型。
    fn retype_scalar_defined(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
    ) -> RegisterWordFieldFoldingResult {
        let context = method.method.declaring_type.clone();
        let mut scalars: HashMap<i32, TypeConstraint> = HashMap::new();
        for (id, value) in SemanticDefinitions::collect(&method) {
            if let SemanticExpressionKind::Field { .. } = &value.kind
                && matches!(
                    &value.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                )
                && Self::bytes(&value.ty, lookup, Some(&context)).is_some()
            {
                scalars.insert(id, value.ty.clone());
            }
        }
        if scalars.is_empty() {
            return RegisterWordFieldFoldingResult { method, folded: 0 };
        }

        let folded = Cell::new(0i32);
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        SemanticExpressionMap::map_statement(statement, &|expression| {
                            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                                && let TypeConstraint::ManagedValue { ty: held, .. } =
                                    &expression.ty
                                && let Some(scalar) = scalars.get(id)
                                && !Self::is_primitive(held)
                                && lookup
                                    .unboxed_instance_size(held, Some(&context))
                                    .is_some_and(|size| {
                                        size as i64
                                            > Self::bytes(scalar, lookup, Some(&context))
                                                .unwrap_or(0)
                                                as i64
                                    })
                            {
                                folded.set(folded.get() + 1);
                                return Arc::new(SemanticExpression {
                                    kind: expression.kind.clone(),
                                    ty: scalar.clone(),
                                    evidence: expression.evidence.clone(),
                                });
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
        if folded.get() == 0 {
            RegisterWordFieldFoldingResult { method, folded: 0 }
        } else {
            RegisterWordFieldFoldingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded: folded.get(),
            }
        }
    }

    fn once(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
    ) -> RegisterWordFieldFoldingResult {
        let context = method.method.declaring_type.clone();
        let definitions = SemanticDefinitions::collect(&method);
        let stability = SemanticValueStability::new(&method);
        let words = std::rc::Rc::new(RefCell::new(WideWords::new(&method, &definitions, lookup)));
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let reaching = Cell::new(Option::<ReachingDefinitions>::None);
        let mut word32: Option<HashSet<i32>> = None;
        let mut masked_uses: Option<HashMap<i32, i32>> = None;

        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                let stable_snapshot: IndexMap<i32, Arc<SemanticExpression>> = {
                    let stable = stability.definitions_at(&definitions, block.id, index as i32);
                    stable
                        .keys()
                        .iter()
                        .filter_map(|id| stable.get(*id).map(|value| (*id, value)))
                        .collect()
                };
                let mut scope = Scope {
                    visible: stable_snapshot,
                    words: words.clone(),
                    reaching: None,
                    site: (block.id, index as i32),
                };
                let count = Cell::new(0i32);
                let mut current = statement.clone();

                // 返回 bool 的方法把一次位测试的掩码本身当返回值：读的是真值，就是 `!= 0`。
                if let SemanticStatementKind::Return {
                    value: Some(masked),
                } = &current.kind
                    && Self::is_boolean(&method.return_type)
                    && matches!(&masked.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "&")
                    && (SemanticConstants::try_int64(&masked_right(masked)).is_some()
                        || SemanticConstants::try_int64(&masked_left(masked)).is_some())
                {
                    let truth = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("!="),
                            left: masked.clone(),
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(0),
                                    written_to_register: false,
                                },
                                ty: masked.ty.clone(),
                                evidence: masked.evidence.clone(),
                            }),
                        },
                        ty: method.return_type.clone(),
                        evidence: masked.evidence.clone(),
                    });
                    let tested = Self::bit_test(&truth, lookup, &context, &mut scope)
                        .or_else(|| Self::mask_compare(&truth, lookup, &context, &mut scope));
                    if let Some(tested) = tested {
                        current = SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: Some(tested),
                            },
                            evidence: current.evidence.clone(),
                        };
                        count.set(count.get() + 1);
                    }
                }

                // 整颗值赋给一个标量：读的就是首个寄存器字里目标宽度的那个字段。
                if let SemanticStatementKind::Assign {
                    target,
                    value: assigned,
                } = &current.kind
                    && Self::scalar(&target.ty)
                {
                    let assigned_local_id = match &assigned.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    };
                    let carried_projectable = matches!(&target.kind, SemanticExpressionKind::Field { .. })
                        && assigned_local_id.is_some()
                        && scope
                            .visible
                            .get(&assigned_local_id.expect("checked above"))
                            .is_some_and(|carried_value| {
                                matches!(&carried_value.kind, SemanticExpressionKind::Binary { operator, left, .. }
                                    if operator.as_ref() == ">>u" && Self::register_word(left, lookup))
                            });
                    let call_projectable = matches!(
                        &assigned.kind,
                        SemanticExpressionKind::Call { .. }
                    ) && matches!(&assigned.ty, TypeConstraint::ManagedValue { ty: produced, .. } if !Self::is_primitive(produced) && !Self::is_its_only_field(produced, lookup));
                    let shifted = matches!(&assigned.kind, SemanticExpressionKind::Binary { operator, left, .. }
                        if matches!(operator.as_ref(), ">>u" | ">>") && Self::register_word(left, lookup));
                    if (Self::register_word(assigned, lookup)
                        || shifted
                        || carried_projectable
                        || call_projectable)
                        && let Some(projected) =
                            Self::project(assigned, &target.ty, lookup, &context, &mut scope)
                    {
                        current = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: projected,
                            },
                            evidence: current.evidence.clone(),
                        };
                        count.set(count.get() + 1);
                    }
                }

                // 小值类型目标接收的是另一颗打包值的一段字节切片：按目标值类型投影。
                if let SemanticStatementKind::Assign {
                    target,
                    value: assigned_slice,
                } = &current.kind
                    && let TypeConstraint::ManagedValue {
                        ty: wanted_value, ..
                    } = &target.ty
                    && !Self::is_primitive(wanted_value)
                    && !matches!(&assigned_slice.ty, TypeConstraint::ManagedValue { .. })
                    && let Some(projected_value) = Self::project_value(
                        assigned_slice,
                        wanted_value,
                        lookup,
                        &context,
                        &mut scope,
                    )
                {
                    current = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: projected_value,
                        },
                        evidence: current.evidence.clone(),
                    };
                    count.set(count.get() + 1);
                }

                // 一枚寄存器字交给引用 / 指针局部：那 8 个字节正好是一个引用字段时就是它。
                if let SemanticStatementKind::Assign {
                    target: word_target,
                    value: word,
                } = &current.kind
                    && Self::pointer(&word_target.ty)
                    && ((matches!(&word_target.kind, SemanticExpressionKind::Local { .. })
                        && OriginScope::is_general_register_word(word_target) == Some(true))
                        || matches!(
                            &word_target.kind,
                            SemanticExpressionKind::Field { .. }
                                | SemanticExpressionKind::ArrayElement { .. }
                        ))
                    && Self::register_word(word, lookup)
                    && let Some(word_field) =
                        Self::project(word, &word_target.ty, lookup, &context, &mut scope)
                {
                    current = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: word_target.clone(),
                            value: word_field,
                        },
                        evidence: current.evidence.clone(),
                    };
                    count.set(count.get() + 1);
                }

                // 整颗小值类型进整数局部、每处读都只取低 k 字节：赋值读到的就是偏移 0、宽 k 的字段。
                if let SemanticStatementKind::Assign {
                    target,
                    value: used_whole,
                } = &current.kind
                    && matches!(&target.ty, TypeConstraint::Integer { width, .. } if *width > 8)
                    && let SemanticExpressionKind::Local {
                        id: narrowed_id, ..
                    } = &target.kind
                {
                    let whole_ok = Self::whole_value(used_whole, lookup)
                        || (matches!(&used_whole.kind, SemanticExpressionKind::Call { .. })
                            && matches!(&used_whole.ty, TypeConstraint::ManagedValue { ty: whole_type, .. }
                                if !Self::is_primitive(whole_type) && !Self::is_its_only_field(whole_type, lookup)));
                    let used_bytes_map =
                        masked_uses.get_or_insert_with(|| Self::masked_use_bytes(&method));
                    if whole_ok
                        && let Some(used_bytes) = used_bytes_map.get(narrowed_id).copied()
                        && let Some(used_field) = Self::project(
                            used_whole,
                            &TypeConstraint::Integer {
                                width: used_bytes * 8,
                                signedness: Signedness::Unsigned,
                                evidence: used_whole.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            lookup,
                            &context,
                            &mut scope,
                        )
                    {
                        current = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: used_field,
                            },
                            evidence: current.evidence.clone(),
                        };
                        count.set(count.get() + 1);
                    }
                }

                // Nullable 的低字节掩码算好放进局部：投成 hasValue。
                if let SemanticStatementKind::Assign { value, .. } = &current.kind
                    && matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "&")
                    && let Some(has_value_field) =
                        Self::masked_field(value, lookup, &context, &mut scope, true)
                {
                    let inner = match &has_value_field.kind {
                        SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                        _ => has_value_field.clone(),
                    };
                    if Self::nullable_member(&inner) {
                        current = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: match &current.kind {
                                    SemanticStatementKind::Assign { target, .. } => target.clone(),
                                    _ => unreachable!(),
                                },
                                value: has_value_field,
                            },
                            evidence: current.evidence.clone(),
                        };
                        count.set(count.get() + 1);
                    }
                }

                // 64 位寄存器局部、别的定义都是 32 位：这条路上读的是首个 32 位字段。
                if let SemanticStatementKind::Assign {
                    target,
                    value: image,
                } = &current.kind
                    && matches!(&target.ty, TypeConstraint::Integer { width: 64, .. })
                    && let SemanticExpressionKind::Local { id: merged_id, .. } = &target.kind
                    && Self::whole_value(image, lookup)
                {
                    let word32_locals = word32.get_or_insert_with(|| Self::word32_locals(&method));
                    if word32_locals.contains(merged_id)
                        && let Some(low_word) = Self::project(
                            image,
                            &TypeConstraint::Integer {
                                width: 32,
                                signedness: Signedness::Signed,
                                evidence: image.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            lookup,
                            &context,
                            &mut scope,
                        )
                    {
                        current = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: low_word,
                            },
                            evidence: current.evidence.clone(),
                        };
                        count.set(count.get() + 1);
                    }
                }

                // 高半字赋给还没定型的局部：右移 32 位只剩 4 个字节，读的就是第 4 字节起的字段。
                if let SemanticStatementKind::Assign {
                    target,
                    value: high,
                } = &current.kind
                    && matches!(&target.ty, TypeConstraint::Unknown { .. })
                    && matches!(&high.kind, SemanticExpressionKind::Binary { operator, left, right, .. }
                        if operator.as_ref() == ">>u"
                            && SemanticConstants::try_int64(right) == Some(32)
                            && Self::whole_value(left, lookup))
                    && let Some(high_field) = Self::project(
                        high,
                        &TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: high.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        lookup,
                        &context,
                        &mut scope,
                    )
                {
                    current = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: high_field,
                        },
                        evidence: current.evidence.clone(),
                    };
                    count.set(count.get() + 1);
                }

                let next = SemanticExpressionMap::map_statement(&current, &|expression| {
                    let mut sc = Scope {
                        visible: scope.visible.clone(),
                        words: scope.words.clone(),
                        reaching: None,
                        site: scope.site,
                    };
                    Self::rewrite(expression, lookup, &context, &mut sc, &count)
                });
                folded.set(folded.get() + count.get());
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
                let _ = &reaching;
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

        words.borrow_mut().insert_reads(&mut rewritten);
        if folded.get() == 0 {
            RegisterWordFieldFoldingResult { method, folded: 0 }
        } else {
            RegisterWordFieldFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            // 把一颗值自己的字段按原位插回去：结果就是这颗值。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.bfi"
                && !arguments.is_empty()
                && matches!(&arguments[0].ty, TypeConstraint::ManagedValue { .. }) =>
            {
                let whole_key = match &arguments[0].ty {
                    TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                    _ => unreachable!(),
                };
                if let Some(same) = Self::repacked(&expression, &whole_key, lookup, scope) {
                    folded.set(folded.get() + 1);
                    return same;
                }
            }
            SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "&" => {
                if let Some(whole) = Self::whole_masked(&expression, lookup) {
                    folded.set(folded.get() + 1);
                    return whole;
                }
                if let Some(masked) = Self::masked_field(&expression, lookup, context, scope, false)
                {
                    folded.set(folded.get() + 1);
                    return masked;
                }
                if let Some(flag) = Self::boolean_bit(&expression, lookup, context, scope) {
                    folded.set(folded.get() + 1);
                    return flag;
                }
            }
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "==" | "!=") =>
            {
                if let Some(tested) = Self::bit_test(&expression, lookup, context, scope) {
                    folded.set(folded.get() + 1);
                    return tested;
                }
                if let Some(split) = Self::mask_compare(&expression, lookup, context, scope) {
                    folded.set(folded.get() + 1);
                    return split;
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast"
                && arguments.len() == 1
                && matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width <= 32) =>
            {
                let whole = Arc::new(arguments[0].clone());
                if Self::whole_value(&whole, lookup)
                    && let Some(narrowed_field) =
                        Self::project(&whole, &expression.ty, lookup, context, scope)
                {
                    folded.set(folded.get() + 1);
                    return narrowed_field;
                }
            }
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), ">>" | ">>u")
                    && matches!(
                        &expression.ty,
                        TypeConstraint::Integer { width: 32 | 64, .. }
                    ) =>
            {
                if let Some(shifted) = Self::shifted_field(&expression, lookup, context, scope) {
                    folded.set(folded.get() + 1);
                    return shifted;
                }
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "truncate" | "cast" | "int_convert" | "uint_convert"
            ) && matches!(&expression.ty, TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32)) =>
            {
                let _ = operand;
                // 截断到窄整数：按目标读首个寄存器字里目标宽度的字段。
                if matches!(&expression.ty, TypeConstraint::Integer { width: target_width, .. } if matches!(target_width, 8 | 16 | 32))
                    && let Some(narrowed) =
                        Self::project(operand, &expression.ty, lookup, context, scope)
                    && !matches!(&narrowed.kind, SemanticExpressionKind::Field { key, .. } if key.name.as_ref() == "value__")
                {
                    folded.set(folded.get() + 1);
                    return narrowed;
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.sbfx" | "arm64.ubfx") && arguments.len() == 3 => {
                if let Some(extracted) = Self::extracted_field(
                    &expression,
                    &Arc::new(arguments[0].clone()),
                    &Arc::new(arguments[1].clone()),
                    &Arc::new(arguments[2].clone()),
                    lookup,
                    context,
                    scope,
                ) {
                    folded.set(folded.get() + 1);
                    return extracted;
                }
            }
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(&expression.ty, TypeConstraint::Integer { .. })
                    && Self::is_integer_operator(operator) =>
            {
                if let Some(unwrapped) = Self::unwrapped(&expression, lookup) {
                    folded.set(folded.get() + 1);
                    return unwrapped;
                }
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "~" => {
                let wrapped = Self::wrapped_field(operand, lookup)
                    .or_else(|| Self::first_word_field(operand, lookup));
                if let Some(wrapped) = wrapped {
                    folded.set(folded.get() + 1);
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: wrapped.clone(),
                        },
                        ty: wrapped.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "float_convert" =>
            {
                if let Some(leading) = Self::leading_integer_field(operand, lookup) {
                    folded.set(folded.get() + 1);
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: leading,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }
            SemanticExpressionKind::NewObject { .. } => {
                let SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    members,
                    ..
                } = &expression.kind
                else {
                    unreachable!()
                };
                // HFA 分量构造：每个实参都是同型浮点分量，读成这个宽度。
                if let Some(element) = Self::homogeneous_element(&expression, lookup) {
                    let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                    let mut changed = false;
                    for (index, argument) in arguments.iter().enumerate() {
                        if let Some(field) = Self::project(
                            &Arc::new(argument.clone()),
                            &element,
                            lookup,
                            context,
                            scope,
                        ) {
                            new_arguments[index] = (*field).clone();
                            folded.set(folded.get() + 1);
                            changed = true;
                        }
                    }
                    if changed {
                        let mut kind = expression.kind.clone();
                        if let SemanticExpressionKind::NewObject {
                            arguments: args, ..
                        } = &mut kind
                        {
                            *args = Arc::from(new_arguments);
                        }
                        return Arc::new(SemanticExpression {
                            kind,
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        });
                    }
                }
                // 构造实参按形参读。
                if members.is_empty() && !arguments.is_empty() {
                    let resolved_params: Vec<TypeConstraint> = if parameter_types.is_empty() {
                        match lookup_constructor_params(lookup, &expression) {
                            Some(params) => params,
                            None => Vec::new(),
                        }
                    } else {
                        parameter_types.to_vec()
                    };
                    if !resolved_params.is_empty() {
                        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                        let mut changed = false;
                        for index in 0..arguments.len().min(resolved_params.len()) {
                            if Self::scalar(&resolved_params[index])
                                && !matches!(&arguments[index].ty, TypeConstraint::Float { .. })
                                && let Some(field) = Self::project(
                                    &Arc::new(arguments[index].clone()),
                                    &resolved_params[index],
                                    lookup,
                                    context,
                                    scope,
                                )
                            {
                                new_arguments[index] = (*field).clone();
                                folded.set(folded.get() + 1);
                                changed = true;
                            }
                        }
                        if changed {
                            let mut kind = expression.kind.clone();
                            if let SemanticExpressionKind::NewObject {
                                arguments: args, ..
                            } = &mut kind
                            {
                                *args = Arc::from(new_arguments);
                            }
                            return Arc::new(SemanticExpression {
                                kind,
                                ty: expression.ty.clone(),
                                evidence: expression.evidence.clone(),
                            });
                        }
                    }
                }
            }
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } if !parameter_types.is_empty() => {
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                let mut changed = false;
                for index in 0..arguments.len().min(parameter_types.len()) {
                    let param_type = &parameter_types[index];
                    let field = if Self::scalar(param_type)
                        || (Self::pointer(param_type)
                            && Self::register_word(&Arc::new(arguments[index].clone()), lookup))
                    {
                        Self::project(
                            &Arc::new(arguments[index].clone()),
                            param_type,
                            lookup,
                            context,
                            scope,
                        )
                    } else if matches!(param_type, TypeConstraint::ManagedValue { ty: wanted, .. } if !Self::is_primitive(wanted))
                    {
                        let wanted = match param_type {
                            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                            _ => unreachable!(),
                        };
                        Self::project_value(
                            &Arc::new(arguments[index].clone()),
                            &wanted,
                            lookup,
                            context,
                            scope,
                        )
                    } else {
                        None
                    };
                    if let Some(field) = field {
                        new_arguments[index] = (*field).clone();
                        folded.set(folded.get() + 1);
                        changed = true;
                    }
                }
                if changed {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::Call {
                        arguments: args, ..
                    } = &mut kind
                    {
                        *args = Arc::from(new_arguments);
                    }
                    return Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }
            SemanticExpressionKind::Binary { .. } => {
                let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &expression.kind
                else {
                    unreachable!()
                };
                if (Self::whole_value(left, lookup) || Self::whole_value(right, lookup))
                    && !Self::is_byte_slice(&expression, lookup)
                    && let Some(access) = Self::operand_access(&expression)
                {
                    let new_left = if Self::whole_value(left, lookup) {
                        Self::project_whole(left, &access, lookup, context, scope)
                    } else {
                        None
                    };
                    let new_right = if Self::whole_value(right, lookup) {
                        Self::project_whole(right, &access, lookup, context, scope)
                    } else {
                        None
                    };
                    if new_left.is_some() || new_right.is_some() {
                        folded.set(
                            folded.get()
                                + (if new_left.is_some() { 1 } else { 0 })
                                + (if new_right.is_some() { 1 } else { 0 }),
                        );
                        return Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: operator.clone(),
                                left: new_left.unwrap_or_else(|| left.clone()),
                                right: new_right.unwrap_or_else(|| right.clone()),
                            },
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        });
                    }
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && matches!(&expression.ty, TypeConstraint::Float { .. }) =>
            {
                let part_bits = match &expression.ty {
                    TypeConstraint::Float { width, .. } => *width,
                    _ => unreachable!(),
                };
                let word = Arc::new(arguments[0].clone());
                if let Some(part) = SemanticConstants::try_int64(&arguments[1])
                    && part >= 0
                {
                    let projected = Self::project_wide(
                        &word,
                        part * (part_bits / 8) as i64,
                        &expression.ty,
                        lookup,
                        context,
                        scope,
                    )
                    .or_else(|| {
                        Self::try_slice(&word, &scope.visible, 0).and_then(
                            |(owner, source, start)| {
                                (!Arc::ptr_eq(&source, &word)).then(|| {
                                    Self::project_at(
                                        &source,
                                        &owner,
                                        start + part * (part_bits / 8) as i64,
                                        &expression.ty,
                                        &expression.evidence,
                                        lookup,
                                        context,
                                    )
                                })?
                            },
                        )
                    });
                    if let Some(component) = projected {
                        folded.set(folded.get() + 1);
                        return component;
                    }
                }
            }
            _ => {}
        }
        expression.clone()
    }

    fn project(
        expression: &Arc<SemanticExpression>,
        access: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
    ) -> Option<Arc<SemanticExpression>> {
        Self::project_wide(expression, 0, access, lookup, context, scope).or_else(|| {
            Self::try_slice(expression, &scope.visible, 0).and_then(|(owner, value, offset)| {
                Self::project_at(
                    &value,
                    &owner,
                    offset,
                    access,
                    &expression.evidence,
                    lookup,
                    &context,
                )
            })
        })
    }

    /// 一次 8 字节宽读的寄存器字里、首字段之后的那几个字节读成 `access`。
    fn project_wide(
        expression: &Arc<SemanticExpression>,
        extra: i64,
        access: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
    ) -> Option<Arc<SemanticExpression>> {
        let (word, mut offset) = Self::try_wide_slice(expression, scope, 0)?;
        let width = Self::bytes(access, lookup, None)?;
        offset += extra;
        let first_field_bytes = Self::field_bytes(&word.read.ty, lookup, None)?;
        if offset < word.start + first_field_bytes as i64
            || offset + width as i64 > word.start + REGISTER_BYTES as i64
        {
            return None;
        }
        let resolved = resolve_value_field_shim(
            lookup,
            &context,
            &word.read_receiver(),
            &word.owner,
            offset,
            access,
            &expression.evidence,
        )?;
        let SemanticExpressionKind::Field { .. } = &resolved.kind else {
            return None;
        };
        if Self::field_bytes(&resolved.ty, lookup, None) != Some(width) {
            return None;
        }
        Some(scope.words.borrow_mut().read(&word, &resolved))
    }

    fn masked_field(
        mask_expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
        nullable_members: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &mask_expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        let (sliced, constant, width) = if let Some(right_width) = Self::mask_bytes(right) {
            (left.clone(), right.clone(), right_width)
        } else if let Some(left_width) = Self::mask_bytes(left) {
            (right.clone(), left.clone(), left_width)
        } else {
            return None;
        };
        let field = Self::project(
            &sliced,
            &TypeConstraint::Integer {
                width: width * 8,
                signedness: Signedness::Unsigned,
                evidence: mask_expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            lookup,
            context,
            scope,
        )?;

        // Nullable<T> 的位测试留给结构化阶段：这里先投成私有字段会让那一步认不出来。
        if Self::nullable_member(&field) && !nullable_members {
            if let SemanticExpressionKind::Field {
                receiver: Some(whole),
                ..
            } = &field.kind
                && !SemanticDefinitions::structurally_equal(&sliced, whole)
            {
                let mut kind = mask_expression.kind.clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut kind
                {
                    if Arc::ptr_eq(&constant, right) {
                        *l = whole.clone();
                    } else {
                        *r = whole.clone();
                    }
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: mask_expression.ty.clone(),
                    evidence: mask_expression.evidence.clone(),
                }));
            }
            return None;
        }

        let unsigned_or_bool_or_char = matches!(
            &field.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            } | TypeConstraint::Integer { width: 1, .. }
                | TypeConstraint::Integer {
                    is_character: true,
                    ..
                }
        );
        if !unsigned_or_bool_or_char {
            let mut kind = mask_expression.kind.clone();
            if let SemanticExpressionKind::Binary {
                left: l, right: r, ..
            } = &mut kind
            {
                if Arc::ptr_eq(&sliced, left) {
                    *l = field.clone();
                } else {
                    *r = field.clone();
                }
            }
            return Some(Arc::new(SemanticExpression {
                kind,
                ty: mask_expression.ty.clone(),
                evidence: mask_expression.evidence.clone(),
            }));
        }

        // 掩码本身是 64 位的值而字段只有 32 位：零扩展回原宽。
        if matches!(
            &mask_expression.ty,
            TypeConstraint::Integer { width: 64, .. }
        ) && matches!(&field.ty, TypeConstraint::Integer { width, .. } if *width < 64)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("zero_extend"),
                    operand: field.clone(),
                },
                ty: mask_expression.ty.clone(),
                evidence: mask_expression.evidence.clone(),
            }));
        }
        Some(field)
    }

    /// 只留一段的最低位：那个字节是 bool 字段时读的就是这个 bool。
    fn boolean_bit(
        mask_expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary { left, right, .. } = &mask_expression.kind else {
            return None;
        };
        if SemanticConstants::try_int64(right) != Some(1) {
            return None;
        }
        let projected = Self::project(
            left,
            &TypeConstraint::Integer {
                width: 8,
                signedness: Signedness::Unsigned,
                evidence: mask_expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            lookup,
            context,
            scope,
        )?;
        match &projected.kind {
            SemanticExpressionKind::Field { .. }
                if matches!(&projected.ty, TypeConstraint::Integer { width: 1, .. }) =>
            {
                Some(projected)
            }
            _ => None,
        }
    }

    fn nullable_member(projected: &Arc<SemanticExpression>) -> bool {
        matches!(&projected.kind, SemanticExpressionKind::Field { key, .. } if is_nullable_key(&key.declaring_type))
    }

    /// 位测试 `(v & M) == 0` / `!= 0`：M 的置位都落在寄存器字里同一个整数字段的字节上时，测的是那个字段。
    fn bit_test(
        test_expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &test_expression.kind
        else {
            return None;
        };
        let masked = if SemanticConstants::try_int64(right) == Some(0) {
            Some(left.clone())
        } else if SemanticConstants::try_int64(left) == Some(0) {
            Some(right.clone())
        } else {
            None
        }?;
        let SemanticExpressionKind::Binary {
            operator: and_op,
            left: and_left,
            right: and_right,
        } = &masked.kind
        else {
            return None;
        };
        if and_op.as_ref() != "&" {
            return None;
        }
        let (value, mask_bits) = if let Some(right_mask) = SemanticConstants::try_int64(and_right) {
            (and_left.clone(), right_mask)
        } else if let Some(left_mask) = SemanticConstants::try_int64(and_left) {
            (and_right.clone(), left_mask)
        } else {
            return None;
        };
        if mask_bits == 0 {
            return None;
        }
        let bits = mask_bits as u64;
        let low_byte = bits.trailing_zeros() / 8;
        let high_byte = (63 - bits.leading_zeros()) / 8;
        let span = high_byte - low_byte + 1;

        for width in [1i32, 2, 4, 8] {
            if width < span as i32 {
                continue;
            }
            let min_start = (high_byte as i32 - width + 1).max(0);
            let mut field_byte = low_byte as i32;
            while field_byte >= min_start {
                if field_byte + width <= REGISTER_BYTES {
                    let slice = if field_byte == 0 {
                        value.clone()
                    } else {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from(">>u"),
                                left: value.clone(),
                                right: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::I64(field_byte as i64 * 8),
                                        written_to_register: false,
                                    },
                                    ty: TypeConstraint::Integer {
                                        width: 32,
                                        signedness: Signedness::Signed,
                                        evidence: test_expression.evidence.clone(),
                                        is_character: false,
                                        is_zero_literal: false,
                                    },
                                    evidence: test_expression.evidence.clone(),
                                }),
                            },
                            ty: value.ty.clone(),
                            evidence: value.evidence.clone(),
                        })
                    };
                    if let Some(field) = Self::project(
                        &slice,
                        &TypeConstraint::Integer {
                            width: width * 8,
                            signedness: Signedness::Unsigned,
                            evidence: test_expression.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        lookup,
                        context,
                        scope,
                    ) && matches!(
                        &field.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                    ) && !matches!(&field.kind, SemanticExpressionKind::Field { key, .. } if key.name.as_ref() == "value__")
                        && !(Self::nullable_member(&field)
                            && matches!(&field.kind, SemanticExpressionKind::Field { key, .. } if key.name.as_ref() == "hasValue"))
                    {
                        let field_mask = bits >> (field_byte as u32 * 8);
                        let zero = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(0),
                                written_to_register: false,
                            },
                            ty: field.ty.clone(),
                            evidence: test_expression.evidence.clone(),
                        });
                        if matches!(&field.ty, TypeConstraint::Integer { width: 1, .. }) {
                            // bool 只有 0 / 1：测不到最低位的掩码对它恒为 0，那不是在测它。
                            if field_mask & 1 == 0 {
                                return None;
                            }
                            return Some(Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: operator.clone(),
                                    left: field.clone(),
                                    right: zero,
                                },
                                ty: test_expression.ty.clone(),
                                evidence: test_expression.evidence.clone(),
                            }));
                        }

                        // 单一符号位测试直接写成 `field >= 0` / `field < 0`。
                        if let TypeConstraint::Integer {
                            width: fw,
                            signedness: field_sign,
                            ..
                        } = &field.ty
                            && matches!(fw, 8 | 16 | 32 | 64)
                            && *field_sign != Signedness::Unsigned
                            && field_mask == (1u64 << (fw - 1))
                        {
                            return Some(Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from(if operator.as_ref() == "==" {
                                        ">="
                                    } else {
                                        "<"
                                    }),
                                    left: field.clone(),
                                    right: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Constant {
                                            value: if *fw <= 32 {
                                                ConstValue::I32(0)
                                            } else {
                                                ConstValue::I64(0)
                                            },
                                            written_to_register: false,
                                        },
                                        ty: field.ty.clone(),
                                        evidence: test_expression.evidence.clone(),
                                    }),
                                },
                                ty: test_expression.ty.clone(),
                                evidence: test_expression.evidence.clone(),
                            }));
                        }

                        let full_mask: u64 = if width >= 8 {
                            u64::MAX
                        } else {
                            (1u64 << (width * 8)) - 1
                        };
                        let new_left = if field_mask == full_mask {
                            field.clone()
                        } else {
                            Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from("&"),
                                    left: field.clone(),
                                    right: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Constant {
                                            value: ConstValue::I64(field_mask as i64),
                                            written_to_register: false,
                                        },
                                        ty: field.ty.clone(),
                                        evidence: test_expression.evidence.clone(),
                                    }),
                                },
                                ty: field.ty.clone(),
                                evidence: test_expression.evidence.clone(),
                            })
                        };
                        return Some(Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: operator.clone(),
                                left: new_left,
                                right: zero,
                            },
                            ty: test_expression.ty.clone(),
                            evidence: test_expression.evidence.clone(),
                        }));
                    }
                }
                field_byte -= 1;
            }
        }
        None
    }

    /// 寄存器像上的掩码比较按字段拆开：各字段上 `(f & m_f) == c_f` 同时成立；bool 只有最低位。
    fn mask_compare(
        test_expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left: test_left,
            right: test_right,
        } = &test_expression.kind
        else {
            return None;
        };
        let compared = SemanticConstants::try_int64(test_right)?;
        let SemanticExpressionKind::Binary {
            operator: and_op,
            left: and_left,
            right: and_right,
        } = &test_left.kind
        else {
            return None;
        };
        if and_op.as_ref() != "&" {
            return None;
        }
        let (mut operand, mask_bits) =
            if let Some(right_mask) = SemanticConstants::try_int64(and_right) {
                (and_left.clone(), right_mask)
            } else if let Some(left_mask) = SemanticConstants::try_int64(and_left) {
                (and_right.clone(), left_mask)
            } else {
                return None;
            };
        if mask_bits == 0 {
            return None;
        }
        let mask = mask_bits as u64;
        let mut expected = compared as u64;
        if let SemanticExpressionKind::Unary {
            operator: comp_op,
            operand: complemented,
        } = &operand.kind
            && comp_op.as_ref() == "~"
        {
            if expected != 0 {
                return None;
            }
            operand = complemented.clone();
            expected = mask;
        }
        if (expected & !mask) != 0 || !Self::whole_value(&operand, lookup) {
            return None;
        }

        let evidence = test_expression.evidence.clone();
        let mut conjunction: Option<Arc<SemanticExpression>> = None;
        let mut remaining = mask;
        while remaining != 0 {
            let start = remaining.trailing_zeros() / 8;
            let mut term: Option<Arc<SemanticExpression>> = None;
            let mut covered: u64 = 0;
            for width in [1i32, 2, 4, 8] {
                if (start as i32) + width > REGISTER_BYTES {
                    break;
                }
                let slice = if start == 0 {
                    operand.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from(">>u"),
                            left: operand.clone(),
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(start as i64 * 8),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 32,
                                    signedness: Signedness::Signed,
                                    evidence: evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: evidence.clone(),
                            }),
                        },
                        ty: operand.ty.clone(),
                        evidence: operand.evidence.clone(),
                    })
                };
                let Some(field) = Self::project(
                    &slice,
                    &TypeConstraint::Integer {
                        width: width * 8,
                        signedness: Signedness::Unsigned,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    lookup,
                    context,
                    scope,
                ) else {
                    continue;
                };
                if !matches!(
                    &field.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                ) || matches!(&field.kind, SemanticExpressionKind::Field { key, .. } if key.name.as_ref() == "value__")
                    || Self::nullable_member(&field)
                {
                    continue;
                }

                let width_mask: u64 = if width == REGISTER_BYTES {
                    u64::MAX
                } else {
                    (1u64 << (width * 8)) - 1
                };
                let field_mask = (remaining >> (start * 8)) & width_mask;
                let field_value = (expected >> (start * 8)) & width_mask;
                covered = width_mask << (start * 8);
                term = Some(
                    if matches!(&field.ty, TypeConstraint::Integer { width: 1, .. }) {
                        // bool 只有 0 / 1：测的必须正好是最低位。
                        if field_mask != 1 {
                            return None;
                        }
                        if field_value == 1 {
                            field.clone()
                        } else {
                            Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Unary {
                                    operator: Arc::from("!"),
                                    operand: field.clone(),
                                },
                                ty: test_expression.ty.clone(),
                                evidence: evidence.clone(),
                            })
                        }
                    } else {
                        let tested = if field_mask == width_mask {
                            field.clone()
                        } else {
                            Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from("&"),
                                    left: field.clone(),
                                    right: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Constant {
                                            value: ConstValue::I64(field_mask as i64),
                                            written_to_register: false,
                                        },
                                        ty: field.ty.clone(),
                                        evidence: evidence.clone(),
                                    }),
                                },
                                ty: field.ty.clone(),
                                evidence: evidence.clone(),
                            })
                        };
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from("=="),
                                left: tested,
                                right: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::I64(field_value as i64),
                                        written_to_register: false,
                                    },
                                    ty: field.ty.clone(),
                                    evidence: evidence.clone(),
                                }),
                            },
                            ty: test_expression.ty.clone(),
                            evidence: evidence.clone(),
                        })
                    },
                );
                break;
            }

            let term = term?;
            remaining &= !covered;
            conjunction = Some(match conjunction {
                None => term,
                Some(prev) => Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("&&"),
                        left: prev,
                        right: term,
                    },
                    ty: test_expression.ty.clone(),
                    evidence: evidence.clone(),
                }),
            });
        }

        conjunction.map(|conjunction| {
            if operator.as_ref() == "==" {
                conjunction
            } else {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("!"),
                        operand: conjunction,
                    },
                    ty: test_expression.ty.clone(),
                    evidence: evidence.clone(),
                })
            }
        })
    }

    fn is_boolean(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean")
    }

    /// 打包值按 W 位整字节右移：结果就是从第 s/8 字节起到这 W 位视图顶端的那几个字节。
    fn shifted_field(
        shift: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &shift.kind
        else {
            return None;
        };
        let mut view = match &shift.ty {
            TypeConstraint::Integer { width, .. } => *width,
            _ => return None,
        };
        let mut bits = SemanticConstants::try_int64(right)?;
        if bits <= 0 || bits >= view as i64 || bits % 8 != 0 {
            return None;
        }

        // 先左移再右移（sbfx 的展开）：视图从顶上收窄、右移量扣掉左移量。
        let mut source = left.clone();
        if let SemanticExpressionKind::Binary {
            operator: left_op,
            left: raised,
            right: raise,
        } = &source.kind
            && left_op.as_ref() == "<<"
            && let Some(up) = SemanticConstants::try_int64(raise)
            && up > 0
            && up <= bits
            && up % 8 == 0
        {
            view -= up as i32;
            bits -= up;
            source = Self::unmasked(raised, lookup, scope).unwrap_or_else(|| raised.clone());
        }

        let (owner, value, offset) = Self::try_slice(&source, &scope.visible, 0)?;
        if offset % REGISTER_BYTES as i64 + (view / 8) as i64 > REGISTER_BYTES as i64 {
            return None;
        }

        let signedness = if operator.as_ref() == ">>" {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        };
        let access = TypeConstraint::Integer {
            width: view - bits as i32,
            signedness,
            evidence: shift.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let field = Self::project_at(
            &value,
            &owner,
            offset + bits / 8,
            &access,
            &shift.evidence,
            lookup,
            context,
        )?;
        let SemanticExpressionKind::Field { .. } = &field.kind else {
            return None;
        };
        let field_ty = &field.ty;
        let TypeConstraint::Integer {
            width: field_width,
            signedness: field_sign,
            is_character: field_char,
            ..
        } = field_ty
        else {
            return None;
        };
        if *field_width <= 1 || *field_char {
            return None;
        }
        if *field_sign == signedness {
            return Some(field);
        }

        // 移位把那个字段的位原样搬到底，上面补的是 0 或符号位：符号不一致时写明这次扩展。
        if *field_width != view - bits as i32
            || !matches!(field_sign, Signedness::Signed | Signedness::Unsigned)
        {
            return None;
        }
        let reinterpreted = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: field.clone(),
            },
            ty: TypeConstraint::Integer {
                width: *field_width,
                signedness,
                evidence: shift.evidence.clone(),
                is_character: *field_char,
                is_zero_literal: false,
            },
            evidence: shift.evidence.clone(),
        });
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from(if signedness == Signedness::Unsigned {
                    "zero_extend"
                } else {
                    "sign_extend"
                }),
                operand: reinterpreted,
            },
            ty: shift.ty.clone(),
            evidence: shift.evidence.clone(),
        }))
    }

    /// 位域取出 `sbfx / ubfx(v, lsb, w)`：从第 lsb/8 字节起 w 位，宿主里那几个字节正好是一个同符号整数字段时就是它。
    fn extracted_field(
        _extract: &Arc<SemanticExpression>,
        packed: &Arc<SemanticExpression>,
        lsb_argument: &Arc<SemanticExpression>,
        width_argument: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
    ) -> Option<Arc<SemanticExpression>> {
        let lsb = SemanticConstants::try_int64(lsb_argument)?;
        let width = SemanticConstants::try_int64(width_argument)?;
        if lsb < 0 || lsb % 8 != 0 || width < 8 || width % 8 != 0 {
            return None;
        }
        let unmasked = Self::unmasked(packed, lookup, scope).unwrap_or_else(|| packed.clone());
        let (owner, value, offset) = Self::try_slice(&unmasked, &scope.visible, 0)?;
        if offset % REGISTER_BYTES as i64 + (lsb + width) / 8 > REGISTER_BYTES as i64 {
            return None;
        }
        let signedness = if matches!(&_extract.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "arm64.sbfx")
        {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        };
        let access = TypeConstraint::Integer {
            width: width as i32,
            signedness,
            evidence: _extract.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let field = Self::project_at(
            &value,
            &owner,
            offset + lsb / 8,
            &access,
            &_extract.evidence,
            lookup,
            context,
        )?;
        match &field.ty {
            TypeConstraint::Integer {
                width: field_width,
                signedness: field_sign,
                is_character: false,
                ..
            } if *field_width > 1 && *field_sign == signedness => Some(field),
            _ => None,
        }
    }

    /// 小值类型实参是另一颗打包值里的一段：按字节偏移找宿主里类型正是形参类型的字段。
    fn project_value(
        argument: &Arc<SemanticExpression>,
        wanted: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        _context: &TypeKey,
        scope: &mut Scope,
    ) -> Option<Arc<SemanticExpression>> {
        // 自己的字段按原位插回自己，拼完还是 v。
        if let Some(whole) = Self::repacked(argument, wanted, lookup, scope) {
            return Some(whole);
        }
        let width = lookup.unboxed_instance_size(wanted, None)?;
        if width <= 0 || width > REGISTER_BYTES {
            return None;
        }

        let mut sliced = argument.clone();
        for _depth in 0..4 {
            if matches!(&sliced.kind, SemanticExpressionKind::Local { .. })
                && !matches!(&sliced.ty, TypeConstraint::ManagedValue { .. })
                && let SemanticExpressionKind::Local { id, .. } = &sliced.kind
                && let Some(defined) = scope.visible.get(id)
            {
                sliced = defined.clone();
                continue;
            }
            break;
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &sliced.kind
            && operator.as_ref() == "&"
        {
            if Self::mask_bytes(right) == Some(width) {
                sliced = left.clone();
            } else if Self::mask_bytes(left) == Some(width) {
                sliced = right.clone();
            }
        }

        let (owner, mut value, offset) = Self::try_slice(&sliced, &scope.visible, 0)?;
        if TypeKey::same_definition(&owner, wanted) {
            return None;
        }
        if offset % REGISTER_BYTES as i64 + width as i64 > REGISTER_BYTES as i64 {
            return None;
        }
        let size = lookup.unboxed_instance_size(&owner, None)?;
        if size <= 0 || size > 2 * REGISTER_BYTES || offset + width as i64 > size as i64 {
            return None;
        }

        // 按定义比：字段声明的是 Range<T>，形参是代换过的那个实例，同一个定义就是同一种布局。
        let mut host = owner.clone();
        let mut at = offset;
        for _depth in 0..4 {
            let binding = lookup.find_instance_field(&host, at, None)?;
            let TypeConstraint::ManagedValue { ty: inner, .. } = &binding.ty else {
                return None;
            };
            value = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: binding.key.clone(),
                    receiver: Some(value.clone()),
                    is_static: false,
                },
                ty: binding.ty.clone(),
                evidence: argument.evidence.clone(),
            });
            if TypeKey::same_definition(inner, wanted) {
                return Some(value);
            }
            host = inner.clone();
            at = 0;
        }
        None
    }

    /// 与上盖住整颗值体积的低位掩码：被掩的是一整颗不超过一个寄存器字的结构体时给出它本身。
    fn whole_masked(
        mask_expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary { left, right, .. } = &mask_expression.kind else {
            return None;
        };
        let (value, bytes) = if let Some(right_bytes) = Self::low_bytes(right) {
            (left.clone(), right_bytes)
        } else if let Some(left_bytes) = Self::low_bytes(left) {
            (right.clone(), left_bytes)
        } else {
            return None;
        };
        let whole_ok = Self::whole_value(&value, lookup)
            || (matches!(&value.kind, SemanticExpressionKind::Call { .. })
                && matches!(&value.ty, TypeConstraint::ManagedValue { ty: produced, .. }
                    if !Self::is_primitive(produced) && !Self::is_its_only_field(produced, lookup)));
        if !whole_ok {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: key, .. } = &value.ty else {
            return None;
        };
        let size = lookup.unboxed_instance_size(key, None)?;
        if size <= 0 || size > REGISTER_BYTES || bytes < size {
            return None;
        }
        Some(value)
    }

    /// 整颗值按体积掩过（经局部也看进去）：掩码对它是恒等，给出那颗值。
    fn unmasked(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        scope: &Scope,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = expression.clone();
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(defined) = scope.visible.get(id)
            {
                current = defined.clone();
                continue;
            }
            break;
        }
        if matches!(&current.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "&")
        {
            Self::whole_masked(&current, lookup)
        } else {
            None
        }
    }

    /// 低 n 字节全 1 的掩码（n = 1..8）给出 n。
    fn low_bytes(expression: &Arc<SemanticExpression>) -> Option<i32> {
        let bits = SemanticConstants::try_int64(expression)? as u64;
        for bytes in 1..=REGISTER_BYTES {
            let expected = if bytes == REGISTER_BYTES {
                u64::MAX
            } else {
                (1u64 << (bytes * 8)) - 1
            };
            if bits == expected {
                return Some(bytes);
            }
        }
        None
    }

    /// 寄存器像里把一颗值自己的字段按原位插回去，结果就是 v。
    fn repacked(
        expression: &Arc<SemanticExpression>,
        wanted: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        scope: &Scope,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = Self::through(expression, scope);
        let mut masked: Option<i32> = None;
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && operator.as_ref() == "&"
        {
            if let Some(right_bytes) = Self::low_bytes(right) {
                masked = Some(right_bytes);
                current = Self::through(left, scope);
            } else if let Some(left_bytes) = Self::low_bytes(left) {
                masked = Some(left_bytes);
                current = Self::through(right, scope);
            }
        }

        // 由外向内剥插入，每层插回的都是同一颗值 v 的字段。
        let mut inserted: Vec<(i64, i64, Arc<SemanticExpression>, Arc<SemanticExpression>)> =
            Vec::new();
        for _depth in 0..8 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            else {
                break;
            };
            if name.as_ref() != "arm64.bfi" || arguments.len() != 4 {
                break;
            }
            let Some(low) = SemanticConstants::try_int64(&arguments[2]) else {
                return None;
            };
            if low % 8 != 0 {
                return None;
            }
            let Some(bits) = SemanticConstants::try_int64(&arguments[3]) else {
                return None;
            };
            let piece = Self::through(&Arc::new(arguments[1].clone()), scope);
            let SemanticExpressionKind::Field {
                receiver: Some(source),
                ..
            } = &piece.kind
            else {
                break;
            };
            inserted.push((low, bits, piece.clone(), Self::through(source, scope)));
            current = Self::through(&Arc::new(arguments[0].clone()), scope);
        }

        // 底座是 v 开头的那个字段时，同样是在拼 v，只是没插回的字段成了 0。
        let mut leading: Option<String> = None;
        if !inserted.is_empty()
            && let SemanticExpressionKind::Field {
                key: head_key,
                receiver: Some(owner),
                is_static: false,
            } = &current.kind
            && Self::same_value(
                &inserted.last().expect("non-empty").3,
                &Self::through(owner, scope),
                scope,
            )
        {
            leading = Some(head_key.name.to_string());
            current = Self::through(owner, scope);
        }

        if inserted.is_empty()
            || inserted
                .iter()
                .any(|(_, _, _, source)| !Self::same_value(source, &current, scope))
            || !matches!(
                &current.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
            )
        {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: key, .. } = &current.ty else {
            return None;
        };
        if !TypeKey::same_definition(key, wanted) {
            return None;
        }
        let size = lookup.unboxed_instance_size(key, None)?;
        if size <= 0 || size > REGISTER_BYTES {
            return None;
        }
        if let Some(kept) = masked
            && kept < size
        {
            return None;
        }

        let fields = lookup.complete_unboxed_instance_fields(key, None);
        if let Some(leading_name) = &leading {
            let Some(fields) = &fields else {
                return None;
            };
            let Some(first) = lookup.find_instance_field(key, 0, None) else {
                return None;
            };
            if first.key.name.as_ref() != leading_name.as_str() {
                return None;
            }
            if fields.iter().any(|other| {
                other.1.key.name.as_ref() != leading_name.as_str()
                    && !inserted.iter().any(|(_, _, field_expr, _)| {
                        matches!(&field_expr.kind, SemanticExpressionKind::Field { key: fk, .. } if fk.name == other.1.key.name)
                    })
            }) {
                return None;
            }
        }

        // 插回的每一段都是这颗值自己在那个位移上的字段，宽度盖住字段、不出寄存器字。
        for index in 0..inserted.len() {
            let (low, bits, field_expr, _) = &inserted[index];
            let SemanticExpressionKind::Field { key: field_key, .. } = &field_expr.kind else {
                return None;
            };
            let Some(binding) = lookup.find_instance_field(key, low / 8, None) else {
                return None;
            };
            if binding.key.name != field_key.name {
                return None;
            }
            let Some(field_bytes) = Self::field_bytes(&binding.ty, lookup, None) else {
                return None;
            };
            if *bits < field_bytes as i64 * 8 || low + bits > 8 * REGISTER_BYTES as i64 {
                return None;
            }
            if let Some(fields) = &fields {
                let outer_names: HashSet<String> = inserted[..index]
                    .iter()
                    .filter_map(|(_, _, outer_field, _)| match &outer_field.kind {
                        SemanticExpressionKind::Field { key, .. } => Some(key.name.to_string()),
                        _ => None,
                    })
                    .collect();
                if fields.iter().any(|other| {
                    other.0 as i64 * 8 > *low
                        && other.0 as i64 * 8 < low + bits
                        && other.1.key.name != field_key.name
                        && !outer_names.contains(other.1.key.name.as_ref())
                }) {
                    return None;
                }
            }
        }

        Some(current)
    }

    fn same_value(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        scope: &Scope,
    ) -> bool {
        if Arc::ptr_eq(left, right) {
            return true;
        }
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: Some(owner_a),
                    is_static: false,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: Some(owner_b),
                    is_static: false,
                },
            ) => {
                ka.name == kb.name
                    && Self::same_value(
                        &Self::through(owner_a, scope),
                        &Self::through(owner_b, scope),
                        scope,
                    )
            }
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    fn through(expression: &Arc<SemanticExpression>, scope: &Scope) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _hop in 0..4 {
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(operator.as_ref(), "zero_extend" | "cast" | "truncate")
            {
                current = operand.clone();
                continue;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                let defined = scope.visible.get(id).cloned().or_else(|| {
                    scope
                        .reaching
                        .as_ref()
                        .and_then(|reaching| reaching.try_resolve(*id, scope.site))
                });
                if let Some(defined) = defined
                    && (!matches!(&current.ty, TypeConstraint::ManagedValue { .. })
                        || matches!(&defined.kind, SemanticExpressionKind::Local { .. }))
                {
                    current = defined;
                    continue;
                }
            }
            break;
        }
        current
    }

    fn mask_bytes(expression: &Arc<SemanticExpression>) -> Option<i32> {
        match SemanticConstants::try_int64(expression) {
            Some(0xFF) => Some(1),
            Some(0xFFFF) => Some(2),
            Some(0xFFFF_FFFF) => Some(4),
            _ => None,
        }
    }

    fn is_integer_operator(op: &str) -> bool {
        matches!(
            op,
            "+" | "-"
                | "*"
                | "&"
                | "|"
                | "^"
                | "<<"
                | ">>"
                | ">>u"
                | "=="
                | "!="
                | "<"
                | "<="
                | ">"
                | ">="
        )
    }

    fn unwrapped(
        binary: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        let new_left = Self::wrapped_field(left, lookup);
        let new_right = Self::wrapped_field(right, lookup);
        if new_left.is_none() && new_right.is_none() {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: new_left.unwrap_or_else(|| left.clone()),
                right: new_right.unwrap_or_else(|| right.clone()),
            },
            ty: binary.ty.clone(),
            evidence: binary.evidence.clone(),
        }))
    }

    /// 整颗值类型开头那个 4 / 8 字节的整数字段：把整颗值当整数读时，寄存器的低位就是它。
    fn leading_integer_field(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(
            &expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &expression.ty else {
            return None;
        };
        if Self::is_primitive(owner)
            || !lookup
                .unboxed_instance_size(owner, None)
                .is_some_and(|size| size > 0 && size <= 2 * REGISTER_BYTES)
        {
            return None;
        }
        let field = lookup.find_instance_field(owner, 0, None)?;
        if !matches!(&field.ty, TypeConstraint::Integer { width: 32 | 64, .. })
            || field.key.name.as_ref() == "value__"
        {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(expression.clone()),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    /// 通用寄存器里装着的小值类型整颗当整数运算的操作数：这 8 个字节正好是一个 8 字节整数字段时就是它。
    fn first_word_field(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(
            &expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &expression.ty else {
            return None;
        };
        if Self::is_primitive(owner)
            || !lookup
                .unboxed_instance_size(owner, None)
                .is_some_and(|size| size > REGISTER_BYTES && size <= 2 * REGISTER_BYTES)
        {
            return None;
        }
        let field = lookup.find_instance_field(owner, 0, None)?;
        if !matches!(&field.ty, TypeConstraint::Integer { width: 64, .. })
            || field.key.name.as_ref() == "value__"
        {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(expression.clone()),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    /// 只有一个整数实例字段、体积正好是它的值类型（不是枚举）：整颗值就是那个字段。
    fn wrapped_field(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(
            &expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
        ) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &expression.ty else {
            return None;
        };
        if Self::is_primitive(owner) {
            return None;
        }
        let size = lookup.unboxed_instance_size(owner, None)?;
        let field = lookup.find_instance_field(owner, 0, None)?;
        let TypeConstraint::Integer { width, .. } = &field.ty else {
            return None;
        };
        if *width <= 1 || field.key.name.as_ref() == "value__" || (width + 7) / 8 != size {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(expression.clone()),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    /// 整颗值的首 lane。结构体不能含有自己类型的字段：按外层结构体定型的字段读不是一整颗值。
    fn project_whole(
        operand: &Arc<SemanticExpression>,
        access: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        scope: &mut Scope,
    ) -> Option<Arc<SemanticExpression>> {
        let projected = Self::project(operand, access, lookup, context, scope)?;
        if let SemanticExpressionKind::Field { key, .. } = &operand.kind
            && let TypeConstraint::ManagedValue { ty: whole, .. } = &operand.ty
            && Self::declared_in(key, whole, lookup)
        {
            return match &projected.kind {
                SemanticExpressionKind::Field { key: first, .. }
                    if FieldKey::same_definition(first, key) =>
                {
                    Some(Arc::new(SemanticExpression {
                        kind: operand.kind.clone(),
                        ty: projected.ty.clone(),
                        evidence: operand.evidence.clone(),
                    }))
                }
                _ => None,
            };
        }
        Some(projected)
    }

    /// T 的布局里有这个字段：按 T 定型的这次读其实只读了 T 的一个字段。
    fn declared_in(key: &FieldKey, whole: &TypeKey, lookup: &dyn IInstanceFieldLookup) -> bool {
        let Some(size) = lookup.unboxed_instance_size(whole, None) else {
            return false;
        };
        if size <= 0 || size > 2 * REGISTER_BYTES {
            return false;
        }
        (0..size).any(|offset| {
            lookup
                .find_instance_field(whole, offset as i64, None)
                .is_some_and(|found| FieldKey::same_definition(&found.key, key))
        })
    }

    fn project_at(
        value: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let width = Self::bytes(access, lookup, None)?;
        if offset % REGISTER_BYTES as i64 + width as i64 > REGISTER_BYTES as i64 {
            return None;
        }
        if matches!(access, TypeConstraint::ManagedValue { ty: wanted, .. } if TypeKey::same_definition(wanted, owner))
        {
            return None;
        }
        let size = lookup.unboxed_instance_size(owner, None)?;
        if size <= 0 || size > 2 * REGISTER_BYTES || offset + width as i64 > size as i64 {
            return None;
        }
        let resolved =
            resolve_value_field_shim(lookup, &context, value, owner, offset, access, evidence)?;
        match &resolved.kind {
            SemanticExpressionKind::Field { .. }
                if Self::field_bytes(&resolved.ty, lookup, None) == Some(width) =>
            {
                Some(resolved)
            }
            _ => None,
        }
    }

    /// 分量构造的元素类型：值类型的全部实例字段都是同一种浮点、个数与实参个数相同时，就是 HFA 的打包构造。
    fn homogeneous_element(
        created: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<TypeConstraint> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &created.kind
        else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        // NOTE(port): C# 用 IValueTypePartLookup.FindInstanceFieldByLayoutIndex；Rust 侧
        // apply 签名只有 &dyn IInstanceFieldLookup，按 value_type_instance_fields 的
        // 布局顺序近似（布局顺序即声明顺序排列时等价）。
        let fields = lookup.value_type_instance_fields(object_type, None)?;
        if fields.len() != arguments.len() {
            return None;
        }
        let mut element: Option<TypeConstraint> = None;
        for field in fields.iter() {
            let TypeConstraint::Float { .. } = &field.ty else {
                return None;
            };
            if let Some(existing) = &element
                && let (
                    TypeConstraint::Float {
                        width: existing_width,
                        ..
                    },
                    TypeConstraint::Float { width, .. },
                ) = (existing, &field.ty)
                && existing_width != width
            {
                return None;
            }
            element.get_or_insert_with(|| field.ty.clone());
        }
        element
    }

    fn field_bytes(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        _context: Option<&TypeKey>,
    ) -> Option<i32> {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty
            && let Some(field) = lookup.find_instance_field(key, 0, None)
            && field.key.name.as_ref() == "value__"
        {
            Self::bytes(&field.ty, lookup, None)
        } else {
            Self::bytes(ty, lookup, None)
        }
    }

    /// 寄存器字的一段：整颗值、显式第 k 字、对它们按整字节右移、截断。v 必须是非基元的值类型。
    fn try_slice(
        expression: &Arc<SemanticExpression>,
        visible: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<(TypeKey, Arc<SemanticExpression>, i64)> {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
                if matches!(&expression.ty, TypeConstraint::ManagedValue { ty: key, .. } if !Self::is_primitive(key)) =>
            {
                let TypeConstraint::ManagedValue { ty: key, .. } = &expression.ty else {
                    unreachable!()
                };
                Some((key.clone(), expression.clone(), 0))
            }
            SemanticExpressionKind::Local { id, .. } => {
                // 调用返回的小值类型装在寄存器里：局部按寄存器宽度定成了整数，按返回类型看这个局部。
                if let Some(produced) = visible.get(id)
                    && matches!(&produced.kind, SemanticExpressionKind::Call { .. })
                    && matches!(&produced.ty, TypeConstraint::ManagedValue { ty: returned, .. } if !Self::is_primitive(returned))
                {
                    let TypeConstraint::ManagedValue { ty: returned, .. } = &produced.ty else {
                        unreachable!()
                    };
                    let mut local = (**expression).clone();
                    local.ty = produced.ty.clone();
                    return Some((returned.clone(), Arc::new(local), 0));
                }
                if depth < 4
                    && let Some(definition) = visible.get(id)
                {
                    return Self::try_slice(definition, visible, depth + 1);
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && matches!(&arguments[0].ty, TypeConstraint::Integer { .. })
                && SemanticConstants::try_int64(&arguments[1]) == Some(0) =>
            {
                Self::try_slice(&Arc::new(arguments[0].clone()), visible, depth)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == LOAD
                && arguments.len() == 2
                && matches!(&arguments[0].ty, TypeConstraint::ManagedValue { ty: lane_owner, .. } if !Self::is_primitive(lane_owner))
                && matches!(
                    SemanticConstants::try_int64(&arguments[1]),
                    Some(0) | Some(1)
                ) =>
            {
                let lane = SemanticConstants::try_int64(&arguments[1]).unwrap_or(0);
                let TypeConstraint::ManagedValue { ty: lane_owner, .. } = &arguments[0].ty else {
                    unreachable!()
                };
                Some((
                    lane_owner.clone(),
                    Arc::new(arguments[0].clone()),
                    lane * REGISTER_BYTES as i64,
                ))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if name.as_ref() == "load.compound_part"
                && *access_width == REGISTER_BYTES
                && arguments.len() == 2
                && matches!(&arguments[0].ty, TypeConstraint::ManagedValue { ty: pair_owner, .. } if !Self::is_primitive(pair_owner))
                && matches!(
                    SemanticConstants::try_int64(&arguments[1]),
                    Some(0) | Some(1)
                ) =>
            {
                let word = SemanticConstants::try_int64(&arguments[1]).unwrap_or(0);
                let TypeConstraint::ManagedValue { ty: pair_owner, .. } = &arguments[0].ty else {
                    unreachable!()
                };
                Some((
                    pair_owner.clone(),
                    Arc::new(arguments[0].clone()),
                    word * REGISTER_BYTES as i64,
                ))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && (*access_width == REGISTER_BYTES
                    || matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. }))
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
                && matches!(
                    SemanticConstants::try_int64(&arguments[1]),
                    Some(0) | Some(1)
                )
                && {
                    let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
                        unreachable!()
                    };
                    visible.get(id).is_some_and(|definition| {
                            matches!(&definition.ty, TypeConstraint::ManagedValue { ty: defined_owner, .. } if !Self::is_primitive(defined_owner))
                        })
                } =>
            {
                let defined_word = SemanticConstants::try_int64(&arguments[1]).unwrap_or(0);
                let pair_local = &arguments[0];
                let SemanticExpressionKind::Local { id, .. } = &pair_local.kind else {
                    unreachable!()
                };
                let definition = visible.get(id).expect("checked above");
                let TypeConstraint::ManagedValue {
                    ty: defined_owner, ..
                } = &definition.ty
                else {
                    unreachable!()
                };
                let mut local = (*pair_local).clone();
                local.ty = definition.ty.clone();
                Some((
                    defined_owner.clone(),
                    Arc::new(local),
                    defined_word * REGISTER_BYTES as i64,
                ))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), ">>u" | ">>")
                && SemanticConstants::try_int64(right)
                    .is_some_and(|bits| bits > 0 && bits < 64 && bits % 8 == 0) =>
            {
                let bits = SemanticConstants::try_int64(right).unwrap_or(0);
                Self::try_slice(left, visible, depth)
                    .map(|(owner, value, offset)| (owner, value, offset + bits / 8))
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "truncate" | "zero_extend") =>
            {
                Self::try_slice(operand, visible, depth)
            }
            _ => None,
        }
    }

    /// 寄存器字的一段，寄存器字是一次 8 字节宽读：读本身、装着它的局部，对它们按整字节右移、截断 / 零扩展、fmov。
    fn try_wide_slice(
        expression: &Arc<SemanticExpression>,
        scope: &Scope,
        depth: i32,
    ) -> Option<(WideWord, i64)> {
        match &expression.kind {
            // 读就在这个表达式里：相邻字段就地读。
            SemanticExpressionKind::Field { .. } if depth == 0 => {
                let word = scope.words.borrow().of_field(expression)?;
                h_subst_word_local_none(&word);
                Some((word.clone(), word.start))
            }
            SemanticExpressionKind::Local { .. } => {
                if let Some(word) = scope.words.borrow().of_local(expression) {
                    return Some((word.clone(), word.start));
                }
                if depth < 4
                    && let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && let Some(definition) = scope.visible.get(id)
                {
                    return Self::try_wide_slice(definition, scope, depth + 1);
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && matches!(&arguments[0].ty, TypeConstraint::Integer { .. })
                && SemanticConstants::try_int64(&arguments[1]) == Some(0) =>
            {
                Self::try_wide_slice(&Arc::new(arguments[0].clone()), scope, depth)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), ">>u" | ">>")
                && SemanticConstants::try_int64(right)
                    .is_some_and(|bits| bits > 0 && bits < 64 && bits % 8 == 0) =>
            {
                let bits = SemanticConstants::try_int64(right).unwrap_or(0);
                Self::try_wide_slice(left, scope, depth)
                    .map(|(word, offset)| (word, offset + bits / 8))
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "truncate" | "zero_extend") =>
            {
                Self::try_wide_slice(operand, scope, depth)
            }
            _ => None,
        }
    }

    /// 每处读都是「与低位全 1 的掩码按位与」的局部：读到的只有低 k 字节。
    fn masked_use_bytes(method: &SemanticMethod) -> HashMap<i32, i32> {
        let mut widths: HashMap<i32, i32> = HashMap::new();
        let mut masked: HashMap<i32, i32> = HashMap::new();
        let mut reads: HashMap<i32, i32> = HashMap::new();
        fn note(map: &mut HashMap<i32, i32>, id: i32) {
            *map.entry(id).or_insert(0) += 1;
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let nodes: Vec<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        SemanticExpressionWalk::all(Some(value))
                    }
                    _ => SemanticExpressionWalk::all_statement(statement),
                };
                for node in &nodes {
                    match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => note(&mut reads, *id),
                        SemanticExpressionKind::Binary {
                            operator,
                            left,
                            right,
                        } if operator.as_ref() == "&" => {
                            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                                && let Some(left_bytes) = Self::mask_bytes(right)
                            {
                                note(&mut masked, *id);
                                let entry = widths.entry(*id).or_insert(left_bytes);
                                *entry = (*entry).max(left_bytes);
                            } else if let SemanticExpressionKind::Local { id, .. } = &right.kind
                                && let Some(right_bytes) = Self::mask_bytes(left)
                            {
                                note(&mut masked, *id);
                                let entry = widths.entry(*id).or_insert(right_bytes);
                                *entry = (*entry).max(right_bytes);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        widths
            .into_iter()
            .filter(|(id, _)| {
                masked.get(id).copied().unwrap_or(0) == reads.get(id).copied().unwrap_or(0)
            })
            .collect()
    }

    fn word32_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut groups: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    groups.entry(*id).or_default().push(value.clone());
                }
            }
        }
        groups
            .iter()
            .filter(|(_, values)| {
                values.iter().any(|value| {
                    matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
                }) && values.iter().all(|value| {
                    matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
                        || matches!(&value.ty, TypeConstraint::ManagedValue { .. })
                })
            })
            .map(|(id, _)| *id)
            .collect()
    }

    fn whole_value(operand: &Arc<SemanticExpression>, lookup: &dyn IInstanceFieldLookup) -> bool {
        matches!(
            &operand.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
        ) && matches!(&operand.ty, TypeConstraint::ManagedValue { ty: key, .. } if !Self::is_its_only_field(key, lookup))
    }

    fn is_its_only_field(key: &TypeKey, lookup: &dyn IInstanceFieldLookup) -> bool {
        let Some(first) = lookup.find_instance_field(key, 0, None) else {
            return false;
        };
        let Some(size) = lookup.unboxed_instance_size(key, None) else {
            return false;
        };
        Self::field_bytes(&first.ty, lookup, None) == Some(size)
    }

    /// 这次运算按什么读操作数：比较取另一边的类型，其余取结果类型；不是标量就不读。
    /// 整颗值按 8 的整倍数右移：从那个字节起的一段切片（见 `try_slice`）。
    fn is_byte_slice(binary: &Arc<SemanticExpression>, lookup: &dyn IInstanceFieldLookup) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return false;
        };
        matches!(operator.as_ref(), ">>u" | ">>")
            && Self::whole_value(left, lookup)
            && SemanticConstants::try_int64(right)
                .is_some_and(|bits| bits > 0 && bits < 64 && bits % 8 == 0)
    }

    fn operand_access(binary: &Arc<SemanticExpression>) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return None;
        };
        if matches!(
            operator.as_ref(),
            "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
        ) {
            if Self::scalar(&left.ty) {
                return Some(left.ty.clone());
            }
            if Self::scalar(&right.ty) {
                return Some(right.ty.clone());
            }
            return None;
        }
        Self::scalar(&binary.ty).then(|| binary.ty.clone())
    }

    fn scalar(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { width, .. } if *width > 1
        ) || matches!(
            ty,
            TypeConstraint::Float { .. } | TypeConstraint::Enum { .. }
        )
    }

    /// 占一整枚通用寄存器的引用 / 指针（按引用传的 ref / out 不算）。
    fn pointer(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
        )
    }

    /// 一枚寄存器字：整颗（多于一个字段的）值类型当首字用，或显式的第 k 字。
    fn register_word(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        Self::whole_value(expression, lookup)
            || (RegisterLanes::try_load_lane(expression).is_some_and(|(aggregate, _)| {
                matches!(&aggregate.ty, TypeConstraint::ManagedValue { .. })
            }))
    }

    fn bytes(
        ty: &TypeConstraint,
        _lookup: &dyn IInstanceFieldLookup,
        _context: Option<&TypeKey>,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 1 => Some((width + 7) / 8),
            TypeConstraint::Integer { .. } => Some(1),
            TypeConstraint::Float { width, .. } => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some((width + 7) / 8),
                _ => None,
            },
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(REGISTER_BYTES)
            }
            _ => None,
        }
    }

    fn is_primitive(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Single"
                    | "Double"
                    | "Int32"
                    | "Int64"
                    | "UInt32"
                    | "UInt64"
                    | "Int16"
                    | "UInt16"
                    | "Byte"
                    | "SByte"
                    | "Boolean"
                    | "Char"
                    | "IntPtr"
                    | "UIntPtr"
                    | "Void"
            )
    }

    /// `FoldMaskedFields`：寄存器内 ≤8 字节值类型的按位掩码 / 无符号右移字段提取。
    pub fn fold_masked_fields(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> RegisterWordFieldFoldingResult {
        let Some(lookup) = lookup else {
            return RegisterWordFieldFoldingResult { method, folded: 0 };
        };
        let context = method.method.declaring_type.clone();
        let definitions = SemanticDefinitions::collect(&method);
        let folded = Cell::new(0i32);
        let rewritten = SemanticExpressionMap::map_method(&method, &|expression| {
            match Self::extract_masked_field(
                &expression,
                &definitions,
                lookup,
                &method.method,
                &context,
            ) {
                Some(field) => {
                    folded.set(folded.get() + 1);
                    field
                }
                None => expression.clone(),
            }
        });
        RegisterWordFieldFoldingResult {
            method: if folded.get() == 0 { method } else { rewritten },
            folded: folded.get(),
        }
    }

    fn extract_masked_field(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        method_key: &MethodKey,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&" => {
                let width = Self::byte_mask_width(right).or_else(|| Self::byte_mask_width(left))?;
                let operand = if Self::byte_mask_width(right).is_some() {
                    left.clone()
                } else {
                    right.clone()
                };
                let (value, shift) = match &operand.kind {
                    SemanticExpressionKind::Binary {
                        operator: shift_op,
                        left: shifted_left,
                        right: shifted_right,
                    } if shift_op.as_ref() == ">>u" => (
                        shifted_left.clone(),
                        SemanticConstants::try_int64(shifted_right)?,
                    ),
                    _ => (operand.clone(), 0),
                };
                if shift % 8 != 0 {
                    return None;
                }
                if let Some(field) =
                    Self::masked_field_of(&value, shift / 8, width, lookup, context)
                {
                    return Some(field);
                }
                // AAPCS64 子字空结构体经寄存器返回/传递时高位未定义，clang 发 and 清高位；恒等于该值本身。
                if shift == 0 {
                    return Self::whole_sub_word_struct(
                        &value,
                        width,
                        definitions,
                        lookup,
                        method_key,
                        context,
                    );
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == ">>u"
                && matches!(&expression.ty, TypeConstraint::Integer { .. })
                && SemanticConstants::try_int64(right).is_some_and(|amount| amount % 8 == 0) =>
            {
                let amount = SemanticConstants::try_int64(right).unwrap_or(0);
                let size = Self::small_struct_size(left, lookup, context)?;
                let bits = match &expression.ty {
                    TypeConstraint::Integer { width, .. } => *width,
                    _ => unreachable!(),
                };
                if bits != size * 8 || amount / 8 >= size as i64 {
                    return None;
                }
                Self::masked_field_of(
                    left,
                    amount / 8,
                    size - (amount / 8) as i32,
                    lookup,
                    context,
                )
            }
            _ => None,
        }
    }

    fn whole_sub_word_struct(
        value: &Arc<SemanticExpression>,
        width: i32,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        method_key: &MethodKey,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut effective_type = value.ty.clone();
        if matches!(
            &value.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
        ) && let SemanticExpressionKind::Local { id, .. } = &value.kind
            && let Some(defined) = definitions.get(id)
        {
            effective_type = defined.ty.clone();
        }

        let type_key: Option<TypeKey> = match &effective_type {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(open_param),
                ..
            } if Self::is_bare_type_parameter(open_param) => Some(
                Self::resolve_positional_type_parameter(open_param, method_key)
                    .unwrap_or_else(|| open_param.clone()),
            ),
            _ => None,
        };
        let struct_type = type_key?;
        if width != 1
            || Self::is_primitive_or_enum(&struct_type, lookup, context)
            || !lookup.is_empty_value_type(&struct_type, Some(context))
        {
            return None;
        }
        if matches!(&value.kind, SemanticExpressionKind::Local { .. }) && value.ty != effective_type
        {
            Some(Arc::new(SemanticExpression {
                kind: value.kind.clone(),
                ty: effective_type,
                evidence: value.evidence.clone(),
            }))
        } else {
            Some(value.clone())
        }
    }

    fn is_bare_type_parameter(key: &TypeKey) -> bool {
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && key.generic_arguments.is_empty()
            && !key.name.is_empty()
            && !key.name.contains('.')
            && !key.name.contains('`')
    }

    fn resolve_positional_type_parameter(key: &TypeKey, method_key: &MethodKey) -> Option<TypeKey> {
        let index: i32 = if key.name.as_ref() == "T" {
            0
        } else if key.name.len() >= 2 && key.name.starts_with('T') {
            key.name[1..].parse().ok()?
        } else {
            -1
        };
        if index < 0 {
            return None;
        }
        let class_args =
            PrintedGenericTypeKeys::normalize(method_key.declaring_type.clone()).generic_arguments;
        if (index as usize) < class_args.len() {
            return Some(class_args[index as usize].clone());
        }
        if (index as usize) < method_key.generic_arguments.len() {
            return Some(method_key.generic_arguments[index as usize].clone());
        }
        None
    }

    fn is_primitive_or_enum(
        type_key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        Self::is_primitive(type_key)
            || lookup
                .value_type_instance_fields(type_key, Some(context))
                .is_some_and(|fields| fields.len() == 1 && fields[0].key.name.as_ref() == "value__")
    }

    fn byte_mask_width(expression: &Arc<SemanticExpression>) -> Option<i32> {
        match SemanticConstants::try_int64(expression) {
            Some(0xFF) => Some(1),
            Some(0xFFFF) => Some(2),
            Some(0xFFFF_FFFF) => Some(4),
            _ => None,
        }
    }

    fn small_struct_size(
        value: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        let TypeConstraint::ManagedValue { ty, .. } = &value.ty else {
            return None;
        };
        let size = lookup.unboxed_instance_size(ty, Some(context))?;
        (size > 0 && size <= 8).then_some(size)
    }

    fn masked_field_of(
        value: &Arc<SemanticExpression>,
        offset: i64,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let size = Self::small_struct_size(value, lookup, context)?;
        if offset + width as i64 > size as i64 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty, .. } = &value.ty else {
            return None;
        };
        let fields = lookup.complete_unboxed_instance_fields(ty, Some(context))?;
        let matches: Vec<&InstanceFieldBinding> = fields
            .iter()
            .filter(|(field_offset, _)| *field_offset as i64 == offset)
            .map(|(_, field)| field)
            .collect();
        // NOTE(port): C# 额外检查 IInlinedAccessorPolicy.CanAccessFieldDirectly；Rust 无此接口，跳过。
        let _ = matches;
        let matched: Vec<_> = fields
            .iter()
            .filter(|(offset_value, field)| {
                *offset_value as i64 == offset
                    && matches!(&field.ty, TypeConstraint::Integer { signedness: Signedness::Unsigned, width: bits, .. } if *bits == width * 8)
            })
            .collect();
        match matched.as_slice() {
            [(bundle_offset, field)] => {
                let _ = bundle_offset;
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: field.key.clone(),
                        receiver: Some(value.clone()),
                        is_static: false,
                    },
                    ty: field.ty.clone(),
                    evidence: value.evidence.clone(),
                }))
            }
            _ => None,
        }
    }
}

fn masked_left(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::Binary { left, .. } => left.clone(),
        _ => expression.clone(),
    }
}

fn masked_right(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::Binary { right, .. } => right.clone(),
        _ => expression.clone(),
    }
}

fn h_subst_word_local_none(word: &WideWord) {
    let _ = word.local;
}

fn lookup_constructor_params(
    lookup: &dyn IInstanceFieldLookup,
    expression: &Arc<SemanticExpression>,
) -> Option<Vec<TypeConstraint>> {
    // C# `(lookup as IConstructorSignatureLookup)?.ConstructorParameterTypes(...)`
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        ..
    } = &expression.kind
    else {
        return None;
    };
    let ctors = lookup.constructor_signatures_lookup()?;
    let params = ctors.constructor_parameter_types(object_type, arguments.len() as i32)?;
    if params.is_empty() {
        None
    } else {
        Some(params.to_vec())
    }
}

/// C# `resolver.ResolveValueField(...)`：经 `lookup.self_arc()` 取同一适配器的共享句柄
/// 构造 `AccessPathResolver`（与 C# 传同一 lookup 对象等价）。
fn resolve_value_field_shim(
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    value: &Arc<SemanticExpression>,
    owner: &TypeKey,
    offset: i64,
    access: &TypeConstraint,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let lookup_arc = lookup.self_arc()?;
    let mut resolver = super::access_path_resolver::AccessPathResolver::new(
        lookup_arc,
        Some(context.clone()),
    );
    resolver.resolve_value_field(value, owner, offset, access, evidence)
}

fn is_nullable_key(key: &TypeKey) -> bool {
    // C# Emit.CSharpTypeRenderer.IsNullable: name Nullable`1 / Nullable (System).
    matches!(key.name.as_ref(), "Nullable`1" | "Nullable")
        && (key.namespace.as_ref() == "System" || key.namespace.is_empty())
}
