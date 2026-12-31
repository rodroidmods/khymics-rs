//! Port of `Khymics.Decompiler/Semantics/ArrayAbiWitnessFolding.cs` (1182 lines).
//!
//! 运行期的 `Il2CppClass*` 可以不唯一，数组对象的布局却是死的。
//!
//! 64 位 il2cpp（2020–6000，`il2cpp-object-internals.h` 的 `Il2CppArray`）
//! 一律是 `max_length` 在 +24、`vector` 在 +32。一条偏移对得上很多类型，
//! 所以按“这个基址是不是某个唯一类”去折，基址一旦是无类型指针就整段留下。
//! 这里改成看**同一基址上的联合见证**：既有一处 4/8 字节的 `+24` 读
//! （长度），又有 `+32 + index * stride` 的元素访存，并且步长和访问类型
//! 收得拢成同一种元素，才把这一基址整段收成 `T[]`。
//! 少任何一条都不动——`NativeArray` 没有 +24 的长度槽，普通对象字段也不会
//! 同时走出这个头。符号对不上、步长不止一种、基址已经有具体类类型、或者基址是
//! 丢失的帧指针，一律放弃。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::FieldKey;

use super::access_path_facts::AccessPathFacts;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `record ArrayAbiWitnessFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct ArrayAbiWitnessFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct ArrayAbiWitnessFolding;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RootId {
    parameter: bool,
    id: i32,
}

#[derive(Clone)]
struct Piece {
    root: Option<RootId>,
    node: Arc<SemanticExpression>,
    scale: i64,
}

#[derive(Default)]
struct Vote {
    ty: Option<TypeConstraint>,
    sign_open: bool,
    conflict: bool,
    length: bool,
    element: bool,
}

struct Induction {
    counter: Arc<SemanticExpression>,
    scale: i64,
    constant: i64,
}

struct Raw {
    node: Option<Arc<SemanticExpression>>,
    init: Option<i64>,
    step: Option<i64>,
    bad: bool,
    step_blocks: HashSet<i32>,
}

impl Default for Raw {
    fn default() -> Self {
        Self {
            node: None,
            init: None,
            step: None,
            bad: false,
            step_blocks: HashSet::new(),
        }
    }
}

impl ArrayAbiWitnessFolding {
    pub fn apply(
        method: SemanticMethod,
        sizes: Option<&dyn IInstanceFieldLookup>,
    ) -> ArrayAbiWitnessFoldingResult {
        let facts = AccessPathFacts::new(&method, None);
        let votes = Self::collect(&method, &facts);
        let induction = Self::collect_induction(&method);
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in method.blocks.iter() {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for statement in block.statements.iter() {
                statements.push(Self::rewrite_statement(
                    statement, &facts, &votes, sizes, &induction, &folded,
                ));
            }
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }

        if crate::cached_env!("IL2CPP_TRACE_ARRAYABI") == Some("1") && folded.get() > 0 {
            eprintln!(
                "[array-abi] {} folded={} regions={}",
                method.method,
                folded.get(),
                votes.len()
            );
        }

        if folded.get() == 0 {
            ArrayAbiWitnessFoldingResult { method, folded: 0 }
        } else {
            ArrayAbiWitnessFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    fn collect(method: &SemanticMethod, facts: &AccessPathFacts) -> HashMap<RootId, Vote> {
        let mut votes: HashMap<RootId, Vote> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let is_load = matches!(
                    &expression.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown"
                );
                if is_load && let Some((address, offset)) = Self::try_parse_load(&expression) {
                    let access = expression.ty.clone();
                    let access_width = match &expression.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => {
                            *access_width
                        }
                        _ => 0,
                    };
                    Self::note(
                        facts,
                        &mut votes,
                        &address,
                        offset,
                        &access,
                        access_width,
                        false,
                    );
                }
            }

            if matches!(
                &statement.kind,
                SemanticStatementKind::StoreIntrinsic { name, .. } if name.as_ref() == "store.unknown"
            ) && let Some((stored, destination, store_offset)) = Self::try_parse_store(statement)
            {
                let access = stored.ty.clone();
                let access_width = match &statement.kind {
                    SemanticStatementKind::StoreIntrinsic { access_width, .. } => *access_width,
                    _ => 0,
                };
                Self::note(
                    facts,
                    &mut votes,
                    &destination,
                    store_offset,
                    &access,
                    access_width,
                    true,
                );
            }
        }

        votes.retain(|_, vote| {
            vote.length && vote.element && !vote.conflict && vote.ty.is_some() && !vote.sign_open
        });
        votes
    }

    #[allow(clippy::too_many_arguments)]
    fn note(
        facts: &AccessPathFacts,
        votes: &mut HashMap<RootId, Vote>,
        address: &SemanticExpression,
        offset: i64,
        access: &TypeConstraint,
        access_width: i32,
        store: bool,
    ) {
        let Some((pieces, extra)) = Self::try_sum(address, facts) else {
            return;
        };
        let constant = extra.wrapping_add(offset);
        let Some((id, root_node)) = Self::try_root(&pieces) else {
            return;
        };
        let root_piece = Piece {
            root: Some(id),
            node: root_node,
            scale: 1,
        };
        if !Self::eligible(facts, &root_piece) {
            return;
        }

        let indexes: Vec<&Piece> = pieces
            .iter()
            .filter(|piece| piece.scale != 1 || piece.root.is_none())
            .collect();
        let vote = votes.entry(id).or_default();
        if indexes.is_empty()
            && !store
            && constant == i64::from(ManagedArrayType::LENGTH_OFFSET)
            && Self::is_length_load(access, access_width)
        {
            vote.length = true;
            return;
        }

        if indexes.len() == 1
            && constant == i64::from(ManagedArrayType::VECTOR_OFFSET)
            && matches!(indexes[0].scale, 1 | 2 | 4 | 8)
            && let Some((element, sign_open)) =
                Self::try_element(indexes[0].scale, access, access_width)
        {
            vote.element = true;
            Self::merge(vote, Some(element), sign_open);
        }
    }

    fn eligible(facts: &AccessPathFacts, root: &Piece) -> bool {
        let Some(id) = root.root else {
            return false;
        };
        if !Self::untyped_pointer(&root.node.ty) {
            return false;
        }

        // 负 id 是「帧槽里的那个指针」，不是帧地址本身。同一槽上的 +24/+32
        // 是 Il2CppArray 的头，2020–6000 布局不变。帧地址自己当基址仍由下面的
        // IsLostStackAllocation 拒绝。
        if id.id < 0 {
            return true;
        }

        if !facts.is_stable(&root.node) {
            return false;
        }

        id.parameter
            || match facts.single_definition(id.id) {
                None => true,
                Some(definition) => {
                    !FramePointerAddressFolding::is_lost_stack_allocation(&definition)
                }
            }
    }

    /// 还没有具体类类型的指针。已经定成某个类的，交给字段布局，不在这里抢。
    fn untyped_pointer(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer { .. }
            | TypeConstraint::Unknown { .. }
            | TypeConstraint::NativePointer { .. } => true,
            TypeConstraint::ManagedReference { ty: None, .. } => true,
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                ManagedArrayType::is_array_key(key)
            }
            _ => false,
        }
    }

    fn is_length_load(access: &TypeConstraint, access_width: i32) -> bool {
        matches!(access, TypeConstraint::Integer { .. }) && matches!(access_width, 0 | 4 | 8)
    }

    fn try_element(
        stride: i64,
        access: &TypeConstraint,
        access_width: i32,
    ) -> Option<(TypeConstraint, bool)> {
        let bytes = if access_width > 0 {
            access_width
        } else {
            Self::byte_size(access)
        };
        if i64::from(bytes) != stride {
            return None;
        }

        match access {
            TypeConstraint::Float { width: 32, .. } if stride == 4 => Some((
                TypeConstraint::Float {
                    width: 32,
                    evidence: access.evidence().clone(),
                },
                false,
            )),
            TypeConstraint::Float { width: 64, .. } if stride == 8 => Some((
                TypeConstraint::Float {
                    width: 64,
                    evidence: access.evidence().clone(),
                },
                false,
            )),
            TypeConstraint::Integer {
                width,
                signedness,
                is_character,
                ..
            } if stride == i64::from(width / 8) && matches!(width, 8 | 16 | 32 | 64) => {
                let sign_open = *signedness == Signedness::Unknown;
                Some((
                    TypeConstraint::Integer {
                        width: *width,
                        signedness: if *signedness == Signedness::Unsigned {
                            Signedness::Unsigned
                        } else {
                            Signedness::Signed
                        },
                        evidence: access.evidence().clone(),
                        is_character: *is_character,
                        is_zero_literal: false,
                    },
                    sign_open,
                ))
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if stride == 8 && !key.name.is_empty() =>
            {
                Some((
                    TypeConstraint::ManagedReference {
                        ty: Some(key.clone()),
                        evidence: access.evidence().clone(),
                    },
                    false,
                ))
            }
            _ => None,
        }
    }

    fn byte_size(access: &TypeConstraint) -> i32 {
        match access {
            TypeConstraint::Integer { width, .. } => width / 8,
            TypeConstraint::Float { width, .. } => width / 8,
            TypeConstraint::ManagedReference { .. } => 8,
            _ => 0,
        }
    }

    fn target_slot_bytes(
        ty: &TypeConstraint,
        sizes: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::Float { width, .. } if *width > 0 => Some(width / 8),
            TypeConstraint::Integer { width, .. } if *width > 0 => {
                Some((*width + 7) / 8).map(|v| v.max(1))
            }
            TypeConstraint::Enum { underlying, .. } => {
                let bits = match underlying.as_ref() {
                    TypeConstraint::Integer { width, .. } => Some(*width),
                    TypeConstraint::Float { width, .. } => Some(*width),
                    _ => None,
                };
                match bits {
                    Some(bits) if bits > 0 => Some(((bits + 7) / 8).max(1)),
                    _ => None,
                }
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                sizes.and_then(|sizes| sizes.unboxed_instance_size(key, None))
            }
            _ => None,
        }
    }

    fn merge(vote: &mut Vote, element: Option<TypeConstraint>, sign_open: bool) {
        let Some(element) = element else {
            vote.conflict = true;
            return;
        };

        let Some(current) = vote.ty.clone() else {
            vote.ty = Some(element);
            vote.sign_open = sign_open;
            return;
        };

        if TypeConstraintShape::same(Some(&current), Some(&element)) {
            vote.sign_open &= sign_open;
            return;
        }

        // 符号未知的整数访问可以并进已经确定符号的同宽整数，不能自己单独定型。
        if Self::same_integer_width(&current, &element)
            && (vote.sign_open || sign_open)
            && !(vote.sign_open && sign_open)
        {
            if vote.sign_open {
                vote.ty = Some(element);
            }
            vote.sign_open = false;
            return;
        }

        vote.conflict = true;
    }

    fn same_integer_width(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::Integer {
                    width: aw,
                    is_character: ac,
                    ..
                },
                TypeConstraint::Integer {
                    width: bw,
                    is_character: bc,
                    ..
                },
            ) => aw == bw && ac == bc,
            _ => false,
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        facts: &AccessPathFacts,
        votes: &HashMap<RootId, Vote>,
        sizes: Option<&dyn IInstanceFieldLookup>,
        induction: &IndexMap<i32, Induction>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        let rewritten = SemanticExpressionRewrite::statement(
            statement,
            &|expression: Arc<SemanticExpression>| {
                Self::fold_load(expression, facts, votes, sizes, induction, folded)
            },
            false,
        );

        if let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &rewritten.kind
            && matches!(name.as_ref(), "store.unknown" | "store.compound")
        {
            let access_width = *access_width;
            let evidence = rewritten.evidence.clone();
            if let Some((value, destination, displacement)) = Self::try_split_store(&rewritten)
                && let Some(typed_target) = Self::try_typed_element(
                    facts,
                    sizes,
                    induction,
                    &destination,
                    displacement.as_deref(),
                    &value.ty,
                )
            {
                let blocked = access_width > 0
                    && matches!(Self::target_slot_bytes(&typed_target.ty, sizes), Some(slot) if slot > 0 && slot < access_width);
                if !blocked {
                    folded.set(folded.get() + 1);
                    return SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: typed_target,
                            value,
                        },
                        evidence,
                    };
                }
            }
        }

        if let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &rewritten.kind
            && name.as_ref() == "store.unknown"
        {
            let access_width = *access_width;
            let evidence = rewritten.evidence.clone();
            if let Some((untyped_value, untyped_destination, untyped_offset)) =
                Self::try_parse_store(&rewritten)
                && let Some((element, array, index)) = Self::try_element_access(
                    facts,
                    votes,
                    &untyped_destination,
                    untyped_offset,
                    &untyped_value.ty,
                    access_width,
                )
            {
                folded.set(folded.get() + 1);
                let target = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::ArrayElement {
                        array,
                        index,
                        second: None,
                        extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                    },
                    element,
                    evidence.clone(),
                ));
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target,
                        value: untyped_value,
                    },
                    evidence,
                };
            }
        }

        rewritten
    }

    fn fold_load(
        expression: Arc<SemanticExpression>,
        facts: &AccessPathFacts,
        votes: &HashMap<RootId, Vote>,
        sizes: Option<&dyn IInstanceFieldLookup>,
        induction: &IndexMap<i32, Induction>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let is_load = matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown"
        );
        if !is_load {
            return expression;
        }
        let Some((address, offset)) = Self::try_parse_load(&expression) else {
            return expression;
        };

        let (access_width, displacement_owned) = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments,
                access_width,
                ..
            } => (
                *access_width,
                if arguments.len() == 2 {
                    Some(arguments[1].clone())
                } else {
                    None
                },
            ),
            _ => (0, None),
        };

        if let Some(typed_target) = Self::try_typed_element(
            facts,
            sizes,
            induction,
            &address,
            displacement_owned.as_ref(),
            &expression.ty,
        ) {
            folded.set(folded.get() + 1);
            return typed_target;
        }

        if let Some(length) =
            Self::try_length(facts, votes, &address, offset, &expression.ty, access_width)
        {
            folded.set(folded.get() + 1);
            return length;
        }

        if let Some((element, array, index)) =
            Self::try_element_access(facts, votes, &address, offset, &expression.ty, access_width)
        {
            folded.set(folded.get() + 1);
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second: None,
                    extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                },
                element,
                expression.evidence.clone(),
            ));
        }

        expression
    }

    fn try_length(
        facts: &AccessPathFacts,
        votes: &HashMap<RootId, Vote>,
        address: &SemanticExpression,
        offset: i64,
        access: &TypeConstraint,
        access_width: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if !Self::is_length_load(access, access_width) {
            return None;
        }
        let (pieces, extra) = Self::try_sum(address, facts)?;
        if extra.wrapping_add(offset) != i64::from(ManagedArrayType::LENGTH_OFFSET) {
            return None;
        }
        let (id, root) = Self::try_root(&pieces)?;
        let vote = votes.get(&id)?;
        let vote_ty = vote.ty.clone()?;
        let array_key = ManagedArrayType::try_create(&vote_ty)?;
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: FieldKey::new(array_key, "Length"),
                receiver: Some(root),
                is_static: false,
            },
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: access.evidence().clone(),
                is_character: false,
                is_zero_literal: false,
            },
            access.evidence().clone(),
        )))
    }

    fn try_element_access(
        facts: &AccessPathFacts,
        votes: &HashMap<RootId, Vote>,
        address: &SemanticExpression,
        offset: i64,
        access: &TypeConstraint,
        access_width: i32,
    ) -> Option<(
        TypeConstraint,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        let (pieces, extra) = Self::try_sum(address, facts)?;
        if extra.wrapping_add(offset) != i64::from(ManagedArrayType::VECTOR_OFFSET) {
            return None;
        }
        let (id, array) = Self::try_root(&pieces)?;
        let vote = votes.get(&id)?;
        let vote_ty = vote.ty.clone()?;

        let indexes: Vec<&Piece> = pieces
            .iter()
            .filter(|piece| piece.scale != 1 || piece.root.is_none())
            .collect();
        if indexes.len() != 1 || !matches!(indexes[0].scale, 1 | 2 | 4 | 8) {
            return None;
        }

        let (voted, _) = Self::try_element(indexes[0].scale, access, access_width)?;
        if !Self::compatible(&vote_ty, &voted) {
            return None;
        }

        Some((vote_ty, array, indexes[0].node.clone()))
    }

    fn compatible(decided: &TypeConstraint, access: &TypeConstraint) -> bool {
        if TypeConstraintShape::same(Some(decided), Some(access)) {
            return true;
        }
        Self::same_integer_width(decided, access)
    }

    fn try_root(pieces: &[Piece]) -> Option<(RootId, Arc<SemanticExpression>)> {
        let roots: Vec<&Piece> = pieces
            .iter()
            .filter(|piece| piece.root.is_some() && piece.scale == 1)
            .collect();
        if roots.len() != 1 {
            return None;
        }
        let id = roots[0].root?;
        Some((id, roots[0].node.clone()))
    }

    fn try_parse_load(load: &SemanticExpression) -> Option<(Arc<SemanticExpression>, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        if !(1..=2).contains(&arguments.len()) {
            return None;
        }
        let address = Arc::new(arguments[0].clone());
        let offset = if arguments.len() == 1 {
            0
        } else {
            AccessPathFacts::try_integer(&arguments[1])?
        };
        Some((address, offset))
    }

    fn try_parse_store(
        store: &SemanticStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, i64)> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return None;
        };
        if !matches!(arguments.len(), 2 | 3) {
            return None;
        }
        let value = Arc::new(arguments[0].clone());
        let destination = Arc::new(arguments[1].clone());
        let offset = if arguments.len() == 2 {
            0
        } else {
            AccessPathFacts::try_integer(&arguments[2])?
        };
        Some((value, destination, offset))
    }

    fn try_sum(
        expression: &SemanticExpression,
        facts: &AccessPathFacts,
    ) -> Option<(Vec<Piece>, i64)> {
        let mut pieces: Vec<Piece> = Vec::new();
        let mut offset: i64 = 0;
        let mut expanding: HashSet<i32> = HashSet::new();
        if !Self::decompose(
            expression,
            1,
            facts,
            &mut expanding,
            &mut pieces,
            &mut offset,
            0,
        ) {
            return None;
        }
        Some((Self::coalesce(pieces), offset))
    }

    /// 同一指针被加上两次时系数合并。`(i<<1)+(i<<1)` 是步长 4，不是两个下标。
    fn coalesce(pieces: Vec<Piece>) -> Vec<Piece> {
        let mut scales: IndexMap<RootId, (Arc<SemanticExpression>, i64)> = IndexMap::new();
        let mut merged: Vec<Piece> = Vec::new();
        for piece in pieces {
            let Some(id) = piece.root else {
                if piece.scale != 0 {
                    merged.push(piece);
                }
                continue;
            };
            if let Some(existing) = scales.get_mut(&id) {
                existing.1 = existing.1.wrapping_add(piece.scale);
            } else {
                scales.insert(id, (piece.node.clone(), piece.scale));
            }
        }

        for (id, (node, scale)) in scales {
            if scale != 0 {
                merged.push(Piece {
                    root: Some(id),
                    node,
                    scale,
                });
            }
        }

        merged
    }

    fn decompose(
        expression: &SemanticExpression,
        factor: i64,
        facts: &AccessPathFacts,
        expanding: &mut HashSet<i32>,
        pieces: &mut Vec<Piece>,
        offset: &mut i64,
        depth: i32,
    ) -> bool {
        if depth > 32 || factor == 0 {
            return factor == 0;
        }

        // Constant
        if matches!(expression.kind, SemanticExpressionKind::Constant { .. })
            && let Some(value) = AccessPathFacts::try_integer(expression)
        {
            *offset = offset.wrapping_add(value.wrapping_mul(factor));
            return true;
        }

        // Local (expanding)
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            let id = *id;
            if expanding.insert(id) {
                let definition = facts.single_definition(id);
                let before = pieces.len();
                let offset_before = *offset;
                let expanded = match &definition {
                    Some(def) => {
                        Self::decompose(def, factor, facts, expanding, pieces, offset, depth + 1)
                            && Self::linear_only(pieces, before)
                    }
                    None => false,
                };
                expanding.remove(&id);
                if !expanded {
                    pieces.truncate(before);
                    *offset = offset_before;
                    pieces.push(Piece {
                        root: Some(RootId {
                            parameter: false,
                            id,
                        }),
                        node: Arc::new(expression.clone()),
                        scale: factor,
                    });
                }
                return true;
            }
            pieces.push(Piece {
                root: Some(RootId {
                    parameter: false,
                    id,
                }),
                node: Arc::new(expression.clone()),
                scale: factor,
            });
            return true;
        }

        // Parameter
        if let SemanticExpressionKind::Parameter { index, .. } = &expression.kind {
            pieces.push(Piece {
                root: Some(RootId {
                    parameter: true,
                    id: *index,
                }),
                node: Arc::new(expression.clone()),
                scale: factor,
            });
            return true;
        }

        // Binary cases
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        {
            let op = operator.as_ref();
            if matches!(op, "+" | "add") {
                return Self::decompose(left, factor, facts, expanding, pieces, offset, depth + 1)
                    && Self::decompose(right, factor, facts, expanding, pieces, offset, depth + 1);
            }
            if matches!(op, "-" | "sub") {
                return Self::decompose(left, factor, facts, expanding, pieces, offset, depth + 1)
                    && Self::decompose(
                        right,
                        factor.wrapping_neg(),
                        facts,
                        expanding,
                        pieces,
                        offset,
                        depth + 1,
                    );
            }
            if matches!(op, "<<" | "lsl")
                && let Some(amount) = AccessPathFacts::try_integer(right)
                && (0..=16).contains(&amount)
            {
                return Self::decompose(
                    left,
                    factor.wrapping_mul(1i64 << amount),
                    facts,
                    expanding,
                    pieces,
                    offset,
                    depth + 1,
                );
            }
            // sbfiz：(x << 32) >> s 是把 32 位下标符号扩展后再乘 2^(32-s)。下标取 x 本身。
            if matches!(op, ">>" | "lsr" | "asr")
                && let SemanticExpressionKind::Binary {
                    operator: widened_op,
                    left: widened_left,
                    right: widened_right,
                } = &left.kind
                && matches!(widened_op.as_ref(), "<<" | "lsl")
                && AccessPathFacts::try_integer(widened_right) == Some(32)
                && let Some(down) = AccessPathFacts::try_integer(right)
                && (16..=32).contains(&down)
            {
                return Self::decompose(
                    widened_left,
                    factor.wrapping_mul(1i64 << (32 - down)),
                    facts,
                    expanding,
                    pieces,
                    offset,
                    depth + 1,
                );
            }
            if matches!(op, "*" | "mul")
                && let Some(right_value) = AccessPathFacts::try_integer(right)
            {
                return Self::decompose(
                    left,
                    factor.wrapping_mul(right_value),
                    facts,
                    expanding,
                    pieces,
                    offset,
                    depth + 1,
                );
            }
            if matches!(op, "*" | "mul")
                && let Some(left_value) = AccessPathFacts::try_integer(left)
            {
                return Self::decompose(
                    right,
                    factor.wrapping_mul(left_value),
                    facts,
                    expanding,
                    pieces,
                    offset,
                    depth + 1,
                );
            }
            // fall through to default piece
            pieces.push(Piece {
                root: None,
                node: Arc::new(expression.clone()),
                scale: factor,
            });
            return true;
        }

        // Unary
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
            )
        {
            return Self::decompose(operand, factor, facts, expanding, pieces, offset, depth + 1);
        }

        // RuntimeIntrinsic
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        {
            if name.as_ref() == "arm64.sbfiz"
                && arguments.len() == 3
                && let Some(bits) = AccessPathFacts::try_integer(&arguments[1])
                && (0..=16).contains(&bits)
                && AccessPathFacts::try_integer(&arguments[2]) == Some(32)
            {
                return Self::decompose(
                    &arguments[0],
                    factor.wrapping_mul(1i64 << bits),
                    facts,
                    expanding,
                    pieces,
                    offset,
                    depth + 1,
                );
            }
            if name.as_ref() == "load.unknown"
                && arguments.len() == 2
                && let Some(slot_root) = Self::try_frame_slot_root(expression, facts)
            {
                pieces.push(Piece {
                    root: Some(slot_root),
                    node: Arc::new(expression.clone()),
                    scale: factor,
                });
                return true;
            }
            if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 {
                return Self::decompose(
                    &arguments[0],
                    factor,
                    facts,
                    expanding,
                    pieces,
                    offset,
                    depth + 1,
                ) && Self::decompose(
                    &arguments[1],
                    factor,
                    facts,
                    expanding,
                    pieces,
                    offset,
                    depth + 1,
                );
            }
        }

        pieces.push(Piece {
            root: None,
            node: Arc::new(expression.clone()),
            scale: factor,
        });
        true
    }

    /// `load.unknown(sp, slot)` 读出的是槽里的对象，不是 sp 本身。
    /// 局部编号非负，槽键用负数，避免和 SSA 局部撞号。
    fn try_frame_slot_root(load: &SemanticExpression, facts: &AccessPathFacts) -> Option<RootId> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        if arguments.len() != 2 {
            return None;
        }
        let slot = AccessPathFacts::try_integer(&arguments[1])?;
        if !(0..=1_000_000).contains(&slot) {
            return None;
        }

        let mut basis: Arc<SemanticExpression> = Arc::new(arguments[0].clone());
        if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            && let Some(definition) = facts.single_definition(*id)
        {
            basis = definition;
        }

        if !FramePointerAddressFolding::is_lost_stack_allocation(&basis) {
            return None;
        }

        Some(RootId {
            parameter: false,
            id: -1 - slot as i32,
        })
    }

    fn try_split_store(
        store: &SemanticStatement,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Option<Arc<SemanticExpression>>,
    )> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return None;
        };
        if !matches!(arguments.len(), 2 | 3) {
            return None;
        }
        let value = Arc::new(arguments[0].clone());
        let destination = Arc::new(arguments[1].clone());
        let displacement = if arguments.len() == 3 {
            Some(Arc::new(arguments[2].clone()))
        } else {
            None
        };
        Some((value, destination, displacement))
    }

    /// 地址里已经有一颗 `T[]`，其余全是整数线性式。
    /// `array + 32 + Σ coeff·term` 能被元素体积整除时，商就是下标。
    /// 类型是地址里带着的，不靠运行期 klass 再唯一一次。
    ///
    /// `p = p + sizeof(T)` 与 `i = i + 1` 锁在同一些块里时，`p` 就是 `sizeof(T) * i`。
    /// 步长来自赋值本身，元素体积来自地址里的 `T[]`，两边对得上才代入。
    /// 余数不是 0 时，只在元素值类型的字段表上有唯一同宽字段才写成 `arr[i].field`。
    fn collect_induction(method: &SemanticMethod) -> IndexMap<i32, Induction> {
        let mut raw: IndexMap<i32, Raw> = IndexMap::new();
        for block in method.blocks.iter() {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
                    continue;
                };
                let local_id = *local_id;
                let cursor = raw.entry(local_id).or_insert_with(|| Raw {
                    node: Some(target.clone()),
                    ..Raw::default()
                });
                if let Some(step) = Self::try_self_step(value, local_id) {
                    if let Some(previous) = cursor.step
                        && previous != step
                    {
                        cursor.bad = true;
                    }
                    cursor.step = Some(step);
                    cursor.step_blocks.insert(block.id);
                } else if !Self::contains_local(value, local_id)
                    && let Some(init) = AccessPathFacts::try_integer(value)
                {
                    if let Some(previous) = cursor.init
                        && previous != init
                    {
                        cursor.bad = true;
                    }
                    cursor.init = Some(init);
                } else {
                    cursor.bad = true;
                }
            }
        }

        let mut paired: IndexMap<i32, Induction> = IndexMap::new();
        // Collect ids first to satisfy borrow rules while scanning raw.
        let ids: Vec<i32> = raw.keys().copied().collect();
        for id in ids {
            let (step, init, node_present, step_blocks) = {
                let cursor = &raw[&id];
                if cursor.bad || cursor.node.is_none() {
                    continue;
                }
                let (Some(step), Some(init)) = (cursor.step, cursor.init) else {
                    continue;
                };
                if step == 0 {
                    continue;
                }
                (step, init, true, cursor.step_blocks.clone())
            };
            let _ = node_present;

            let mut partner_id: Option<i32> = None;
            let mut ambiguous = false;
            for (other_id, other) in raw.iter() {
                if *other_id == id
                    || other.bad
                    || other.node.is_none()
                    || other.init.is_none()
                    || other.step_blocks != step_blocks
                {
                    continue;
                }
                let Some(other_step) = other.step else {
                    continue;
                };
                if other_step == 0 || step % other_step != 0 {
                    continue;
                }
                if partner_id.is_none() {
                    partner_id = Some(*other_id);
                } else {
                    let partner_step = raw[&partner_id.unwrap()].step.unwrap_or(0);
                    if other_step == 1 && partner_step != 1 {
                        partner_id = Some(*other_id);
                    } else if partner_step != 1 || other_step == 1 {
                        ambiguous = true;
                        break;
                    }
                }
            }

            if ambiguous {
                continue;
            }
            let Some(partner_id) = partner_id else {
                continue;
            };
            let partner = &raw[&partner_id];
            let (Some(partner_step), Some(partner_init)) = (partner.step, partner.init) else {
                continue;
            };
            let Some(partner_node) = partner.node.clone() else {
                continue;
            };
            if partner_step == 0 {
                continue;
            }
            let factor = step / partner_step;
            paired.insert(
                id,
                Induction {
                    counter: partner_node,
                    scale: factor,
                    constant: init.wrapping_sub(factor.wrapping_mul(partner_init)),
                },
            );
        }

        paired
    }

    fn try_typed_element(
        facts: &AccessPathFacts,
        sizes: Option<&dyn IInstanceFieldLookup>,
        induction: &IndexMap<i32, Induction>,
        address: &SemanticExpression,
        displacement: Option<&SemanticExpression>,
        value: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let (address_pieces, address_constant) = Self::try_sum(address, facts)?;

        if let Some(target) = Self::try_solve(
            facts,
            sizes,
            induction,
            address_pieces.clone(),
            address_constant,
            displacement,
            value,
        ) {
            return Some(target);
        }

        // 第三路是下标而不是字节（步长不是 sizeof(T)，所以按字节加进去除不尽）。
        // 地址自己已经落在元素边界上时，把这一路加进下标。纯常量位移不算下标。
        let displacement = displacement?;
        if AccessPathFacts::try_integer(displacement).is_some() {
            return None;
        }
        let (index_pieces, index_constant) = Self::try_sum(displacement, facts)?;
        if index_constant != 0
            || index_pieces.is_empty()
            || !index_pieces.iter().all(|piece| piece.scale == 1)
        {
            return None;
        }
        let without = Self::try_solve(
            facts,
            sizes,
            induction,
            address_pieces,
            address_constant,
            None,
            value,
        )?;
        Self::attach_index(&without, &index_pieces, value.evidence())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_solve(
        facts: &AccessPathFacts,
        sizes: Option<&dyn IInstanceFieldLookup>,
        induction: &IndexMap<i32, Induction>,
        address_pieces: Vec<Piece>,
        address_constant: i64,
        displacement: Option<&SemanticExpression>,
        value: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let mut pieces = address_pieces;
        let mut constant = address_constant;
        if let Some(displacement) = displacement {
            if let Some(extra) = AccessPathFacts::try_integer(displacement) {
                constant = constant.wrapping_add(extra);
            } else if let Some((more, more_offset)) = Self::try_sum(displacement, facts) {
                let mut combined = pieces;
                combined.extend(more);
                pieces = Self::coalesce(combined);
                constant = constant.wrapping_add(more_offset);
            } else {
                return None;
            }
        }

        let mut array_at: Option<usize> = None;
        for (i, piece) in pieces.iter().enumerate() {
            if piece.scale != 1 || !ManagedArrayType::is_single_dimensional(&piece.node.ty) {
                continue;
            }
            if array_at.is_some() {
                return None;
            }
            array_at = Some(i);
        }

        let array_at = array_at?;
        let element = ManagedArrayType::try_element(&pieces[array_at].node.ty)?;
        let stride = Self::stride(&element, sizes)?;
        if stride <= 0 {
            return None;
        }
        let stride_i64 = i64::from(stride);

        pieces = Self::apply_induction(pieces, induction, &mut constant);
        let mut array_at2: Option<usize> = None;
        for (i, piece) in pieces.iter().enumerate() {
            if piece.scale == 1 && ManagedArrayType::is_single_dimensional(&piece.node.ty) {
                if array_at2.is_some() {
                    return None;
                }
                array_at2 = Some(i);
            }
        }
        let array_at = array_at2?;
        if constant < i64::from(ManagedArrayType::VECTOR_OFFSET) {
            return None;
        }

        let relative = constant - i64::from(ManagedArrayType::VECTOR_OFFSET);
        let mut built = Self::term(relative / stride_i64, value.evidence());
        for (i, piece) in pieces.iter().enumerate() {
            if i == array_at {
                continue;
            }
            if piece.scale % stride_i64 != 0 {
                return None;
            }
            built = Self::add_term(
                built,
                &piece.node,
                piece.scale / stride_i64,
                value.evidence(),
            );
        }

        let field_offset = relative % stride_i64;
        let index = built.unwrap_or_else(|| {
            Arc::new(SemanticExpression::constant(
                ConstValue::I64(0),
                integer_ty(32, value.evidence()),
                value.evidence().clone(),
            ))
        });
        let slot_type = Self::slot_type(&element, sizes);
        let slot = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array: pieces[array_at].node.clone(),
                index,
                second: None,
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            slot_type,
            value.evidence().clone(),
        ));
        if field_offset == 0 {
            if !Self::fits(value, &element) {
                return None;
            }
            return Some(slot);
        }

        let element_key = ManagedArrayType::key_of(&element)?;
        let field = sizes?.find_instance_field(&element_key, field_offset, None)?;
        if !Self::fits(value, &field.ty) {
            return None;
        }

        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: field.key,
                receiver: Some(slot),
                is_static: false,
            },
            field.ty,
            value.evidence().clone(),
        )))
    }

    /// 定义里出现除不尽的运算（移位、调用）就停在这颗局部上，不把步长拆碎。
    /// 数组引用可以留下：它是基址，不是系数。但只留读出来的引用（字段、元素、局部）：
    /// 局部的定义是 `new T[n]` / 调用时，展开等于在每个访存点再分配一次，基址要停在那颗局部上。
    fn linear_only(pieces: &[Piece], from: usize) -> bool {
        for piece in pieces.iter().skip(from) {
            if piece.root.is_none()
                && !(ManagedArrayType::is_single_dimensional(&piece.node.ty)
                    && Self::is_read_reference(&piece.node))
            {
                return false;
            }
        }
        true
    }

    fn is_read_reference(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_read_reference(receiver),
            SemanticExpressionKind::ArrayElement { array, .. } => Self::is_read_reference(array),
            _ => false,
        }
    }

    fn apply_induction(
        pieces: Vec<Piece>,
        induction: &IndexMap<i32, Induction>,
        constant: &mut i64,
    ) -> Vec<Piece> {
        let mut rewritten: Vec<Piece> = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let mut applied = false;
            if let Some(root) = piece.root
                && !root.parameter
                && let Some(affine) = induction.get(&root.id)
            {
                *constant = constant.wrapping_add(piece.scale.wrapping_mul(affine.constant));
                if let SemanticExpressionKind::Local { id: counter_id, .. } = &affine.counter.kind {
                    let counter_id = *counter_id;
                    rewritten.push(Piece {
                        root: Some(RootId {
                            parameter: false,
                            id: counter_id,
                        }),
                        node: affine.counter.clone(),
                        scale: piece.scale.wrapping_mul(affine.scale),
                    });
                    applied = true;
                }
            }
            if !applied {
                rewritten.push(piece);
            }
        }
        Self::coalesce(rewritten)
    }

    fn add_term(
        built: Option<Arc<SemanticExpression>>,
        node: &Arc<SemanticExpression>,
        coefficient: i64,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if coefficient == 0 {
            return built;
        }

        let term: Arc<SemanticExpression> = if coefficient == 1 {
            node.clone()
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("*"),
                    left: node.clone(),
                    right: Arc::new(SemanticExpression::constant(
                        ConstValue::I64(coefficient),
                        integer_ty(64, evidence),
                        evidence.clone(),
                    )),
                },
                node.ty.clone(),
                evidence.clone(),
            ))
        };
        match built {
            None => Some(term),
            Some(built) => Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: built,
                    right: term.clone(),
                },
                term.ty.clone(),
                evidence.clone(),
            ))),
        }
    }

    fn attach_index(
        target: &Arc<SemanticExpression>,
        index_pieces: &[Piece],
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let mut extra: Option<Arc<SemanticExpression>> = None;
        for piece in index_pieces {
            extra = Self::add_term(extra, &piece.node, piece.scale, evidence);
        }

        let Some(extra) = extra else {
            return Some(target.clone());
        };
        match &target.kind {
            // 往下标上再加一段是一维元素的事：T[,] 的两个下标各管一维，没有「线性下标」可加。
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                extra_indices,
            } => Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: array.clone(),
                    index: Self::combine_index(index, &extra, evidence),
                    second: None,
                    extra_indices: extra_indices.clone(),
                },
                target.ty.clone(),
                target.evidence.clone(),
            ))),
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second: None,
                    extra_indices,
                } = &receiver.kind
                else {
                    return None;
                };
                let new_receiver = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::ArrayElement {
                        array: array.clone(),
                        index: Self::combine_index(index, &extra, evidence),
                        second: None,
                        extra_indices: extra_indices.clone(),
                    },
                    receiver.ty.clone(),
                    receiver.evidence.clone(),
                ));
                Some(Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: Some(new_receiver),
                        is_static: *is_static,
                    },
                    target.ty.clone(),
                    target.evidence.clone(),
                )))
            }
            _ => None,
        }
    }

    fn combine_index(
        index: &Arc<SemanticExpression>,
        extra: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if matches!(index.kind, SemanticExpressionKind::Constant { .. })
            && AccessPathFacts::try_integer(index) == Some(0)
        {
            extra.clone()
        } else {
            Self::add_term(Some(index.clone()), extra, 1, evidence).unwrap_or_else(|| index.clone())
        }
    }

    fn slot_type(
        element: &TypeConstraint,
        sizes: Option<&dyn IInstanceFieldLookup>,
    ) -> TypeConstraint {
        if let TypeConstraint::ManagedReference { ty: Some(key), .. } = element
            && sizes.is_some_and(|sizes| sizes.is_value_type(key, None) == Some(true))
        {
            return TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: element.evidence().clone(),
            };
        }
        element.clone()
    }

    fn try_self_step(value: &SemanticExpression, local: i32) -> Option<i64> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return None;
        };
        let op = operator.as_ref();
        if matches!(op, "+" | "add") {
            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                && *id == local
                && let Some(step) = AccessPathFacts::try_integer(right)
                && step != 0
            {
                return Some(step);
            }
            if let SemanticExpressionKind::Local { id, .. } = &right.kind
                && *id == local
                && let Some(step) = AccessPathFacts::try_integer(left)
                && step != 0
            {
                return Some(step);
            }
            return None;
        }
        if matches!(op, "-" | "sub")
            && let SemanticExpressionKind::Local { id, .. } = &left.kind
            && *id == local
            && let Some(subtracted) = AccessPathFacts::try_integer(right)
        {
            let step = subtracted.wrapping_neg();
            if step != 0 {
                return Some(step);
            }
        }
        None
    }

    fn contains_local(expression: &SemanticExpression, local: i32) -> bool {
        let wrapped = Arc::new(expression.clone());
        SemanticExpressionWalk::all(Some(&wrapped)).iter().any(
            |item| matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local),
        )
    }

    fn term(coefficient: i64, evidence: &EvidenceSet) -> Option<Arc<SemanticExpression>> {
        if coefficient == 0 {
            None
        } else {
            Some(Arc::new(SemanticExpression::constant(
                ConstValue::I64(coefficient),
                integer_ty(64, evidence),
                evidence.clone(),
            )))
        }
    }

    fn stride(element: &TypeConstraint, sizes: Option<&dyn IInstanceFieldLookup>) -> Option<i32> {
        match element {
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            TypeConstraint::ManagedValue { ty, .. } => {
                sizes.and_then(|sizes| sizes.unboxed_instance_size(ty, None))
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                let sizes = sizes?;
                match sizes.is_value_type(key, None) {
                    Some(true) => sizes.unboxed_instance_size(key, None),
                    Some(false) => Some(8),
                    None => None,
                }
            }
            _ => None,
        }
    }

    fn fits(value: &TypeConstraint, element: &TypeConstraint) -> bool {
        if TypeConstraintShape::same(Some(value), Some(element))
            || Self::same_integer_width(value, element)
        {
            return true;
        }

        let left = ManagedArrayType::key_of(value);
        let right = ManagedArrayType::key_of(element);
        match (&left, &right) {
            (Some(left_key), Some(right_key)) => {
                AccessPathFacts::same_type(Some(left_key), Some(right_key))
            }
            _ => false,
        }
    }
}

fn integer_ty(width: i32, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}
