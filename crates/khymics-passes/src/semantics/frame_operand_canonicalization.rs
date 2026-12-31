//! Port of `Khymics.Decompiler/Semantics/FrameOperandCanonicalization.cs` (227 lines).
//!
//! 访存的帧地址只留一种写法：`(栈指针局部, 位移)`。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use super::frame_addresses::FrameAddresses;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

#[derive(Debug)]
pub struct FrameOperandCanonicalizationResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct FrameOperandCanonicalization;

impl FrameOperandCanonicalization {
    pub fn apply(method: SemanticMethod) -> FrameOperandCanonicalizationResult {
        // 栈指针的各版是锚点，不往它们的定义里走。
        let mut anchors: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local {
                    id, preferred_name, ..
                } = &target.kind
                && Self::is_stack_pointer_name(preferred_name.as_deref())
            {
                anchors.insert(*id);
            }
        }
        let definitions: IndexMap<i32, Arc<SemanticExpression>> =
            SemanticDefinitions::collect(&method)
                .into_iter()
                .filter(|(key, _)| !anchors.contains(key))
                .collect();
        let reassigned = Self::reassigned(&method);
        let values = Self::used_as_values(&method);
        let folded = Cell::new(0);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            for index in 0..statements.len() {
                let mut next = SemanticExpressionRewrite::statement(
                    &statements[index],
                    &|node: Arc<SemanticExpression>| {
                        Self::load(node, &definitions, &reassigned, &values, &folded)
                    },
                    false,
                );
                if let SemanticStatementKind::StoreIntrinsic { .. } = &next.kind {
                    next = Self::store(next, &definitions, &reassigned, &values, &folded);
                }
                if !next.ptr_eq(&statements[index]) {
                    statements[index] = next;
                }
            }
            if statements.as_slice() != &block.statements[..] {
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

        let folded = folded.get();
        if folded == 0 {
            FrameOperandCanonicalizationResult { method, folded: 0 }
        } else {
            FrameOperandCanonicalizationResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn load(
        node: Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        reassigned: &HashSet<i32>,
        values: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &node.kind
        else {
            return node;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
            || !(arguments.len() == 1 || arguments.len() == 2)
        {
            return node;
        }
        let mut displacement: i64 = 0;
        if arguments.len() == 2 {
            match SemanticConstants::try_int64(&arguments[1]) {
                Some(d) => displacement = d,
                None => return node,
            }
        }
        if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            && values.contains(id)
        {
            return node;
        }
        let Some((root, delta)) =
            Self::try_stack_pointer_offset(&arguments[0], definitions, reassigned)
        else {
            return node;
        };
        folded.set(folded.get() + 1);
        let displaced = if arguments.len() == 2 {
            Some(arguments[1].clone())
        } else {
            None
        };
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: Self::operand(
                    &[],
                    &root,
                    displacement + delta,
                    displaced.as_ref(),
                    &node.evidence,
                ),
                access: match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { access, .. } => access.clone(),
                    _ => None,
                },
                is_slot_address: match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        is_slot_address, ..
                    } => *is_slot_address,
                    _ => false,
                },
                access_width: match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => *access_width,
                    _ => 0,
                },
                structure_return: match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        structure_return, ..
                    } => structure_return.clone(),
                    _ => None,
                },
                calls_resolved_method: match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        calls_resolved_method,
                        ..
                    } => *calls_resolved_method,
                    _ => false,
                },
                float_registers: match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        float_registers, ..
                    } => float_registers.clone(),
                    _ => Arc::from(Vec::<SemanticExpression>::new()),
                },
                argument_registers: match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        argument_registers, ..
                    } => argument_registers.clone(),
                    _ => Arc::from(Vec::<Arc<str>>::new()),
                },
                usage_method: match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { usage_method, .. } => {
                        usage_method.clone()
                    }
                    _ => None,
                },
                usage_field: match &node.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { usage_field, .. } => {
                        usage_field.clone()
                    }
                    _ => None,
                },
            },
            node.ty.clone(),
            node.evidence.clone(),
        ))
    }

    fn store(
        store: SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        reassigned: &HashSet<i32>,
        values: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } = &store.kind
        else {
            return store;
        };
        let Some(at) = Self::destination_index(name, arguments) else {
            return store;
        };
        let displaced = if at + 1 < arguments.len() {
            Some(arguments[at + 1].clone())
        } else {
            None
        };
        let mut displacement: i64 = 0;
        if let Some(displaced_expr) = &displaced {
            match SemanticConstants::try_int64(displaced_expr) {
                Some(d) => displacement = d,
                None => return store,
            }
        }
        if let SemanticExpressionKind::Local { id, .. } = &arguments[at].kind
            && values.contains(id)
        {
            return store;
        }
        let Some((root, delta)) =
            Self::try_stack_pointer_offset(&arguments[at], definitions, reassigned)
        else {
            return store;
        };
        folded.set(folded.get() + 1);
        SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Self::operand(
                    &arguments[..at],
                    &root,
                    displacement + delta,
                    displaced.as_ref(),
                    &store.evidence,
                ),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            },
            evidence: store.evidence.clone(),
        }
    }

    /// 栈指针局部 ± 常数的派生地址：给出栈指针局部和总位移（本身就是栈指针局部的不算）。
    pub fn try_stack_pointer_offset(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        reassigned: &HashSet<i32>,
    ) -> Option<(SemanticExpression, i64)> {
        let (flattened, offset) = FrameAddresses::try_flatten(expression, definitions, None, false);
        let SemanticExpressionKind::Local {
            id: anchor_id,
            preferred_name,
            ..
        } = &flattened.kind
        else {
            return None;
        };
        if !Self::is_stack_pointer_name(preferred_name.as_deref()) {
            return None;
        }
        if let SemanticExpressionKind::Local { id: direct, .. } = &expression.kind
            && *direct == *anchor_id
        {
            return None;
        }
        if reassigned.contains(anchor_id) {
            return None;
        }
        Some((flattened, offset))
    }

    /// 基址实参的下标。
    fn destination_index(name: &str, arguments: &[SemanticExpression]) -> Option<usize> {
        let displaced = arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some();
        match (name, arguments.len()) {
            (_, 2) => Some(1),
            ("store.unknown", 3) if displaced => Some(1),
            ("store.compound", 3) => Some(if displaced { 1 } else { 2 }),
            ("store.compound", 4) if displaced => Some(2),
            _ => None,
        }
    }

    fn is_stack_pointer_name(name: Option<&str>) -> bool {
        matches!(name, Some("sp" | "wsp"))
    }

    fn operand(
        values: &[SemanticExpression],
        root: &SemanticExpression,
        displacement: i64,
        displaced: Option<&SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<[SemanticExpression]> {
        let mut operand: Vec<SemanticExpression> = values.to_vec();
        operand.push(root.clone());
        if displaced.is_none() && displacement == 0 {
            return Arc::from(operand);
        }
        operand.push(SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::I64(displacement),
                written_to_register: false,
            },
            displaced.map_or_else(
                || TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                |d| d.ty.clone(),
            ),
            displaced.map_or_else(|| evidence.clone(), |d| d.evidence.clone()),
        ));
        Arc::from(operand)
    }

    /// 除了当访存基址（和被赋值）之外还出现过的局部：它的值在别处按值用了。
    fn used_as_values(method: &SemanticMethod) -> HashSet<i32> {
        let mut uses: HashMap<i32, i32> = HashMap::new();
        let mut bases: HashMap<i32, i32> = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        *uses.entry(*id).or_default() += 1;
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                        if let Some(SemanticExpressionKind::Local { id, .. }) =
                            arguments.first().map(|a| &a.kind)
                        {
                            *bases.entry(*id).or_default() += 1;
                        }
                    }
                    _ => {}
                }
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *uses.entry(*id).or_default() -= 1;
            }
            if let SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } = &statement.kind
                && let Some(at) = Self::destination_index(name, arguments)
                && let SemanticExpressionKind::Local { id, .. } = &arguments[at].kind
            {
                *bases.entry(*id).or_default() += 1;
            }
        }
        uses.into_iter()
            .filter(|(id, count)| *count > bases.get(id).copied().unwrap_or(0))
            .map(|(id, _)| id)
            .collect()
    }

    /// 赋值不止一次的局部（`x = x` 不算赋值）。
    fn reassigned(method: &SemanticMethod) -> HashSet<i32> {
        let mut once: HashSet<i32> = HashSet::new();
        let mut reassigned: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !matches!(&value.kind, SemanticExpressionKind::Local { id: copied, .. } if copied == id)
                && !once.insert(*id)
            {
                reassigned.insert(*id);
            }
        }
        reassigned
    }
}
