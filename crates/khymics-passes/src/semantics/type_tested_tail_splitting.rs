//! Port of `Khymics.Decompiler/Semantics/TypeTestedTailSplitting.cs`.
//!
//! clang 把几个 `x is D` 分支的尾巴并成一块：`TelepathyTransport.port` 和 `KcpTransport.Port` 恰好在同一个位移，
//! 两条路都跳进同一条 `ldrh w0, [x0, #112]`。基址的静态类型（Transport）上没有这个字段，单看这一句解不出来；
//! 每条入边的条件却已经证明了那条路上的类型。把这块按入边拆开，访存各按自己那条路的类型解成字段，写出来就是源码的两个分支。
//! 只认：块小、所有入边都是对同一个值的类型测试、每个类型在这个位移上都有宽度相符的字段。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::frame_slot_promotion::FrameSlotPromotion;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct TypeTestedTailSplitting;

const MAXIMUM_STATEMENTS: usize = 6;

impl TypeTestedTailSplitting {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();

        let mut predecessors: IndexMap<i32, Vec<SemanticBlock>> = IndexMap::new();
        for block in &method.blocks {
            let mut seen: HashSet<i32> = HashSet::new();
            for successor in SemanticReachability::successors(block) {
                if seen.insert(successor) {
                    predecessors
                        .entry(successor)
                        .or_default()
                        .push(block.clone());
                }
            }
        }

        let exception_targets: HashSet<i32> = method
            .blocks
            .iter()
            .flat_map(|block| block.exception_successors.iter().copied())
            .collect();
        let mut next_id = method
            .blocks
            .iter()
            .map(|block| block.id)
            .max()
            .unwrap_or(0)
            + 1;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut added: Vec<SemanticBlock> = Vec::new();

        for block in &method.blocks {
            if block.id == method.entry_block_id
                || block.statements.len() > MAXIMUM_STATEMENTS
                || exception_targets.contains(&block.id)
            {
                continue;
            }
            let Some(incoming) = predecessors.get(&block.id) else {
                continue;
            };
            if incoming.is_empty() {
                continue;
            }
            let Some(basis) = block
                .statements
                .iter()
                .filter_map(|statement| Self::access_basis(statement))
                .next()
            else {
                continue;
            };

            let tested: Vec<Option<TypeKey>> = incoming
                .iter()
                .map(|predecessor| Self::tested_type(predecessor, block.id, &basis))
                .collect();
            if tested.iter().any(|t| t.is_none()) {
                continue;
            }

            let copies: Vec<Option<Arc<[SemanticStatement]>>> = tested
                .iter()
                .map(|t| Self::specialize(block, &basis, t.as_ref().unwrap(), lookup, &context))
                .collect();
            if copies.iter().any(|c| c.is_none()) {
                continue;
            }

            for index in 0..incoming.len() {
                let predecessor = rewritten
                    .get(&incoming[index].id)
                    .cloned()
                    .unwrap_or_else(|| incoming[index].clone());
                let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &predecessor.statements.last().unwrap().kind
                else {
                    continue;
                };
                let (condition, true_block, false_block) =
                    (condition.clone(), *true_block, *false_block);
                if index == 0 {
                    rewritten.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            copies[index].clone().unwrap(),
                            block.exception_successors.clone(),
                        ),
                    );
                    continue;
                }

                let id = next_id;
                next_id += 1;
                added.push(SemanticBlock::with_exception_successors(
                    id,
                    copies[index].clone().unwrap(),
                    block.exception_successors.clone(),
                ));
                let mut statements: Vec<SemanticStatement> = predecessor.statements.to_vec();
                let last_index = statements.len() - 1;
                statements[last_index] = SemanticStatement {
                    kind: SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block: if true_block == block.id {
                            id
                        } else {
                            true_block
                        },
                        false_block: if false_block == block.id {
                            id
                        } else {
                            false_block
                        },
                    },
                    evidence: statements[last_index].evidence.clone(),
                };
                rewritten.insert(
                    predecessor.id,
                    SemanticBlock::with_exception_successors(
                        predecessor.id,
                        Arc::from(statements),
                        predecessor.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            return method;
        }

        let mut blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone())
            })
            .collect();
        blocks.extend(added);
        super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks)
    }

    /// 语句里第一处还没解成字段的访存的基址（静态类型是某个类）。
    fn access_basis(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        if let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
            && name.as_ref() == "store.unknown"
            && arguments.len() == 3
            && matches!(
                &arguments[1].ty,
                TypeConstraint::ManagedReference { ty: Some(_), .. }
            )
            && SemanticConstants::try_int64(&arguments[2]).is_some()
        {
            return Some(Arc::new(arguments[1].clone()));
        }

        for root in SemanticExpressionWalk::roots(statement) {
            for expression in SemanticExpressionWalk::all(Some(&root)) {
                if let Some((basis, _offset)) = Self::try_managed_load_base_offset(&expression) {
                    return Some(basis);
                }
            }
        }
        None
    }

    fn try_managed_load_base_offset(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" {
            return None;
        }

        if arguments.len() == 2
            && matches!(
                &arguments[0].ty,
                TypeConstraint::ManagedReference { ty: Some(_), .. }
            )
            && let Some(direct_off) = SemanticConstants::try_int64(&arguments[1])
        {
            return Some((Arc::new(arguments[0].clone()), direct_off));
        }

        if arguments.len() == 1 {
            let addr = &arguments[0];
            let (l, r) = match &addr.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+" => (left.clone(), right.clone()),
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: n,
                    arguments: a,
                    ..
                } if n.as_ref() == "ptr.add" && a.len() == 2 => {
                    (Arc::new(a[0].clone()), Arc::new(a[1].clone()))
                }
                _ => return None,
            };
            if matches!(&l.ty, TypeConstraint::ManagedReference { ty: Some(_), .. })
                && let Some(r_off) = SemanticConstants::try_int64(&r)
            {
                return Some((l, r_off));
            }
            if matches!(&r.ty, TypeConstraint::ManagedReference { ty: Some(_), .. })
                && let Some(l_off) = SemanticConstants::try_int64(&l)
            {
                return Some((r, l_off));
            }
        }

        None
    }

    /// 这条边上类型测试证明的类型：
    /// - `(x as D) != null` 为真进来，或 `== null` 为假进来；
    /// - `x.GetType() == typeof(D)`（或 `metadata.type:D`）为真进来，或 `!=` 为假进来。
    fn tested_type(
        predecessor: &SemanticBlock,
        target: i32,
        basis: &Arc<SemanticExpression>,
    ) -> Option<TypeKey> {
        let Some(last) = predecessor.statements.last() else {
            return None;
        };
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            return None;
        };
        if true_block == false_block {
            return None;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        let comparison = operator.as_ref();
        if comparison != "!=" && comparison != "==" {
            return None;
        }

        if let SemanticExpressionKind::Unary {
            operator: uop,
            operand: value,
            ..
        } = &left.kind
            && uop.as_ref() == "as"
            && let TypeConstraint::ManagedReference {
                ty: Some(as_type), ..
            } = &left.ty
            && matches!(
                &right.kind,
                SemanticExpressionKind::Constant { value, .. }
                    if matches!(value, ConstValue::Null)
                        || matches!(value, ConstValue::I8(0) | ConstValue::I16(0) | ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U8(0) | ConstValue::U16(0) | ConstValue::U32(0) | ConstValue::U64(0))
            )
        {
            let taken = if comparison == "!=" {
                *true_block
            } else {
                *false_block
            };
            if taken == target && SemanticDefinitions::structurally_equal(value, basis) {
                return Some(as_type.clone());
            }
        }

        if let Some(exact_type) = Self::try_exact_type_comparison(left, right, basis)
            .or_else(|| Self::try_exact_type_comparison(right, left, basis))
        {
            let taken = if comparison == "==" {
                *true_block
            } else {
                *false_block
            };
            if taken == target {
                return Some(exact_type);
            }
        }

        None
    }

    fn try_exact_type_comparison(
        get_type_side: &Arc<SemanticExpression>,
        token_side: &Arc<SemanticExpression>,
        basis: &Arc<SemanticExpression>,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method: call_method,
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &get_type_side.kind
        else {
            return None;
        };
        if !arguments.is_empty() {
            return None;
        }
        let is_get_type = call_method
            .as_ref()
            .is_some_and(|m| m.name.as_ref() == "GetType")
            || display_name.as_ref() == "GetType";
        if !is_get_type || !SemanticDefinitions::structurally_equal(receiver, basis) {
            return None;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &token_side.kind
            && let Some((assembly, full_name)) =
                super::allocation_ctor_folding::try_parse_type_usage_name(name)
            && let Some(parsed_type) =
                super::allocation_ctor_folding::type_key_from_full_name(&assembly, &full_name)
        {
            return Some(parsed_type);
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &token_side.kind
            && name.starts_with("metadata.type")
            && let TypeConstraint::ManagedReference {
                ty: Some(token_type),
                ..
            } = &token_side.ty
        {
            return Some(token_type.clone());
        }

        None
    }

    /// 这块在已知基址是 `type` 时的样子；有访存解不成那个类型的字段就是 null。
    fn specialize(
        block: &SemanticBlock,
        basis: &Arc<SemanticExpression>,
        ty: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<[SemanticStatement]>> {
        let failed = Cell::new(false);
        let receiver = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: basis.clone(),
            },
            TypeConstraint::ManagedReference {
                ty: Some(ty.clone()),
                evidence: basis.evidence.clone(),
            },
            basis.evidence.clone(),
        ));

        let field_at = |offset: i64, width: i32| -> Option<Arc<SemanticExpression>> {
            if let Some(field) = lookup.find_instance_field(ty, offset, Some(context)) {
                let width_ok = width <= 0
                    || FrameSlotPromotion::width(&field.ty) == Some(width)
                    || matches!(&field.ty, TypeConstraint::ManagedValue { ty: mv, .. }
                        if lookup.unboxed_instance_size(mv, Some(context)) == Some(width));
                if width_ok {
                    return Some(Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: field.key.clone(),
                            receiver: Some(receiver.clone()),
                            is_static: false,
                        },
                        field.ty.clone(),
                        basis.evidence.clone(),
                    )));
                }
            }
            failed.set(true);
            None
        };

        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        for statement in block.statements.iter() {
            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
                && name.as_ref() == "store.unknown"
                && arguments.len() == 3
                && SemanticDefinitions::structurally_equal(&Arc::new(arguments[1].clone()), basis)
                && let Some(stored) = SemanticConstants::try_int64(&arguments[2])
            {
                if let Some(written) = field_at(stored, *access_width) {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: written,
                            value: Arc::new(arguments[0].clone()),
                        },
                        evidence: statement.evidence.clone(),
                    });
                }
                continue;
            }

            statements.push(SemanticExpressionRewrite::statement(
                statement,
                &|expression| {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, access_width, ..
                    } = &expression.kind
                        && name.as_ref() == "load.unknown"
                        && let Some((from, read)) = Self::try_managed_load_base_offset(&expression)
                        && SemanticDefinitions::structurally_equal(&from, basis)
                    {
                        return field_at(read, *access_width).unwrap_or_else(|| expression.clone());
                    }
                    expression
                },
                false,
            ));
        }

        if failed.get() {
            None
        } else {
            Some(Arc::from(statements))
        }
    }
}
