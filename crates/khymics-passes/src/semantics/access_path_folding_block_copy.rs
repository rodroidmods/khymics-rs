//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.BlockCopy.cs`.
//!
//! `FrameAddressSlotFolding::frame_offset` 与
//! `FrameByteIntervals::{conservative_store_width, conservative_load_width}`（F2）
//! 均已落地并按 C# 签名引用；宽度的两个调用在 C# 本就无 lookup/context 实参
//! （`ConservativeLoadWidth(access)` / `ConservativeStoreWidth(store)` 无参重载），
//! Rust 侧传 `(None, None)` 与之等价。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::access_path_facts::{AccessPathFacts, same_type};
use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::linear_address::AddressEvaluator;
use super::semantic_resolvers::IInstanceFieldLookup;

impl AccessPathFolding {
    /// il2cpp 的 `a[i] = b[j]`：元素先整颗抄进帧上的临时，紧接着抄到目的。两次就是一次拷贝。
    pub(crate) fn forward_frame_block_copies(method: SemanticMethod) -> SemanticMethod {
        let mut definitions: Option<IndexMap<i32, Arc<SemanticExpression>>> = None;
        let mut rewritten: Option<IndexMap<i32, SemanticBlock>> = None;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            if statements.len() < 2 {
                continue;
            }
            for index in (0..statements.len() - 1).rev() {
                let (temporary, source, length) = match &statements[index].kind {
                    SemanticStatementKind::Expression { value } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if (name.as_ref() == "call.memcpy" || name.as_ref() == "call.memmove") && arguments.len() == 3) =>
                    {
                        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                            &value.kind
                        else {
                            unreachable!()
                        };
                        (
                            Arc::new(arguments[0].clone()),
                            Arc::new(arguments[1].clone()),
                            Arc::new(arguments[2].clone()),
                        )
                    }
                    _ => continue,
                };
                let (target, again, repeated) = match &statements[index + 1].kind {
                    SemanticStatementKind::Expression { value } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if (name.as_ref() == "call.memcpy" || name.as_ref() == "call.memmove") && arguments.len() == 3) =>
                    {
                        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                            &value.kind
                        else {
                            unreachable!()
                        };
                        (
                            Arc::new(arguments[0].clone()),
                            Arc::new(arguments[1].clone()),
                            Arc::new(arguments[2].clone()),
                        )
                    }
                    _ => continue,
                };
                let (Some(size), Some(same)) = (
                    AccessPathFacts::try_integer(&length),
                    AccessPathFacts::try_integer(&repeated),
                ) else {
                    continue;
                };
                if size != same {
                    continue;
                }
                if definitions.is_none() {
                    let mut map: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
                    let mut counts: IndexMap<i32, i32> = IndexMap::new();
                    for b in &method.blocks {
                        for s in b.statements.iter() {
                            if let SemanticStatementKind::Assign {
                                target: t,
                                value: v,
                            } = &s.kind
                                && let SemanticExpressionKind::Local { id, .. } = &t.kind
                            {
                                *counts.entry(*id).or_insert(0) += 1;
                                map.insert(*id, v.clone());
                            }
                        }
                    }
                    for id in counts.keys() {
                        if counts[id] != 1 {
                            map.shift_remove(id);
                        }
                    }
                    definitions = Some(map);
                }
                let definitions = definitions.as_ref().unwrap();
                let frame_offset = |e: &Arc<SemanticExpression>| {
                    super::frame_address_slot_folding::FrameAddressSlotFolding::frame_offset(
                        e,
                        definitions,
                        0,
                    )
                };
                let Some(start) = frame_offset(&temporary) else {
                    continue;
                };
                if frame_offset(&again) != Some(start) {
                    continue;
                }
                if Self::touches_frame_range(
                    &method,
                    start,
                    start.wrapping_add(size),
                    &[temporary.clone(), again.clone()],
                    definitions,
                ) {
                    continue;
                }
                // 经帧临时槽中转的两次 memcpy 合并时必须使用重叠安全的 call.memmove 语义。
                let second = match &statements[index + 1].kind {
                    SemanticStatementKind::Expression { value } => value.clone(),
                    _ => unreachable!(),
                };
                let mut kind = second.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &mut kind
                {
                    *name = Arc::from("call.memmove");
                    *arguments = Arc::from(vec![
                        (*target).clone(),
                        (*source).clone(),
                        (*length).clone(),
                    ]);
                }
                let copy = SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(SemanticExpression {
                            kind,
                            ty: second.ty.clone(),
                            evidence: second.evidence.clone(),
                        }),
                    },
                    evidence: statements[index + 1].evidence.clone(),
                };
                statements.remove(index);
                statements[index] = copy;
                rewritten.get_or_insert_with(IndexMap::new).insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: statements.clone().into(),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        match rewritten {
            None => method,
            Some(rewritten) => Self::with_blocks(
                &method,
                method
                    .blocks
                    .iter()
                    .map(|b| rewritten.get(&b.id).cloned().unwrap_or_else(|| b.clone()))
                    .collect(),
            ),
        }
    }

    /// 方法里除这几个实参之外有没有地址落进帧区间。
    fn touches_frame_range(
        method: &SemanticMethod,
        start: i64,
        end: i64,
        except: &[Arc<SemanticExpression>],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        fn frame_offset(
            e: &Arc<SemanticExpression>,
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        ) -> Option<i64> {
            super::frame_address_slot_folding::FrameAddressSlotFolding::frame_offset(
                e,
                definitions,
                0,
            )
        }
        fn touches(
            expression: &Arc<SemanticExpression>,
            start: i64,
            end: i64,
            except: &[Arc<SemanticExpression>],
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        ) -> bool {
            if except.iter().any(|e| Arc::ptr_eq(e, expression)) {
                return false;
            }
            if let Some(offset) = frame_offset(expression, definitions)
                && offset >= start
                && offset < end
            {
                return true;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.starts_with("load.")
                && !arguments.is_empty()
                && arguments.len() <= 2
                && (arguments.len() == 1 || AccessPathFacts::try_integer(&arguments[1]).is_some())
            {
                let at = if arguments.len() == 2 {
                    AccessPathFacts::try_integer(&arguments[1]).unwrap_or(0)
                } else {
                    0
                };
                let address = Arc::new(arguments[0].clone());
                if let Some(based) = frame_offset(&address, definitions) {
                    let load_start = based.wrapping_add(at);
                    let load_end = load_start.wrapping_add(
                        super::frame_byte_intervals::FrameByteIntervals::conservative_load_width(
                            expression, None, None,
                        ) as i64,
                    );
                    if load_start < end && start < load_end {
                        return true;
                    }
                }
            }
            SemanticExpressionWalk::children(expression)
                .iter()
                .any(|c| touches(c, start, end, except, definitions))
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                    && arguments.len() >= 2
                {
                    let has_disp = arguments.len() >= 3
                        && AccessPathFacts::try_integer(&arguments[arguments.len() - 1]).is_some();
                    let disp = if has_disp {
                        AccessPathFacts::try_integer(&arguments[arguments.len() - 1]).unwrap_or(0)
                    } else {
                        0
                    };
                    let addr_expr = Arc::new(
                        arguments[if has_disp {
                            arguments.len() - 2
                        } else {
                            arguments.len() - 1
                        }]
                        .clone(),
                    );
                    if !except.iter().any(|e| Arc::ptr_eq(e, &addr_expr))
                        && let Some(store_base) = frame_offset(&addr_expr, definitions)
                    {
                        let store_start = store_base.wrapping_add(disp);
                        let store_end = store_start.wrapping_add(
                            super::frame_byte_intervals::FrameByteIntervals::conservative_store_width(
                                statement, None, None,
                            ) as i64,
                        );
                        if store_start < end && start < store_end {
                            return true;
                        }
                    }
                }
                for root in SemanticExpressionWalk::roots(statement) {
                    if touches(&root, start, end, except, definitions) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// 末尾的范式：`memcpy(目的, 源, n)` 两头各是一颗值类型的存储、类型相同、n 正好是它的体积时，就是赋值。
    pub fn normalize_value_block_copies(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let is_block_copy = |statement: &SemanticStatement| matches!(&statement.kind, SemanticStatementKind::Expression { value } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if (name.as_ref() == "call.memcpy" || name.as_ref() == "call.memmove") && arguments.len() == 3));
        if !method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .any(is_block_copy)
        {
            return method;
        }
        let mut resolver =
            AccessPathResolver::new(lookup.clone(), Some(method.method.declaring_type.clone()));
        let facts = Arc::new(AccessPathFacts::new(&method, Some(Arc::clone(&lookup))));
        let chunk_copied = Self::chunk_copied_locals(&method, &facts);
        let mut evaluator = AddressEvaluator::new(facts.clone());
        evaluator.chunk_copied = chunk_copied;
        let mut rewritten: Option<IndexMap<i32, SemanticBlock>> = None;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut block_changed = false;
            for index in 0..block.statements.len() {
                let statement = &block.statements[index];
                if !is_block_copy(statement) {
                    continue;
                }
                evaluator.use_site = Some((block.id, index as i32));
                evaluator.statement = Some(statement.clone());
                if let Some(assignment) =
                    Self::try_block_copy(statement, &mut evaluator, &mut resolver)
                        .or_else(|| Self::local_copy(statement, &resolver))
                {
                    statements[index] = assignment;
                    block_changed = true;
                }
            }
            if block_changed {
                rewritten.get_or_insert_with(IndexMap::new).insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: statements.into(),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        match rewritten {
            None => method,
            Some(rewritten) => Self::with_blocks(
                &method,
                method
                    .blocks
                    .iter()
                    .map(|b| rewritten.get(&b.id).cloned().unwrap_or_else(|| b.clone()))
                    .collect(),
            ),
        }
    }

    /// 两头都是值类型局部（末尾没有后续了）。
    fn local_copy(
        statement: &SemanticStatement,
        resolver: &AccessPathResolver,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
            return None;
        };
        if arguments.len() != 3 {
            return None;
        }
        let (target, source) = (&arguments[0], &arguments[1]);
        let TypeConstraint::ManagedValue {
            ty: target_type, ..
        } = &target.ty
        else {
            return None;
        };
        let TypeConstraint::ManagedValue {
            ty: source_type, ..
        } = &source.ty
        else {
            return None;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. })
            || !matches!(source.kind, SemanticExpressionKind::Local { .. })
        {
            return None;
        }
        let size = AccessPathFacts::try_integer(&arguments[2])?;
        if !same_type(Some(target_type), Some(source_type)) {
            return None;
        }
        if resolver.value_size(target_type) != Some(size as i32) {
            return None;
        }
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(target.clone()),
                value: Arc::new(source.clone()),
            },
            evidence: value.evidence.clone(),
        })
    }

    /// `il2cpp_codegen_memcpy(目的, 源, n)` 整颗搬一个值类型时就是一次赋值。
    pub(crate) fn try_block_copy(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !(name.as_ref() == "call.memcpy" || name.as_ref() == "call.memmove")
            || arguments.len() != 3
        {
            return None;
        }
        let size = AccessPathFacts::try_integer(&arguments[2])?;
        if size <= 0 || size > i32::MAX as i64 {
            return None;
        }
        let (target, source) = (
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
        );
        if matches!(target.kind, SemanticExpressionKind::Local { .. })
            && matches!(source.kind, SemanticExpressionKind::Local { .. })
        {
            return None;
        }
        let slot = |argument: &Arc<SemanticExpression>,
                    resolver: &mut AccessPathResolver,
                    evaluator: &mut AddressEvaluator|
         -> Option<Arc<SemanticExpression>> {
            if matches!(argument.ty, TypeConstraint::ManagedValue { .. })
                && matches!(
                    argument.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                )
            {
                return Some(argument.clone());
            }
            let (address, _) = evaluator.evaluate(argument);
            let address = address?;
            if address.base.is_none() {
                return None;
            }
            Self::resolve_sized(
                resolver,
                &address,
                &TypeConstraint::unknown(value.evidence.clone()),
                &value.evidence,
                size as i32,
                false,
            )
        };
        let to = slot(&target, resolver, evaluator)?;
        let from = slot(&source, resolver, evaluator)?;
        let TypeConstraint::ManagedValue {
            ty: target_type, ..
        } = &to.ty
        else {
            return None;
        };
        let TypeConstraint::ManagedValue {
            ty: source_type, ..
        } = &from.ty
        else {
            return None;
        };
        if !same_type(Some(target_type), Some(source_type)) {
            return None;
        }
        if resolver.value_size(target_type) != Some(size as i32) {
            return None;
        }
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: to,
                value: from,
            },
            evidence: value.evidence.clone(),
        })
    }
}

// 避免未用集合别名警告。
#[allow(dead_code)]
type _UnusedBlockCopy = HashSet<i32>;
