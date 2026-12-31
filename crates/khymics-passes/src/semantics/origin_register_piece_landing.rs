//! Port of `Khymics.Decompiler/Semantics/OriginRegisterPieceLanding.cs`.
//!
//! 拼在一颗寄存器里的几颗标量（docs/ORIGIN_ENGINE.md §8.3，寄存器字节模型的第一块）。
//! 相邻的几个小字段，编译器常用一条宽指令一起搬：`ldr d0, [常量池]; str d0, [obj, #0x10]` 一次写下两个 int 字段，
//! 各条路只把自己的那 8 个字节装进同一颗寄存器再汇到同一条 `str`。那颗寄存器里不是「一个 64 位的值」，是几颗标量并排放着；
//! 每颗标量是什么、多宽，由写它的那条存储落在哪几个字段上定（消费者切片）。
//! 这颗局部的每一次使用都是这样一条整颗存储（切法相同）、每一次赋值都说得出每一片是什么时，把它按片拆成几颗局部——
//! 赋值各拆成几句，存储换成逐字段赋值。常量按字段的类型读（int 是整数、float 是 IEEE 位型、枚举是成员），不看位型「像不像」。
//! 有一处说不出就整颗不动。

use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use crate::analysis::origins::linear_form::OriginRootKind;
use crate::analysis::origins::origin_analysis::{AddressKind, OriginFacts};
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::origins::origin_types::OriginTypes;

use super::access_path_folding::AccessPathFolding;
use super::frame_slot_promotion::FrameSlotPromotion;
use super::hfa_return_use_folding::HfaReturnUseFolding;
use super::origin_frame_nodes::OriginFrameNodes;
use super::semantic_resolvers::{
    IConstantMemoryReader, IInstanceFieldLookup, InstanceFieldBinding,
};
use super::value_image_decoding::ValueImageDecoding;

/// 一片：在那颗值里的位移、字节数、落在哪个字段上。
struct Piece {
    offset: i32,
    width: i32,
    field: InstanceFieldBinding,
}

/// 一条整颗存储：在哪一块第几句、写到哪个对象上、切成哪几片。
struct Store {
    block: i32,
    index: usize,
    receiver: Arc<SemanticExpression>,
    pieces: Arc<[Piece]>,
}

pub struct OriginRegisterPieceLanding;

impl OriginRegisterPieceLanding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        memory: Option<&dyn IConstantMemoryReader>,
    ) -> (SemanticMethod, i32) {
        let (Some(facts), Some(types)) = (OriginScope::current(), OriginScope::current_types())
        else {
            return (method, 0);
        };
        let Some(lookup) = lookup else {
            return (method, 0);
        };
        let has_whole_store = method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|statement| Self::is_whole_store(statement))
        });
        if !has_whole_store {
            return (method, 0);
        }
        let context = method.method.declaring_type.clone();

        let mut stores: HashMap<i32, Vec<Store>> = HashMap::default();
        let mut assignments: HashMap<i32, Vec<(i32, usize)>> = HashMap::default();
        let mut reads: HashMap<i32, i32> = HashMap::default();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let mut count_reads = |node: &SemanticExpression| {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        *reads.entry(*id).or_insert(0) += 1;
                    }
                };
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. }) =>
                    {
                        let target_id = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        assignments
                            .entry(target_id)
                            .or_default()
                            .push((block.id, index));
                        SemanticExpressionWalk::for_each(Some(value), &mut count_reads);
                    }
                    _ => {
                        SemanticExpressionWalk::for_each_statement(statement, &mut count_reads)
                    }
                }

                if Self::is_whole_store(statement)
                    && let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                    && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
                    && let Some((receiver, pieces)) =
                        Self::layout(statement, &facts, &types, lookup, &context)
                {
                    let carrier_id = match &arguments[0].kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!(),
                    };
                    stores.entry(carrier_id).or_default().push(Store {
                        block: block.id,
                        index,
                        receiver,
                        pieces,
                    });
                }
            }
        }

        let blocks: HashMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut replaced: HashMap<(i32, usize), Vec<SemanticStatement>> = HashMap::default();
        let mut next = HfaReturnUseFolding::next_local_id(&method);
        let mut landed = 0i32;

        let mut store_ids: Vec<i32> = stores.keys().copied().collect();
        store_ids.sort_unstable();
        for id in store_ids {
            let uses = &stores[&id];
            // 每一次使用都是一条整颗存储（存储那一句里它只出现一次：当值），切法都一样；至少有一次赋值。
            if reads.get(&id).copied().unwrap_or(0) != uses.len() as i32 {
                continue;
            }
            let Some(defined) = assignments.get(&id) else {
                continue;
            };
            if uses
                .iter()
                .any(|use_site| !Self::same_cut(&use_site.pieces, &uses[0].pieces))
            {
                continue;
            }

            let cut = uses[0].pieces.clone();
            let total = cut.last().map(|p| p.offset + p.width).unwrap_or(0);
            let carrier = match &blocks[&uses[0].block].statements[uses[0].index].kind {
                SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments[0].clone(),
                _ => continue,
            };
            let locals: Vec<Arc<SemanticExpression>> = cut
                .iter()
                .enumerate()
                .map(|(order, piece)| {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: next + order as i32,
                            preferred_name: Some(piece.field.key.name.clone()),
                            ssa_identity: 0,
                        },
                        ty: piece.field.ty.clone(),
                        evidence: carrier.evidence.clone(),
                    })
                })
                .collect();

            let mut rewritten: HashMap<(i32, usize), Vec<SemanticStatement>> = HashMap::default();
            let mut complete = true;
            for (block, index) in defined {
                let assign = &blocks[block].statements[*index];
                let SemanticStatementKind::Assign { value, .. } = &assign.kind else {
                    complete = false;
                    break;
                };
                let undefined_value = Self::undefined(value, &assignments, &blocks);
                let Some(values) = Self::slices(
                    &undefined_value,
                    &cut,
                    total,
                    &facts,
                    lookup,
                    memory,
                    &context,
                ) else {
                    complete = false;
                    break;
                };
                rewritten.insert(
                    (*block, *index),
                    locals
                        .iter()
                        .zip(values.iter())
                        .map(|(local, value)| SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: local.clone(),
                                value: value.clone(),
                            },
                            evidence: assign.evidence.clone(),
                        })
                        .collect(),
                );
            }
            if !complete {
                continue;
            }

            for use_site in uses {
                let store_statement = &blocks[&use_site.block].statements[use_site.index];
                rewritten.insert(
                    (use_site.block, use_site.index),
                    use_site
                        .pieces
                        .iter()
                        .enumerate()
                        .map(|(order, piece)| SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Field {
                                        key: piece.field.key.clone(),
                                        receiver: Some(use_site.receiver.clone()),
                                        is_static: false,
                                    },
                                    ty: piece.field.ty.clone(),
                                    evidence: store_statement.evidence.clone(),
                                }),
                                value: locals[order].clone(),
                            },
                            evidence: store_statement.evidence.clone(),
                        })
                        .collect(),
                );
            }

            for (at, statements) in rewritten {
                replaced.insert(at, statements);
            }
            next += cut.len() as i32;
            landed += 1;
        }

        if landed == 0 {
            return (method, 0);
        }

        let result_blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                if !(0..block.statements.len())
                    .any(|index| replaced.contains_key(&(block.id, index)))
                {
                    return block.clone();
                }
                let mut statements: Vec<SemanticStatement> = Vec::new();
                for (index, statement) in block.statements.iter().enumerate() {
                    if let Some(instead) = replaced.get(&(block.id, index)) {
                        statements.extend(instead.iter().cloned());
                    } else {
                        statements.push(statement.clone());
                    }
                }
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();

        (
            AccessPathFolding::with_blocks(&method, result_blocks),
            landed,
        )
    }

    // 赋进来的是另一颗局部、而那颗局部每一次赋的都是「没有定义」的占位（被调用破坏的寄存器经汇合抄过来）：它也没有定义。
    fn undefined(
        value: &Arc<SemanticExpression>,
        assignments: &HashMap<i32, Vec<(i32, usize)>>,
        blocks: &HashMap<i32, &SemanticBlock>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Local { id, .. } = &value.kind else {
            return value.clone();
        };
        let Some(sources) = assignments.get(id) else {
            return value.clone();
        };
        let origins: Vec<Arc<SemanticExpression>> = sources
            .iter()
            .filter_map(
                |(block, index)| match &blocks[block].statements[*index].kind {
                    SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
                    _ => None,
                },
            )
            .collect();
        if !origins.is_empty()
            && origins
                .iter()
                .all(|origin| matches!(&origin.kind, SemanticExpressionKind::Unknown { .. }))
        {
            origins[0].clone()
        } else {
            value.clone()
        }
    }

    /// 一条指令把一颗局部整颗写进内存（降层记了值的个数是 1、宽度至少 2 字节）。
    fn is_whole_store(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, value_count: 1, access_width, arguments, .. }
            if name.as_ref() == "store.unknown"
                && *access_width >= 2
                && !arguments.is_empty()
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. }))
    }

    fn same_cut(left: &[Piece], right: &[Piece]) -> bool {
        left.len() == right.len()
            && left.iter().zip(right.iter()).all(|(a, b)| {
                a.offset == b.offset
                    && a.width == b.width
                    && TypeConstraintShape::same(Some(&a.field.ty), Some(&b.field.ty))
            })
    }

    /// 这条存储写的那段字节正好是某个对象上连着的几个标量字段（至少两个，中间没有空档，首尾对齐）：对象的写法与切法。
    fn layout(
        store: &SemanticStatement,
        facts: &OriginFacts,
        types: &OriginTypes,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(Arc<SemanticExpression>, Arc<[Piece]>)> {
        let operation = OriginFrameNodes::store_operation(facts, store)?;
        let site = facts.site_of_operation(&operation)?;
        let SemanticStatementKind::StoreIntrinsic {
            arguments,
            access_width,
            ..
        } = &store.kind
        else {
            return None;
        };
        if site.values.len() != 1 || site.size != *access_width {
            return None;
        }
        let classified = facts.classify(&types.through(&site.address));
        if classified.kind != AddressKind::Rooted {
            return None;
        }
        let root = classified.base;
        let start = classified.offset;
        let owner = types.type_of(root).object()?;
        if lookup.is_value_type(&owner, Some(context)) != Some(false) {
            return None;
        }

        let receiver = if root.kind == OriginRootKind::Entry {
            OriginScope::entry_expression(root.value).map(Arc::new)
        } else {
            let named = Arc::new(arguments[1].clone());
            let form = OriginScope::form_of(&named)?;
            let (held, moved) = form.try_single_root()?;
            (moved == 0 && held == root).then_some(named)
        }?;
        let receiver: Arc<SemanticExpression> = receiver;

        let mut pieces: Vec<Piece> = Vec::new();
        let mut cursor = start;
        let end = start + site.size as i64;
        while cursor < end {
            let binding = lookup.find_instance_field(&owner, cursor, Some(context))?;
            let width = Self::scalar_width(&binding.ty, lookup, context)?;
            if width <= 0 || cursor + width as i64 > end {
                return None;
            }
            pieces.push(Piece {
                offset: (cursor - start) as i32,
                width,
                field: binding,
            });
            cursor += width as i64;
        }
        if pieces.len() >= 2 {
            Some((receiver, Arc::from(pieces)))
        } else {
            None
        }
    }

    /// 标量字段占几个字节：整数 / 浮点 / 枚举 / 引用按类型；写成值类型键的基元与枚举按体积。
    fn scalar_width(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        if let Some(width) = FrameSlotPromotion::width(ty) {
            return Some(width);
        }
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty {
            let size = lookup.unboxed_instance_size(key, Some(context))?;
            if size > 0
                && size <= 8
                && ValueImageDecoding::literal(
                    ty,
                    &vec![0u8; size as usize],
                    lookup,
                    Some(context),
                    &EvidenceSet::empty(),
                )
                .is_some()
            {
                return Some(size);
            }
        }
        None
    }

    /// 赋进来的这颗值按 `cut` 切出来的各片；有一片说不出为空。
    fn slices(
        value: &Arc<SemanticExpression>,
        cut: &[Piece],
        total: i32,
        facts: &OriginFacts,
        lookup: &dyn IInstanceFieldLookup,
        memory: Option<&dyn IConstantMemoryReader>,
        context: &TypeKey,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        // 没有定义的值（入口时寄存器里的残值、被调用破坏的）：各片也没有定义。
        if matches!(&value.kind, SemanticExpressionKind::Unknown { .. }) {
            return Some(
                cut.iter()
                    .map(|piece| {
                        let mut undefined = (**value).clone();
                        undefined.ty = piece.field.ty.clone();
                        Arc::new(undefined)
                    })
                    .collect(),
            );
        }

        let image = Self::image(value, total, facts, memory)?;
        let mut slices = Vec::new();
        for piece in cut {
            let literal = ValueImageDecoding::literal(
                &piece.field.ty,
                &image[piece.offset as usize..(piece.offset + piece.width) as usize],
                lookup,
                Some(context),
                &value.evidence,
            )?;
            slices.push(literal);
        }
        Some(slices)
    }

    /// 这颗值的前 `total` 个字节是编译期就定下的：只读段上的读，或立即数 / 按排列广播的立即数。
    fn image(
        value: &Arc<SemanticExpression>,
        total: i32,
        facts: &OriginFacts,
        memory: Option<&dyn IConstantMemoryReader>,
    ) -> Option<Vec<u8>> {
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
            && let Some(memory) = memory
            && let Some(form) = OriginScope::form_of(value)
            && let Some((root, offset)) = form.try_single_root()
            && offset == 0
            && root.kind == OriginRootKind::Memory
            && let Some(site) = facts.load_of(root.value)
            && site.size >= total
            && let classified = facts.classify(&site.address)
            && classified.kind == AddressKind::Image
            && memory.is_read_only(classified.offset as u64, total)
            && let Some(data) = memory.try_read(classified.offset as u64, total)
            && (data.len() as i32) >= total
        {
            return Some(data);
        }

        let (image, defined) = ValueImageDecoding::try_image(value)?;
        if defined >= total && (image.len() as i32) >= total {
            Some(image)
        } else {
            None
        }
    }
}
