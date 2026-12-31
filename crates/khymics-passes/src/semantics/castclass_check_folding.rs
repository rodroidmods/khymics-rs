//! Port of `Khymics.Decompiler/Semantics/CastclassCheckFolding.cs`.
//!
//! il2cpp 内联的 `CastclassClass`：先比继承深度 `klass(x)->typeHierarchyDepth < T->typeHierarchyDepth`，
//! 再比槽 `klass(x)->typeHierarchy[T->typeHierarchyDepth - 1] != T`，任何一条成立就
//! `RaiseInvalidCastException(x, T)`——一次已证不返回、头两个实参正是被测对象与被测类的调用。密封类的
//! `CastclassSealed` 直接比 `klass(x) != T`，失败一侧相同。
//! 源码里那只是 `(T)x`：转换本身在失败时抛 InvalidCastException，检查不是用户写的。
//! 检查删掉，转换不能跟着丢：证明类型的那一比（继承槽 == T，或密封类 klass(x) == T）之后写下 `y = (T)x`，
//! 受它支配的块里对 x 的使用换成 y。
//! `(x as T).M()`：内联 `IsInstClass` 的两比失败都给 null，紧跟的 `NullCheck` 让它们同 x 的判空一起落到
//! `throw new NullReferenceException()`。检查同样删掉，证明处写 `y = x as T`。
//! 对不上（比的不是同一个对象 / 同一个类、失败一侧还做了别的事）就不动。
//!
//! NOTE(port): `ImplicitCheckFolding.ThrowsNullReference`（F8）在其文件 deferred 未落地，
//! 本文件以本地等价 `throws_null_reference` 承担（逻辑逐字：沿 goto 至多 4 跳找
//! `throw new NullReferenceException()`）；`RgctxTypeFolding.TypeSlot` 待该文件主体完成后切换。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, SyntheticNoreturn, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::il2cpp_class_facts::Il2CppClassFacts;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IStaticFieldLookup;

#[derive(Clone, Debug)]
pub struct CastclassCheckFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl CastclassCheckFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

struct CastSite {
    block: i32,
    instance: Arc<SemanticExpression>,
    ty: TypeKey,
    conversion: String,
}

#[derive(Default)]
struct FailureInfo {
    instance: Option<Arc<SemanticExpression>>,
    klass: Option<Arc<SemanticExpression>>,
    fail_when_true: bool,
    proves: bool,
}

pub struct CastclassCheckFolding;

impl CastclassCheckFolding {
    pub fn apply(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
    ) -> CastclassCheckFoldingResult {
        let Some(layout) = layout else {
            return CastclassCheckFoldingResult::new(method, 0);
        };
        let (Some(table), Some(depth)) = (
            layout.type_hierarchy_displacement(),
            layout.type_hierarchy_depth_displacement(),
        ) else {
            return CastclassCheckFoldingResult::new(method, 0);
        };

        let definitions = SemanticDefinitions::collect(&method);
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut casts: Vec<CastSite> = Vec::new();

        for block in &method.blocks {
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                continue;
            };
            let (condition, true_block, false_block) =
                (condition.clone(), *true_block, *false_block);

            let failure = Self::failure(&condition, &definitions, table, depth);
            let (Some(instance), Some(klass)) = (failure.instance.clone(), failure.klass.clone())
            else {
                continue;
            };
            let failing = if failure.fail_when_true {
                true_block
            } else {
                false_block
            };
            let success = if failure.fail_when_true {
                false_block
            } else {
                true_block
            };

            let conversion: Option<&str> = if failing == success {
                None
            } else if Self::raises_invalid_cast(failing, &instance, &klass, &blocks, &definitions) {
                Some("cast")
            } else if Self::throws_null_reference(failing, &blocks) {
                Some("as")
            } else {
                None
            };
            let Some(conversion) = conversion else {
                continue;
            };

            let mut new_statements: Vec<khymics_core::ir::SemanticStatement> =
                block.statements[..block.statements.len() - 1].to_vec();
            new_statements.push(khymics_core::ir::SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: success,
                },
                evidence: last.evidence.clone(),
            });
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(new_statements),
                    block.exception_successors.clone(),
                ),
            );
            if failure.proves
                && let Some(ty) = Self::tested_type(&klass, &definitions, &method.method, layout)
            {
                casts.push(CastSite {
                    block: block.id,
                    instance,
                    ty,
                    conversion: conversion.to_string(),
                });
            }
        }

        if rewritten.is_empty() {
            return CastclassCheckFoldingResult::new(method, 0);
        }

        let folded_method = SemanticReachability::keep_reachable(&method, &rewritten);
        let folded_count = rewritten.len() as i32;

        // 证明之后 clang 有时把 IsInstClass 的值再算一遍（`slot == T ? x : null`）：受证明支配时恒为真，就是 x。
        let rechecked = |expression: &Arc<SemanticExpression>| -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, TypeKey)> {
            let SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } = &expression.kind else {
                return None;
            };
            if name.as_ref() != "ssa.select" || arguments.len() != 3 {
                return None;
            }
            let failure =
                Self::failure(&Arc::new(arguments[0].clone()), &definitions, table, depth);
            if !failure.proves {
                return None;
            }
            let (instance, klass) = (failure.instance.clone()?, failure.klass.clone()?);
            let (kept, dropped) = if failure.fail_when_true {
                (
                    Arc::new(arguments[2].clone()),
                    Arc::new(arguments[1].clone()),
                )
            } else {
                (
                    Arc::new(arguments[1].clone()),
                    Arc::new(arguments[2].clone()),
                )
            };
            if !Self::is_null(&dropped) {
                return None;
            }
            let ty = Self::tested_type(&klass, &definitions, &method.method, layout)?;
            Some((instance, kept, ty))
        };
        // 同一处还有完整的第二次 `x as T`（先比深度、再比槽）时，深度那一比同样恒「通过」。
        let depth_checked = |condition: &Arc<SemanticExpression>| -> Option<(Arc<SemanticExpression>, TypeKey, bool)> {
            let failure = Self::failure(condition, &definitions, table, depth);
            if failure.proves {
                return None;
            }
            let instance = failure.instance.clone()?;
            let klass = failure.klass.clone()?;
            let ty = Self::tested_type(&klass, &definitions, &method.method, layout)?;
            Some((instance, ty, failure.fail_when_true))
        };

        let written = Self::write_casts(&folded_method, casts, &rechecked, &depth_checked);
        CastclassCheckFoldingResult::new(written, folded_count)
    }

    /// 被测类是 `metadata.type:T`（klass 槽的值，类型上挂着 T）时的 T。
    /// NOTE(port): RGCTX 槽查表（`RgctxTypeFolding.TypeSlot`）待该文件主体完成。
    fn tested_type(
        klass: &Arc<SemanticExpression>,
        definitions: &Definitions,
        method: &MethodKey,
        layout: &dyn IStaticFieldLookup,
    ) -> Option<TypeKey> {
        let unwrapped = Self::unwrap(klass, definitions);
        let candidate = if matches!(&unwrapped.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("metadata.type:"))
        {
            Some(unwrapped.clone())
        } else {
            super::rgctx_type_folding::RgctxTypeFolding::type_slot(
                &unwrapped,
                method,
                definitions,
                layout,
            )
        };
        match candidate {
            Some(expr) => match &expr.ty {
                TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
                _ => None,
            },
            None => None,
        }
    }

    /// 证明类型的那一比折掉之后写下 `y = (T)x` / `y = x as T`（检查块末尾、跳到成功块之前），
    /// 受检查块支配的后续块里对 x 的使用换成 y。同一个 x 有几次检查时，每个块取支配它的最内层那次。
    fn write_casts(
        method: &SemanticMethod,
        casts: Vec<CastSite>,
        rechecked: &dyn Fn(
            &Arc<SemanticExpression>,
        )
            -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, TypeKey)>,
        depth_checked: &dyn Fn(
            &Arc<SemanticExpression>,
        ) -> Option<(Arc<SemanticExpression>, TypeKey, bool)>,
    ) -> SemanticMethod {
        if casts.is_empty() {
            return method.clone();
        }

        let mut defining_blocks: HashMap<i32, Vec<i32>> = HashMap::new();
        let mut mutated_parameters: HashSet<i32> = HashSet::new();
        let mut escaped_locals: HashSet<i32> = HashSet::new();

        for defining_block in &method.blocks {
            for statement in defining_block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            defining_blocks
                                .entry(*id)
                                .or_default()
                                .push(defining_block.id);
                        }
                        SemanticExpressionKind::Parameter { index, .. } => {
                            mutated_parameters.insert(*index);
                        }
                        _ => {}
                    }
                }

                for node in SemanticExpressionWalk::all_statement(statement) {
                    match &node.kind {
                        SemanticExpressionKind::AddressOf { target } => match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                escaped_locals.insert(*id);
                            }
                            SemanticExpressionKind::Parameter { index, .. } => {
                                mutated_parameters.insert(*index);
                            }
                            _ => {}
                        },
                        SemanticExpressionKind::Call {
                            structure_return: Some(slot),
                            arguments,
                            parameter_types,
                            ..
                        } => {
                            if let SemanticExpressionKind::Local { id, .. } = &slot.kind {
                                defining_blocks
                                    .entry(*id)
                                    .or_default()
                                    .push(defining_block.id);
                            }
                            if !parameter_types.is_empty() {
                                let count = arguments.len().min(parameter_types.len());
                                for i in 0..count {
                                    if matches!(&parameter_types[i], TypeConstraint::ManagedByRef { direction, .. }
                                        if *direction != khymics_core::ir::ByRefDirection::In)
                                    {
                                        Self::note_by_ref_arg(
                                            &arguments[i],
                                            defining_block.id,
                                            &mut defining_blocks,
                                            &mut mutated_parameters,
                                        );
                                    }
                                }
                            }
                        }
                        SemanticExpressionKind::NewObject {
                            arguments,
                            parameter_types,
                            ..
                        } if !parameter_types.is_empty() => {
                            let count = arguments.len().min(parameter_types.len());
                            for i in 0..count {
                                if matches!(&parameter_types[i], TypeConstraint::ManagedByRef { direction, .. }
                                    if *direction != khymics_core::ir::ByRefDirection::In)
                                {
                                    Self::note_by_ref_arg(
                                        &arguments[i],
                                        defining_block.id,
                                        &mut defining_blocks,
                                        &mut mutated_parameters,
                                    );
                                }
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            structure_return: Some(slot),
                            ..
                        } => {
                            if let SemanticExpressionKind::Local { id, .. } = &slot.kind {
                                defining_blocks
                                    .entry(*id)
                                    .or_default()
                                    .push(defining_block.id);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let stable = |instance: &SemanticExpression| -> bool {
            match &instance.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    !escaped_locals.contains(id)
                        && defining_blocks.get(id).is_some_and(|defs| defs.len() == 1)
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    !mutated_parameters.contains(index)
                        && !ByRefParameterAccessFolding::is_by_ref(instance)
                }
                _ => false,
            }
        };

        let region_dominators = SemanticDominators::compute(method);
        let not_reassigned_below = |instance: &SemanticExpression, proof: i32| -> bool {
            if let SemanticExpressionKind::Local { id, .. } = &instance.kind {
                !escaped_locals.contains(id)
                    && defining_blocks.get(id).is_some_and(|defined| {
                        defined.iter().all(|defined_in| {
                            *defined_in == proof || !region_dominators.dominates(proof, *defined_in)
                        })
                    })
            } else {
                false
            }
        };

        let mut blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut next_local = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
            .filter_map(|node| match node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        let predecessors = Self::normal_predecessors(method);

        struct Written {
            block: i32,
            instance: Arc<SemanticExpression>,
            cast: Arc<SemanticExpression>,
            ty: TypeKey,
        }
        let mut written: Vec<Written> = Vec::new();
        for site in &casts {
            if !blocks.contains_key(&site.block) {
                continue;
            }
            let block_id =
                Self::above_null_guard(site.block, &site.instance, &blocks, &predecessors);
            if !stable(&site.instance) && !not_reassigned_below(&site.instance, block_id) {
                continue;
            }

            let evidence = site.instance.evidence.clone();
            let cast_ty = TypeConstraint::ManagedReference {
                ty: Some(site.ty.clone()),
                evidence: evidence.clone(),
            };
            let cast = Arc::new(SemanticExpression::local(
                next_local,
                None,
                cast_ty.clone(),
                evidence.clone(),
            ));
            next_local += 1;
            let block = blocks.get(&block_id).unwrap().clone();
            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                block.statements[..block.statements.len() - 1].to_vec();
            statements.push(khymics_core::ir::SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: cast.clone(),
                    value: Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Unary {
                            operator: Arc::from(site.conversion.as_str()),
                            operand: site.instance.clone(),
                        },
                        cast_ty,
                        evidence.clone(),
                    )),
                },
                evidence: evidence.clone(),
            });
            statements.push(block.statements.last().unwrap().clone());
            blocks.insert(
                block_id,
                SemanticBlock::with_exception_successors(
                    block_id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                ),
            );
            written.push(Written {
                block: block_id,
                instance: site.instance.clone(),
                cast,
                ty: site.ty.clone(),
            });
        }

        if written.is_empty() {
            return method.clone();
        }

        let with_casts_blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| blocks.get(&block.id).unwrap().clone())
            .collect();
        let with_casts =
            super::access_path_folding::AccessPathFolding::with_blocks(method, with_casts_blocks);
        let dominators = SemanticDominators::compute(&with_casts);

        // 按实例分组（C# 按 dump 文本分组；Rust 以结构等价分组近似）。
        let mut groups: Vec<Vec<&Written>> = Vec::new();
        for item in &written {
            if let Some(group) = groups.iter_mut().find(|group: &&mut Vec<&Written>| {
                group
                    .first()
                    .is_some_and(|first| Self::same_instance(&first.instance, &item.instance))
            }) {
                group.push(item);
            } else {
                groups.push(vec![item]);
            }
        }

        let mut result: Vec<SemanticBlock> = Vec::new();
        let mut settled = false;
        for block in &with_casts.blocks {
            let mut updated = block.clone();
            for group in &groups {
                // 支配这个块（且不是它自己）的各次检查里最内层的那次：被其余所有次支配。
                let covering: Vec<&Written> = group
                    .iter()
                    .filter(|item| {
                        item.block != block.id && dominators.dominates(item.block, block.id)
                    })
                    .copied()
                    .collect();
                let Some(innermost) = covering
                    .iter()
                    .find(|item| {
                        covering
                            .iter()
                            .all(|other| dominators.dominates(other.block, item.block))
                    })
                    .copied()
                else {
                    continue;
                };
                let replacement = innermost.cast.clone();
                let instance = innermost.instance.clone();

                if let Some(last) = updated.statements.last()
                    && let SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } = &last.kind
                    && let Some((checked_instance, checked_type, fail_when_true)) =
                        depth_checked(condition)
                    && Self::same_instance(&checked_instance, &instance)
                    && TypeKey::same_definition(&checked_type, &innermost.ty)
                {
                    let target = if fail_when_true {
                        *false_block
                    } else {
                        *true_block
                    };
                    let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                        updated.statements[..updated.statements.len() - 1].to_vec();
                    statements.push(khymics_core::ir::SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: target,
                        },
                        evidence: last.evidence.clone(),
                    });
                    updated = SemanticBlock::with_exception_successors(
                        updated.id,
                        Arc::from(statements),
                        updated.exception_successors.clone(),
                    );
                    settled = true;
                }

                let statements: Vec<khymics_core::ir::SemanticStatement> = updated
                    .statements
                    .iter()
                    .map(|statement| {
                        SemanticExpressionRewrite::statement(
                            statement,
                            &|expression| {
                                if Self::same_instance(&expression, &instance) {
                                    return replacement.clone();
                                }
                                // 自底向上改写：走到这个 select 时，它保留的那一臂已经换成了 y。
                                if let Some((again, kept, ty)) = rechecked(&expression)
                                    && Self::same_instance(&again, &instance)
                                    && (Self::same_instance(&kept, &instance)
                                        || Self::same_instance(&kept, &replacement))
                                    && TypeKey::same_definition(&ty, &innermost.ty)
                                {
                                    return replacement.clone();
                                }
                                expression
                            },
                            false,
                        )
                    })
                    .collect();
                updated = SemanticBlock::with_exception_successors(
                    updated.id,
                    Arc::from(statements),
                    updated.exception_successors.clone(),
                );
            }
            result.push(updated);
        }

        if settled {
            let map: IndexMap<i32, SemanticBlock> =
                result.into_iter().map(|block| (block.id, block)).collect();
            SemanticReachability::keep_reachable(&with_casts, &map)
        } else {
            super::access_path_folding::AccessPathFolding::with_blocks(&with_casts, result)
        }
    }

    fn note_by_ref_arg(
        arg: &SemanticExpression,
        block_id: i32,
        defining_blocks: &mut HashMap<i32, Vec<i32>>,
        mutated_parameters: &mut HashSet<i32>,
    ) {
        match &arg.kind {
            SemanticExpressionKind::Local { id, .. } => {
                defining_blocks.entry(*id).or_default().push(block_id);
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                mutated_parameters.insert(*index);
            }
            _ => {}
        }
    }

    /// `(T)x` 对 null 不抛：先判空再做继承检查。从证明处顺着唯一前驱往回走，碰到对同一个对象的判空就把转换提到判空之前。
    fn above_null_guard(
        proving: i32,
        instance: &Arc<SemanticExpression>,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> i32 {
        let mut current = proving;
        for _step in 0..4 {
            let Some(above) = predecessors.get(&current) else {
                return proving;
            };
            if above.len() != 1 {
                return proving;
            }
            let Some(previous) = blocks.get(&above[0]) else {
                return proving;
            };

            if let Some(last) = previous.statements.last()
                && let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &last.kind
            {
                return if Self::non_null_target(condition, *true_block, *false_block, instance)
                    == Some(current)
                {
                    previous.id
                } else {
                    proving
                };
            }

            let side_effect_free_prefix = previous.statements[..previous.statements.len().saturating_sub(1)]
                .iter()
                .all(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) && Self::side_effect_free(value))
                });
            if !previous.statements.is_empty() && !side_effect_free_prefix {
                return proving;
            }

            current = previous.id;
        }
        proving
    }

    /// 判空分支（`x == null` / `x != null`）里 x 非空的那一侧；不是对这个对象判空时为 null。
    fn non_null_target(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        instance: &Arc<SemanticExpression>,
    ) -> Option<i32> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        let is_eq = operator.as_ref() == "==";
        if !is_eq && operator.as_ref() != "!=" {
            return None;
        }
        let tests_instance = (Self::same_instance(left, instance) && Self::is_null(right))
            || (Self::same_instance(right, instance) && Self::is_null(left));
        if !tests_instance {
            return None;
        }
        Some(if is_eq { false_block } else { true_block })
    }

    fn is_null(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    fn normal_predecessors(method: &SemanticMethod) -> IndexMap<i32, Vec<i32>> {
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            let mut seen: HashSet<i32> = HashSet::new();
            for successor in SemanticReachability::statement_successors(block) {
                if seen.insert(successor) {
                    predecessors.entry(successor).or_default().push(block.id);
                }
            }
        }
        predecessors
    }

    fn same_instance(expression: &SemanticExpression, instance: &SemanticExpression) -> bool {
        match (&expression.kind, &instance.kind) {
            (
                SemanticExpressionKind::Local { id: left, .. },
                SemanticExpressionKind::Local { id: right, .. },
            ) => left == right,
            (
                SemanticExpressionKind::Parameter { index: left, .. },
                SemanticExpressionKind::Parameter { index: right, .. },
            ) => left == right,
            _ => false,
        }
    }

    /// 条件是继承深度或继承槽测试时：被测对象、被测类（照条件里的写法）、条件为真是否就是失败，以及这一比是否证明了类型。
    fn failure(
        condition: &Arc<SemanticExpression>,
        definitions: &Definitions,
        table: i64,
        depth: i64,
    ) -> FailureInfo {
        let mut inverted = false;
        let mut current = condition.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if operator.as_ref() != "!" {
                break;
            }
            inverted = !inverted;
            current = operand.clone();
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return FailureInfo::default();
        };

        // klass(x)->typeHierarchyDepth < T->typeHierarchyDepth：x 的类在继承链上比 T 还浅，不可能是 T 的后代。
        if matches!(operator.as_ref(), "<" | ">" | ">=" | "<=") {
            let negated = matches!(operator.as_ref(), ">=" | "<=");
            let (shallow, deep) = if matches!(operator.as_ref(), "<" | ">=") {
                (left.clone(), right.clone())
            } else {
                (right.clone(), left.clone())
            };
            if let Some(instance_klass) = Self::depth_of(&shallow, definitions, depth)
                && let Some(instance) = Self::instance(&instance_klass, definitions)
                && let Some(tested) = Self::depth_of(&deep, definitions, depth)
            {
                return FailureInfo {
                    instance: Some(instance),
                    klass: Some(tested),
                    fail_when_true: (!inverted) != negated,
                    proves: false,
                };
            }
            return FailureInfo::default();
        }

        if !matches!(operator.as_ref(), "==" | "!=") {
            return FailureInfo::default();
        }

        for (entry, expected) in [(left.clone(), right.clone()), (right.clone(), left.clone())] {
            if let Some((table_read, depth_read)) =
                Il2CppClassFacts::try_hierarchy_slot(&entry, definitions)
                && let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &Self::unwrap(&table_read, definitions).kind
                && name.as_ref() == "load.unknown"
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]) == Some(table)
                && let Some(tested) = Self::depth_of(&depth_read, definitions, depth)
                && Self::same(&tested, &expected, definitions)
                && let Some(instance) = Self::instance(&arguments[0], definitions)
            {
                // 槽 == T 是成功；!= 是失败。
                return FailureInfo {
                    instance: Some(instance),
                    klass: Some(expected),
                    fail_when_true: (operator.as_ref() == "!=") != inverted,
                    proves: true,
                };
            }
        }

        // 密封类（CastclassSealed）：klass(x) 直接与 T 比，不走继承表。
        for (entry, expected) in [(left.clone(), right.clone()), (right.clone(), left.clone())] {
            if let Some(instance) = Self::instance(&entry, definitions)
                && Self::instance(&expected, definitions).is_none()
            {
                return FailureInfo {
                    instance: Some(instance),
                    klass: Some(expected),
                    fail_when_true: (operator.as_ref() == "!=") != inverted,
                    proves: true,
                };
            }
        }

        FailureInfo::default()
    }

    // (Default 实现见文件末尾 impl 块外)

    /// `load.unknown(k, typeHierarchyDepth)` 里的 k（允许外层带 `& 0xFF` 字节掩码）。
    fn depth_of(
        read: &Arc<SemanticExpression>,
        definitions: &Definitions,
        depth: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let mut peeled = Il2CppClassFacts::peel(read, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
            && operator.as_ref() == "&"
        {
            if SemanticConstants::try_int64(right) == Some(0xFF) {
                peeled = Il2CppClassFacts::peel(left, definitions);
            } else if SemanticConstants::try_int64(left) == Some(0xFF) {
                peeled = Il2CppClassFacts::peel(right, definitions);
            }
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
        else {
            return None;
        };
        if name.as_ref() == "load.unknown"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(depth)
        {
            Some(Arc::new(arguments[0].clone()))
        } else {
            None
        }
    }

    /// klass 是 `load.unknown(x)` / `load.unknown(x, 0)`（对象头第一个字）时的 x。
    fn instance(
        klass: &SemanticExpression,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let unwrapped = Self::unwrap(&Arc::new(klass.clone()), definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &unwrapped.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" {
            return None;
        }
        match arguments.len() {
            1 => Some(Arc::new(arguments[0].clone())),
            2 if SemanticConstants::try_int64(&arguments[1]) == Some(0) => {
                Some(Arc::new(arguments[0].clone()))
            }
            _ => None,
        }
    }

    /// 失败一侧：经无条件跳转走到一次以合成 noreturn 终结的调用，头两个实参在那一刻就是 (x, T)。
    /// 路上只许给局部赋无副作用的值；被测对象与类若是局部，路上不能改它。
    fn raises_invalid_cast(
        start: i32,
        instance: &Arc<SemanticExpression>,
        klass: &Arc<SemanticExpression>,
        blocks: &IndexMap<i32, SemanticBlock>,
        definitions: &Definitions,
    ) -> bool {
        let mut path: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut current = start;
        let mut visited: HashSet<i32> = HashSet::new();
        while visited.insert(current) {
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            if block.statements.is_empty() {
                return false;
            }
            let mut raised: Option<Arc<SemanticExpression>> = None;
            for statement in &block.statements[..block.statements.len() - 1] {
                if let Some(call) = Self::call_of(statement) {
                    if raised.is_some() {
                        return false;
                    }
                    raised = Some(call);
                    continue;
                }
                if raised.is_some() {
                    return false;
                }
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    return false;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    return false;
                };
                if !Self::side_effect_free(value) {
                    return false;
                }
                path.insert(*id, value.clone());
            }

            match &block.statements.last().unwrap().kind {
                SemanticStatementKind::Throw { value, .. }
                    if SyntheticNoreturn::is_terminator(block.statements.last().unwrap()) =>
                {
                    let _ = value;
                    let Some(raised) = raised else {
                        return false;
                    };
                    let arguments: Vec<SemanticExpression> = match &raised.kind {
                        SemanticExpressionKind::Call { arguments, .. } => arguments.to_vec(),
                        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                            arguments.to_vec()
                        }
                        _ => return false,
                    };
                    if arguments.len() < 2 {
                        return false;
                    }
                    let obj = Arc::new(arguments[0].clone());
                    let target = Arc::new(arguments[1].clone());
                    return Self::untouched(instance, &path)
                        && Self::untouched(klass, &path)
                        && Self::same(&Self::resolve(&obj, &path), instance, definitions)
                        && Self::same(&Self::resolve(&target, &path), klass, definitions);
                }
                // 抛出 helper 降成了 `throw new InvalidCastException()`，不再带 (x, T)：失败一侧还是这一处转换。
                SemanticStatementKind::Throw {
                    value,
                    runtime_raised: true,
                    ..
                } if raised.is_none()
                    && matches!(&value.kind, SemanticExpressionKind::NewObject { object_type, .. }
                        if object_type.namespace.as_ref() == "System" && object_type.name.as_ref() == "InvalidCastException") =>
                {
                    return Self::untouched(instance, &path) && Self::untouched(klass, &path);
                }
                SemanticStatementKind::Branch { target_block } if raised.is_none() => {
                    current = *target_block;
                    continue;
                }
                _ => return false,
            }
        }
        false
    }

    fn call_of(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => value,
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                value
            }
            _ => return None,
        };
        match &value.kind {
            SemanticExpressionKind::Call { .. } => Some(value.clone()),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call.") => {
                Some(value.clone())
            }
            _ => None,
        }
    }

    /// 不读写内存以外状态的值：没有调用、没有引用类型的分配。
    fn side_effect_free(value: &SemanticExpression) -> bool {
        !SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .any(|item| {
                matches!(item.kind, SemanticExpressionKind::Call { .. })
                    || matches!(&item.kind, SemanticExpressionKind::NewObject { .. }) && !matches!(item.ty, TypeConstraint::ManagedValue { .. })
                    || matches!(item.kind, SemanticExpressionKind::NewArray { .. })
                    || matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
            })
    }

    fn untouched(
        expression: &Arc<SemanticExpression>,
        path: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        !SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if path.contains_key(id))
            })
    }

    fn resolve(
        expression: &Arc<SemanticExpression>,
        path: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(assigned) = path.get(id)
        {
            return assigned.clone();
        }
        expression.clone()
    }

    fn unwrap(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        Il2CppClassFacts::peel(expression, definitions)
    }

    fn same_index(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        Self::same(left, right, definitions)
            || matches!(
                (SemanticConstants::try_int64(left), SemanticConstants::try_int64(right)),
                (Some(a), Some(b)) if a == b
            )
    }

    /// 同一个值：同号局部 / 同一形参 / 同一字段（接收者也相同）/ 同名运行时用法，单赋值局部按定义看。
    fn same(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        if let (
            SemanticExpressionKind::Local { id: first, .. },
            SemanticExpressionKind::Local { id: second, .. },
        ) = (&left.kind, &right.kind)
            && first == second
        {
            return true;
        }

        let left = Self::unwrap(left, definitions);
        let right = Self::unwrap(right, definitions);
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    receiver: a_receiver,
                    is_static: a_static,
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    receiver: b_receiver,
                    is_static: b_static,
                },
            ) => {
                a_key == b_key
                    && a_static == b_static
                    && match (a_receiver, b_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b, definitions),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic { name: a, .. },
                SemanticExpressionKind::RuntimeIntrinsic { name: b, .. },
            ) => a.starts_with("metadata.type:") && a == b,
            // 失败一侧把对象又读了一遍交给 raise（`ldr x0, [x19, #32]`，x21 早已被挪作他用）：同一格。
            (
                SemanticExpressionKind::ArrayElement {
                    array: a_array,
                    index: a_index,
                    second: a_second,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: b_array,
                    index: b_index,
                    second: b_second,
                    ..
                },
            ) => {
                Self::same(a_array, b_array, definitions)
                    && Self::same_index(a_index, b_index, definitions)
                    && match (a_second, b_second) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_index(a, b, definitions),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// `ImplicitCheckFolding.ThrowsNullReference` 的本地等价（见文件头 NOTE）：
    /// 沿无条件跳转至多 4 跳，找 `throw new NullReferenceException()`（含经局部构造的）。
    fn throws_null_reference(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
        Self::thrown_exception_name(block_id, blocks) == Some("NullReferenceException".to_string())
    }

    fn thrown_exception_name(
        block_id: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
    ) -> Option<String> {
        let mut constructed: HashMap<i32, String> = HashMap::new();
        let mut current = block_id;
        for _hop in 0..4 {
            let block = blocks.get(&current)?;
            if block.statements.is_empty() {
                return None;
            }
            for statement in &block.statements[..block.statements.len() - 1] {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind
                {
                    constructed.insert(*id, object_type.name.to_string());
                }
            }
            match &block.statements.last().unwrap().kind {
                SemanticStatementKind::Throw { value, .. } => match &value.kind {
                    SemanticExpressionKind::NewObject { object_type, .. } => {
                        return Some(object_type.name.to_string());
                    }
                    SemanticExpressionKind::Local { id, .. } => {
                        return constructed.get(id).cloned();
                    }
                    _ => return None,
                },
                SemanticStatementKind::Branch { target_block } => {
                    current = *target_block;
                }
                _ => return None,
            }
        }
        None
    }
}
