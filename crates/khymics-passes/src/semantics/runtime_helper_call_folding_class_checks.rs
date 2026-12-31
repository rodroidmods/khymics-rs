//! Port of `Khymics.Decompiler/Semantics/RuntimeHelperCallFolding.ClassChecks.cs`
//! (partial sibling of `runtime_helper_call_folding.rs`).
//!
//! 已移植（全文，1343 行）：`FoldInlinedClassChecks`（32–71）/
//! `DropOneCastNullTest`（78–135）/ `TryObjectNullTest`（138–159）/
//! `FoldOneClassCheck`（161–269）/ `TryDepthOperands`（275–332）/
//! `TryCheckedObject`（342–452）/ `IsHierarchySlotRead` / `KlassOf` /
//! `OffsetLoad`（454–466）/ `RewriteDeepArm`（473–532）/
//! `IsInteriorAddress`（535–547）/ `AsCheckedType`（553–561）/
//! `SimplifyClassSelect`（563–617）/ `IsReadAnywhere`（620–634）/
//! `RetypeAsTargets`（637–662），以及内部类 `ClassCheckFacts`（668–849）
//! 与 `ClassCheckCoSimulation`（856–1342）。深度/层级助手
//! （`PeelConversions`/`TryOffsetLoad`/`TryTypeName`/`TryHierarchyObject`/
//! `TryTypeKey`/`IsZeroConstant`/`BlockDefinitions`/`ScopedTypeLocals`/
//! `ReachingTypeLocals`/`RetypeZeroAssignments`）在中心文件（C# partial 同类）。
//! NOTE(port): C# 的 `SemanticDump.Expression/Statement` 只喂两处——
//! `IL2CPP_TRACE_CLASSCHECK` 的 stderr 诊断与协同模拟的 `Failure`/`Key` 字符串；
//! Rust 侧以 `{:?}`（Debug）代替，`s_traceClassChecks` 的环境开关诊断整段省略
//! （`Failure` 字段保留而无输出方）。`StructuralEquality.Equal` 对应
//! `SemanticDefinitions::structurally_equal`。`StructuredStatementFactory.Negate`
//! 在本文件就地移植（含 `CSharpOperators.InvertEquality` 的内联版）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::allocation_ctor_folding::type_key_from_full_name;
use super::il2cpp_class_facts::Il2CppClassFacts;
use super::runtime_helper_call_folding::RuntimeHelperCallFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IStaticFieldLookup;
use super::semantic_variable_writes::SemanticVariableWrites;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;
type TypeLocals = IndexMap<i32, Arc<str>>;
type Store = IndexMap<i32, Arc<SemanticExpression>>;

const MAXIMUM_CLASS_CHECK_ROUNDS: i32 = 64;

/// C# `ClassCheckSlot`（335）。
struct ClassCheckSlot {
    index: usize,
    comparison: Arc<SemanticExpression>,
    equal_is_true: bool,
}

impl RuntimeHelperCallFolding {
    /// C# `FoldInlinedClassChecks`（32–71）。
    pub fn fold_inlined_class_checks(
        mut method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        method_type_locals: &IndexMap<i32, Arc<str>>,
        folded: &mut i32,
    ) -> SemanticMethod {
        let Some(hierarchy) = layout.and_then(|l| l.type_hierarchy_displacement()) else {
            return method;
        };
        let Some(depth) = layout.and_then(|l| l.type_hierarchy_depth_displacement()) else {
            return method;
        };
        let Some(pointer_size) = layout.and_then(|l| l.pointer_size()) else {
            return method;
        };
        if pointer_size <= 0 {
            return method;
        }
        // 证不出来的深度比较这一趟不再试（C# 注释）。
        let mut failed: HashSet<i32> = HashSet::new();
        for _ in 0..MAXIMUM_CLASS_CHECK_ROUNDS {
            match Self::fold_one_class_check(
                &method,
                hierarchy,
                depth,
                method_type_locals,
                &mut failed,
            ) {
                Some(next) => {
                    method = next;
                    *folded += 1;
                }
                None => break,
            }
        }
        for _ in 0..MAXIMUM_CLASS_CHECK_ROUNDS {
            match Self::drop_one_cast_null_test(method.clone(), &mut failed) {
                Some(next) => {
                    method = next;
                    *folded += 1;
                }
                None => break,
            }
        }
        method
    }

    /// C# `DropOneCastNullTest`（78–135）。
    fn drop_one_cast_null_test(
        method: SemanticMethod,
        failed: &mut HashSet<i32>,
    ) -> Option<SemanticMethod> {
        let mut cast: Vec<Arc<SemanticExpression>> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for root in SemanticExpressionWalk::roots(statement) {
                    for node in SemanticExpressionWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
                            && operator.as_ref() == "as"
                        {
                            let peeled = Self::peel_conversions(operand);
                            if matches!(
                                &peeled.kind,
                                SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Parameter { .. }
                            ) {
                                cast.push(peeled);
                            }
                        }
                    }
                }
            }
        }
        if cast.is_empty() {
            return None;
        }
        let mut blocks: Option<IndexMap<i32, SemanticBlock>> = None;
        for block in &method.blocks {
            if failed.contains(&(-block.id - 1)) {
                continue;
            }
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
            let Some((tested, when_null, when_not_null)) =
                Self::try_object_null_test(condition, *true_block, *false_block)
            else {
                continue;
            };
            if when_null == when_not_null
                || !cast
                    .iter()
                    .any(|operand| SemanticDefinitions::structurally_equal(operand, &tested))
            {
                continue;
            }
            failed.insert(-block.id - 1);
            let blocks_map = blocks.get_or_insert_with(|| {
                method
                    .blocks
                    .iter()
                    .map(|item| (item.id, item.clone()))
                    .collect()
            });
            let mut simulation = ClassCheckCoSimulation::new(
                blocks_map.clone(),
                blocks_map.clone(),
                HashSet::from([block.id]),
                tested,
                true,
                None,
            );
            if !simulation.equivalent(when_not_null, when_null) {
                continue;
            }
            failed.remove(&(-block.id - 1));
            let mut statements: Vec<SemanticStatement> =
                block.statements[..block.statements.len() - 1].to_vec();
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: when_not_null,
                },
                evidence: last.evidence.clone(),
            });
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
            return Some(SemanticReachability::keep_reachable(&method, &rewritten));
        }
        None
    }

    /// C# `TryObjectNullTest`（138–159）：`o == null` / `o != null`
    /// （o 是局部或形参，null 也可能写成 0）。条件与真/假块由分支给出。
    fn try_object_null_test(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
    ) -> Option<(Arc<SemanticExpression>, i32, i32)> {
        let peeled = Self::peel_conversions(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let (candidate, other) = if Self::is_zero_constant(right) {
            (left.clone(), right.clone())
        } else {
            (right.clone(), left.clone())
        };
        let candidate = Self::peel_conversions(&candidate);
        if !Self::is_zero_constant(&other)
            || !matches!(
                &candidate.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
        {
            return None;
        }
        let (when_null, when_not_null) = if operator.as_ref() == "==" {
            (true_block, false_block)
        } else {
            (false_block, true_block)
        };
        Some((candidate, when_null, when_not_null))
    }

    /// C# `FoldOneClassCheck`（161–269）。
    fn fold_one_class_check(
        method: &SemanticMethod,
        hierarchy: i64,
        depth: i64,
        method_type_locals: &IndexMap<i32, Arc<str>>,
        failed: &mut HashSet<i32>,
    ) -> Option<SemanticMethod> {
        let definitions = SemanticDefinitions::collect(method);
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut landings: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            let mut seen_successors: HashSet<i32> = HashSet::new();
            for successor in SemanticReachability::statement_successors(block) {
                if seen_successors.insert(successor) {
                    predecessors.entry(successor).or_default().push(block.id);
                }
            }
            landings.extend(block.exception_successors.iter().copied());
        }
        let mut facts: Option<ClassCheckFacts> = None;
        let mut reaching: Option<IndexMap<i32, TypeLocals>> = None;
        for block in &method.blocks {
            if failed.contains(&block.id) {
                continue;
            }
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
            if reaching.is_none() {
                reaching = Some(Self::reaching_type_locals(method));
            }
            let reaching_ref = reaching.as_ref().expect("reaching initialized");
            let type_locals =
                Self::scoped_type_locals_in(block, method_type_locals, reaching_ref.get(&block.id));
            let block_definitions = Self::block_definitions(&definitions, block);
            let Some((object_depth, type_basis, type_name, deep, shallow)) =
                Self::try_depth_operands(
                    &condition,
                    true_block,
                    false_block,
                    &block_definitions,
                    &type_locals,
                    depth,
                )
            else {
                continue;
            };
            if deep == shallow || deep == block.id || shallow == block.id {
                continue;
            }
            let Some(deep_block) = blocks.get(&deep).cloned() else {
                continue;
            };
            if predecessors
                .get(&deep)
                .is_none_or(|list| list.len() != 1 || list[0] != block.id)
            {
                continue;
            }
            if landings.contains(&deep) {
                continue;
            }
            failed.insert(block.id);
            let deep_type_locals = Self::scoped_type_locals_in(
                &deep_block,
                method_type_locals,
                reaching_ref.get(&deep),
            );
            let deep_definitions = Self::block_definitions(&block_definitions, &deep_block);
            if facts.is_none() {
                facts = Some(ClassCheckFacts::new(
                    blocks.clone(),
                    predecessors.clone(),
                    landings.clone(),
                    method.entry_block_id,
                ));
            }
            let facts = facts.as_mut().expect("facts initialized");
            let Some((obj, slots)) = Self::try_checked_object(
                block,
                &object_depth,
                &deep_block,
                &deep_definitions,
                &deep_type_locals,
                &block_definitions,
                &type_locals,
                &type_name,
                hierarchy,
                depth,
                facts,
            ) else {
                continue;
            };
            let resolved = Self::try_type_key(&type_basis, &block_definitions, &type_locals)
                .or_else(|| type_key_from_full_name("", &type_name));
            let Some(resolved) = resolved else {
                continue;
            };
            if Self::is_primitive(&resolved) {
                continue;
            }
            let evidence = last.evidence.clone();
            let as_type = TypeConstraint::ManagedReference {
                ty: Some(resolved.clone()),
                evidence: evidence.clone(),
            };
            let Some(rewritten_deep) =
                Self::rewrite_deep_arm(method, &deep_block, &slots, &obj, &as_type, &evidence)
            else {
                continue;
            };
            let mut new_blocks = blocks.clone();
            new_blocks.insert(deep, rewritten_deep.clone());
            let mut simulation = ClassCheckCoSimulation::new(
                new_blocks,
                blocks.clone(),
                HashSet::from([block.id, deep]),
                obj.clone(),
                false,
                Some(resolved),
            );
            if !simulation.equivalent(deep, shallow) {
                continue;
            }
            failed.remove(&block.id);
            let mut statements: Vec<SemanticStatement> =
                block.statements[..block.statements.len() - 1].to_vec();
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Branch { target_block: deep },
                evidence: evidence.clone(),
            });
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            rewritten.insert(deep, rewritten_deep.clone());
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
            let result = SemanticReachability::keep_reachable(method, &rewritten);
            return Some(Self::retype_as_targets(result, &rewritten_deep, &as_type));
        }
        None
    }

    /// C# `TryDepthOperands`（275–332）；条件与真/假块由分支语句给出。
    fn try_depth_operands(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        definitions: &Definitions,
        type_locals: &TypeLocals,
        depth_offset: i64,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        String,
        i32,
        i32,
    )> {
        let peeled = Self::peel_conversions(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | ">" | "<=" | ">=") {
            return None;
        }
        let left = Self::peel_conversions(left);
        let right = Self::peel_conversions(right);
        let is_type_depth =
            |side: &Arc<SemanticExpression>| -> Option<(Arc<SemanticExpression>, String)> {
                let basis = Self::try_offset_load(side, depth_offset, definitions)?;
                let name = Self::try_type_name(&basis, definitions, type_locals)?;
                Some((basis, name))
            };
        let (object_depth, type_basis, type_name, deep_when_true) = if let Some((basis, name)) =
            is_type_depth(&right)
            && is_type_depth(&left).is_none()
        {
            if matches!(operator.as_ref(), ">" | "<=") {
                return None;
            }
            (left, basis, name, operator.as_ref() == ">=")
        } else if let Some((basis, name)) = is_type_depth(&left)
            && is_type_depth(&right).is_none()
        {
            if matches!(operator.as_ref(), "<" | ">=") {
                return None;
            }
            (right, basis, name, operator.as_ref() == "<=")
        } else {
            return None;
        };
        let deep_block = if deep_when_true {
            true_block
        } else {
            false_block
        };
        let shallow_block = if deep_when_true {
            false_block
        } else {
            true_block
        };
        Some((
            object_depth,
            type_basis,
            type_name,
            deep_block,
            shallow_block,
        ))
    }

    /// C# `TryCheckedObject`（342–452）。
    #[allow(clippy::too_many_arguments)]
    fn try_checked_object(
        test_block: &SemanticBlock,
        object_depth: &Arc<SemanticExpression>,
        deep_block: &SemanticBlock,
        deep_definitions: &Definitions,
        deep_type_locals: &TypeLocals,
        test_definitions: &Definitions,
        test_type_locals: &TypeLocals,
        type_name: &str,
        hierarchy_offset: i64,
        depth_offset: i64,
        facts: &mut ClassCheckFacts,
    ) -> Option<(Arc<SemanticExpression>, Vec<ClassCheckSlot>)> {
        let mut found: Vec<(
            usize,
            Arc<SemanticExpression>,
            Arc<SemanticExpression>,
            Arc<SemanticExpression>,
            bool,
        )> = Vec::new();
        for (index, statement) in deep_block.statements.iter().enumerate() {
            for root in SemanticExpressionWalk::roots(statement) {
                for node in SemanticExpressionWalk::all(Some(&root)) {
                    if let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &node.kind
                        && matches!(operator.as_ref(), "==" | "!=")
                    {
                        let left_slot = Self::is_hierarchy_slot_read(left, deep_definitions);
                        let right_slot = Self::is_hierarchy_slot_read(right, deep_definitions);
                        if left_slot != right_slot {
                            let (slot, type_side) = if left_slot {
                                (left.clone(), right.clone())
                            } else {
                                (right.clone(), left.clone())
                            };
                            found.push((
                                index,
                                node.clone(),
                                slot,
                                type_side,
                                operator.as_ref() == "==",
                            ));
                        }
                    }
                }
            }
        }
        // 深臂里别的继承槽读（不在比较里、或比较对象认不出）一律不收。
        let empty_definitions = Definitions::new();
        let mut slot_reads = 0usize;
        for statement in deep_block.statements.iter() {
            for root in SemanticExpressionWalk::roots(statement) {
                for node in SemanticExpressionWalk::all(Some(&root)) {
                    if Self::is_hierarchy_slot_read(&node, &empty_definitions) {
                        slot_reads += 1;
                    }
                }
            }
        }
        if found.is_empty() || slot_reads != found.len() {
            return None;
        }
        let mut candidates: Vec<Arc<SemanticExpression>> = Vec::new();
        if let Some(klass) = Self::try_offset_load(object_depth, depth_offset, test_definitions)
            && let Some(direct) =
                Self::try_hierarchy_object(&klass, test_definitions, test_type_locals)
        {
            candidates.push(direct);
        }
        for statement in deep_block.statements.iter() {
            for root in SemanticExpressionWalk::roots(statement) {
                for node in SemanticExpressionWalk::all(Some(&root)) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &node.kind
                        && matches!(name.as_ref(), "ssa.select" | "cselect")
                        && arguments.len() == 3
                    {
                        for arm in [&arguments[1], &arguments[2]] {
                            let peeled = Self::peel_conversions(&Arc::new(arm.clone()));
                            if matches!(
                                &peeled.kind,
                                SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Parameter { .. }
                            ) && !candidates
                                .iter()
                                .any(|item| SemanticDefinitions::structurally_equal(item, &peeled))
                            {
                                candidates.push(peeled);
                            }
                        }
                    }
                }
            }
        }
        for candidate in candidates {
            let klass_of = Self::klass_of(&candidate);
            let depth_load = Self::offset_load(&klass_of, depth_offset);
            if !facts.same(
                test_block.id,
                test_block.statements.len() as i32 - 1,
                object_depth,
                &depth_load,
            ) {
                continue;
            }
            let mut verified = true;
            for (index, _comparison, slot, type_side, _equal) in &found {
                let compared = Self::try_type_name(
                    &Self::peel_conversions(type_side),
                    deep_definitions,
                    deep_type_locals,
                );
                let hierarchy_pair = Il2CppClassFacts::try_hierarchy_slot(slot, deep_definitions);
                let ok = compared.as_deref() == Some(type_name)
                    && hierarchy_pair.is_some_and(|(table_read, depth_read)| {
                        let table_load = Self::offset_load(&klass_of, hierarchy_offset);
                        // 同一候选的 klassOf 在两次 facts.Same 之间不变；
                        // 先行求值深度读（借用与 C# 的 && 短序等价到结果上）。
                        let depth_basis = Self::try_offset_load(
                            &Self::peel_conversions(&depth_read),
                            depth_offset,
                            deep_definitions,
                        );
                        facts.same(deep_block.id, *index as i32, &table_read, &table_load)
                            && depth_basis.is_some_and(|basis| {
                                Self::try_type_name(&basis, deep_definitions, deep_type_locals)
                                    .as_deref()
                                    == Some(type_name)
                            })
                    });
                if !ok {
                    verified = false;
                    break;
                }
            }
            if verified {
                let slots = found
                    .iter()
                    .map(
                        |(index, comparison, _slot, _type_side, equal_is_true)| ClassCheckSlot {
                            index: *index,
                            comparison: comparison.clone(),
                            equal_is_true: *equal_is_true,
                        },
                    )
                    .collect();
                return Some((candidate, slots));
            }
        }
        None
    }

    /// C# `IsHierarchySlotRead`（454–456）。
    fn is_hierarchy_slot_read(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let peeled = Self::peel_conversions(expression);
        matches!(
            &peeled.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound")
        ) && Il2CppClassFacts::try_hierarchy_slot(expression, definitions).is_some()
    }

    /// C# `KlassOf`（458–459）。
    fn klass_of(obj: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        Self::load_unknown(
            vec![SemanticExpression::clone(&*obj)],
            TypeConstraint::unknown(obj.evidence.clone()),
            obj,
        )
    }

    /// C# `OffsetLoad`（461–466）。
    fn offset_load(basis: &Arc<SemanticExpression>, offset: i64) -> Arc<SemanticExpression> {
        let constant = SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::U64(offset as u64),
                written_to_register: false,
            },
            ty: TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Unknown,
                evidence: basis.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: basis.evidence.clone(),
        };
        Self::load_unknown(
            vec![(**basis).clone(), constant],
            TypeConstraint::unknown(basis.evidence.clone()),
            basis,
        )
    }

    fn load_unknown(
        arguments: Vec<SemanticExpression>,
        ty: TypeConstraint,
        evidence_source: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.unknown"),
                arguments: Arc::from(arguments),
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
            ty,
            evidence: evidence_source.evidence.clone(),
        })
    }

    /// C# `RewriteDeepArm`（473–532）。
    fn rewrite_deep_arm(
        method: &SemanticMethod,
        deep_block: &SemanticBlock,
        slots: &[ClassCheckSlot],
        obj: &Arc<SemanticExpression>,
        as_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<SemanticBlock> {
        let cast = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("as"),
                operand: obj.clone(),
            },
            ty: as_type.clone(),
            evidence: evidence.clone(),
        });
        let is_type = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("!="),
                left: cast.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::Null,
                        written_to_register: false,
                    },
                    ty: as_type.clone(),
                    evidence: evidence.clone(),
                }),
            },
            ty: TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: evidence.clone(),
        });
        let not_type = {
            let mut cloned = (*is_type).clone();
            if let SemanticExpressionKind::Binary { operator, .. } = &mut cloned.kind {
                *operator = Arc::from("==");
            }
            Arc::new(cloned)
        };
        let mut statements: Vec<SemanticStatement> =
            Vec::with_capacity(deep_block.statements.len());
        // 深臂里先算好的 o 里面的地址（`x = o + 24`，只赋值这一次）。
        let mut interior: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut assigned_once: HashSet<i32> = HashSet::new();
        {
            let mut counts: IndexMap<i32, usize> = IndexMap::new();
            for statement in deep_block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *counts.entry(*id).or_default() += 1;
                }
            }
            assigned_once.extend(
                counts
                    .into_iter()
                    .filter(|(_, count)| *count == 1)
                    .map(|(id, _)| id),
            );
        }
        for (index, original) in deep_block.statements.iter().enumerate() {
            let here: Vec<&ClassCheckSlot> = slots.iter().filter(|s| s.index == index).collect();
            let statement = if here.is_empty() {
                original.clone()
            } else {
                SemanticExpressionMap::map_statement(original, &|expression| {
                    here.iter()
                        .find(|slot| Arc::ptr_eq(&slot.comparison, &expression))
                        .map(|slot| {
                            if slot.equal_is_true {
                                is_type.clone()
                            } else {
                                not_type.clone()
                            }
                        })
                        .unwrap_or(expression)
                })
            };
            let statement = SemanticExpressionMap::map_statement(&statement, &|expression| {
                Self::simplify_class_select(expression, obj, &cast, &is_type, &not_type, &interior)
            });
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && assigned_once.contains(id)
                && Self::is_interior_address(value, obj)
            {
                interior.insert(*id, value.clone());
            }
            statements.push(statement);
        }
        // 只读继承槽、改写后没人读的局部赋值去掉；还有人读就不收。
        let empty_definitions = Definitions::new();
        let mut kept: Vec<SemanticStatement> = Vec::new();
        for statement in statements.iter() {
            let has_slot_read = SemanticExpressionWalk::roots(statement)
                .iter()
                .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                .any(|node| Self::is_hierarchy_slot_read(&node, &empty_definitions));
            if has_slot_read {
                let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                    return None;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    return None;
                };
                if Self::is_read_anywhere(method, deep_block.id, &statements, *id) {
                    return None;
                }
                continue;
            }
            kept.push(statement.clone());
        }
        Some(SemanticBlock::with_exception_successors(
            deep_block.id,
            kept,
            deep_block.exception_successors.clone(),
        ))
    }

    /// C# `IsInteriorAddress`（535–547）：`o + 常量` / `ptr.add(常量, o)`。
    fn is_interior_address(value: &Arc<SemanticExpression>, obj: &Arc<SemanticExpression>) -> bool {
        let peeled = Self::peel_conversions(value);
        let pair = match &peeled.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => (
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
            ),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => (left.clone(), right.clone()),
            _ => return false,
        };
        (SemanticConstants::try_int64(&pair.0).is_some()
            && SemanticDefinitions::structurally_equal(&Self::peel_conversions(&pair.1), obj))
            || (SemanticConstants::try_int64(&pair.1).is_some()
                && SemanticDefinitions::structurally_equal(&Self::peel_conversions(&pair.0), obj))
    }

    /// C# `AsCheckedType`（553–561）。
    fn as_checked_type(
        arm: &Arc<SemanticExpression>,
        obj: &Arc<SemanticExpression>,
        cast: &Arc<SemanticExpression>,
        interior: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionMap::map(arm.clone(), &|node| {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && let Some(address) = interior.get(id)
            {
                SemanticExpressionMap::map(address.clone(), &|inner| {
                    if SemanticDefinitions::structurally_equal(&inner, obj) {
                        cast.clone()
                    } else {
                        inner
                    }
                })
            } else if SemanticDefinitions::structurally_equal(&node, obj) {
                cast.clone()
            } else {
                node
            }
        })
    }

    /// C# `SimplifyClassSelect`（563–617）。
    fn simplify_class_select(
        expression: Arc<SemanticExpression>,
        obj: &Arc<SemanticExpression>,
        cast: &Arc<SemanticExpression>,
        is_type: &Arc<SemanticExpression>,
        not_type: &Arc<SemanticExpression>,
        interior: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return expression;
        };
        if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
            return expression;
        }
        let condition = Arc::new(arguments[0].clone());
        let when_true = Arc::new(arguments[1].clone());
        let when_false = Arc::new(arguments[2].clone());
        let positive = if Arc::ptr_eq(&condition, is_type) {
            true
        } else if Arc::ptr_eq(&condition, not_type) {
            false
        } else {
            return expression;
        };
        let (success, failure) = if positive {
            (when_true, when_false)
        } else {
            (when_false, when_true)
        };
        if SemanticDefinitions::structurally_equal(&Self::peel_conversions(&success), obj) {
            return if Self::is_zero_constant(&failure) {
                cast.clone()
            } else {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("??"),
                        left: cast.clone(),
                        right: failure.clone(),
                    },
                    ty: cast.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            };
        }
        if matches!(expression.ty, TypeConstraint::Integer { width: 1, .. })
            && let (Some(yes), Some(no)) = (
                SemanticConstants::try_int64(&success),
                SemanticConstants::try_int64(&failure),
            )
        {
            if yes == 1 && no == 0 {
                return is_type.clone();
            }
            if yes == 0 && no == 1 {
                return not_type.clone();
            }
        }
        // 「是 T」那一臂经 o 读内存（`o is T ? o->f : d`）：那一臂里的 o 按 T 写。
        let typed = if SemanticExpressionWalk::all(Some(&success))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("load."))
            }) {
            Self::as_checked_type(&success, obj, cast, interior)
        } else {
            success.clone()
        };
        let mut rebuilt = (*expression).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: slot, ..
        } = &mut rebuilt.kind
        {
            *slot = Arc::from(vec![
                SemanticExpression::clone(&*is_type),
                SemanticExpression::clone(&*typed),
                SemanticExpression::clone(&*failure),
            ]);
        }
        Arc::new(rebuilt)
    }

    /// C# `IsReadAnywhere`（620–634）。
    fn is_read_anywhere(
        method: &SemanticMethod,
        deep_block: i32,
        deep_statements: &[SemanticStatement],
        local: i32,
    ) -> bool {
        let reads_local = |statement: &SemanticStatement| -> bool {
            let nodes: Vec<Arc<SemanticExpression>> =
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                {
                    SemanticExpressionWalk::all(Some(value))
                } else {
                    SemanticExpressionWalk::roots(statement)
                        .iter()
                        .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                        .collect()
                };
            nodes.iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
            })
        };
        for block in method.blocks.iter().filter(|block| block.id != deep_block) {
            if block.statements.iter().any(reads_local) {
                return true;
            }
        }
        deep_statements.iter().any(reads_local)
    }

    /// C# `RetypeAsTargets`（637–662）。
    fn retype_as_targets(
        method: SemanticMethod,
        deep_block: &SemanticBlock,
        as_type: &TypeConstraint,
    ) -> SemanticMethod {
        let mut current = method;
        for statement in deep_block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if !matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. }
                if operator.as_ref() == "as")
            {
                continue;
            }
            let target_id = *id;
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            Self::retype_zero_assignments(&current, target, as_type, &mut rewritten);
            if let Some(deep) = current
                .blocks
                .iter()
                .find(|block| block.id == deep_block.id)
                .cloned()
            {
                let block = rewritten.get(&deep.id).cloned().unwrap_or(deep);
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|item| {
                        if let SemanticStatementKind::Assign {
                            target: item_target,
                            value: item_value,
                        } = &item.kind
                            && let SemanticExpressionKind::Local { id, .. } = &item_target.kind
                            && *id == target_id
                            && matches!(&item_value.kind, SemanticExpressionKind::Unary { operator, .. }
                                if operator.as_ref() == "as")
                        {
                            let mut new_target = (**item_target).clone();
                            new_target.ty = as_type.clone();
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(new_target),
                                    value: item_value.clone(),
                                },
                                evidence: item.evidence.clone(),
                            }
                        } else {
                            item.clone()
                        }
                    })
                    .collect();
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
            current = SemanticReachability::keep_reachable(&current, &rewritten);
        }
        current
    }
}

/// C# `ClassCheckFacts`（668–849）：在某一点上表达式 a 与 b 的值相同，
/// 沿每条到达这一点的路倒着证。只用于 klass / 类元数据。
struct ClassCheckFacts {
    blocks: IndexMap<i32, SemanticBlock>,
    predecessors: IndexMap<i32, Vec<i32>>,
    landings: HashSet<i32>,
    entry: i32,
    budget: i32,
}

impl ClassCheckFacts {
    fn new(
        blocks: IndexMap<i32, SemanticBlock>,
        predecessors: IndexMap<i32, Vec<i32>>,
        landings: HashSet<i32>,
        entry: i32,
    ) -> Self {
        Self {
            blocks,
            predecessors,
            landings,
            entry,
            budget: 4000,
        }
    }

    fn same(
        &mut self,
        block: i32,
        index: i32,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> bool {
        self.same_depth(block, index, left, right, 0)
    }

    fn same_depth(
        &mut self,
        block: i32,
        index: i32,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        depth: i32,
    ) -> bool {
        let left = RuntimeHelperCallFolding::peel_conversions(left);
        let right = RuntimeHelperCallFolding::peel_conversions(right);
        if depth > 12 {
            return false;
        }
        self.budget -= 1;
        if self.budget < 0 {
            return false;
        }
        if SemanticDefinitions::structurally_equal(&left, &right) {
            return true;
        }
        let left_is_local = matches!(left.kind, SemanticExpressionKind::Local { .. });
        let right_is_local = matches!(right.kind, SemanticExpressionKind::Local { .. });
        if left_is_local && !right_is_local {
            let SemanticExpressionKind::Local { id, .. } = &left.kind else {
                unreachable!()
            };
            return self.holds(block, index, *id, &right, depth + 1);
        }
        if right_is_local && !left_is_local {
            let SemanticExpressionKind::Local { id, .. } = &right.kind else {
                unreachable!()
            };
            return self.holds(block, index, *id, &left, depth + 1);
        }
        if left_is_local && right_is_local {
            let SemanticExpressionKind::Local { id, .. } = &left.kind else {
                unreachable!()
            };
            return self.holds(block, index, *id, &right, depth + 1);
        }
        match (&left.kind, &right.kind) {
            (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Constant { .. }) => {
                SemanticConstants::try_int64(&left)
                    .is_some_and(|a| SemanticConstants::try_int64(&right).is_some_and(|b| a == b))
            }
            (
                SemanticExpressionKind::Binary {
                    operator: a_op,
                    left: a_left,
                    right: a_right,
                },
                SemanticExpressionKind::Binary {
                    operator: b_op,
                    left: b_left,
                    right: b_right,
                },
            ) if a_op == b_op => {
                self.same_depth(block, index, a_left, b_left, depth + 1)
                    && self.same_depth(block, index, a_right, b_right, depth + 1)
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: a_name,
                    arguments: a_args,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: b_name,
                    arguments: b_args,
                    ..
                },
            ) if a_name == b_name => {
                let a_args = Self::load_arguments(a_name, a_args);
                let b_args = Self::load_arguments(b_name, b_args);
                a_args.len() == b_args.len()
                    && a_args
                        .iter()
                        .zip(b_args.iter())
                        .all(|(a, b)| self.same_depth(block, index, a, b, depth + 1))
            }
            _ => false,
        }
    }

    /// C# `LoadArguments`（713–718）：`load.unknown(x)` 与 `load.unknown(x, 0)` 是同一次读。
    fn load_arguments(
        name: &Arc<str>,
        arguments: &Arc<[SemanticExpression]>,
    ) -> Vec<Arc<SemanticExpression>> {
        if name.starts_with("load.")
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
        {
            return vec![Arc::new(arguments[0].clone())];
        }
        arguments
            .iter()
            .map(|argument| Arc::new(argument.clone()))
            .collect()
    }

    /// C# `Holds`（721–786）。
    fn holds(
        &mut self,
        block: i32,
        index: i32,
        local: i32,
        expected: &Arc<SemanticExpression>,
        depth: i32,
    ) -> bool {
        let mut pending: Vec<(i32, i32, Arc<SemanticExpression>)> =
            vec![(block, index, expected.clone())];
        let mut seen: HashSet<(i32, String)> = HashSet::new();
        while let Some((at, before, mut value)) = pending.pop() {
            self.budget -= 1;
            if self.budget < 0 {
                return false;
            }
            let Some(current) = self.blocks.get(&at).cloned() else {
                return false;
            };
            // 绕回来时状态一样：这条环路上没有别的定义，不影响结论。
            if before == current.statements.len() as i32
                && !seen.insert((at, format!("{:?}", value)))
            {
                continue;
            }
            let mut resolved = false;
            for position in (0..before).rev() {
                let Some(statement) = current.statements.get(position as usize).cloned() else {
                    continue;
                };
                if let SemanticStatementKind::Assign {
                    target,
                    value: assigned,
                } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && *id == local
                {
                    if !self.same_depth(at, position, assigned, &value, depth + 1) {
                        return false;
                    }
                    resolved = true;
                    break;
                }
                if !Self::untouched(&statement, local, &mut value) {
                    return false;
                }
            }
            if resolved {
                continue;
            }
            if at == self.entry
                || self.landings.contains(&at)
                || !self.predecessors.contains_key(&at)
                || self
                    .predecessors
                    .get(&at)
                    .is_none_or(|froms| froms.is_empty())
            {
                return false;
            }
            let froms = self.predecessors.get(&at).cloned().unwrap_or_default();
            for from in froms {
                if let Some(previous) = self.blocks.get(&from) {
                    pending.push((from, previous.statements.len() as i32, value.clone()));
                }
            }
        }
        true
    }

    /// C# `Untouched`（792–828）。
    fn untouched(
        statement: &SemanticStatement,
        local: i32,
        expected: &mut Arc<SemanticExpression>,
    ) -> bool {
        let reads: HashSet<i32> = SemanticExpressionWalk::all(Some(expected))
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
        {
            if !Self::is_quiet(value) {
                let writes = SemanticVariableWrites::of(statement);
                if writes.anything
                    || writes.locals.contains(&local)
                    || writes
                        .locals
                        .iter()
                        .any(|id| *id != *target_id && reads.contains(id))
                {
                    return false;
                }
            }
            if reads.contains(target_id) {
                let replacement = RuntimeHelperCallFolding::peel_conversions(value);
                if !matches!(
                    &replacement.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                ) {
                    return false;
                }
                let target_id = *target_id;
                *expected = SemanticExpressionMap::map(expected.clone(), &|node| {
                    if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == target_id)
                    {
                        replacement.clone()
                    } else {
                        node
                    }
                });
            }
            return true;
        }
        if Self::is_quiet_statement(statement) {
            return true;
        }
        let others = SemanticVariableWrites::of(statement);
        !others.anything
            && !others.locals.contains(&local)
            && !others.locals.iter().any(|id| reads.contains(id))
    }

    /// C# `IsQuietStatement`（830–831）。
    fn is_quiet_statement(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::roots(statement)
            .iter()
            .all(|root| Self::is_quiet(root))
            && !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
    }

    /// C# `IsQuiet`（835–842）。
    fn is_quiet(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Unknown { .. } => false,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    Self::is_quiet_intrinsic(name)
                }
                _ => true,
            })
    }

    /// C# `IsQuietIntrinsic`（844–848）。
    fn is_quiet_intrinsic(name: &str) -> bool {
        name.starts_with("load.")
            || name.starts_with("metadata.")
            || matches!(
                name,
                "ssa.select" | "cselect" | "Default" | "runtime.methodinfo" | "ptr.add"
            )
    }
}

/// C# `ClassCheckCoSimulation`（856–1342）：两段控制流同步执行，
/// 问它们做的是不是同一件事。
struct ClassCheckCoSimulation {
    left: Arc<IndexMap<i32, SemanticBlock>>,
    right: Arc<IndexMap<i32, SemanticBlock>>,
    forbidden: HashSet<i32>,
    obj: Arc<SemanticExpression>,
    object_is_null: bool,
    tested_type: Option<TypeKey>,
    budget: i32,
    visited: HashSet<String>,
    opaque: i32,
    failure: String,
}

impl ClassCheckCoSimulation {
    fn new(
        left: IndexMap<i32, SemanticBlock>,
        right: IndexMap<i32, SemanticBlock>,
        forbidden: HashSet<i32>,
        obj: Arc<SemanticExpression>,
        object_is_null: bool,
        tested_type: Option<TypeKey>,
    ) -> Self {
        Self {
            left: Arc::new(left),
            right: Arc::new(right),
            forbidden,
            obj,
            object_is_null,
            tested_type,
            budget: 3000,
            visited: HashSet::new(),
            opaque: 0,
            failure: String::new(),
        }
    }

    /// C# `Equivalent`（870–871）。
    fn equivalent(&mut self, left_start: i32, right_start: i32) -> bool {
        self.walk(
            left_start,
            0,
            IndexMap::new(),
            true,
            right_start,
            0,
            IndexMap::new(),
            true,
        )
    }

    fn fail(&mut self, reason: String) -> bool {
        self.failure = reason;
        false
    }

    /// C# `Walk`（879–1003）。
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &mut self,
        mut left_block: i32,
        mut left_index: i32,
        mut left_store: Store,
        mut sigma: bool,
        mut right_block: i32,
        mut right_index: i32,
        mut right_store: Store,
        mut start: bool,
    ) -> bool {
        loop {
            self.budget -= 1;
            if self.budget < 0 {
                return self.fail("超出预算".to_string());
            }
            let left_program = self.left.clone();
            let Some(left_statement) = self.settle(
                &left_program,
                &mut left_block,
                &mut left_index,
                &mut left_store,
                &mut sigma,
                start,
            ) else {
                return false;
            };
            let right_program = self.right.clone();
            let mut no_sigma = false;
            let Some(right_statement) = self.settle(
                &right_program,
                &mut right_block,
                &mut right_index,
                &mut right_store,
                &mut no_sigma,
                start,
            ) else {
                return false;
            };
            start = false;
            if left_block == right_block && left_index == right_index {
                return self.agree(left_block, left_index, &left_store, &right_store);
            }
            // 代入记账之后条件已定的一边直接走定下的那臂。
            if let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &left_statement.kind
                && let Some(left_value) =
                    Self::truth(&self.substitute(condition, &left_store, sigma))
            {
                left_block = if left_value {
                    *true_block
                } else {
                    *false_block
                };
                left_index = 0;
                continue;
            }
            if let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &right_statement.kind
                && let Some(right_value) =
                    Self::truth(&self.substitute(condition, &right_store, false))
            {
                right_block = if right_value {
                    *true_block
                } else {
                    *false_block
                };
                right_index = 0;
                continue;
            }
            let key = format!(
                "{}:{}|{}:{}|{}|{}|{}",
                left_block,
                left_index,
                right_block,
                right_index,
                sigma,
                Self::store_key(&left_store),
                Self::store_key(&right_store)
            );
            if !self.visited.insert(key) {
                return true;
            }
            match (&left_statement.kind, &right_statement.kind) {
                (
                    SemanticStatementKind::ConditionalBranch {
                        condition: left_condition,
                        true_block: left_true,
                        false_block: left_false,
                    },
                    SemanticStatementKind::ConditionalBranch {
                        condition: right_condition,
                        true_block: right_true,
                        false_block: right_false,
                    },
                ) => {
                    let left_condition = self.substitute(left_condition, &left_store, sigma);
                    let right_condition = self.substitute(right_condition, &right_store, false);
                    if !self.same_handlers(left_block, right_block, &left_store, &right_store) {
                        return false;
                    }
                    let positive = if Self::loose(&left_condition, &right_condition) {
                        true
                    } else if Self::loose(&left_condition, &negate_expression(&right_condition))
                        || Self::loose(&negate_expression(&left_condition), &right_condition)
                    {
                        false
                    } else {
                        return self.fail(format!(
                            "条件对不上：{:?} / {:?}",
                            left_condition, right_condition
                        ));
                    };
                    let (right_true, right_false) = if positive {
                        (*right_true, *right_false)
                    } else {
                        (*right_false, *right_true)
                    };
                    return self.walk(
                        *left_true,
                        0,
                        left_store.clone(),
                        sigma,
                        right_true,
                        0,
                        right_store.clone(),
                        false,
                    ) && self.walk(
                        *left_false,
                        0,
                        left_store,
                        sigma,
                        right_false,
                        0,
                        right_store,
                        false,
                    );
                }
                (
                    SemanticStatementKind::Return { value: left_value },
                    SemanticStatementKind::Return { value: right_value },
                ) => {
                    return match (left_value, right_value) {
                        (None, None) => true,
                        (Some(left_value), Some(right_value)) => {
                            let left_sub = self.substitute(left_value, &left_store, sigma);
                            let right_sub = self.substitute(right_value, &right_store, false);
                            Self::loose(&left_sub, &right_sub)
                        }
                        _ => self.fail("返回值不同".to_string()),
                    };
                }
                (
                    SemanticStatementKind::Throw {
                        value: left_value, ..
                    },
                    SemanticStatementKind::Throw {
                        value: right_value, ..
                    },
                ) => {
                    if !self.same_handlers(left_block, right_block, &left_store, &right_store) {
                        return false;
                    }
                    let left_sub = self.substitute(left_value, &left_store, sigma);
                    let right_sub = self.substitute(right_value, &right_store, false);
                    return if Self::loose(&left_sub, &right_sub) {
                        true
                    } else {
                        self.fail("抛出的值不同".to_string())
                    };
                }
                (
                    SemanticStatementKind::Assign { .. }
                    | SemanticStatementKind::Expression { .. }
                    | SemanticStatementKind::StoreIntrinsic { .. },
                    SemanticStatementKind::Assign { .. }
                    | SemanticStatementKind::Expression { .. }
                    | SemanticStatementKind::StoreIntrinsic { .. },
                ) => {
                    let left_effect =
                        self.substitute_statement(&left_statement, &left_store, sigma);
                    let right_effect =
                        self.substitute_statement(&right_statement, &right_store, false);
                    if !Self::same_statement(&left_effect, &right_effect) {
                        return self.fail(format!(
                            "副作用不同：{:?} / {:?}",
                            left_effect, right_effect
                        ));
                    }
                    if !self.same_handlers(left_block, right_block, &left_store, &right_store) {
                        return false;
                    }
                    let writes = SemanticVariableWrites::of(&left_effect);
                    if writes.anything {
                        return self.fail("副作用写到说不清的地方".to_string());
                    }
                    let (new_left, new_right) =
                        self.after_effect(&left_effect, &writes, left_store, right_store);
                    left_store = new_left;
                    right_store = new_right;
                    if sigma && self.writes_object(&writes) {
                        sigma = false;
                    }
                    left_index += 1;
                    right_index += 1;
                    continue;
                }
                _ => {
                    return self.fail(format!(
                        "语句种类不同：{} / {}",
                        Self::short_statement(&left_statement),
                        Self::short_statement(&right_statement)
                    ));
                }
            }
        }
    }

    /// C# `Settle`（1009–1055）。
    #[allow(clippy::too_many_arguments)]
    fn settle(
        &mut self,
        program: &IndexMap<i32, SemanticBlock>,
        block: &mut i32,
        index: &mut i32,
        store: &mut Store,
        sigma: &mut bool,
        mut start: bool,
    ) -> Option<SemanticStatement> {
        for _ in 0..256 {
            if !start && *index == 0 && self.forbidden.contains(block) {
                self.fail(format!("回到了 B{}", block));
                return None;
            }
            start = false;
            let Some(current) = program.get(block) else {
                self.fail(format!("B{} 没有终结语句", block));
                return None;
            };
            if *index as usize >= current.statements.len() {
                self.fail(format!("B{} 没有终结语句", block));
                return None;
            }
            let next = current.statements[*index as usize].clone();
            match &next.kind {
                SemanticStatementKind::Branch { target_block } => {
                    *block = *target_block;
                    *index = 0;
                    continue;
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && self.is_bookkeeping(value) =>
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    let substituted = self.substitute(value, store, *sigma);
                    store.insert(*id, substituted);
                    // 对象本身被改写之后，后面的 `o as T` 不再按「检查失败」代 null。
                    if *sigma
                        && let SemanticExpressionKind::Local { id: object_id, .. } =
                            &RuntimeHelperCallFolding::peel_conversions(&self.obj).kind
                        && object_id == id
                    {
                        *sigma = false;
                    }
                    *index += 1;
                    continue;
                }
                _ => return Some(next),
            }
        }
        self.fail("跳转链太长".to_string());
        None
    }

    /// C# `IsBookkeeping`（1062–1072）。
    fn is_bookkeeping(&self, value: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(value))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Binary { operator, .. } => {
                    !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                }
                SemanticExpressionKind::Unary { operator, .. } => matches!(
                    operator.as_ref(),
                    "as" | "!"
                        | "-"
                        | "~"
                        | "sign_extend"
                        | "zero_extend"
                        | "truncate"
                        | "int_convert"
                        | "uint_convert"
                        | "copy"
                ),
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    matches!(
                        name.as_ref(),
                        "ssa.select" | "cselect" | "Default" | "runtime.methodinfo" | "ptr.add"
                    ) || name.starts_with("metadata.")
                        || (!self.object_is_null && name.starts_with("load."))
                }
                _ => false,
            })
    }

    /// C# `AfterEffect`（1079–1110）。
    fn after_effect(
        &mut self,
        effect: &SemanticStatement,
        writes: &SemanticVariableWrites,
        mut left_store: Store,
        mut right_store: Store,
    ) -> (Store, Store) {
        let definite: Option<i32> = if let SemanticStatementKind::Assign { target, .. } =
            &effect.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            Some(*id)
        } else {
            None
        };
        let mut touched: IndexSet<i32> = writes.locals.clone();
        touched.extend(
            left_store
                .iter()
                .filter(|(_, value)| Self::reads_memory(value))
                .map(|(id, _)| *id),
        );
        touched.extend(
            right_store
                .iter()
                .filter(|(_, value)| Self::reads_memory(value))
                .map(|(id, _)| *id),
        );
        for id in touched {
            let agree = definite == Some(id)
                || match (left_store.get(&id), right_store.get(&id)) {
                    (Some(a), Some(b)) => {
                        Self::loose(a, b)
                            && !matches!(a.kind, SemanticExpressionKind::Unknown { .. })
                    }
                    (Some(_), None) => false,
                    (None, _) => !right_store.contains_key(&id),
                };
            if agree {
                left_store.shift_remove(&id);
                right_store.shift_remove(&id);
            } else {
                let left_opaque = self.opaque();
                let right_opaque = self.opaque();
                left_store.insert(id, left_opaque);
                right_store.insert(id, right_opaque);
            }
        }
        (left_store, right_store)
    }

    /// C# `ReadsMemory`（1112–1113）。
    fn reads_memory(value: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(value)).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("load."))
        })
    }

    /// C# `Opaque`（1115–1116）。
    fn opaque(&mut self) -> Arc<SemanticExpression> {
        self.opaque += 1;
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unknown {
                reason: Arc::from(format!("opaque#{}", self.opaque).as_str()),
                address: None,
            },
            ty: TypeConstraint::unknown(self.obj.evidence.clone()),
            evidence: self.obj.evidence.clone(),
        })
    }

    /// C# `WritesObject`（1118–1124）。
    fn writes_object(&self, writes: &SemanticVariableWrites) -> bool {
        match &RuntimeHelperCallFolding::peel_conversions(&self.obj).kind {
            SemanticExpressionKind::Local { id, .. } => writes.locals.contains(id),
            SemanticExpressionKind::Parameter { index, .. } => writes.parameters.contains(index),
            _ => true,
        }
    }

    /// C# `Substitute`（1126–1142）。
    fn substitute(
        &self,
        expression: &Arc<SemanticExpression>,
        store: &Store,
        sigma: bool,
    ) -> Arc<SemanticExpression> {
        let peeled_obj = RuntimeHelperCallFolding::peel_conversions(&self.obj);
        let mapped = SemanticExpressionMap::map(expression.clone(), &|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(known) = store.get(id) {
                    return known.clone();
                }
                if sigma
                    && self.object_is_null
                    && SemanticDefinitions::structurally_equal(&node, &peeled_obj)
                {
                    return Self::null_constant(&node.ty, &node.evidence);
                }
                node
            }
            SemanticExpressionKind::Parameter { .. }
                if sigma
                    && self.object_is_null
                    && SemanticDefinitions::structurally_equal(&node, &peeled_obj) =>
            {
                Self::null_constant(&node.ty, &node.evidence)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "as"
                    && sigma
                    && !self.object_is_null
                    && self.tested_type.is_some()
                    && matches!(
                        &node.ty,
                        TypeConstraint::ManagedReference { ty: Some(_), .. }
                    ) =>
            {
                let expected = self.tested_type.as_ref().expect("checked above");
                let cast_type = match &node.ty {
                    TypeConstraint::ManagedReference { ty: Some(key), .. } => key,
                    _ => unreachable!(),
                };
                if Self::same_type(cast_type, expected)
                    && SemanticDefinitions::structurally_equal(
                        &RuntimeHelperCallFolding::peel_conversions(operand),
                        &peeled_obj,
                    )
                {
                    Self::null_constant(&node.ty, &node.evidence)
                } else {
                    node
                }
            }
            _ => node,
        });
        Self::fold(&mapped)
    }

    fn null_constant(ty: &TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                written_to_register: false,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        })
    }

    /// C# `SameType`（1144–1155）。
    fn same_type(left: &TypeKey, right: &TypeKey) -> bool {
        if !TypeKey::same_definition(left, right) {
            return false;
        }
        left.generic_arguments.len() == right.generic_arguments.len()
            && left
                .generic_arguments
                .iter()
                .zip(right.generic_arguments.iter())
                .all(|(a, b)| Self::same_type(a, b))
    }

    /// C# `SubstituteStatement`（1157–1163）。
    fn substitute_statement(
        &self,
        statement: &SemanticStatement,
        store: &Store,
        sigma: bool,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: self.substitute(value, store, sigma),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: self.substitute(target, store, sigma),
                    value: self.substitute(value, store, sigma),
                },
                evidence: statement.evidence.clone(),
            },
            _ => SemanticExpressionMap::map_statement(statement, &|node| {
                self.substitute(&node, store, sigma)
            }),
        }
    }

    /// C# `Fold`（1166–1167）。
    fn fold(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        SemanticExpressionMap::map(expression.clone(), &|node| Self::fold_node(node))
    }

    /// C# `FoldNode`（1169–1193）：常量折叠。
    fn fold_node(node: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &node.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=") => {
                if let (Some(a), Some(b)) = (
                    SemanticConstants::try_int64(&Self::zeroed(left)),
                    SemanticConstants::try_int64(&Self::zeroed(right)),
                ) {
                    return Self::bool_constant((a == b) == (operator.as_ref() == "=="), &node);
                }
                node
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                if let Some(negated) = Self::truth(operand) {
                    Self::bool_constant(!negated, &node)
                } else {
                    node
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => {
                if let Some(first) = Self::truth(left) {
                    if first {
                        right.clone()
                    } else {
                        Self::bool_constant(false, &node)
                    }
                } else {
                    node
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" => {
                if let Some(first) = Self::truth(left) {
                    if first {
                        Self::bool_constant(true, &node)
                    } else {
                        right.clone()
                    }
                } else {
                    node
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "??"
                && matches!(
                    &left.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Null,
                        ..
                    }
                ) =>
            {
                right.clone()
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "as"
                    && matches!(&operand.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                if SemanticConstants::try_int64(&Self::zeroed(operand)) == Some(0) {
                    Self::null_constant(&node.ty, &node.evidence)
                } else {
                    node
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let condition = Arc::new(arguments[0].clone());
                if let Some(chosen) = Self::truth(&condition) {
                    Arc::new(arguments[if chosen { 1 } else { 2 }].clone())
                } else {
                    node
                }
            }
            _ => node,
        }
    }

    /// C# `Zeroed`（1195–1201）。
    fn zeroed(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return expression.clone();
        };
        let replacement = match value {
            ConstValue::Null => Some(ConstValue::I64(0)),
            ConstValue::Bool(flag) => Some(ConstValue::I64(if *flag { 1 } else { 0 })),
            _ => None,
        };
        match replacement {
            Some(value) => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value,
                    written_to_register: false,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            None => expression.clone(),
        }
    }

    /// C# `BoolConstant`（1203–1204）。
    fn bool_constant(value: bool, at: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::Bool(value),
                written_to_register: false,
            },
            ty: TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: at.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: at.evidence.clone(),
        })
    }

    /// C# `Truth`（1206–1212）。
    fn truth(expression: &Arc<SemanticExpression>) -> Option<bool> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        if let ConstValue::Bool(flag) = value {
            return Some(*flag);
        }
        SemanticConstants::try_int64(&Self::zeroed(expression)).map(|value| value != 0)
    }

    /// C# `Loose`（1215–1250）：结构相等，常量按数值比，
    /// 忽略局部 / 常量上的定型差别。
    fn loose(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        if SemanticDefinitions::structurally_equal(left, right) {
            return true;
        }
        let left = RuntimeHelperCallFolding::peel_conversions(left);
        let right = RuntimeHelperCallFolding::peel_conversions(right);
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => {
                (SemanticConstants::try_int64(&Self::zeroed(&left)).is_some_and(|a64| {
                    SemanticConstants::try_int64(&Self::zeroed(&right))
                        .is_some_and(|b64| a64 == b64)
                })) || a == b
            }
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Binary {
                    operator: a_op,
                    left: a_left,
                    right: a_right,
                },
                SemanticExpressionKind::Binary {
                    operator: b_op,
                    left: b_left,
                    right: b_right,
                },
            ) => a_op == b_op && Self::loose(a_left, b_left) && Self::loose(a_right, b_right),
            (
                SemanticExpressionKind::Unary {
                    operator: a_op,
                    operand: a_operand,
                },
                SemanticExpressionKind::Unary {
                    operator: b_op,
                    operand: b_operand,
                },
            ) => {
                a_op == b_op
                    && Self::loose(a_operand, b_operand)
                    && (a_op.as_ref() != "as" || left.ty == right.ty)
            }
            (
                SemanticExpressionKind::Call {
                    method: a_method,
                    receiver: a_receiver,
                    arguments: a_args,
                    ..
                },
                SemanticExpressionKind::Call {
                    method: b_method,
                    receiver: b_receiver,
                    arguments: b_args,
                    ..
                },
            ) => {
                a_method == b_method
                    && match (a_receiver, b_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::loose(a, b),
                        _ => false,
                    }
                    && a_args.len() == b_args.len()
                    && a_args
                        .iter()
                        .zip(b_args.iter())
                        .all(|(a, b)| Self::loose(&Arc::new(a.clone()), &Arc::new(b.clone())))
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: a_name,
                    arguments: a_args,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: b_name,
                    arguments: b_args,
                    ..
                },
            ) => {
                a_name == b_name
                    && a_args.len() == b_args.len()
                    && a_args
                        .iter()
                        .zip(b_args.iter())
                        .all(|(a, b)| Self::loose(&Arc::new(a.clone()), &Arc::new(b.clone())))
            }
            _ => false,
        }
    }

    /// C# `SameStatement`（1252–1260）。
    fn same_statement(left: &SemanticStatement, right: &SemanticStatement) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticStatementKind::Assign {
                    target: a_target,
                    value: a_value,
                },
                SemanticStatementKind::Assign {
                    target: b_target,
                    value: b_value,
                },
            ) => Self::loose(a_target, b_target) && Self::loose(a_value, b_value),
            (
                SemanticStatementKind::Expression { value: a },
                SemanticStatementKind::Expression { value: b },
            ) => Self::loose(a, b),
            (
                SemanticStatementKind::StoreIntrinsic {
                    name: a_name,
                    arguments: a_args,
                    ..
                },
                SemanticStatementKind::StoreIntrinsic {
                    name: b_name,
                    arguments: b_args,
                    ..
                },
            ) => {
                a_name == b_name
                    && a_args.len() == b_args.len()
                    && a_args
                        .iter()
                        .zip(b_args.iter())
                        .all(|(a, b)| Self::loose(&Arc::new(a.clone()), &Arc::new(b.clone())))
            }
            _ => false,
        }
    }

    /// C# `SameHandlers`（1263–1273）。
    fn same_handlers(
        &mut self,
        left_block: i32,
        right_block: i32,
        left_store: &Store,
        right_store: &Store,
    ) -> bool {
        let left_handlers: Vec<i32> = self
            .left
            .get(&left_block)
            .map(|block| block.exception_successors.to_vec())
            .unwrap_or_default();
        let right_handlers: Vec<i32> = self
            .right
            .get(&right_block)
            .map(|block| block.exception_successors.to_vec())
            .unwrap_or_default();
        if left_handlers != right_handlers {
            return self.fail(format!("落地点不同：B{} / B{}", left_block, right_block));
        }
        left_handlers
            .iter()
            .all(|handler| self.agree(*handler, 0, left_store, right_store))
    }

    /// C# `Agree`（1276–1288）。
    fn agree(&mut self, block: i32, index: i32, left_store: &Store, right_store: &Store) -> bool {
        let mut ids: IndexSet<i32> = IndexSet::new();
        ids.extend(left_store.keys().copied());
        ids.extend(right_store.keys().copied());
        for id in ids {
            let same = match (left_store.get(&id), right_store.get(&id)) {
                (Some(a), Some(b)) => {
                    Self::loose(a, b) && !matches!(a.kind, SemanticExpressionKind::Unknown { .. })
                }
                _ => false,
            };
            if !same && self.read_before_write(block, index, id) {
                return self.fail(format!(
                    "汇合到 B{} 时局部 {} 两边不同且之后还要读",
                    block, id
                ));
            }
        }
        true
    }

    /// C# `ReadBeforeWrite`（1291–1338）。
    fn read_before_write(&self, start: i32, index: i32, local: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, i32)> = vec![(start, index)];
        while let Some((at, from)) = pending.pop() {
            if from == 0 && !seen.insert(at) {
                continue;
            }
            let Some(block) = self.right.get(&at).cloned() else {
                continue;
            };
            for handler in block.exception_successors.iter().copied() {
                pending.push((handler, 0));
            }
            let mut written = false;
            for position in from..block.statements.len() as i32 {
                let statement = &block.statements[position as usize];
                let reads: Vec<Arc<SemanticExpression>> =
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    {
                        SemanticExpressionWalk::all(Some(value))
                    } else {
                        SemanticExpressionWalk::roots(statement)
                            .iter()
                            .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                            .collect()
                    };
                if reads.iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                }) {
                    return true;
                }
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && *id == local
                {
                    written = true;
                    break;
                }
            }
            if !written {
                for next in SemanticReachability::statement_successors(&block) {
                    pending.push((next, 0));
                }
            }
        }
        false
    }

    /// C# `Key`（1340–1341）。
    fn store_key(store: &Store) -> String {
        let mut keys: Vec<i32> = store.keys().copied().collect();
        keys.sort_unstable();
        keys.iter()
            .map(|id| format!("{}={:?}", id, store.get(id).expect("key present")))
            .collect::<Vec<_>>()
            .join(";")
    }

    fn short_statement(statement: &SemanticStatement) -> String {
        let text = format!("{:?}", statement);
        if text.chars().count() > 140 {
            text.chars().take(140).collect()
        } else {
            text
        }
    }
}

/// C# `StructuredStatementFactory.Negate`（`distribute: true`，119–175）
/// 的就地移植：协同模拟只用它做条件极性配对。
fn negate_expression(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && operator.as_ref() == "!"
    {
        return operand.clone();
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    {
        let inverted = match operator.as_ref() {
            "==" => Some("!="),
            "!=" => Some("=="),
            "<" => Some(">="),
            ">=" => Some("<"),
            ">" => Some("<="),
            "<=" => Some(">"),
            _ => None,
        };
        if let Some(inverted) = inverted
            && !matches!(left.ty, TypeConstraint::Float { .. })
            && !matches!(right.ty, TypeConstraint::Float { .. })
            && (matches!(operator.as_ref(), "==" | "!=")
                || can_invert_order_comparison(&left.ty, &right.ty))
        {
            let mut flipped = (**expression).clone();
            if let SemanticExpressionKind::Binary { operator, .. } = &mut flipped.kind {
                *operator = Arc::from(inverted);
            }
            return Arc::new(flipped);
        }
        if matches!(operator.as_ref(), "&&" | "||") {
            let wrapped = negate_wrapped(expression);
            let distributed = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(if operator.as_ref() == "&&" {
                        "||"
                    } else {
                        "&&"
                    }),
                    left: negate_expression(left),
                    right: negate_expression(right),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
            return if negations(&distributed) <= negations(&wrapped) {
                distributed
            } else {
                wrapped
            };
        }
    }
    if let SemanticExpressionKind::Call { method, .. } = &expression.kind
        && has_complementary_equality_operators(method.as_ref().map(|key| &key.declaring_type))
        && let Some(equality) = invert_equality(expression)
    {
        return equality;
    }
    negate_wrapped(expression)
}

fn negate_wrapped(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Unary {
            operator: Arc::from("!"),
            operand: expression.clone(),
        },
        ty: expression.ty.clone(),
        evidence: expression.evidence.clone(),
    })
}

/// C# `Negations`（223–224）。
fn negations(expression: &Arc<SemanticExpression>) -> usize {
    SemanticExpressionWalk::all(Some(expression))
        .iter()
        .filter(|node| {
            matches!(&node.kind, SemanticExpressionKind::Unary { operator, .. }
                if operator.as_ref() == "!")
        })
        .count()
}

/// C# `CanInvertOrderComparison`（190–201）。
fn can_invert_order_comparison(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    if is_forbidden_order_type(left) || is_forbidden_order_type(right) {
        return false;
    }
    (is_ordered_scalar(left) && is_ordered_scalar(right))
        || (matches!(
            left,
            TypeConstraint::Integer { .. } | TypeConstraint::NativePointer { .. }
        ) && matches!(right, TypeConstraint::Unknown { .. }))
        || (matches!(
            right,
            TypeConstraint::Integer { .. } | TypeConstraint::NativePointer { .. }
        ) && matches!(left, TypeConstraint::Unknown { .. }))
}

/// C# `IsForbiddenOrderType`（203–206）。
fn is_forbidden_order_type(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Float { .. } | TypeConstraint::Conflict { .. }
    ) || is_nullable_value(ty)
        || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(), "Single" | "Double" | "Half" | "NFloat"))
}

/// C# `IsOrderedScalar`（208–210）。
fn is_ordered_scalar(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Integer { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::Enum { .. }
    ) || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
    if key.namespace.as_ref() == "System"
        && matches!(
            key.name.as_ref(),
            "Boolean" | "Byte" | "SByte" | "Int16" | "UInt16" | "Int32" | "UInt32"
                | "Int64" | "UInt64" | "Char" | "IntPtr" | "UIntPtr" | "Decimal"
                | "DateTime" | "TimeSpan" | "DateTimeOffset"
        ))
}

/// C# `IsNullableValue`（220–221）。
fn is_nullable_value(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
        if key.namespace.as_ref() == "System"
            && matches!(key.name.as_ref(), "Nullable`1" | "Nullable"))
}

/// C# `HasComplementaryEqualityOperators`（212–218）。
fn has_complementary_equality_operators(owner: Option<&TypeKey>) -> bool {
    let Some(owner) = owner else {
        return true;
    };
    (owner.namespace.as_ref() == "System"
        && matches!(
            owner.name.as_ref(),
            "String"
                | "Type"
                | "Guid"
                | "Decimal"
                | "DateTime"
                | "TimeSpan"
                | "DateTimeOffset"
                | "IntPtr"
                | "UIntPtr"
        ))
        || (owner.namespace.as_ref() == "UnityEngine"
            && matches!(
                owner.name.as_ref(),
                "Object"
                    | "Vector2"
                    | "Vector3"
                    | "Vector4"
                    | "Quaternion"
                    | "Color"
                    | "Color32"
                    | "Vector2Int"
                    | "Vector3Int"
                    | "Rect"
                    | "RectInt"
                    | "Bounds"
                    | "BoundsInt"
            ))
}

/// C# `CSharpOperators.InvertEquality`（138–159）的内联版。
pub(crate) fn invert_equality(call: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &call.kind
    else {
        return None;
    };
    let name: &str = match method {
        Some(key) => &key.name,
        None => display_name.as_ref(),
    };
    if !matches!(name, "op_Equality" | "op_Inequality") {
        return None;
    }
    if !matches!(
        call.ty,
        TypeConstraint::Integer { width: 1, .. } | TypeConstraint::Unknown { .. }
    ) {
        return None;
    }
    let flipped = if name == "op_Equality" {
        "op_Inequality"
    } else {
        "op_Equality"
    };
    let mut rebuilt = (**call).clone();
    if let SemanticExpressionKind::Call {
        method: slot_method,
        display_name: slot_display,
        ..
    } = &mut rebuilt.kind
    {
        if let Some(key) = slot_method.as_mut() {
            key.name = Arc::from(flipped);
        }
        *slot_display = Arc::from(flipped);
    }
    Some(Arc::new(rebuilt))
}
