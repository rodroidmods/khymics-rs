//! Port of `Khymics.Decompiler/Semantics/ManualOpenRecovery.cs`.
//!
//! 残留访存里还能用方法地址或数组头对上的部分。
//! （以前还有「基址类型说不清时，一组至少三个位移只对得上全库一种布局就当那个类型」——那是猜，11-19 删掉。）
//! 调用目标要地址或 metadata 名字唯一，并且参数个数对得上：方法地址只认间接调用的跳转目标（降层把它放在实参表末尾），
//! 实参里别处的方法地址是当数据传的函数指针（委托构造）；带着运行时 helper 操作的 call.unknown（metadata_init 的 usage 槽、
//! object_new 的 typeof …）不是对那个方法的调用，不绑。
//! 位移不是常数时，只认数组元素区（头在 +32，下标按元素宽缩放）。
//! 写屏障和内存屏障源码里没有，整句删掉。对上两种解释就保持原指令。
//!
//! `ArrayAddressing::try_slot`（F2 已落地）与
//! `SemanticDefinitions::structurally_equal`（Wave 0 已落地）已接线；
//! `LeftoverSiteChoiceResult` 改引 F8 `leftover_site_choice.rs` 的定义。
//! NOTE(port): C# 还认 `RuntimeIntrinsic.Operation is WriteBarrier/MemoryBarrier`
//! 与 `intrinsic.Operation is not null`，核心 IR 的 `RuntimeIntrinsic` 无
//! `operation` 字段（`semantic_ir.rs` 的 TODO(port)），按规范名认（见
//! `is_barrier` / `try_call` 处注）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::array_addressing::ArrayAddressing;
use super::correlated_branch_threading::collect_definitions;
use super::loop_counter_sinking::try_int64;
use super::semantic_definitions::SemanticDefinitions;

/// C# `LeftoverSiteChoiceResult` 定义在 F8 的 `leftover_site_choice.rs`（已落地），
/// 改引之（字段同形：`method` / `folded`）。
pub use super::leftover_site_choice::LeftoverSiteChoiceResult;
use super::semantic_resolvers::{DispatchMethodInfo, IInstanceFieldLookup, INamedMethodResolver};
use super::straight_line_merge::keep_reachable;

pub struct ManualOpenRecovery;

impl ManualOpenRecovery {
    pub fn apply(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        methods: Option<&dyn INamedMethodResolver>,
    ) -> LeftoverSiteChoiceResult {
        let definitions = collect_definitions(&method);
        let context = method.method.declaring_type.clone();
        let mut folded: i32 = 0;
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();

        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            let nested = std::cell::Cell::new(0i32);
            for statement in block.statements.iter() {
                if Self::is_barrier(statement) {
                    folded += 1;
                    changed = true;
                    continue;
                }

                if let Some(copy) = Self::try_copy(statement, lookup, &context) {
                    statements.push(copy);
                    folded += 1;
                    changed = true;
                    continue;
                }

                if let Some(call) = Self::try_call(statement, methods) {
                    statements.push(call);
                    folded += 1;
                    changed = true;
                    continue;
                }

                let next = khymics_core::ir::SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::fold_expression(expression, &definitions, lookup, &context, &nested)
                    },
                    true,
                );
                if let SemanticStatementKind::StoreIntrinsic { .. } = &next.kind {
                    if matches!(&next.kind, SemanticStatementKind::StoreIntrinsic { name, arguments, .. }
                        if matches!(name.as_ref(), "store.unknown" | "store.compound") && arguments.len() >= 3)
                    {
                        if let Some(stored) = Self::try_store(&next, &definitions, lookup, &context)
                        {
                            if !stored.is_empty() {
                                folded += stored.len() as i32;
                                statements.extend(stored);
                                changed = true;
                                continue;
                            }
                        }
                    }
                }

                changed |= next != *statement;
                statements.push(next);
            }

            folded += nested.get();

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

        if folded == 0 {
            LeftoverSiteChoiceResult { method, folded: 0 }
        } else {
            LeftoverSiteChoiceResult {
                method: keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn is_barrier(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Expression { value }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(),
                    "il2cpp.write_barrier" | "il2cpp.memory_barrier" | "write_barrier" | "memory_barrier")))
        // NOTE(port): C# 还认 `RuntimeIntrinsic.Operation is WriteBarrier/MemoryBarrier`，
        // 核心 IR `RuntimeIntrinsic` 无 `operation: Option<RuntimeOperation>`
        // 字段（crates/khymics-core/src/ir/semantic_ir.rs 的 TODO(port)），
        // 按规范名认（见上）。
    }

    fn try_copy(
        statement: &SemanticStatement,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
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
        if !matches!(
            name.as_ref(),
            "call.memcpy" | "call.memmove" | "il2cpp.memcpy" | "il2cpp.memmove"
        ) || arguments.len() < 3
        {
            return None;
        }
        let length = try_int64(&arguments[2])?;
        if length <= 0 || !Self::is_lvalue(&arguments[0]) {
            return None;
        }
        let source = Self::owner(&arguments[1])?;
        if lookup.is_value_type(&source, Some(context)) != Some(true) {
            return None;
        }
        if lookup.unboxed_instance_size(&source, Some(context)) != Some(length as i32) {
            return None;
        }

        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(arguments[0].clone()),
                value: Arc::new(arguments[1].clone()),
            },
            evidence: statement.evidence.clone(),
        })
    }

    fn is_lvalue(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Parameter { .. }
        )
    }

    fn try_call(
        statement: &SemanticStatement,
        methods: Option<&dyn INamedMethodResolver>,
    ) -> Option<SemanticStatement> {
        let methods = methods?;
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind else {
            return None;
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect") {
            return None;
        }
        // NOTE(port): C# 的 `intrinsic.Operation is not null` 检查在核心 IR 无对应
        // 字段（`RuntimeIntrinsic` 无 `operation`，见 `is_barrier` 处注）。
        let call = Self::bind_call(value, methods)?;
        Some(SemanticStatement {
            kind: SemanticStatementKind::Expression { value: call },
            evidence: statement.evidence.clone(),
        })
    }

    fn bind_call(
        intrinsic_expr: &SemanticExpression,
        methods: &dyn INamedMethodResolver,
    ) -> Option<Arc<SemanticExpression>> {
        let mut hits: Vec<Arc<SemanticExpression>> = Vec::new();
        Self::consider_address(intrinsic_expr, methods, &mut hits);
        Self::consider_metadata(intrinsic_expr, methods, &mut hits);
        if hits.len() == 1 {
            hits.into_iter().next()
        } else {
            None
        }
    }

    fn consider_address(
        intrinsic_expr: &SemanticExpression,
        methods: &dyn INamedMethodResolver,
        hits: &mut Vec<Arc<SemanticExpression>>,
    ) {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic_expr.kind
        else {
            return;
        };
        let start = if name.as_ref() == "call.indirect" {
            arguments.len().saturating_sub(1)
        } else {
            arguments.len()
        };
        for index in start..arguments.len() {
            let Some(address) = try_int64(&arguments[index]) else {
                continue;
            };
            if address <= 0 {
                continue;
            }
            let Some(info) = methods.method_at(address as u64) else {
                continue;
            };
            let without: Vec<SemanticExpression> = arguments
                .iter()
                .enumerate()
                .filter(|(cursor, _)| *cursor != index)
                .map(|(_, argument)| argument.clone())
                .collect();
            Self::add_if_shape(intrinsic_expr, &info, &without, hits);
        }
    }

    fn consider_metadata(
        intrinsic_expr: &SemanticExpression,
        methods: &dyn INamedMethodResolver,
        hits: &mut Vec<Arc<SemanticExpression>>,
    ) {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &intrinsic_expr.kind
        else {
            return;
        };
        for (index, argument) in arguments.iter().enumerate() {
            let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &argument.kind else {
                continue;
            };
            if !name.starts_with("metadata.method") {
                continue;
            }
            let matches_found = methods.resolve_named_methods(name);
            if matches_found.len() != 1 {
                continue;
            }
            let without: Vec<SemanticExpression> = arguments
                .iter()
                .enumerate()
                .filter(|(cursor, _)| *cursor != index)
                .map(|argument| argument.1.clone())
                .collect();
            Self::add_if_shape(intrinsic_expr, &matches_found[0], &without, hits);
        }
    }

    fn add_if_shape(
        intrinsic_expr: &SemanticExpression,
        info: &DispatchMethodInfo,
        arguments: &[SemanticExpression],
        hits: &mut Vec<Arc<SemanticExpression>>,
    ) {
        let Some((receiver, args)) = Self::try_shape(arguments, info) else {
            return;
        };
        let (return_type, evidence) = match &intrinsic_expr.kind {
            SemanticExpressionKind::RuntimeIntrinsic { .. } => (
                info.return_type
                    .clone()
                    .unwrap_or_else(|| intrinsic_expr.ty.clone()),
                intrinsic_expr.evidence.clone(),
            ),
            _ => (intrinsic_expr.ty.clone(), intrinsic_expr.evidence.clone()),
        };
        let call = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(info.method.clone()),
                display_name: info.name.clone(),
                receiver: receiver.map(Arc::new),
                arguments: Arc::from(args),
                dispatch: CallDispatch::Direct,
                parameter_types: info.parameter_types.clone(),
                structure_return: None,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            ty: return_type,
            evidence,
        });
        if hits
            .iter()
            .any(|existing| SemanticDefinitions::structurally_equal(existing, &call))
        {
            return;
        }
        hits.push(call);
    }

    fn try_shape(
        raw: &[SemanticExpression],
        info: &DispatchMethodInfo,
    ) -> Option<(Option<SemanticExpression>, Vec<SemanticExpression>)> {
        let mut receiver: Option<SemanticExpression> = None;
        let mut args: Vec<SemanticExpression> = raw.to_vec();
        if info.is_static == Some(false) && args.len() as i32 == info.parameter_count + 1 {
            receiver = Some(args[0].clone());
            args = args[1..].to_vec();
        }
        if args.len() as i32 != info.parameter_count {
            return None;
        }
        if info.parameter_types.is_empty() || info.parameter_types.len() != args.len() {
            return Some((receiver, args));
        }
        for (index, argument) in args.iter().enumerate() {
            if !matches!(argument.ty, TypeConstraint::Unknown { .. })
                && !Self::compatible(&info.parameter_types[index], &argument.ty)
            {
                return None;
            }
        }
        Some((receiver, args))
    }

    fn compatible(expected: &TypeConstraint, actual: &TypeConstraint) -> bool {
        match (expected, actual) {
            (
                TypeConstraint::ManagedReference { ty: Some(left), .. },
                TypeConstraint::ManagedReference {
                    ty: Some(right), ..
                },
            ) => TypeKey::same_definition(left, right),
            (
                TypeConstraint::ManagedValue { ty: left, .. },
                TypeConstraint::ManagedValue { ty: right, .. },
            ) => TypeKey::same_definition(left, right),
            (
                TypeConstraint::Integer { width: left, .. },
                TypeConstraint::Integer { width: right, .. },
            ) => left == right || *left == 0 || *right == 0,
            (
                TypeConstraint::Float { width: left, .. },
                TypeConstraint::Float { width: right, .. },
            ) => left == right,
            _ => false,
        }
    }

    fn fold_expression(
        expression: Arc<SemanticExpression>,
        definitions: &HashMap<i32, SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        folded: &std::cell::Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if matches!(
            expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) {
            if let Some(element) = Self::try_array(&expression, definitions, lookup, context) {
                folded.set(folded.get() + 1);
                return Arc::new(element);
            }
        }
        expression
    }

    fn try_store(
        statement: &SemanticStatement,
        definitions: &HashMap<i32, SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() < 3 {
            return None;
        }
        Self::try_array_store(statement, definitions, lookup, context)
    }

    fn try_array(
        intrinsic: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &intrinsic.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() < 2 {
            return None;
        }
        if let Some(offset) = try_int64(&arguments[1]) {
            let address = Self::unwrap_address(&arguments[0], definitions);
            if !Self::is_array_address(&address) && offset >= 0 {
                return None;
            }
            return Self::array_access(
                &address,
                offset,
                definitions,
                lookup,
                context,
                &intrinsic.evidence,
                *access_width,
            );
        }

        let sum = SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(arguments[0].clone()),
                right: Arc::new(arguments[1].clone()),
            },
            ty: arguments[0].ty.clone(),
            evidence: intrinsic.evidence.clone(),
        };
        Self::array_access(
            &sum,
            0,
            definitions,
            lookup,
            context,
            &intrinsic.evidence,
            *access_width,
        )
    }

    fn try_array_store(
        statement: &SemanticStatement,
        definitions: &HashMap<i32, SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() < 3 {
            return None;
        }
        let offset = try_int64(&arguments[arguments.len() - 1])?;
        let basis = Self::unwrap_address(&arguments[arguments.len() - 2], definitions);
        if !Self::is_array_address(&basis) && offset >= 0 {
            return None;
        }

        let values: Vec<SemanticExpression> = arguments[..arguments.len() - 2].to_vec();
        if values.is_empty() || values.len() > 2 {
            return None;
        }
        let access = Self::array_access(
            &basis,
            offset,
            definitions,
            lookup,
            context,
            &statement.evidence,
            if values.len() == 1 { *access_width } else { 0 },
        )?;

        if values.len() == 1 {
            // 一次写只写它的指令宽度：落点宽度对不上就不收。
            if *access_width > 0 {
                let written = Self::field_width(&access.ty, lookup, context);
                if written > 0 && written != *access_width {
                    return None;
                }
            }
            return Some(vec![SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(access),
                    value: Arc::new(values[0].clone()),
                },
                evidence: statement.evidence.clone(),
            }]);
        }

        let element_key = match &access.ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => return None,
        };
        let element_access = match &access.kind {
            SemanticExpressionKind::ArrayElement { .. } => access.clone(),
            _ => return None,
        };

        let mut cursor: i64 = 0;
        let mut fields: Vec<SemanticExpression> = Vec::new();
        for value in &values {
            let width = Self::width(&value.ty, 0)?;
            let field = lookup.find_instance_field(&element_key, cursor, Some(context))?;
            if Self::field_width(&field.ty, lookup, context) != width {
                return None;
            }
            fields.push(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(Arc::new(element_access.clone())),
                    is_static: false,
                },
                ty: field.ty.clone(),
                evidence: statement.evidence.clone(),
            });
            cursor += width as i64;
        }

        Some(
            values
                .iter()
                .zip(fields.iter())
                .map(|(value, field)| SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(field.clone()),
                        value: Arc::new(value.clone()),
                    },
                    evidence: statement.evidence.clone(),
                })
                .collect(),
        )
    }

    /// 局部常常只是 `数组 + 下标 × 元素宽` 的抄写。负位移是指针已经停在元素内部，
    /// 往前读前一个字段。
    fn unwrap_address(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> SemanticExpression {
        let mut current = expression.clone();
        let mut seen: HashSet<i32> = HashSet::new();
        for _ in 0..4 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            if !seen.insert(*id) {
                break;
            }
            let Some(defined) = definitions.get(id) else {
                break;
            };
            let follow = matches!(
                defined.kind,
                SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Local { .. }
            ) || matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "ptr.add" | "arm64.add"));
            if !follow {
                break;
            }
            current = defined.clone();
        }
        current
    }

    fn is_array_address(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "+" | "add"))
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "ptr.add" | "arm64.add"))
    }

    /// C# `ArrayAddressing.TrySlot`（ArrayAddressing.cs:28）：返回
    /// (array, index, field_offset, element_type)。C# 调用不带游标表
    /// （ManualOpenRecovery.cs:451 的五参重载），此处传 `None`。
    /// 本文件的 `definitions` 是 `HashMap<i32, SemanticExpression>`，
    /// `try_slot` 要 `IndexMap<i32, Arc<SemanticExpression>>`，逐项转换。
    fn try_slot(
        address: &SemanticExpression,
        offset: i64,
        definitions: &HashMap<i32, SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(SemanticExpression, SemanticExpression, i64, TypeConstraint)> {
        let converted: IndexMap<i32, Arc<SemanticExpression>> = definitions
            .iter()
            .map(|(id, value)| (*id, Arc::new(value.clone())))
            .collect();
        ArrayAddressing::try_slot(
            address,
            offset,
            &converted,
            Some(lookup),
            Some(context),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn array_access(
        address: &SemanticExpression,
        offset: i64,
        definitions: &HashMap<i32, SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        width: i32,
    ) -> Option<SemanticExpression> {
        let (array, index, field_offset, element_type) =
            Self::try_slot(address, offset, definitions, lookup, context)?;

        // 带宽度时落点得正好那么宽：对不上就不收，留给按字节拼的趟。
        let element = SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: Arc::new(array),
                index: Arc::new(index),
                second: None,
                extra_indices: Arc::from(Vec::new()),
            },
            ty: element_type.clone(),
            evidence: evidence.clone(),
        };
        if field_offset == 0 {
            if width <= 0 {
                return Some(element);
            }
            if let Some(leaf) = Self::leaf_at_start(&element, width, lookup, context, evidence) {
                return Some(leaf);
            }
            let whole = Self::field_width(&element_type, lookup, context);
            return if whole <= 0 || whole == width {
                Some(element)
            } else {
                None
            };
        }

        let element_key = match &element_type {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => return None,
        };
        let field = lookup.find_instance_field(&element_key, field_offset, Some(context))?;
        if width > 0 {
            let field_width = Self::field_width(&field.ty, lookup, context);
            if field_width > 0 && field_width != width {
                return None;
            }
        }

        Some(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(Arc::new(element)),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: evidence.clone(),
        })
    }

    /// 值类型元素起点处、恰好 width 字节宽的那一层字段（沿 0 号字段往里找）；元素不比它宽就为 null。
    fn leaf_at_start(
        whole: &SemanticExpression,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let mut current = whole.clone();
        for _ in 0..6 {
            let type_key = match &current.ty {
                TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                _ => return None,
            };
            let size = lookup.unboxed_instance_size(&type_key, Some(context))?;
            if size <= width {
                return None;
            }
            let first = lookup.find_instance_field(&type_key, 0, Some(context))?;
            let next = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(Arc::new(current.clone())),
                    is_static: false,
                },
                ty: first.ty.clone(),
                evidence: evidence.clone(),
            };
            let leaf_width = Self::width(&first.ty, 0).unwrap_or(0);
            let leaf_width = if leaf_width != 0 {
                leaf_width
            } else {
                match &first.ty {
                    TypeConstraint::ManagedValue { ty, .. } => {
                        lookup.unboxed_instance_size(ty, Some(context)).unwrap_or(0)
                    }
                    _ => 0,
                }
            };
            if leaf_width == width {
                return Some(next);
            }
            if leaf_width < width || !matches!(first.ty, TypeConstraint::ManagedValue { .. }) {
                return None;
            }
            current = next;
        }
        None
    }

    fn width(ty: &TypeConstraint, access_width: i32) -> Option<i32> {
        if access_width > 0 {
            return Some(access_width);
        }
        match ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Integer { width, .. } if *width > 0 => Some(width / 8),
            TypeConstraint::Float { width, .. } if *width > 0 => Some(width / 8),
            _ => None,
        }
    }

    fn field_width(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        match ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::Integer { width, .. } if *width > 0 => width / 8,
            TypeConstraint::Float { width, .. } if *width > 0 => width / 8,
            TypeConstraint::ManagedValue { ty: key, .. } => lookup
                .unboxed_instance_size(key, Some(context))
                .unwrap_or(0),
            _ => 0,
        }
    }

    fn owner(expression: &SemanticExpression) -> Option<TypeKey> {
        match &expression.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }
}
