//! Port of `Khymics.Decompiler/Semantics/SharedGenericFieldFolding.cs` (1691 lines).
//!
//! 完整泛型共享的实例字段：codegen 不发 `this.field` 的固定偏移，
//! 而是 `get_instance_field_data_pointer(obj, &klass->fields[i])`
//! （libil2cpp 2021.2+，`il2cpp-codegen.h`）。字段表指针、
//! `sizeof(FieldInfo)` 都来自画像；量不到整趟不做。
//!
//! 源码就是普通字段读写。`assert_field_size` 只在 Debug 断言，删掉。
//!
//! C# 的 `Apply` 首句是 `lookup is not IStaticFieldLookup layout`——
//! 同一适配器对象兼实现实例字段查询与静态布局查询两个接口。Rust 侧经
//! `IInstanceFieldLookup::static_fields_lookup` 借用面取回同一对象，与 C# 的运行时
//! 向下转换等价；取不到就与 C# 一样整趟不做（返回 `folded = 0`）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::indirect_result_abi::IndirectResultAbi;
use super::method_info_call_folding::MethodInfoCallFolding;
use super::register_lanes::RegisterLanes;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, IStaticFieldLookup};

/// C# `record SharedGenericFieldFoldingResult(SemanticMethod Method, int Folded)`。
#[derive(Debug)]
pub struct SharedGenericFieldFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct SharedGenericFieldFolding;

const DEFAULT_FIELD_INFO_PARENT: i64 = 16;
const DEFAULT_FIELD_INFO_OFFSET: i64 = 24;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
enum HelperKind {
    None,
    Get,
    Write,
    Assert,
}

struct Classified {
    kind: HelperKind,
    instance: Option<Arc<SemanticExpression>>,
    index: i32,
    owner: TypeKey,
    data: Option<Arc<SemanticExpression>>,
    second_word: Option<Arc<SemanticExpression>>,
}

/// C# `FoldContext`：方法、字段查询、布局查询、定义表与字段表位移。
struct FoldContext<'a> {
    declaring_type: TypeKey,
    method_key: MethodKey,
    method_is_static: bool,
    fields: &'a dyn IInstanceFieldLookup,
    layout: Option<&'a dyn IStaticFieldLookup>,
    definitions: IndexMap<i32, Arc<SemanticExpression>>,
    fields_offset: i64,
    field_info_size: i64,
}

impl FoldContext<'_> {
    fn field_info_offset(&self) -> i64 {
        match self
            .layout
            .and_then(|layout| layout.field_info_offset_displacement())
        {
            Some(value) => value,
            None => DEFAULT_FIELD_INFO_OFFSET,
        }
    }

    fn field_info_parent(&self) -> i64 {
        match self
            .layout
            .and_then(|layout| layout.field_info_parent_displacement())
        {
            Some(value) => value,
            None => DEFAULT_FIELD_INFO_PARENT,
        }
    }

    fn declaring(&self) -> &TypeKey {
        &self.declaring_type
    }
}

/// C# `new SemanticExpression.RuntimeIntrinsic("Default", [], ty, evidence)`。
fn default_intrinsic(ty: TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("Default"),
            arguments: Arc::from(Vec::new()),
            access: None,
            is_slot_address: false,
            access_width: 0,
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::new()),
            argument_registers: Arc::from(Vec::new()),
            usage_method: None,
            usage_field: None,
        },
        ty,
        evidence: evidence.clone(),
    })
}

/// C# `new SemanticExpression.Field(key, receiver, is_static, ty, evidence)`。
fn field_expression(
    key: FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        },
        ty,
        evidence,
    })
}

fn managed_value_key(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

fn is_zero(expression: &SemanticExpression) -> bool {
    SemanticConstants::try_int64(expression) == Some(0)
}

impl SharedGenericFieldFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SharedGenericFieldFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::SHARED_GENERIC) {
            return SharedGenericFieldFoldingResult {
                method,
                folded: 0,
            };
        }
        // C# `if (lookup is not IStaticFieldLookup layout) return (method, 0);`
        let Some(layout) = lookup
            .and_then(|lookup| lookup.static_fields_lookup())
            .map(|layout| layout as &dyn IStaticFieldLookup)
        else {
            return SharedGenericFieldFoldingResult { method, folded: 0 };
        };
        Self::apply_with_layout(method, lookup, Some(layout))
    }

    fn apply_with_layout(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        layout: Option<&dyn IStaticFieldLookup>,
    ) -> SharedGenericFieldFoldingResult {
        let Some(fields) = lookup else {
            return SharedGenericFieldFoldingResult { method, folded: 0 };
        };

        let fields_displacement = layout.and_then(|item| item.class_fields_displacement());
        let field_info_size = layout.and_then(|item| item.field_info_size());
        let has_field_table = matches!(fields_displacement, Some(offset) if offset >= 0)
            && matches!(field_info_size, Some(size) if size > 0);
        let has_rgctx_field_offset = Self::contains_rgctx_field_offset(&method);
        if !has_field_table && !has_rgctx_field_offset {
            return SharedGenericFieldFoldingResult { method, folded: 0 };
        }

        let definitions = SemanticDefinitions::collect_seeing_through_copies(&method);
        let context = FoldContext {
            declaring_type: method.method.declaring_type.clone(),
            method_key: method.method.clone(),
            method_is_static: method.is_static,
            fields,
            layout,
            definitions,
            fields_offset: if has_field_table {
                fields_displacement.unwrap_or(-1)
            } else {
                -1
            },
            field_info_size: if has_field_table {
                field_info_size.unwrap_or(0)
            } else {
                0
            },
        };
        let addresses = Self::collect_address_locals(&method, &context);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded: i32 = 0;
        for block in method.blocks.iter() {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            let mut position = 0usize;
            while position < block.statements.len() {
                let statement = &block.statements[position];
                if Self::is_assert(statement, &context) {
                    folded += 1;
                    changed = true;
                    position += 1;
                    continue;
                }

                if let Some((cleared, run)) =
                    Self::zeroed_field(&block.statements, position, &context, &addresses)
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: cleared.clone(),
                            value: default_intrinsic(cleared.ty.clone(), &statement.evidence),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    position += run;
                    folded += 1;
                    changed = true;
                    continue;
                }

                if let Some((written, data)) = Self::try_write_call(statement, &context) {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: written,
                            value: data,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    folded += 1;
                    changed = true;
                    position += 1;
                    continue;
                }

                if let Some((written, data)) =
                    Self::try_store_to_field(statement, &context, &addresses)
                {
                    // 写满一个结构体字段的零：那是整颗的 default（initobj），不是给它的首字段写 0。
                    let value = if is_zero(&data) && Self::is_structure(&written.ty, &context) {
                        default_intrinsic(written.ty.clone(), &statement.evidence)
                    } else {
                        data
                    };
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: written,
                            value,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    folded += 1;
                    changed = true;
                    position += 1;
                    continue;
                }

                if Self::is_unused_get(statement, &context)
                    || Self::is_unused_sizeof(statement, &context)
                {
                    folded += 1;
                    changed = true;
                    position += 1;
                    continue;
                }

                if let Some(static_write) = Self::try_static_write(statement, &context) {
                    statements.push(static_write);
                    folded += 1;
                    changed = true;
                    position += 1;
                    continue;
                }

                let statics = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::try_static_field(&expression, &context).unwrap_or(expression)
                    },
                    false,
                );
                if statics != *statement {
                    statements.push(statics);
                    folded += 1;
                    changed = true;
                    position += 1;
                    continue;
                }

                // 先收「对字段地址 helper 的零位移读」：那次读拿到的是字段的值。
                // 这一遍不碰 helper 本身，外层读看到的还是原来的地址；要是先把 helper 换成字段，
                // 外层就成了「对引用字段再读一次」，会被当成读 klass 而留下来。
                let dereferenced = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        if let Some(helper) = Self::is_pointer_load(&expression)
                            && let Some(value) = Self::try_get_field(&helper, &context)
                        {
                            return value;
                        }
                        expression
                    },
                    false,
                );
                let mut next = SemanticExpressionRewrite::statement(
                    &dereferenced,
                    &|expression: Arc<SemanticExpression>| {
                        Self::fold_load(&expression, &context, &addresses)
                    },
                    false,
                );
                // 地址局部自己的定义（`x = get_instance_field_data_pointer(obj, field)`）：目标那个局部也会被当成字段地址换掉，
                // 成了 `obj.field = obj.field`。迭代器折叠把这条自赋值当成 yield 的值（g4 TaskExtensions.AsIEnumerator 的
                // `yield return default(T)` 成了读 `<>2__current`）。目标原样留局部，死了再由下面删。
                let defined_local: Option<Arc<SemanticExpression>> = match &dereferenced.kind {
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        Some(target.clone())
                    }
                    _ => None,
                };
                let retargeted_value: Option<Arc<SemanticExpression>> = match &next.kind {
                    SemanticStatementKind::Assign { target, value }
                        if defined_local.is_some()
                            && !matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        Some(value.clone())
                    }
                    _ => None,
                };
                if let (Some(defined_local), Some(value)) = (defined_local, retargeted_value) {
                    let evidence = next.evidence.clone();
                    next = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: defined_local,
                            value,
                        },
                        evidence,
                    };
                }

                let keep_local_target: Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> =
                    match &next.kind {
                        SemanticStatementKind::Assign { target, value }
                            if matches!(target.kind, SemanticExpressionKind::Local { .. })
                                && Self::try_get_field(value, &context).is_some() =>
                        {
                            Some((target.clone(), value.clone()))
                        }
                        _ => None,
                    };
                if let Some((target, value)) = keep_local_target {
                    let evidence = next.evidence.clone();
                    next = SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        evidence,
                    };
                }

                let differs = next != *statement;
                changed |= differs;
                if differs && Self::contains_folded_field(&next, statement) {
                    folded += 1;
                }

                statements.push(next);
                position += 1;
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() && addresses.is_empty() {
            return SharedGenericFieldFoldingResult { method, folded: 0 };
        }

        let current = if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let current = Self::drop_dead_address_assigns(current, &context, &mut folded);
        SharedGenericFieldFoldingResult {
            method: current,
            folded,
        }
    }

    fn collect_address_locals(
        method: &SemanticMethod,
        context: &FoldContext,
    ) -> HashMap<i32, Arc<SemanticExpression>> {
        let mut addresses: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if let Some(field) = Self::try_get_field(value, context) {
                addresses.insert(*id, field);
            }
        }
        addresses
    }

    fn fold_load(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
        addresses: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        // get_instance_field_data_pointer 的返回值就是字段地址：
        // memset / memcpy / 直接当引用用时不会再套一层 load。
        if let Some(field) = Self::try_get_field(expression, context) {
            return field;
        }

        if let Some(address) = Self::is_pointer_load(expression)
            && let Some(field) = Self::try_field_at_address(&address, context, addresses)
        {
            return field;
        }

        expression.clone()
    }

    fn try_store_to_field(
        statement: &SemanticStatement,
        context: &FoldContext,
        addresses: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() < 2 {
            return None;
        }

        if let Some(field) =
            Self::try_field_at_address(&Arc::new(arguments[1].clone()), context, addresses)
            && Self::covers_field(*access_width, &field, context)
        {
            return Some((field, Arc::new(arguments[0].clone())));
        }

        if arguments.len() >= 3
            && is_zero(&arguments[2])
            && let Some(field) =
                Self::try_field_at_address(&Arc::new(arguments[1].clone()), context, addresses)
            && Self::covers_field(*access_width, &field, context)
        {
            return Some((field, Arc::new(arguments[0].clone())));
        }

        None
    }

    /// 结构体（不是基元、不是枚举）的值类型。
    fn is_structure(ty: &TypeConstraint, context: &FoldContext) -> bool {
        let Some(key) = managed_value_key(ty) else {
            return false;
        };
        !IndirectResultAbi::is_primitive(ty)
            && context
                .fields
                .find_instance_field_by_name(&key, "value__", Some(context.declaring()))
                .is_none()
    }

    fn covers_field(access_width: i32, field: &SemanticExpression, context: &FoldContext) -> bool {
        if access_width <= 0 {
            return true;
        }
        let Some(key) = managed_value_key(&field.ty) else {
            return true;
        };
        let Some(size) = context
            .fields
            .unboxed_instance_size(&key, Some(context.declaring()))
        else {
            return true;
        };
        access_width >= size
    }

    /// 从 `start` 起相邻的几次零值写都经同一个值类型字段的地址、合起来正好盖住它的全部字节：这就是 `字段 = default`
    /// （源码的 `cancellationTokenRegistration = default;`，clang 把那次 initobj 摊成了 `stp xzr, xzr, [p, #8]; str xzr, [p]`）。
    /// 给出字段和这几句的句数；盖不满就不认，留给按字节切叶子的那几趟。
    fn zeroed_field(
        statements: &[SemanticStatement],
        start: usize,
        context: &FoldContext,
        addresses: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, usize)> {
        let mut field: Option<Arc<SemanticExpression>> = None;
        let mut size: i64 = 0;
        let mut covered: Vec<(i64, i64)> = Vec::new();
        for index in start..statements.len() {
            let Some((target, from, to)) = Self::zero_span(&statements[index], context, addresses)
            else {
                break;
            };
            if let Some(existing) = &field
                && !SemanticDefinitions::structurally_equal(&target, existing)
            {
                break;
            }

            if field.is_none() {
                let Some(key) = managed_value_key(&target.ty) else {
                    return None;
                };
                let Some(known) = context
                    .fields
                    .unboxed_instance_size(&key, Some(context.declaring()))
                    .filter(|value| *value > 0)
                else {
                    return None;
                };
                field = Some(target);
                size = known as i64;
            }

            covered.push((from, to));
            if Self::covers(&covered, size) {
                // 一次写就盖满的是普通整颗赋值，归 TryStoreToField。
                if index == start {
                    return None;
                }
                return field.map(|value| (value, index - start + 1));
            }
        }

        None
    }

    fn covers(spans: &[(i64, i64)], size: i64) -> bool {
        let mut ordered: Vec<(i64, i64)> = spans.to_vec();
        ordered.sort_by_key(|span| span.0);
        let mut reached: i64 = 0;
        for (from, to) in ordered {
            if from > reached {
                return false;
            }
            reached = reached.max(to);
        }
        reached >= size
    }

    /// 一次零值写（store.unknown / store.compound，所有值都是 0、写宽已知）经字段地址写到的字段与字节区间。
    fn zero_span(
        statement: &SemanticStatement,
        context: &FoldContext,
        addresses: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, i64, i64)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound")
            || *access_width <= 0
            || arguments.len() < 2
        {
            return None;
        }
        let width = *access_width as i64;
        let mut count = arguments.len();
        let mut offset: i64 = 0;
        if count >= 3
            && let Some(displacement) = SemanticConstants::try_int64(&arguments[count - 1])
            && Self::try_field_at_address(
                &Arc::new(arguments[count - 1].clone()),
                context,
                addresses,
            )
            .is_none()
        {
            offset = displacement;
            count -= 1;
        }

        if count >= 2
            && arguments[..count - 1].iter().all(is_zero)
            && let Some(field) = Self::try_field_at_address(
                &Arc::new(arguments[count - 1].clone()),
                context,
                addresses,
            )
            && offset >= 0
        {
            return Some((field, offset, offset + width));
        }
        None
    }

    fn try_write_call(
        statement: &SemanticStatement,
        context: &FoldContext,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let call: Arc<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
            _ => None,
        }?;
        Self::try_write_field(&call, context)
    }

    fn is_assert(statement: &SemanticStatement, context: &FoldContext) -> bool {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        Self::try_classify(value, context).is_some_and(|found| found.kind == HelperKind::Assert)
    }

    fn is_unused_get(statement: &SemanticStatement, context: &FoldContext) -> bool {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        Self::try_get_field(value, context).is_some()
    }

    /// 共享泛型的静态字段：`field->parent->static_fields + field->offset`（`il2cpp_codegen_get_static_field_data_pointer` 并进来之后的样子；FieldInfo 的布局 2021.2+ 不变）。
    /// 完全共享的值用指针代表，这个地址就是那颗值。
    fn try_static_field(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "+" {
            return None;
        }
        let statics = context
            .layout
            .and_then(|layout| layout.static_fields_displacement())?;
        let field_info_offset = context.field_info_offset();
        let field_info_parent = context.field_info_parent();
        for (offset, storage) in [(left.clone(), right.clone()), (right.clone(), left.clone())] {
            let Some(first) = Self::load_at(&offset, field_info_offset, context) else {
                continue;
            };
            let Some(parent) = Self::load_at(&storage, statics, context) else {
                continue;
            };
            let Some(second) = Self::load_at(&parent, field_info_parent, context) else {
                continue;
            };
            let Some((index, owner)) = Self::try_field_index(&first, context) else {
                continue;
            };
            let Some((again, _)) = Self::try_field_index(&second, context) else {
                continue;
            };
            if index != again {
                continue;
            }
            let Some(binding) = context.fields.find_class_static_field_by_index(
                &owner,
                index,
                Some(context.declaring()),
            ) else {
                continue;
            };
            return Some(field_expression(
                binding.key,
                None,
                true,
                binding.ty,
                expression.evidence.clone(),
            ));
        }
        None
    }

    /// `il2cpp_codegen_set_static_field(field, 值的地址, 大小)`：完全共享的值用指针代表，就是给字段赋这颗值。
    fn try_static_write(
        statement: &SemanticStatement,
        context: &FoldContext,
    ) -> Option<SemanticStatement> {
        let call: Arc<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Some(value.clone())
            }
            _ => None,
        }?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &call.kind
        else {
            return None;
        };
        if name.as_ref() != "call.unknown" || arguments.len() < 3 {
            return None;
        }
        if !Self::is_hidden_size(&arguments[2], context) {
            return None;
        }
        let (index, owner) = Self::try_field_index(&Arc::new(arguments[0].clone()), context)?;
        let binding = context.fields.find_class_static_field_by_index(
            &owner,
            index,
            Some(context.declaring()),
        )?;
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: field_expression(
                    binding.key,
                    None,
                    true,
                    binding.ty,
                    call.evidence.clone(),
                ),
                value: Arc::new(arguments[1].clone()),
            },
            evidence: statement.evidence.clone(),
        })
    }

    fn contains_rgctx_field_offset(method: &SemanticMethod) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|expression| Self::is_rgctx_field_offset(&expression))
    }

    fn is_rgctx_field_offset(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, usage_field, ..
        } = &expression.kind
        else {
            return false;
        };
        usage_field.is_some() && name.as_ref().starts_with("metadata.field_offset:")
    }

    fn try_rgctx_field_offset(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<FieldKey> {
        let current = SemanticDefinitions::deref(expression, &context.definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            usage_field: Some(key),
            ..
        } = &current.kind
        else {
            return None;
        };
        if name.as_ref().starts_with("metadata.field_offset:") {
            Some(key.clone())
        } else {
            None
        }
    }

    fn try_bind_rgctx_field(
        context: &FoldContext,
        instance: &SemanticExpression,
        rgctx_field: &FieldKey,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let binding = context.fields.find_instance_field_by_name(
            &rgctx_field.declaring_type,
            &rgctx_field.name,
            Some(context.declaring()),
        );
        let key = binding
            .as_ref()
            .map(|value| value.key.clone())
            .unwrap_or_else(|| rgctx_field.clone());
        let ty = binding
            .map(|value| value.ty)
            .unwrap_or_else(|| TypeConstraint::unknown(evidence.clone()));
        field_expression(
            key,
            Some(Arc::new(instance.clone())),
            false,
            ty,
            evidence.clone(),
        )
    }

    /// `load(基址, 位移)` 的基址（顺着单定义局部）。
    fn load_at(
        expression: &Arc<SemanticExpression>,
        displacement: i64,
        context: &FoldContext,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(expression, &context.definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() != 2 {
            return None;
        }
        if SemanticConstants::try_int64(&arguments[1]) == Some(displacement) {
            Some(Arc::new(arguments[0].clone()))
        } else {
            None
        }
    }

    fn try_get_field(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(found) = Self::try_classify(expression, context)
            && found.kind == HelperKind::Get
            && let Some(instance) = &found.instance
            && let Some(field) = Self::try_bind(
                context,
                instance,
                &found.owner,
                found.index,
                &expression.evidence,
            )
        {
            return Some(field);
        }

        let current = SemanticDefinitions::deref(expression, &context.definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "call.unknown" | "call.indirect")
            && arguments.len() == 2
            && let Some(rgctx_get_field) =
                Self::try_rgctx_field_offset(&Arc::new(arguments[1].clone()), context)
        {
            return Some(Self::try_bind_rgctx_field(
                context,
                &arguments[0],
                &rgctx_get_field,
                &expression.evidence,
            ));
        }

        Self::try_inlined_instance_field(expression, context)
    }

    /// 共享泛型里被内联展开的 `il2cpp_codegen_get_instance_field_data_pointer(obj, field)`：
    /// `obj + field->offset`（值类型未装箱地址时再减 `sizeof(Il2CppObject)`），与 `TryStaticField` 对称。
    fn try_inlined_instance_field(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = SemanticDefinitions::deref(expression, &context.definitions);
        let header = context
            .layout
            .and_then(|layout| layout.object_header_size())
            .unwrap_or(0);
        let statics = context
            .layout
            .and_then(|layout| layout.static_fields_displacement());
        let field_info_offset = context.field_info_offset();
        // 外层可能是 `(instance + fieldOffset) - header` 或 `(instance + fieldOffset) + (-header)`（值类型未装箱地址剥除对象头）。
        // 必须先剥离外层 `- header` 再拆内层 `+`，否则 `-` 会被提前拒掉、残留 `(tasks.Item1 - 16)`。
        let mut outer_subtracted_header = false;
        if header > 0 {
            let subtracted = Self::strip_header_subtraction(&current, header, context);
            if let Some(inner) = subtracted {
                current = inner;
                outer_subtracted_header = true;
            }
        }

        let (left, right): (Arc<SemanticExpression>, Arc<SemanticExpression>) = match &current.kind
        {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => (left.clone(), right.clone()),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => (
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
            ),
            _ => return None,
        };

        for (offset_side, object_side) in
            [(left.clone(), right.clone()), (right.clone(), left.clone())]
        {
            let mut peeled_offset = offset_side.clone();
            let mut subtracted_header = outer_subtracted_header;
            if !subtracted_header && header > 0 {
                if let Some(raw) = Self::strip_offset_header(&offset_side, header, context) {
                    peeled_offset = raw;
                    subtracted_header = true;
                }
            }

            // Unity 6000.6 (v108) Il2CppRGCTXDataType.FieldOffset：偏移直接来自 RGCTX，无需经过 FieldInfo->offset。
            if let Some(rgctx_field) = Self::try_rgctx_field_offset(&peeled_offset, context) {
                if let Some(statics_offset) = statics
                    && Self::load_at(&object_side, statics_offset, context).is_some()
                {
                    continue;
                }

                let mut rgctx_instance = object_side.clone();
                if !subtracted_header && header > 0 {
                    if let Some(raw) = Self::strip_binary_subtraction(&object_side, header, context)
                    {
                        rgctx_instance = raw;
                        subtracted_header = true;
                    }
                }

                if subtracted_header
                    && context
                        .fields
                        .is_value_type(&rgctx_field.declaring_type, Some(context.declaring()))
                        != Some(true)
                {
                    continue;
                }

                return Some(Self::try_bind_rgctx_field(
                    context,
                    &rgctx_instance,
                    &rgctx_field,
                    &expression.evidence,
                ));
            }

            if context.field_info_size <= 0 {
                continue;
            }
            let Some(field_ptr) = Self::load_at(&peeled_offset, field_info_offset, context) else {
                continue;
            };
            let Some((index, owner)) = Self::try_field_index(&field_ptr, context) else {
                continue;
            };

            // 静态字段地址（field->parent->static_fields + field->offset）由 TryStaticField 处理，绝不误收成实例字段。
            if let Some(statics_offset) = statics
                && Self::load_at(&object_side, statics_offset, context).is_some()
            {
                continue;
            }

            let mut instance = object_side.clone();
            if !subtracted_header && header > 0 {
                if let Some(raw) = Self::strip_binary_subtraction(&object_side, header, context) {
                    instance = raw;
                    subtracted_header = true;
                }
            }

            if subtracted_header
                && context
                    .fields
                    .is_value_type(&owner, Some(context.declaring()))
                    != Some(true)
            {
                continue;
            }

            if let Some(field) =
                Self::try_bind(context, &instance, &owner, index, &expression.evidence)
            {
                return Some(field);
            }
        }

        None
    }

    /// 外层剥头：`(inner - header)` / `(inner + (-header))` / `ptr.subtract` / `arm64.sub`。
    fn strip_header_subtraction(
        current: &Arc<SemanticExpression>,
        header: i64,
        context: &FoldContext,
    ) -> Option<Arc<SemanticExpression>> {
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                if SemanticConstants::try_int64(right) == Some(header) {
                    return Some(SemanticDefinitions::deref(left, &context.definitions));
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if SemanticConstants::try_int64(right) == Some(-header) {
                    return Some(SemanticDefinitions::deref(left, &context.definitions));
                }
                if SemanticConstants::try_int64(left) == Some(-header) {
                    return Some(SemanticDefinitions::deref(right, &context.definitions));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.subtract" | "arm64.sub") && arguments.len() == 2 => {
                if SemanticConstants::try_int64(&arguments[1]) == Some(header) {
                    return Some(SemanticDefinitions::deref(
                        &Arc::new(arguments[0].clone()),
                        &context.definitions,
                    ));
                }
                None
            }
            _ => None,
        }
    }

    /// C# 对象侧剥头只认 `raw - header`（`Deref(objectSide) is Binary { Operator: "-", ... }`）。
    fn strip_binary_subtraction(
        current: &Arc<SemanticExpression>,
        header: i64,
        context: &FoldContext,
    ) -> Option<Arc<SemanticExpression>> {
        let derefed = SemanticDefinitions::deref(current, &context.definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &derefed.kind
        else {
            return None;
        };
        if operator.as_ref() == "-" && SemanticConstants::try_int64(right) == Some(header) {
            Some(left.clone())
        } else {
            None
        }
    }

    /// 偏移侧自身的剥头：`raw - header` 或 `raw + (-header)`。
    fn strip_offset_header(
        offset_side: &Arc<SemanticExpression>,
        header: i64,
        context: &FoldContext,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(offset_side, &context.definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if operator.as_ref() == "-" && SemanticConstants::try_int64(right) == Some(header) {
            return Some(left.clone());
        }
        if operator.as_ref() == "+" && SemanticConstants::try_int64(right) == Some(-header) {
            return Some(left.clone());
        }
        None
    }

    fn try_write_field(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        // Unity 6000.6 (v108)：il2cpp_codegen_write_field_data(instance, field, fieldOffset, data[, size])
        let current = SemanticDefinitions::deref(expression, &context.definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "call.unknown" | "call.indirect")
            && arguments.len() >= 4
            && let Some(rgctx_write_field) =
                Self::try_rgctx_field_offset(&Arc::new(arguments[2].clone()), context)
        {
            let field = Self::try_bind_rgctx_field(
                context,
                &arguments[0],
                &rgctx_write_field,
                &expression.evidence,
            );
            return Some((field, Arc::new(arguments[3].clone())));
        }

        let found = Self::try_classify(expression, context)?;
        if found.kind != HelperKind::Write {
            return None;
        }
        let instance = found.instance.clone()?;
        let field = Self::try_bind(
            context,
            &instance,
            &found.owner,
            found.index,
            &expression.evidence,
        )?;
        let mut data = found.data.clone()?;

        if let Some(second_word) = &found.second_word {
            // 9..16 字节非 HFA 结构体按 AAPCS64 分占两个通用寄存器（x2:x3）传给 il2cpp_codegen_write_instance_field_data<T>(obj, field, data)：
            // 第一格已经是整颗目标值类型且第二格只是它的高字 / 字段时直接写整颗，否则按寄存器 lane 拼回该值类型。
            let Some(value_key) = managed_value_key(&field.ty) else {
                return None;
            };
            let size = context
                .fields
                .unboxed_instance_size(&value_key, Some(context.declaring()));
            if !matches!(size, Some(value) if value > 8 && value <= 16) {
                return None;
            }

            if let Some(data_key) = managed_value_key(&data.ty)
                && TypeKey::same_definition(&data_key, &value_key)
                && Self::is_second_word_of(second_word, &data, &context.definitions)
            {
                return Some((field, data));
            }

            let blank = default_intrinsic(field.ty.clone(), &expression.evidence);
            let with_low = RegisterLanes::insert_lane(&blank, 0, &data, &expression.evidence);
            data = RegisterLanes::insert_lane(
                &with_low,
                1,
                second_word.as_ref(),
                &expression.evidence,
            );
        }

        Some((field, data))
    }

    fn is_second_word_of(
        second_word: &SemanticExpression,
        whole: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let unwrapped = SemanticDefinitions::deref(&Arc::new(second_word.clone()), definitions);
        let root = SemanticDefinitions::deref(&Arc::new(whole.clone()), definitions);
        if let Some((aggregate, lane)) = RegisterLanes::try_load_lane(&unwrapped)
            && lane == 1
        {
            return SemanticDefinitions::structurally_equal(
                &SemanticDefinitions::deref(&aggregate, definitions),
                &root,
            );
        }

        if let SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } = &unwrapped.kind
        {
            return SemanticDefinitions::structurally_equal(
                &SemanticDefinitions::deref(receiver, definitions),
                &root,
            );
        }

        false
    }

    fn try_field_at_address(
        address: &Arc<SemanticExpression>,
        context: &FoldContext,
        addresses: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(address, &context.definitions);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(field) = addresses.get(id)
        {
            return Some(field.clone());
        }
        Self::try_get_field(&current, context)
    }

    fn try_classify(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<Classified> {
        let current = SemanticDefinitions::deref(expression, &context.definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect") || arguments.len() < 2 {
            return None;
        }

        let mut field_arg: i32 = -1;
        let mut index: i32 = -1;
        let mut owner = TypeKey::default();
        for i in 0..arguments.len() {
            let argument = &arguments[i];
            if MethodInfoCallFolding::is_compiler_hidden_method_info_in(
                &Arc::new(argument.clone()),
                Some(&context.definitions),
                None,
            ) {
                continue;
            }
            let derefed =
                SemanticDefinitions::deref(&Arc::new(argument.clone()), &context.definitions);
            if matches!(derefed.kind, SemanticExpressionKind::Unknown { .. }) {
                continue;
            }
            let Some((found, found_owner)) =
                Self::try_field_index(&Arc::new(argument.clone()), context)
            else {
                continue;
            };
            if field_arg >= 0 {
                return None;
            }
            field_arg = i as i32;
            index = found;
            owner = found_owner;
        }

        if field_arg < 0 {
            return None;
        }

        let mut extras: Vec<(i32, Arc<SemanticExpression>)> = Vec::new();
        for i in 0..arguments.len() {
            let argument = &arguments[i];
            if i as i32 == field_arg
                || MethodInfoCallFolding::is_compiler_hidden_method_info_in(
                    &Arc::new(argument.clone()),
                    Some(&context.definitions),
                    None,
                )
            {
                continue;
            }
            let derefed =
                SemanticDefinitions::deref(&Arc::new(argument.clone()), &context.definitions);
            if matches!(derefed.kind, SemanticExpressionKind::Unknown { .. }) {
                continue;
            }

            // 按字节量的隐藏实参只出现在 helper 签名里放它的位置：断言 `assert_field_size(field, size)` 里紧跟字段，
            // 写 `write_instance_field_data(obj, field, data, size)` 里排在数据后面。
            // 注意 9..16B 结构体（如 KeyValuePair<object, int>）经 `write_instance_field_data<KVP>(this, field, x2, x3)` 传入双寄存器时，
            // `x3`（i == fieldArg + 2）可能是高位常数（如 `1`），只有真正是 sizeof 表达式，或者位于双字之后（i >= fieldArg + 3）、
            // 或该字段不是 >8B 结构体且存在隐藏尺寸语义时才跳过。
            let is_known_wide_struct_field = field_arg > 0
                && context
                    .fields
                    .find_class_field_by_index(&owner, index, Some(context.declaring()))
                    .and_then(|binding| managed_value_key(&binding.ty))
                    .and_then(|target_key| {
                        context
                            .fields
                            .unboxed_instance_size(&target_key, Some(context.declaring()))
                    })
                    .is_some_and(|size| size > 8 && size <= 16);
            if field_arg == 0 && Self::is_hidden_size(argument, context) {
                continue;
            }

            if field_arg > 0 && (i as i32) >= field_arg + 2 {
                let is_computed_size =
                    Self::is_computed_size_expression(&Arc::new(argument.clone()), context);
                if is_computed_size
                    || (!is_known_wide_struct_field && Self::is_hidden_size(argument, context))
                    || (is_known_wide_struct_field
                        && (i as i32) >= field_arg + 3
                        && Self::is_hidden_size(argument, context))
                {
                    continue;
                }
            }

            extras.push((i as i32, Arc::new(argument.clone())));
        }

        match extras.len() {
            0 => Some(Classified {
                kind: HelperKind::Assert,
                instance: None,
                index,
                owner,
                data: None,
                second_word: None,
            }),
            1 => Some(Classified {
                kind: HelperKind::Get,
                instance: Some(extras[0].1.clone()),
                index,
                owner,
                data: None,
                second_word: None,
            }),
            2 => Some(Classified {
                kind: HelperKind::Write,
                instance: Some(extras[0].1.clone()),
                index,
                owner,
                data: Some(extras[1].1.clone()),
                second_word: None,
            }),
            3 => Some(Classified {
                kind: HelperKind::Write,
                instance: Some(extras[0].1.clone()),
                index,
                owner,
                data: Some(extras[1].1.clone()),
                second_word: Some(extras[2].1.clone()),
            }),
            _ => None,
        }
    }

    fn try_field_index(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<(i32, TypeKey)> {
        if context.field_info_size <= 0 || context.fields_offset < 0 {
            return None;
        }
        let derefed = SemanticDefinitions::deref(expression, &context.definitions);
        let (current, extra) = Self::peel_adds(&derefed);
        let owner = Self::try_fields_base(&current, context)?;
        if extra < 0 || extra % context.field_info_size != 0 {
            return None;
        }
        let index = (extra / context.field_info_size) as i32;
        if index >= 0 {
            Some((index, owner))
        } else {
            None
        }
    }

    fn try_fields_base(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<TypeKey> {
        let current = SemanticDefinitions::deref(expression, &context.definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(
                name.as_ref(),
                "load.unknown" | "load.compound" | "load.compound_part"
            )
            && !arguments.is_empty()
        {
            if arguments.len() >= 2
                && SemanticConstants::try_int64(&arguments[1]) == Some(context.fields_offset)
                && let Some(owner) = Self::try_owner(&Arc::new(arguments[0].clone()), context)
            {
                return Some(owner);
            }

            if arguments.len() == 1
                && let Some(owner) =
                    Self::try_addressed_fields(&Arc::new(arguments[0].clone()), context)
            {
                return Some(owner);
            }

            if arguments.len() >= 2
                && is_zero(&arguments[1])
                && let Some(owner) =
                    Self::try_addressed_fields(&Arc::new(arguments[0].clone()), context)
            {
                return Some(owner);
            }
        }

        Self::try_addressed_fields(&current, context)
    }

    fn try_addressed_fields(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<TypeKey> {
        let derefed = SemanticDefinitions::deref(expression, &context.definitions);
        let (current, extra) = Self::peel_adds(&derefed);
        if extra == context.fields_offset {
            Self::try_owner(&current, context)
        } else {
            None
        }
    }

    fn peel_adds(expression: &Arc<SemanticExpression>) -> (Arc<SemanticExpression>, i64) {
        let mut extra: i64 = 0;
        let mut current = expression.clone();
        for _depth in 0..6 {
            // 先算出拥有所有权的下一步再赋值，避开对 `current` 的借用冲突。
            let step: Option<(Arc<SemanticExpression>, i64)> = match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+" => {
                    if let Some(right_value) = SemanticConstants::try_int64(right) {
                        Some((left.clone(), right_value))
                    } else if let Some(left_value) = SemanticConstants::try_int64(left) {
                        Some((right.clone(), left_value))
                    } else {
                        None
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() >= 2 => {
                    // AAPCS64 上 &fields[i] 经常是 add / ptr.add，不是 SSA 的 +。
                    SemanticConstants::try_int64(&arguments[1])
                        .map(|displacement| (Arc::new(arguments[0].clone()), displacement))
                }
                _ => None,
            };
            match step {
                Some((next, displacement)) => {
                    extra += displacement;
                    current = next;
                }
                None => return (current, extra),
            }
        }
        (current, extra)
    }

    fn try_owner(expression: &Arc<SemanticExpression>, context: &FoldContext) -> Option<TypeKey> {
        let mut current = SemanticDefinitions::deref(expression, &context.definitions);
        let mut parent_steps: i32 = 0;
        for _depth in 0..8 {
            if let Some(mut owner) = Self::try_type_usage(&current) {
                if Self::step_to_parents(&mut owner, parent_steps, context) {
                    return Some(owner);
                }
                return None;
            }

            if let Some(mut owner) = Self::try_metadata_method_owner(&current) {
                if Self::step_to_parents(&mut owner, parent_steps, context) {
                    return Some(owner);
                }
                return None;
            }

            if Self::is_own_method_info(&current) {
                let mut owner = context.declaring().clone();
                if !owner.name.is_empty()
                    && Self::step_to_parents(&mut owner, parent_steps, context)
                {
                    return Some(owner);
                }
                return None;
            }

            let is_named_this = matches!(
                &current.kind,
                SemanticExpressionKind::Parameter { index: _, name }
                    if name.as_ref() == "this" || name.as_ref() == "this_"
            );
            if is_named_this || Self::is_this_parameter(&current, context) {
                let mut owner = context.declaring().clone();
                if !owner.name.is_empty()
                    && Self::step_to_parents(&mut owner, parent_steps, context)
                {
                    return Some(owner);
                }
                return None;
            }

            let (load_name, arguments): (Arc<str>, Arc<[SemanticExpression]>) = match &current.kind
            {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } => (name.clone(), arguments.clone()),
                _ => return None,
            };
            if !matches!(
                load_name.as_ref(),
                "load.unknown" | "load.compound" | "load.compound_part"
            ) || arguments.is_empty()
            {
                return None;
            }

            let lane_part = arguments.len() >= 2
                && load_name.as_ref() == "load.compound_part"
                && matches!(
                    SemanticConstants::try_int64(&arguments[1]),
                    Some(0) | Some(1)
                );
            if arguments.len() < 2 || is_zero(&arguments[1]) || lane_part {
                let inner = SemanticDefinitions::deref(
                    &Arc::new(arguments[0].clone()),
                    &context.definitions,
                );
                if let Some(mut owner) = Self::try_rgctx_slot_owner(&inner, 0, context) {
                    if Self::step_to_parents(&mut owner, parent_steps, context) {
                        return Some(owner);
                    }
                    return None;
                }

                // 若 inner 明确是从 rgctx_data 读出的表指针，但 RGCTX 表不存在或槽位不是当前类：
                // 仅当 RGCTX 表未绑定（极简 mock）且槽位为 0 时才回退到方法所属类；若 RGCTX 表有条目却不是类型/不是当前类则绝不乱绑。
                if let Some((is_class_table, table_base)) =
                    Self::is_rgctx_table_load(&inner, context)
                {
                    if Self::has_bound_rgctx_slot(&table_base, is_class_table, 0, context) {
                        return None;
                    }
                    current = table_base;
                    continue;
                }

                current = inner;
                continue;
            }

            let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
                return None;
            };

            // 支持任意非零槽位的 rgctx_data[k]->fields[i]（先查真实 RGCTX 表项）。
            let basis = Arc::new(arguments[0].clone());
            if let Some(mut owner) = Self::try_rgctx_slot_owner(
                &SemanticDefinitions::deref(&basis, &context.definitions),
                offset,
                context,
            ) {
                if Self::step_to_parents(&mut owner, parent_steps, context) {
                    return Some(owner);
                }
                return None;
            }

            let method_info_klass = context
                .layout
                .and_then(|layout| layout.method_info_klass_displacement());
            if method_info_klass == Some(offset) {
                current = SemanticDefinitions::deref(&basis, &context.definitions);
                continue;
            }

            let parent_offset = context
                .layout
                .and_then(|layout| layout.class_parent_displacement());
            if let Some(parent_off) = parent_offset
                && parent_off > 0
                && offset == parent_off
            {
                parent_steps += 1;
                current = SemanticDefinitions::deref(&basis, &context.definitions);
                continue;
            }

            return None;
        }

        None
    }

    fn try_rgctx_slot_owner(
        table_expr: &Arc<SemanticExpression>,
        slot_offset: i64,
        context: &FoldContext,
    ) -> Option<TypeKey> {
        if slot_offset < 0 {
            return None;
        }
        let (is_class_table, table_base) = Self::is_rgctx_table_load(table_expr, context)?;
        let pointer = context
            .layout
            .and_then(|layout| layout.pointer_size())
            .filter(|value| *value > 0)
            .unwrap_or(8);
        if slot_offset % pointer != 0 || slot_offset / pointer > i32::MAX as i64 {
            return None;
        }
        let slot = (slot_offset / pointer) as i32;
        let layout = context.layout?;
        let binding = if is_class_table {
            let host_type = Self::try_owner(&table_base, context)?;
            layout.find_class_rgctx_slot(&host_type, slot)
        } else if Self::is_own_method_info(&table_base) {
            layout.find_rgctx_slot(&context.method_key, slot)
        } else {
            None
        };
        let resolved = binding.and_then(|value| value.ty)?;
        if !resolved.name.is_empty() {
            Some(resolved)
        } else {
            None
        }
    }

    fn has_bound_rgctx_slot(
        table_base: &Arc<SemanticExpression>,
        is_class_table: bool,
        slot: i32,
        context: &FoldContext,
    ) -> bool {
        let Some(layout) = context.layout else {
            return false;
        };
        if is_class_table {
            return Self::try_owner(table_base, context)
                .is_some_and(|host_type| layout.find_class_rgctx_slot(&host_type, slot).is_some());
        }
        Self::is_own_method_info(table_base)
            && layout.find_rgctx_slot(&context.method_key, slot).is_some()
    }

    fn step_to_parents(owner: &mut TypeKey, parent_steps: i32, context: &FoldContext) -> bool {
        for _step in 0..parent_steps {
            let Some(base_type) = context.fields.direct_base_type(owner) else {
                return false;
            };
            *owner = base_type;
        }
        !owner.name.is_empty()
    }

    fn is_rgctx_table_load(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> Option<(bool, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() < 2 {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[1])?;
        let class_rgctx = context
            .layout
            .and_then(|layout| layout.class_rgctx_data_displacement());
        if class_rgctx == Some(offset) {
            return Some((
                true,
                SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), &context.definitions),
            ));
        }
        let method_info_rgctx = context
            .layout
            .and_then(|layout| layout.method_info_rgctx_data_displacement());
        if method_info_rgctx == Some(offset) {
            return Some((
                false,
                SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), &context.definitions),
            ));
        }
        None
    }

    fn try_metadata_method_owner(expression: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return None;
        };
        const PREFIX: &str = "metadata.method:";
        let body = name.as_ref().strip_prefix(PREFIX)?;
        let separator = body.find("::")?;
        if separator == 0 {
            return None;
        }
        let mut type_part = &body[..separator];
        let mut assembly = "";
        if let Some(colon) = type_part.find(':')
            && colon > 0
        {
            assembly = &type_part[..colon];
            type_part = &type_part[colon + 1..];
        }
        type_key_from_full_name(assembly, type_part)
    }

    fn is_computed_size_expression(
        expression: &Arc<SemanticExpression>,
        context: &FoldContext,
    ) -> bool {
        let current = SemanticDefinitions::deref(expression, &context.definitions);
        SemanticConstants::try_int64(&current).is_none()
            && Self::is_hidden_size(expression.as_ref(), context)
    }

    fn try_type_usage(expression: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return None;
        };
        if let Some((assembly, full_name)) = try_parse_type_usage_name(name)
            && let Some(parsed) = type_key_from_full_name(&assembly, &full_name)
        {
            return Some(parsed);
        }
        const TYPEOF_PREFIX: &str = "typeof:";
        let rest = name.as_ref().strip_prefix(TYPEOF_PREFIX)?;
        type_key_from_full_name("", rest)
    }

    fn is_own_method_info(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return false;
        };
        name.as_ref().starts_with("runtime.methodinfo")
    }

    fn is_method_info(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return false;
        };
        name.as_ref().starts_with("runtime.methodinfo")
            || name.as_ref().starts_with("metadata.method:")
    }

    fn is_this_parameter(expression: &SemanticExpression, context: &FoldContext) -> bool {
        let SemanticExpressionKind::Parameter { index, .. } = &expression.kind else {
            return false;
        };
        !context.method_is_static && *index == -1
    }

    fn try_bind(
        context: &FoldContext,
        instance: &Arc<SemanticExpression>,
        owner: &TypeKey,
        index: i32,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let owner = if owner.name.is_empty() {
            context.declaring().clone()
        } else {
            owner.clone()
        };
        let binding =
            context
                .fields
                .find_class_field_by_index(&owner, index, Some(context.declaring()))?;
        Some(field_expression(
            binding.key,
            Some(Self::prefer_receiver(instance, &context.definitions)),
            false,
            binding.ty,
            evidence.union(&instance.evidence),
        ))
    }

    fn prefer_receiver(
        instance: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let peeled = SemanticDefinitions::deref(instance, definitions);
        match &peeled.kind {
            SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. } => peeled,
            _ => instance.clone(),
        }
    }

    fn is_pointer_load(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }
        if arguments.len() >= 2 && !is_zero(&arguments[1]) {
            return None;
        }
        Some(Arc::new(arguments[0].clone()))
    }

    fn is_unused_sizeof(statement: &SemanticStatement, context: &FoldContext) -> bool {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        Self::is_hidden_size(value, context)
    }

    /// `write_instance_field_data(obj, field, data, size)` 和
    /// `assert_field_size(field, sizeof(T))` 都会把
    /// `il2cpp_codegen_sizeof` 夹在 helper 实参里。源码没有这次按字节量。
    /// 2022+ 是 `klass->stack_slot_size`；2021 是
    /// `instance_size - sizeof(Il2CppObject)`。位移来自画像，量不到只认立即数。
    fn is_hidden_size(expression: &SemanticExpression, context: &FoldContext) -> bool {
        let current =
            SemanticDefinitions::deref(&Arc::new(expression.clone()), &context.definitions);
        if Self::is_size_constant(&current) || Self::is_codegen_sizeof(&current, context) {
            return true;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return false;
        };
        if operator.as_ref() != "&" {
            return false;
        }
        (Self::is_alignment_mask(right) && Self::is_size_plus_padding(left.as_ref(), context))
            || (Self::is_alignment_mask(left)
                && Self::is_size_plus_padding(right.as_ref(), context))
    }

    fn is_size_plus_padding(expression: &SemanticExpression, context: &FoldContext) -> bool {
        let current =
            SemanticDefinitions::deref(&Arc::new(expression.clone()), &context.definitions);
        if Self::is_hidden_size_leaf(&current, context) {
            return true;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return false;
        };
        if operator.as_ref() != "+" {
            return false;
        }
        (Self::is_hidden_size_leaf(left.as_ref(), context) && Self::is_size_padding(right.as_ref()))
            || (Self::is_hidden_size_leaf(right.as_ref(), context)
                && Self::is_size_padding(left.as_ref()))
    }

    fn is_hidden_size_leaf(expression: &SemanticExpression, context: &FoldContext) -> bool {
        let current =
            SemanticDefinitions::deref(&Arc::new(expression.clone()), &context.definitions);
        Self::is_size_constant(&current) || Self::is_codegen_sizeof(&current, context)
    }

    fn is_size_padding(expression: &SemanticExpression) -> bool {
        matches!(SemanticConstants::try_int64(expression), Some(7) | Some(15))
    }

    fn is_alignment_mask(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression).is_some_and(|mask| mask != 0 && (mask & 0xF) == 0)
    }

    fn is_codegen_sizeof(expression: &SemanticExpression, context: &FoldContext) -> bool {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "-"
            && let Some(header) = context
                .layout
                .and_then(|layout| layout.object_header_size())
            && header > 0
            && SemanticConstants::try_int64(right) == Some(header)
        {
            let instance_size = context
                .layout
                .and_then(|layout| layout.class_instance_size_displacement());
            if Self::is_class_word(left.as_ref(), context, instance_size) {
                return true;
            }
        }
        let stack_slot_size = context
            .layout
            .and_then(|layout| layout.class_stack_slot_size_displacement());
        Self::is_class_word(expression, context, stack_slot_size)
    }

    fn is_class_word(
        expression: &SemanticExpression,
        context: &FoldContext,
        offset: Option<i64>,
    ) -> bool {
        let Some(displacement) = offset.filter(|value| *value > 0) else {
            return false;
        };
        let current =
            SemanticDefinitions::deref(&Arc::new(expression.clone()), &context.definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return false;
        };
        matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() >= 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(displacement)
            && Self::is_type_info_root(&Arc::new(arguments[0].clone()), context)
    }

    fn is_type_info_root(expression: &Arc<SemanticExpression>, context: &FoldContext) -> bool {
        let mut current = SemanticDefinitions::deref(expression, &context.definitions);
        for _depth in 0..8 {
            if Self::try_type_usage(&current).is_some() || Self::is_method_info(&current) {
                return true;
            }

            let (load_name, arguments): (Arc<str>, Arc<[SemanticExpression]>) = match &current.kind
            {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } => (name.clone(), arguments.clone()),
                _ => return false,
            };
            if !matches!(
                load_name.as_ref(),
                "load.unknown" | "load.compound" | "load.compound_part"
            ) || arguments.is_empty()
            {
                return false;
            }

            let lane_part = arguments.len() >= 2
                && load_name.as_ref() == "load.compound_part"
                && matches!(
                    SemanticConstants::try_int64(&arguments[1]),
                    Some(0) | Some(1)
                );
            if arguments.len() < 2 || is_zero(&arguments[1]) || lane_part {
                current = SemanticDefinitions::deref(
                    &Arc::new(arguments[0].clone()),
                    &context.definitions,
                );
                continue;
            }

            let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
                return false;
            };

            let method_info_klass = context
                .layout
                .and_then(|layout| layout.method_info_klass_displacement());
            let class_rgctx = context
                .layout
                .and_then(|layout| layout.class_rgctx_data_displacement());
            let method_info_rgctx = context
                .layout
                .and_then(|layout| layout.method_info_rgctx_data_displacement());
            if method_info_klass == Some(offset)
                || class_rgctx == Some(offset)
                || method_info_rgctx == Some(offset)
                || offset == 0
            {
                current = SemanticDefinitions::deref(
                    &Arc::new(arguments[0].clone()),
                    &context.definitions,
                );
                continue;
            }

            return false;
        }

        false
    }

    fn is_size_constant(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression).is_some_and(|value| value > 0 && value <= 4096)
    }

    fn contains_folded_field(next: &SemanticStatement, previous: &SemanticStatement) -> bool {
        let has_field = SemanticExpressionWalk::all_statement(next)
            .iter()
            .any(|item| matches!(item.kind, SemanticExpressionKind::Field { .. }));
        let previous_has_field = SemanticExpressionWalk::all_statement(previous)
            .iter()
            .any(|item| matches!(item.kind, SemanticExpressionKind::Field { .. }));
        has_field && !previous_has_field
    }

    fn drop_dead_address_assigns(
        method: SemanticMethod,
        context: &FoldContext,
        folded: &mut i32,
    ) -> SemanticMethod {
        let used = Self::collect_used_locals(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in method.blocks.iter() {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    statements.push(statement.clone());
                    continue;
                };
                let is_dead_field_or_size =
                    matches!(
                        target.kind,
                        SemanticExpressionKind::Local { id, .. } if !used.contains(&id)
                    ) && (matches!(value.kind, SemanticExpressionKind::Field { .. })
                        || Self::try_get_field(value, context).is_some()
                        || Self::is_hidden_size(value, context));
                if is_dead_field_or_size {
                    *folded += 1;
                    changed = true;
                    continue;
                }
                statements.push(statement.clone());
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn collect_used_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut used: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(target.kind, SemanticExpressionKind::Local { .. })
            {
                Self::mark_locals(value, &mut used);
                continue;
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                Self::mark_locals(&expression, &mut used);
            }
        }
        used
    }

    fn mark_locals(expression: &Arc<SemanticExpression>, used: &mut HashSet<i32>) {
        for item in SemanticExpressionWalk::all(Some(expression)) {
            if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                used.insert(*id);
            }
        }
    }
}
