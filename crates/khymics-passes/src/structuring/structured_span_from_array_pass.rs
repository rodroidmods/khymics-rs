//! Port of `Khymics.Decompiler/Structuring/StructuredSpanFromArrayPass.cs` (1109 lines):
//! 内联展开的 `new Span<T>(arr)`：Span / ReadOnlySpan 按值传，两个通用寄存器里是
//! （首元素的托管指针, 长度），构造体内联之后就是 `arr == null ? (null, 0) : (arr + 32, arr.Length)`
//! （il2cpp 数组数据从 32 起，2020–6000 相同）。降层把拼不回字段构造的这种实参两格都留成
//! `insert.register_lane`；这里认出两格是同一个数组的数据起点与长度时写成 `new Span<T>(arr)`。
//!
//! C# 的实例字段 `_singleAssigned` 挂在 `Rewrite` 新建的 run 实例上；Rust 侧对应私有
//! `Runner`，其余成员多为静态辅助（`Self::`）。

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, CallDispatch, ConstValue, InlinedAccessorKind, ManagedArrayType,
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use crate::semantics::register_lanes::INSERT;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_lowering_session::SemanticLoweringSession;
use crate::semantics::semantic_resolvers::AbiTypeKeys;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_equality::StructuredEquality as StructuredEq;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredSpanFromArrayPass : IStructuredResugaringPass`。
pub struct StructuredSpanFromArrayPass;

/// C# `Rewrite` 里新建的 run 实例：`_singleAssigned`。
struct Runner {
    single_assigned: HashMap<i32, Arc<SemanticExpression>>,
}

fn memory_extensions_type_key() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "MemoryExtensions")
}

fn memory_marshal_type_key() -> TypeKey {
    TypeKey::new(
        "mscorlib.dll",
        "System.Runtime.InteropServices",
        "MemoryMarshal",
    )
}

fn unsafe_type_key() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System.Runtime.CompilerServices", "Unsafe")
}

impl IStructuredResugaringPass for StructuredSpanFromArrayPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let run = Runner {
            single_assigned: Self::single_assigned(&body),
        };
        Box::new(run.rewrite_core(&body, context))
    }
}

impl StructuredSpanFromArrayPass {
    /// C# `SingleAssigned`：整个体里只赋值过一次的局部与那次的值。
    fn single_assigned(body: &StructuredStatement) -> HashMap<i32, Arc<SemanticExpression>> {
        let mut values: HashMap<i32, Option<Arc<SemanticExpression>>> = HashMap::new();
        collect_single_assigned(body, &mut values);
        values
            .into_iter()
            .filter_map(|(id, value)| value.map(|value| (id, value)))
            .collect()
    }
}

impl Runner {
    /// C# `RewriteCore`。
    fn rewrite_core(
        &self,
        body: &StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let counts = StructuredExpressionWalk::count_locals(body);
        let rewritten = self.rewrite_block(body, &counts);
        let by_ref_locals = self.collect_by_ref_locals(&rewritten);
        let rewritten = self.rewrite_span_head_and_by_ref_assignments(&rewritten, &by_ref_locals);
        StructuredExpressionMap::map_block::<_, fn(&SemanticStatement) -> SemanticStatement>(
            &rewritten,
            &|expression: Arc<SemanticExpression>| {
                let current: &SemanticExpression = expression.as_ref();
                self.span_of(current, context, &by_ref_locals)
                    .or_else(|| self.span_lane_read(current))
                    .or_else(|| self.span_by_ref_call_argument(current))
                    .or_else(|| Self::by_reference_element_load(current, context, &by_ref_locals))
                    .map(|rewritten| Arc::new(rewritten))
                    .unwrap_or(expression)
            },
            None,
        )
    }

    /// C# `ResolveSpanValue`：返回（Span 值、Span 类型、元素类型）。
    fn resolve_span_value(
        &self,
        expression: &SemanticExpression,
    ) -> Option<(SemanticExpression, TypeKey, TypeKey)> {
        let mut current = peel_cast(expression);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && !matches!(current.ty, TypeConstraint::ManagedValue { .. })
            && let Some(defined) = self.single_assigned.get(id)
        {
            current = peel_cast(defined.as_ref());
        }

        if let TypeConstraint::ManagedValue { ty: span_type, .. } = &current.ty
            && SemanticLoweringSession::is_span_like(span_type)
            && span_type.generic_arguments.len() == 1
            && AbiTypeKeys::is_fully_bound(&span_type.generic_arguments[0])
        {
            return Some((
                current.clone(),
                span_type.clone(),
                span_type.generic_arguments[0].clone(),
            ));
        }

        None
    }

    /// C# `CollectByRefLocals`。
    fn collect_by_ref_locals(&self, body: &StructuredStatement) -> HashMap<i32, TypeKey> {
        let mut defs: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        collect_by_ref_defs(body, &mut defs);
        let mut result: HashMap<i32, TypeKey> = HashMap::new();
        for (id, values) in defs {
            let mut elem: Option<TypeKey> = None;
            let mut has_explicit_by_ref = false;
            let mut valid = !values.is_empty();
            for value in &values {
                let value_ref = value.as_ref();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value_ref.kind
                    && arguments.is_empty()
                    && matches!(name.as_ref(), "Uninitialized" | "Default")
                {
                    continue;
                }

                let candidate: Option<TypeKey> =
                    if let Some(direct_elem) = Self::by_ref_element_of(&value_ref.ty) {
                        has_explicit_by_ref = true;
                        Some(direct_elem)
                    } else if let Some((_, _, span_elem)) = self.resolve_span_value(value_ref) {
                        Some(span_elem)
                    } else {
                        None
                    };

                if candidate.is_none()
                    || elem.as_ref().is_some_and(|existing| {
                        !TypeKey::same_definition(existing, candidate.as_ref().unwrap())
                    })
                {
                    valid = false;
                    break;
                }
                elem = candidate;
            }

            if valid
                && has_explicit_by_ref
                && let Some(resolved) = elem
            {
                result.insert(id, resolved);
            }
        }

        result
    }

    /// C# `RewriteSpanHeadAndByRefAssignments`。
    fn rewrite_span_head_and_by_ref_assignments(
        &self,
        block: &StructuredStatement,
        by_ref_locals: &HashMap<i32, TypeKey>,
    ) -> StructuredStatement {
        if by_ref_locals.is_empty() {
            return block.clone();
        }
        self.map_span_head_block(block, by_ref_locals)
    }

    fn map_span_head_block(
        &self,
        current: &StructuredStatement,
        by_ref_locals: &HashMap<i32, TypeKey>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = current
        else {
            return current.clone();
        };
        StructuredStatement::Block {
            statements: Arc::from(
                statements
                    .iter()
                    .map(|statement| self.map_span_head_statement(statement, by_ref_locals))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        }
    }

    fn map_span_head_statement(
        &self,
        statement: &StructuredStatement,
        by_ref_locals: &HashMap<i32, TypeKey>,
    ) -> StructuredStatement {
        // `x = <span>` 且 x 是跨分支承载 ByReference<T> 的局部：改成 `x = span._pointer`。
        if let StructuredStatement::Semantic {
            statement: assign_stmt,
            evidence: outer_evidence,
        } = statement
            && let SemanticStatementKind::Assign { target, value } = &assign_stmt.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
            && let Some(elem) = by_ref_locals.get(target_id)
            && let Some((span_expr, span_type, span_elem)) = self.resolve_span_value(value.as_ref())
            && TypeKey::same_definition(elem, &span_elem)
        {
            let new_target = if matches!(target.ty, TypeConstraint::Unknown { .. }) {
                let mut retyped = (**target).clone();
                retyped.ty = TypeConstraint::ManagedValue {
                    ty: make_by_ref_key(elem),
                    evidence: target.evidence.clone(),
                };
                Arc::new(retyped)
            } else {
                target.clone()
            };
            return StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target,
                        value: Arc::new(make_span_pointer_field(
                            &span_expr,
                            &span_type,
                            elem,
                            &value.evidence,
                        )),
                    },
                    evidence: assign_stmt.evidence.clone(),
                },
                evidence: outer_evidence.clone(),
            };
        }

        match statement {
            StructuredStatement::Block { .. } => self.map_span_head_block(statement, by_ref_locals),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.map_span_head_block(then, by_ref_locals)),
                otherwise: otherwise
                    .as_ref()
                    .map(|other| Box::new(self.map_span_head_block(other, by_ref_locals))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.map_span_head_block(body, by_ref_locals)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.map_span_head_block(body, by_ref_locals)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(self.map_span_head_block(body, by_ref_locals)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(self.map_span_head_block(body, by_ref_locals)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(self.map_span_head_block(body, by_ref_locals)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = case
                            else {
                                return case.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.map_span_head_block(body, by_ref_locals)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.map_span_head_block(default, by_ref_locals)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(self.map_span_head_block(body, by_ref_locals)),
                handler: Box::new(self.map_span_head_block(handler, by_ref_locals)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// C# `SpanLaneRead`。
    fn span_lane_read(&self, expression: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return None;
        }
        let lane = SemanticConstants::try_int64(&arguments[1])?;
        let (span_expr, span_type, elem) = self.resolve_span_value(&arguments[0])?;
        if lane == 0 {
            return Some(make_span_pointer_field(
                &span_expr,
                &span_type,
                &elem,
                &expression.evidence,
            ));
        }
        if lane == 1 {
            return Some(make_span_length_field(
                &span_expr,
                &span_type,
                &expression.evidence,
            ));
        }
        None
    }

    /// C# `SpanByRefCallArgument`。
    fn span_by_ref_call_argument(
        &self,
        expression: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Call {
            display_name,
            receiver,
            arguments,
            parameter_types,
            method,
            dispatch,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if parameter_types.is_empty() {
            return None;
        }
        let mut updated: Option<Vec<SemanticExpression>> = None;
        let count = arguments.len().min(parameter_types.len());
        for i in 0..count {
            let TypeConstraint::ManagedByRef {
                ty: Some(expected_elem),
                ..
            } = &parameter_types[i]
            else {
                continue;
            };
            let Some((span_expr, span_type, span_elem)) = self.resolve_span_value(&arguments[i])
            else {
                continue;
            };
            if !TypeKey::same_definition(expected_elem, &span_elem) {
                continue;
            }
            let ev = arguments[i].evidence.clone();
            let by_ref_key = make_by_ref_key(&span_elem);
            let ptr_field = make_span_pointer_field(&span_expr, &span_type, &span_elem, &ev);
            let replacement = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: FieldKey::new(by_ref_key, "Value"),
                    receiver: Some(Arc::new(ptr_field)),
                    is_static: false,
                },
                ty: TypeConstraint::ManagedByRef {
                    ty: Some(span_elem.clone()),
                    evidence: ev.clone(),
                    direction: ByRefDirection::Ref,
                    erased_reference: false,
                },
                evidence: ev,
            };
            updated.get_or_insert_with(|| arguments.to_vec())[i] = replacement;
        }

        let updated = updated?;
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: Arc::from(updated),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    /// C# `RewriteBlock`。
    fn rewrite_block(
        &self,
        block: &StructuredStatement,
        counts: &indexmap::IndexMap<i32, i32>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: original,
            evidence: block_evidence,
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = original
            .iter()
            .map(|statement| self.rewrite_nested(statement, counts))
            .collect();
        let mut index = 0usize;
        while index + 1 < statements.len() {
            let Some((pointer, length, source, is_string)) = (|| {
                let StructuredStatement::If { .. } = &statements[index] else {
                    return None;
                };
                self.branch_lanes(&statements[index])
            })() else {
                index += 1;
                continue;
            };

            // 前面同一块里给这两个局部的声明占位随它们一起去掉。
            let placeholders: Vec<usize> = (0..index)
                .filter(|at| {
                    Self::is_placeholder(&statements[*at], pointer)
                        || Self::is_placeholder(&statements[*at], length)
                })
                .collect();
            let placed = placeholders
                .iter()
                .filter(|at| Self::is_placeholder(&statements[**at], pointer))
                .count() as i32;
            if counts.get(&pointer).copied().unwrap_or(0) != 3 + placed
                || counts.get(&length).copied().unwrap_or(0)
                    != 3 + placeholders.len() as i32 - placed
            {
                index += 1;
                continue;
            }

            // 允许消费点不在紧邻的下一句，而在同一块之后的任意语句，只要中间没有改写源对象局部。
            let mut consumer: Option<usize> = None;
            let mut replaced: Option<StructuredStatement> = None;
            for target in index + 1..statements.len() {
                if let Some(candidate) =
                    Self::replace_lanes(&statements[target], pointer, length, &source, is_string)
                {
                    consumer = Some(target);
                    replaced = Some(candidate);
                    break;
                }
                if Self::reassigns_source(&statements[target], &source) {
                    break;
                }
            }

            let (Some(consumer_at), Some(replaced_stmt)) = (consumer, replaced) else {
                index += 1;
                continue;
            };
            statements[consumer_at] = replaced_stmt;
            statements.remove(index);
            for at in placeholders.iter().rev() {
                statements.remove(*at);
            }
            index -= placeholders.len();
            index += 1;
        }

        StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: block_evidence.clone(),
        }
    }

    /// C# `RewriteNested`。
    fn rewrite_nested(
        &self,
        statement: &StructuredStatement,
        counts: &indexmap::IndexMap<i32, i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.rewrite_block(statement, counts),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.rewrite_block(then, counts)),
                otherwise: otherwise
                    .as_ref()
                    .map(|other| Box::new(self.rewrite_block(other, counts))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.rewrite_block(body, counts)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.rewrite_block(body, counts)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(self.rewrite_block(body, counts)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(self.rewrite_block(body, counts)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(self.rewrite_block(body, counts)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = case
                            else {
                                return case.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.rewrite_block(body, counts)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.rewrite_block(default, counts)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(self.rewrite_block(body, counts)),
                handler: Box::new(self.rewrite_block(handler, counts)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// C# `BranchLanes`：返回（指针局部、长度局部、源表达式、是否字符串）。
    fn branch_lanes(
        &self,
        branch: &StructuredStatement,
    ) -> Option<(i32, i32, SemanticExpression, bool)> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = branch
        else {
            return None;
        };
        let otherwise = otherwise.as_ref()?;
        let (tested, is_null_when_true) = Self::null_test(condition.as_ref())?;
        let (full_block, empty_block) = if is_null_when_true {
            (otherwise.as_ref(), then.as_ref())
        } else {
            (then.as_ref(), otherwise.as_ref())
        };
        let full = Self::arm_assigns(full_block)?;
        let empty = Self::arm_assigns(empty_block)?;

        for (pointer_index, length_index) in [(0usize, 1usize), (1, 0)] {
            let full_pointer_id = local_id_of(&full[pointer_index].0)?;
            let full_length_id = local_id_of(&full[length_index].0)?;
            if full_pointer_id == local_id_of(&empty[pointer_index].0).unwrap_or(-1)
                && full_length_id == local_id_of(&empty[length_index].0).unwrap_or(-1)
                && full_pointer_id != full_length_id
                && Self::is_zero(empty[pointer_index].1.as_ref())
                && Self::is_zero(empty[length_index].1.as_ref())
            {
                if let Some(array) = self.data_start_of(full[pointer_index].1.as_ref())
                    && let Some(measured) = Self::length_of(full[length_index].1.as_ref())
                    && StructuredEq::same(Some(&array), Some(&measured))
                    && StructuredEq::same(Some(&array), Some(&tested))
                {
                    return Some((full_pointer_id, full_length_id, array, false));
                }
                if let Some(text) = self.string_data_start_of(full[pointer_index].1.as_ref())
                    && let Some(text_length) = self.string_length_of(full[length_index].1.as_ref())
                    && StructuredEq::same(Some(&text), Some(&text_length))
                    && StructuredEq::same(Some(&text), Some(&tested))
                {
                    return Some((full_pointer_id, full_length_id, text, true));
                }
            }
        }

        None
    }

    /// C# `SpanOf`。
    fn span_of(
        &self,
        expression: &SemanticExpression,
        context: &StructuredResugaringContext,
        by_ref_locals: &HashMap<i32, TypeKey>,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != INSERT || arguments.len() != 3 {
            return None;
        }
        let inner = &arguments[0];
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: inner_name,
            arguments: inner_args,
            ..
        } = &inner.kind
        else {
            return None;
        };
        if inner_name.as_ref() != INSERT || inner_args.len() != 3 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: default_name,
            arguments: default_args,
            ..
        } = &inner_args[0].kind
        else {
            return None;
        };
        if default_name.as_ref() != "Default" || !default_args.is_empty() {
            return None;
        }
        let first_lane = &inner_args[1];
        let pointer = &inner_args[2];
        let second_lane = &arguments[1];
        let length = &arguments[2];
        let TypeConstraint::ManagedValue { ty: span_type, .. } = &expression.ty else {
            return None;
        };
        if !SemanticLoweringSession::is_span_like(span_type)
            || SemanticConstants::try_int64(first_lane) != Some(0)
            || SemanticConstants::try_int64(second_lane) != Some(1)
        {
            return None;
        }

        if let Some(array) = self.array_of(pointer, length)
            && let Some(array_span) = Self::constructed(span_type, &array, &expression.evidence)
        {
            return Some(array_span);
        }

        if let Some(text) = self.string_of(pointer, length)
            && let Some(string_span) =
                Self::constructed_string_span(span_type, &text, &expression.evidence)
        {
            return Some(string_span);
        }

        Self::try_create_span_from_pointer_and_length(
            span_type,
            pointer,
            length,
            &expression.evidence,
            context,
            by_ref_locals,
        )
    }

    /// C# `StringOf`。
    fn string_of(
        &self,
        pointer: &SemanticExpression,
        length: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        if let Some(direct) = self.string_data_start_of(pointer)
            && let Some(measured) = self.string_length_of(length)
            && StructuredEq::same(Some(&direct), Some(&measured))
        {
            return Some(direct);
        }

        let (test, pointer_true, pointer_false) = select_parts(pointer)?;
        let (length_test, length_true, length_false) = select_parts(length)?;
        if !StructuredEq::same(Some(test), Some(length_test)) {
            return None;
        }
        let (tested, is_null_when_true) = Self::null_test(test)?;
        let (empty_pointer, empty_length, full_pointer, full_length) = if is_null_when_true {
            (pointer_true, length_true, pointer_false, length_false)
        } else {
            (pointer_false, length_false, pointer_true, length_true)
        };
        if Self::is_zero(empty_pointer)
            && Self::is_zero(empty_length)
            && let Some(text) = self.string_of(full_pointer, full_length)
            && StructuredEq::same(Some(&text), Some(&tested))
        {
            return Some(text);
        }
        None
    }

    /// C# `StringDataStartOf`。
    fn string_data_start_of(&self, expression: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current = peel_cast(expression);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(defined) = self.single_assigned.get(id)
        {
            current = peel_cast(defined.as_ref());
        }

        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver: Some(receiver),
            arguments,
            ..
        } = &current.kind
        else {
            return None;
        };
        if method.name.as_ref() == "GetRawStringData"
            && arguments.is_empty()
            && Self::is_string_type(&receiver.ty)
        {
            return Some((**receiver).clone());
        }
        None
    }

    /// C# `StringLengthOf`。
    fn string_length_of(&self, expression: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current = peel_cast(expression);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(defined) = self.single_assigned.get(id)
        {
            current = peel_cast(defined.as_ref());
        }

        match &current.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } if matches!(key.name.as_ref(), "Length" | "_stringLength")
                && Self::is_string_type(&receiver.ty) =>
            {
                Some((**receiver).clone())
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                receiver: Some(receiver),
                arguments,
                ..
            } if method.name.as_ref() == "get_Length"
                && arguments.is_empty()
                && Self::is_string_type(&receiver.ty) =>
            {
                Some((**receiver).clone())
            }
            _ => None,
        }
    }

    /// C# `ArrayOf`。
    fn array_of(
        &self,
        pointer: &SemanticExpression,
        length: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        if let Some(direct) = self.data_start_of(pointer)
            && let Some(measured) = Self::length_of(length)
            && StructuredEq::same(Some(&direct), Some(&measured))
        {
            return Some(direct);
        }

        let (test, pointer_true, pointer_false) = select_parts(pointer)?;
        let (length_test, length_true, length_false) = select_parts(length)?;
        if !StructuredEq::same(Some(test), Some(length_test)) {
            return None;
        }
        let (tested, is_null_when_true) = Self::null_test(test)?;
        let (empty_pointer, empty_length, full_pointer, full_length) = if is_null_when_true {
            (pointer_true, length_true, pointer_false, length_false)
        } else {
            (pointer_false, length_false, pointer_true, length_true)
        };
        if Self::is_zero(empty_pointer)
            && Self::is_zero(empty_length)
            && let Some(array) = self.array_of(full_pointer, full_length)
            && StructuredEq::same(Some(&array), Some(&tested))
        {
            return Some(array);
        }
        None
    }

    /// C# `DataStartOf`。
    fn data_start_of(&self, expression: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current: &SemanticExpression = expression;
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(defined) = self.single_assigned.get(id)
        {
            current = defined.as_ref();
        }

        let (left_arc, right_arc): (Arc<SemanticExpression>, Arc<SemanticExpression>) =
            match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+" => (left.clone(), right.clone()),
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.add" && arguments.len() == 2 => (
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                ),
                _ => return None,
            };

        let (array, offset) =
            if let Some(right_offset) = SemanticConstants::try_int64(right_arc.as_ref()) {
                (left_arc, right_offset)
            } else if let Some(left_offset) = SemanticConstants::try_int64(left_arc.as_ref()) {
                (right_arc, left_offset)
            } else {
                return None;
            };
        if offset == ManagedArrayType::VECTOR_OFFSET as i64
            && ManagedArrayType::is_single_dimensional(&array.ty)
        {
            return Some((*array).clone());
        }
        None
    }

    // ---- 静态辅助 ----

    /// C# `ByRefElementOf`。
    fn by_ref_element_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && key.name.as_ref() == "ByReference`1"
                    && key.generic_arguments.len() == 1
                    && AbiTypeKeys::is_fully_bound(&key.generic_arguments[0]) =>
            {
                Some(key.generic_arguments[0].clone())
            }
            // Unity 6000.5+ / CoreCLR：Span<T> / ReadOnlySpan<T> 直接使用 `internal readonly ref T _reference`。
            TypeConstraint::ManagedByRef {
                ty: Some(ref_elem), ..
            } if AbiTypeKeys::is_fully_bound(ref_elem) => Some(ref_elem.clone()),
            _ => None,
        }
    }

    /// C# `IsPlaceholder`。
    fn is_placeholder(statement: &StructuredStatement, local: i32) -> bool {
        let StructuredStatement::Semantic {
            statement: assign_stmt,
            ..
        } = statement
        else {
            return false;
        };
        let SemanticStatementKind::Assign { target, value } = &assign_stmt.kind else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return false;
        };
        local_id_of(target.as_ref()) == Some(local)
            && arguments.is_empty()
            && matches!(name.as_ref(), "Uninitialized" | "Default")
    }

    /// C# `ReassignsSource`。
    fn reassigns_source(statement: &StructuredStatement, source: &SemanticExpression) -> bool {
        if !matches!(
            source.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return true;
        }
        Self::has_assignment(statement, source)
    }

    /// C# `HasAssignment`（`ReassignsSource` 的私有静态本地函数）。
    fn has_assignment(current: &StructuredStatement, target: &SemanticExpression) -> bool {
        match current {
            StructuredStatement::Semantic { statement, .. } => {
                let SemanticStatementKind::Assign {
                    target: assign_target,
                    ..
                } = &statement.kind
                else {
                    return false;
                };
                StructuredEq::same(Some(assign_target.as_ref()), Some(target))
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::has_assignment(item, target)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::has_assignment(then, target)
                    || otherwise
                        .as_ref()
                        .is_some_and(|other| Self::has_assignment(other, target))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => Self::has_assignment(body, target),
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return false;
                    };
                    Self::has_assignment(body, target)
                }) || Self::has_assignment(default, target)
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::has_assignment(body, target) || Self::has_assignment(handler, target)
            }
            _ => false,
        }
    }

    /// C# `ArmAssigns`：返回两条（局部, 值）。
    fn arm_assigns(
        arm: &StructuredStatement,
    ) -> Option<Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)>> {
        let flat = StructuredBlocks::flatten(arm);
        let statements = block_statements(&flat);
        if statements.len() == 2 {
            let mut assigns = Vec::with_capacity(2);
            for item in statements {
                assigns.push(local_assign_of(item)?);
            }
            return Some(assigns);
        }

        if statements.len() == 3 {
            let (temp, temp_value) = local_assign_of(&statements[0])?;
            let (second, second_value) = local_assign_of(&statements[1])?;
            let (third, third_value) = local_assign_of(&statements[2])?;
            let temp_id = local_id_of(temp.as_ref());
            if let SemanticExpressionKind::Local { id, .. } = &peel_cast(third_value.as_ref()).kind
                && Some(*id) == temp_id
            {
                return Some(vec![(second, second_value), (third, temp_value)]);
            }
            if let SemanticExpressionKind::Local { id, .. } = &peel_cast(second_value.as_ref()).kind
                && Some(*id) == temp_id
            {
                return Some(vec![(second, temp_value), (third, third_value)]);
            }
        }

        None
    }

    /// C# `ReplaceLanes`。
    fn replace_lanes(
        statement: &StructuredStatement,
        pointer: i32,
        length: i32,
        source: &SemanticExpression,
        is_string: bool,
    ) -> Option<StructuredStatement> {
        let replaced = Cell::new(0i32);
        let rewritten = StructuredExpressionMap::map::<
            _,
            fn(&SemanticStatement) -> SemanticStatement,
        >(
            statement,
            &|expression: Arc<SemanticExpression>| {
                let Some(constructed) =
                    Self::lane_constructed(expression.as_ref(), pointer, length, source, is_string)
                else {
                    return expression;
                };
                replaced.set(replaced.get() + 1);
                Arc::new(constructed)
            },
            None,
        );
        if replaced.get() == 1 {
            Some(rewritten)
        } else {
            None
        }
    }

    /// `ReplaceLanes` 闭包里的一处 `insert(insert(default, 0, 指针局部), 1, 长度局部)` 判定。
    fn lane_constructed(
        expression: &SemanticExpression,
        pointer: i32,
        length: i32,
        source: &SemanticExpression,
        is_string: bool,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != INSERT || arguments.len() != 3 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: inner_name,
            arguments: inner_args,
            ..
        } = &arguments[0].kind
        else {
            return None;
        };
        if inner_name.as_ref() != INSERT || inner_args.len() != 3 {
            return None;
        }
        match &inner_args[0].kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name: default_name,
                arguments: default_args,
                ..
            } if default_name.as_ref() == "Default" && default_args.is_empty() => {}
            _ => return None,
        }
        if local_id_of(&inner_args[2]) != Some(pointer)
            || local_id_of(&arguments[2]) != Some(length)
        {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: span_type, .. } = &expression.ty else {
            return None;
        };
        if is_string {
            Self::constructed_string_span(span_type, source, &expression.evidence)
        } else {
            Self::constructed(span_type, source, &expression.evidence)
        }
    }

    /// C# `ByReferenceElementLoad`。
    fn by_reference_element_load(
        expression: &SemanticExpression,
        context: &StructuredResugaringContext,
        by_ref_locals: &HashMap<i32, TypeKey>,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() || arguments.len() > 2 {
            return None;
        }

        let mut pointer = arguments[0].clone();
        let mut by_ref_type: Option<TypeKey> = None;
        let elem_type: TypeKey;
        let mut is_core_clr_direct_ref = false;
        if let TypeConstraint::ManagedValue {
            ty: direct_by_ref, ..
        } = &pointer.ty
            && direct_by_ref.namespace.as_ref() == "System"
            && direct_by_ref.name.as_ref() == "ByReference`1"
            && direct_by_ref.generic_arguments.len() == 1
            && AbiTypeKeys::is_fully_bound(&direct_by_ref.generic_arguments[0])
        {
            by_ref_type = Some(direct_by_ref.clone());
            elem_type = direct_by_ref.generic_arguments[0].clone();
        } else if let TypeConstraint::ManagedByRef {
            ty: Some(ref_elem), ..
        } = &pointer.ty
            && AbiTypeKeys::is_fully_bound(ref_elem)
        {
            elem_type = ref_elem.clone();
            is_core_clr_direct_ref = true;
        } else if let SemanticExpressionKind::Local { id: ptr_id, .. } = &pointer.kind
            && let Some(inferred_elem) = by_ref_locals.get(ptr_id)
        {
            by_ref_type = Some(make_by_ref_key(inferred_elem));
            elem_type = inferred_elem.clone();
            if matches!(pointer.ty, TypeConstraint::Unknown { .. }) {
                let mut retyped = pointer.clone();
                retyped.ty = TypeConstraint::ManagedValue {
                    ty: by_ref_type.clone().unwrap(),
                    evidence: pointer.evidence.clone(),
                };
                pointer = retyped;
            }
        } else {
            return None;
        }

        let elem_size = Self::element_byte_size(&elem_type, context);
        if elem_size <= 0 {
            return None;
        }
        if *access_width > 0 && *access_width != elem_size {
            return None;
        }

        let index_expr: Option<SemanticExpression> = if arguments.len() == 1 {
            None
        } else {
            Some(Self::extract_element_index(&arguments[1], elem_size)?)
        };

        let evidence = expression.evidence.clone();
        let elem_by_ref = TypeConstraint::ManagedByRef {
            ty: Some(elem_type.clone()),
            evidence: evidence.clone(),
            direction: ByRefDirection::Ref,
            erased_reference: false,
        };
        let value_ref = if is_core_clr_direct_ref {
            pointer.clone()
        } else {
            SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: FieldKey::new(by_ref_type.unwrap(), "Value"),
                    receiver: Some(Arc::new(pointer.clone())),
                    is_static: false,
                },
                ty: elem_by_ref.clone(),
                evidence: evidence.clone(),
            }
        };
        if let Some(index) = &index_expr {
            if SemanticConstants::try_int64(index) == Some(0) {
                return Some(value_ref);
            }
        } else {
            return Some(value_ref);
        }
        let index_expr = index_expr.unwrap();

        let i32_type = integer_32(&evidence);
        let index_arg = if matches!(
            &index_expr.ty,
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                ..
            }
        ) {
            index_expr.clone()
        } else {
            cast_expression(index_expr, &i32_type, &evidence)
        };
        Some(make_call(
            MethodKey::new(unsafe_type_key(), "Add")
                .with_generic_arity(1)
                .with_generic_arguments(Arc::from(vec![elem_type.clone()])),
            "Unsafe.Add",
            vec![value_ref, index_arg],
            elem_by_ref.clone(),
            &evidence,
            vec![elem_by_ref, i32_type],
            true,
        ))
    }

    /// C# `TryCreateSpanFromPointerAndLength`。
    fn try_create_span_from_pointer_and_length(
        span_type: &TypeKey,
        pointer: &SemanticExpression,
        length: &SemanticExpression,
        evidence: &EvidenceSet,
        _context: &StructuredResugaringContext,
        by_ref_locals: &HashMap<i32, TypeKey>,
    ) -> Option<SemanticExpression> {
        let inferred_by_ref_elem: Option<TypeKey> =
            if let SemanticExpressionKind::Local { id, .. } = &pointer.kind {
                by_ref_locals.get(id).cloned()
            } else {
                None
            };
        let element_key: Option<TypeKey> = if span_type.generic_arguments.len() == 1 {
            Some(span_type.generic_arguments[0].clone())
        } else {
            Self::by_ref_element_of(&pointer.ty).or(inferred_by_ref_elem.clone())
        };
        let elem = element_key?;
        if !AbiTypeKeys::is_fully_bound(&elem) {
            return None;
        }

        let is_read_only = span_type.name.as_ref() == "ReadOnlySpan`1";
        let constructed = TypeKey::with_generic_arguments(
            span_type.assembly.clone(),
            span_type.namespace.clone(),
            span_type.name.clone(),
            Arc::from(vec![elem.clone()]),
        );
        let result_type = TypeConstraint::ManagedValue {
            ty: constructed,
            evidence: evidence.clone(),
        };
        let i32_type = integer_32(evidence);
        let len_arg = if matches!(
            &length.ty,
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                ..
            }
        ) {
            length.clone()
        } else {
            cast_expression(length.clone(), &i32_type, evidence)
        };
        let elem_by_ref = TypeConstraint::ManagedByRef {
            ty: Some(elem.clone()),
            evidence: evidence.clone(),
            direction: ByRefDirection::Ref,
            erased_reference: false,
        };

        let ref_arg: Option<SemanticExpression> = if let TypeConstraint::ManagedValue {
            ty: by_ref_type,
            ..
        } = &pointer.ty
            && by_ref_type.namespace.as_ref() == "System"
            && by_ref_type.name.as_ref() == "ByReference`1"
        {
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: FieldKey::new(by_ref_type.clone(), "Value"),
                    receiver: Some(Arc::new(pointer.clone())),
                    is_static: false,
                },
                ty: elem_by_ref.clone(),
                evidence: evidence.clone(),
            })
        } else if let Some(inferred_key) = &inferred_by_ref_elem {
            let typed_ptr = if matches!(pointer.kind, SemanticExpressionKind::Local { .. })
                && matches!(pointer.ty, TypeConstraint::Unknown { .. })
            {
                let mut retyped = pointer.clone();
                retyped.ty = TypeConstraint::ManagedValue {
                    ty: make_by_ref_key(inferred_key),
                    evidence: pointer.evidence.clone(),
                };
                retyped
            } else {
                pointer.clone()
            };
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: FieldKey::new(make_by_ref_key(inferred_key), "Value"),
                    receiver: Some(Arc::new(typed_ptr)),
                    is_static: false,
                },
                ty: elem_by_ref.clone(),
                evidence: evidence.clone(),
            })
        } else if matches!(pointer.ty, TypeConstraint::ManagedByRef { .. }) {
            Some(pointer.clone())
        } else {
            None
        };
        let ref_arg = ref_arg?;

        let method_name = if is_read_only {
            "CreateReadOnlySpan"
        } else {
            "CreateSpan"
        };
        Some(make_call(
            MethodKey::new(memory_marshal_type_key(), method_name)
                .with_generic_arity(1)
                .with_generic_arguments(Arc::from(vec![elem.clone()])),
            &format!("MemoryMarshal.{method_name}"),
            vec![ref_arg, len_arg],
            result_type,
            evidence,
            vec![elem_by_ref, i32_type],
            true,
        ))
    }

    /// C# `ConstructedStringSpan`。
    fn constructed_string_span(
        span_type: &TypeKey,
        text: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        if span_type.name.as_ref() != "ReadOnlySpan`1" || !Self::is_string_type(&text.ty) {
            return None;
        }
        let char_key = TypeKey::new("mscorlib.dll", "System", "Char");
        let constructed = TypeKey::with_generic_arguments(
            span_type.assembly.clone(),
            span_type.namespace.clone(),
            span_type.name.clone(),
            Arc::from(vec![char_key]),
        );
        Some(make_call(
            MethodKey::new(memory_extensions_type_key(), "AsSpan"),
            "MemoryExtensions.AsSpan",
            vec![text.clone()],
            TypeConstraint::ManagedValue {
                ty: constructed,
                evidence: evidence.clone(),
            },
            evidence,
            vec![text.ty.clone()],
            false,
        ))
    }

    /// C# `IsStringType`。
    fn is_string_type(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "String"
        )
    }

    /// C# `ElementByteSize`。
    fn element_byte_size(elem_type: &TypeKey, context: &StructuredResugaringContext) -> i32 {
        match (elem_type.namespace.as_ref(), elem_type.name.as_ref()) {
            ("System", "Byte" | "SByte" | "Boolean") => 1,
            ("System", "Char" | "Int16" | "UInt16") => 2,
            ("System", "Int32" | "UInt32" | "Single") => 4,
            ("System", "Int64" | "UInt64" | "Double" | "IntPtr" | "UIntPtr") => 8,
            _ => context
                .field_lookup
                .as_deref()
                .and_then(|lookup| {
                    lookup.unboxed_instance_size(
                        elem_type,
                        Some(&context.semantic.method.declaring_type),
                    )
                })
                .unwrap_or(0),
        }
    }

    /// C# `ExtractElementIndex`。
    fn extract_element_index(
        offset: &SemanticExpression,
        elem_size: i32,
    ) -> Option<SemanticExpression> {
        if elem_size <= 0 {
            return None;
        }
        let current = peel_cast(offset);
        if let Some(constant) = SemanticConstants::try_int64(current) {
            return if constant >= 0 && constant % elem_size as i64 == 0 {
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(constant / elem_size as i64),
                        written_to_register: false,
                    },
                    ty: integer_32(&offset.evidence),
                    evidence: offset.evidence.clone(),
                })
            } else {
                None
            };
        }

        if elem_size == 1 {
            return Some(current.clone());
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "<<" | "shl")
            && let Some(bits) = SemanticConstants::try_int64(right.as_ref())
            && (0..16).contains(&bits)
            && (1i64 << bits) == elem_size as i64
        {
            return Some((**left).clone());
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "*" | "mul")
        {
            if SemanticConstants::try_int64(right.as_ref()) == Some(elem_size as i64) {
                return Some((**left).clone());
            }
            if SemanticConstants::try_int64(left.as_ref()) == Some(elem_size as i64) {
                return Some((**right).clone());
            }
        }

        None
    }

    /// C# `Constructed`：`new Span<元素>(A)`。
    fn constructed(
        span_type: &TypeKey,
        array: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        if !SemanticLoweringSession::is_span_like(span_type) {
            return None;
        }
        let element = ManagedArrayType::try_element(&array.ty)?;
        let element_key = Self::element_key(&element)?;
        let constructed = TypeKey::with_generic_arguments(
            span_type.assembly.clone(),
            span_type.namespace.clone(),
            span_type.name.clone(),
            Arc::from(vec![element_key]),
        );
        Some(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: constructed.clone(),
                arguments: Arc::from(vec![array.clone()]),
                parameter_types: Arc::from(vec![array.ty.clone()]),
                members: Arc::from(Vec::<FieldKey>::new()),
                collection_items: Arc::from(
                    Vec::<khymics_core::ir::CollectionInitializerItem>::new(),
                ),
            },
            ty: TypeConstraint::ManagedValue {
                ty: constructed,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }

    /// C# `LengthOf`。
    fn length_of(expression: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(array),
            is_static: false,
        } = &expression.kind
        else {
            return None;
        };
        if key.name.as_ref() == "Length" && ManagedArrayType::is_single_dimensional(&array.ty) {
            return Some((**array).clone());
        }
        None
    }

    /// C# `NullTest`：返回（被测表达式、为真时是否为 null）。
    fn null_test(test: &SemanticExpression) -> Option<(SemanticExpression, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &test.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        if Self::is_zero(right.as_ref()) {
            return Some(((**left).clone(), operator.as_ref() == "=="));
        }
        if Self::is_zero(left.as_ref()) {
            return Some(((**right).clone(), operator.as_ref() == "=="));
        }
        None
    }

    /// C# `IsZero`。
    fn is_zero(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    /// C# `ElementKey`。
    fn element_key(element: &TypeConstraint) -> Option<TypeKey> {
        match element {
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }
}

/// C# `MakeByRefKey`。
fn make_by_ref_key(elem: &TypeKey) -> TypeKey {
    TypeKey::with_generic_arguments(
        "mscorlib.dll",
        "System",
        "ByReference`1",
        Arc::from(vec![elem.clone()]),
    )
}

/// C# `MakeSpanPointerField`。
fn make_span_pointer_field(
    span_expr: &SemanticExpression,
    span_type: &TypeKey,
    elem: &TypeKey,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: FieldKey::new(span_type.clone(), "_pointer"),
            receiver: Some(Arc::new(span_expr.clone())),
            is_static: false,
        },
        ty: TypeConstraint::ManagedValue {
            ty: make_by_ref_key(elem),
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    }
}

/// C# `MakeSpanLengthField`。
fn make_span_length_field(
    span_expr: &SemanticExpression,
    span_type: &TypeKey,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: FieldKey::new(span_type.clone(), "_length"),
            receiver: Some(Arc::new(span_expr.clone())),
            is_static: false,
        },
        ty: integer_32(evidence),
        evidence: evidence.clone(),
    }
}

fn integer_32(evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width: 32,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

/// `(cast) operand` 表达式（C# `new SemanticExpression.Unary("cast", …)`）。
fn cast_expression(
    operand: SemanticExpression,
    ty: &TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Unary {
            operator: Arc::from("cast"),
            operand: Arc::new(operand),
        },
        ty: ty.clone(),
        evidence: evidence.clone(),
    }
}

/// 调用表达式（C# `new SemanticExpression.Call(...) { GenericArgumentsProven = … }`）。
fn make_call(
    method: MethodKey,
    display_name: &str,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
    parameter_types: Vec<TypeConstraint>,
    generic_arguments_proven: bool,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: Some(method),
            display_name: Arc::from(display_name),
            receiver: None,
            arguments: Arc::from(arguments),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(parameter_types),
            structure_return: None,
            inlined_accessor: InlinedAccessorKind::None,
            inlined_field: None,
            hidden_method_info: None,
            runtime_method_stack_offset: None,
            generic_arguments_proven,
            instance_value_return: None,
            usage_instance: None,
            receiver_read: None,
            limited_argument: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        },
        ty,
        evidence: evidence.clone(),
    }
}

/// C# `PeelCast`。
fn peel_cast(expression: &SemanticExpression) -> &SemanticExpression {
    let mut current = expression;
    while let SemanticExpressionKind::Unary { operator, operand } = &current.kind
        && matches!(
            operator.as_ref(),
            "cast" | "zero_extend" | "sign_extend" | "truncate"
        )
    {
        current = operand.as_ref();
    }
    current
}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// 一句 `x = v`（目标是局部时）：返回（目标表达式，值）。
fn local_assign_of(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    let StructuredStatement::Semantic { statement, .. } = statement else {
        return None;
    };
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
        Some((target.clone(), value.clone()))
    } else {
        None
    }
}

/// `ssa.select` 的三段（测试、真臂、假臂）。
fn select_parts(
    expression: &SemanticExpression,
) -> Option<(
    &SemanticExpression,
    &SemanticExpression,
    &SemanticExpression,
)> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "ssa.select" || arguments.len() != 3 {
        return None;
    }
    Some((&arguments[0], &arguments[1], &arguments[2]))
}

/// C# `CollectByRefLocals` 里的本地递归 `Collect`。
fn collect_by_ref_defs(
    statement: &StructuredStatement,
    defs: &mut HashMap<i32, Vec<Arc<SemanticExpression>>>,
) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return;
            };
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                defs.entry(*id).or_default().push(value.clone());
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for nested in statements.iter() {
                collect_by_ref_defs(nested, defs);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect_by_ref_defs(then, defs);
            if let Some(otherwise) = otherwise {
                collect_by_ref_defs(otherwise, defs);
            }
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => {
            collect_by_ref_defs(body, defs);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for case in cases.iter() {
                let StructuredStatement::SwitchCase { body, .. } = case else {
                    continue;
                };
                collect_by_ref_defs(body, defs);
            }
            collect_by_ref_defs(default, defs);
        }
        StructuredStatement::Try { body, handler, .. } => {
            collect_by_ref_defs(body, defs);
            collect_by_ref_defs(handler, defs);
        }
        _ => {}
    }
}

/// C# `SingleAssigned` 里的本地递归 `Collect`。
fn collect_single_assigned(
    statement: &StructuredStatement,
    values: &mut HashMap<i32, Option<Arc<SemanticExpression>>>,
) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return;
            };
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                // C#：第二次赋值即作废（`ContainsKey ? null : value`）。
                if values.contains_key(id) {
                    values.insert(*id, None);
                } else {
                    values.insert(*id, Some(value.clone()));
                }
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for nested in statements.iter() {
                collect_single_assigned(nested, values);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect_single_assigned(then, values);
            if let Some(otherwise) = otherwise {
                collect_single_assigned(otherwise, values);
            }
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            collect_single_assigned(body, values);
        }
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            ..
        } => {
            // for 的初值 / 步进也是赋值：经它们改的局部不算只赋一次。
            for part in [initializer, iterator] {
                for expression in CoreWalk::all_statement(part) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        values.insert(*id, None);
                    }
                }
            }
            collect_single_assigned(body, values);
        }
        StructuredStatement::ForEach { item, body, .. } => {
            // `foreach (var _ in …)` 没有迭代变量。
            if let Some(variable) = item
                && let SemanticExpressionKind::Local { id, .. } = &variable.kind
            {
                values.insert(*id, None);
            }
            collect_single_assigned(body, values);
        }
        StructuredStatement::Using { resource, body, .. } => {
            if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                values.insert(*id, None);
            }
            collect_single_assigned(body, values);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for case in cases.iter() {
                let StructuredStatement::SwitchCase { body, .. } = case else {
                    continue;
                };
                collect_single_assigned(body, values);
            }
            collect_single_assigned(default, values);
        }
        StructuredStatement::Try {
            body,
            handler,
            exception,
            ..
        } => {
            if let Some(caught) = exception
                && let SemanticExpressionKind::Local { id, .. } = &caught.kind
            {
                values.insert(*id, None);
            }
            collect_single_assigned(body, values);
            collect_single_assigned(handler, values);
        }
        _ => {}
    }
}
