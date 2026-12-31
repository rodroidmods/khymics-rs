//! Port of `Khymics.Decompiler/Semantics/NativeArrayElementFolding.cs` (200 lines).
//!
//! Unity 的 `NativeArray<T>`：整颗 T 的 `load(m_Buffer + k)` / `store(v, m_Buffer + k)`，
//! k 是 T 体积的倍数：写回 `a[k / sizeof(T)]` / `a[k / sizeof(T)] = v`。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct NativeArrayElementFolding;

impl NativeArrayElementFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();
        let changed = std::cell::Cell::new(false);
        let mapped =
            SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                else {
                    return expression;
                };
                if name.as_ref() != "load.unknown" || arguments.is_empty() {
                    return expression;
                }
                let TypeConstraint::ManagedValue { ty: loaded, .. } = &expression.ty else {
                    return expression;
                };
                let rest = &arguments[1..];
                if rest.len() > 1 {
                    return expression;
                }
                let Some(displacement) = Self::displacement(rest) else {
                    return expression;
                };
                let Some((array, array_type, element, index)) =
                    Self::element(&arguments[0], displacement, lookup, &context)
                else {
                    return expression;
                };
                if !TypeKey::same_definition(&element, loaded) {
                    return expression;
                }
                changed.set(true);
                Arc::new(Self::call(
                    MethodKey::new(array_type, "get_Item"),
                    "get_Item",
                    Some(array),
                    Arc::from(vec![index.clone()]),
                    expression.ty.clone(),
                    expression.evidence.clone(),
                    Arc::from(vec![index.ty.clone()]),
                ))
            });

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &mapped.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (position, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                else {
                    continue;
                };
                if name.as_ref() != "store.unknown" || arguments.len() < 2 {
                    continue;
                }
                let (value, address, rest) = (&arguments[0], &arguments[1], &arguments[2..]);
                if rest.len() > 1 {
                    continue;
                }
                let TypeConstraint::ManagedValue { ty: stored, .. } = &value.ty else {
                    continue;
                };
                let Some(displacement) = Self::displacement(rest) else {
                    continue;
                };
                let Some((array, array_type, element, index)) =
                    Self::element(address, displacement, lookup, &context)
                else {
                    continue;
                };
                if !TypeKey::same_definition(&element, stored) {
                    continue;
                }
                let call = Self::call(
                    MethodKey::new(array_type, "set_Item"),
                    "set_Item",
                    Some(array),
                    Arc::from(vec![index.clone(), value.clone()]),
                    TypeConstraint::ManagedValue {
                        ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                        evidence: statement.evidence.clone(),
                    },
                    statement.evidence.clone(),
                    Arc::from(vec![index.ty.clone(), value.ty.clone()]),
                );
                let replacement = SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(call),
                    },
                    evidence: statement.evidence.clone(),
                };
                let statements = statements.get_or_insert_with(|| block.statements.to_vec());
                statements[position] = replacement;
                changed.set(true);
            }
            if let Some(statements) = statements {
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

        if !changed.get() {
            method
        } else if rewritten.is_empty() {
            mapped
        } else {
            SemanticReachability::keep_reachable(&mapped, &rewritten)
        }
    }

    fn call(
        method: MethodKey,
        display_name: &str,
        receiver: Option<Arc<SemanticExpression>>,
        arguments: Arc<[SemanticExpression]>,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        parameter_types: Arc<[TypeConstraint]>,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(method),
                display_name: Arc::from(display_name),
                receiver,
                arguments,
                dispatch: CallDispatch::Direct,
                parameter_types,
                structure_return: None,
                inlined_accessor: InlinedAccessorKind::None,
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
            ty,
            evidence,
        )
    }

    fn displacement(rest: &[SemanticExpression]) -> Option<i64> {
        if rest.is_empty() {
            Some(0)
        } else {
            SemanticConstants::try_int64(&rest[0])
        }
    }

    /// 地址 = 某个 NativeArray 的 m_Buffer + 偏移，偏移是元素体积的倍数。
    fn element(
        address: &SemanticExpression,
        displacement: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(
        Arc<SemanticExpression>,
        TypeKey,
        TypeKey,
        SemanticExpression,
    )> {
        let mut terms: Vec<SemanticExpression> = Vec::new();
        let mut constant = displacement;
        if !Self::terms(address, &mut terms, &mut constant, 0) {
            return None;
        }
        let mut buffer: Option<SemanticExpression> = None;
        let mut buffer_count = 0;
        for term in &terms {
            if Self::buffer(term).is_some() {
                buffer = Some(term.clone());
                buffer_count += 1;
            }
        }
        if buffer_count != 1 {
            return None;
        }
        let buffer_expr = buffer?;
        let (array, array_type, element) = Self::buffer(&buffer_expr)?;
        let size = lookup.unboxed_instance_size(&element, Some(context))?;
        if size <= 0 || constant % size as i64 != 0 {
            return None;
        }
        let evidence = address.evidence.clone();
        let integer = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let others: Vec<&SemanticExpression> = terms
            .iter()
            .filter(|term| !std::ptr::eq(*term, &buffer_expr))
            .collect();
        let index: SemanticExpression = match others.len() {
            0 => SemanticExpression::constant(
                ConstValue::I64(constant / size as i64),
                integer.clone(),
                evidence.clone(),
            ),
            1 => {
                let offset = others[0];
                if let Some(scaled) = Self::scaled(offset, size, &evidence) {
                    Self::offset(scaled, constant / size as i64, &integer, &evidence)
                } else if constant == 0 {
                    SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from("/"),
                            left: Arc::new(offset.clone()),
                            right: Arc::new(SemanticExpression::constant(
                                ConstValue::I64(size as i64),
                                offset.ty.clone(),
                                evidence.clone(),
                            )),
                        },
                        offset.ty.clone(),
                        evidence.clone(),
                    )
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let index = if matches!(&index.ty, TypeConstraint::Integer { width: 32, .. }) {
            index
        } else {
            SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: Arc::new(index.clone()),
                },
                integer,
                evidence,
            )
        };
        Some((array, array_type, element, index))
    }

    /// 加法的各项（`+`、`ptr.add`，地址上的转换剥掉），常数项并进 `constant`。
    fn terms(
        expression: &SemanticExpression,
        terms: &mut Vec<SemanticExpression>,
        constant: &mut i64,
        depth: i32,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                Self::terms(left, terms, constant, depth + 1)
                    && Self::terms(right, terms, constant, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                Self::terms(&arguments[0], terms, constant, depth + 1)
                    && Self::terms(&arguments[1], terms, constant, depth + 1)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast" | "zero_extend" | "sign_extend" | "int_convert" | "uint_convert"
                ) && Self::buffer(operand).is_some() =>
            {
                terms.push((**operand).clone());
                true
            }
            _ => {
                if let Some(value) = SemanticConstants::try_int64(expression) {
                    *constant += value;
                    return true;
                }
                terms.push(expression.clone());
                true
            }
        }
    }

    /// `a.m_Buffer`，a 是 `Unity.Collections.NativeArray<T>`（值、引用或按引用）。
    fn buffer(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, TypeKey, TypeKey)> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(array),
            is_static: false,
        } = &expression.kind
        else {
            return None;
        };
        if key.name.as_ref() != "m_Buffer" {
            return None;
        }
        let array_type = match &array.ty {
            TypeConstraint::ManagedValue { ty, .. }
            | TypeConstraint::ManagedReference { ty: Some(ty), .. }
            | TypeConstraint::ManagedByRef { ty: Some(ty), .. } => ty.clone(),
            _ => return None,
        };
        if array_type.namespace.as_ref() != "Unity.Collections"
            || array_type.name.as_ref() != "NativeArray`1"
            || array_type.generic_arguments.len() != 1
        {
            return None;
        }
        Some((
            array.clone(),
            array_type.clone(),
            array_type.generic_arguments[0].clone(),
        ))
    }

    /// 偏移是「下标 × 元素体积」：`i * s`、`i << log2(s)`（可以隔着抬宽），返回下标。
    fn scaled(
        mut offset: &SemanticExpression,
        size: i32,
        _evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        while let SemanticExpressionKind::Unary { operator, operand } = &offset.kind {
            if !matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "cast"
            ) {
                break;
            }
            offset = operand;
        }
        match &offset.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*" => {
                if SemanticConstants::try_int64(right) == Some(size as i64) {
                    Some((**left).clone())
                } else if SemanticConstants::try_int64(left) == Some(size as i64) {
                    Some((**right).clone())
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => {
                let shift = SemanticConstants::try_int64(right)?;
                if (0..31).contains(&shift) && (1i64 << shift) == size as i64 {
                    Some((**left).clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn offset(
        index: SemanticExpression,
        added: i64,
        integer: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        if added == 0 {
            return index;
        }
        let index_ty = index.ty.clone();
        SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(index),
                right: Arc::new(SemanticExpression::constant(
                    ConstValue::I64(added),
                    integer.clone(),
                    evidence.clone(),
                )),
            },
            index_ty,
            evidence.clone(),
        )
    }
}
