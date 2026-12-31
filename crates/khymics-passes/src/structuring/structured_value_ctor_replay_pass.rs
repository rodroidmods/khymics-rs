//! Port of `Khymics.Decompiler/Structuring/StructuredValueCtorReplayPass.cs`
//! (395 lines): 把「先分配，再 .ctor」收成一次 `new T(args)`。
//!
//! il2cpp（2020–6000）把 `new T(x)` 拆成 `il2cpp_codegen_object_new` / 栈槽和
//! `call T::.ctor(this, x)`。结构化之后常是 `t = new T(…占位…); …算实参…; t..ctor(实参)`、
//! `t = Default(); t..ctor(x)`，或引用类型委托 `t = call.unknown(); t..ctor(this, method)`。
//! 源码只有后一次构造。
//!
//! 只合并「对同一局部的 .ctor、中间没有再给它赋值」。`new T(args)` 写在原来的 .ctor 处，
//! 中间算出的实参保持在前面。用户自己的 `x = new T(); x.M()` 不是 .ctor，不动。

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::allocation_ctor_folding::AllocationCtorFolding;
use crate::semantics::semantic_resolvers::IConstructorSignatureLookup;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `DisabledCallSiteInstance`：`IL2CPP_NO_CTOR_SITE_INSTANCE=1` 时构造出来的类型
/// 回到只看方法键的声明类型（开关验证用）。
fn disabled_call_site_instance() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| crate::cached_env!("IL2CPP_NO_CTOR_SITE_INSTANCE") == Some("1"))
}

/// C# `StructuredValueCtorReplayPass : IStructuredResugaringPass`。
pub struct StructuredValueCtorReplayPass;

impl Default for StructuredValueCtorReplayPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredValueCtorReplayPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_block(
        block: &StructuredStatement,
        constructors: Option<&dyn IConstructorSignatureLookup>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let flattened = StructuredBlocks::flatten(&StructuredStatementFactory::block(
            statements
                .iter()
                .map(|statement| Self::rewrite_nested(statement, constructors)),
        ));
        let mut statements: Vec<StructuredStatement> = match &flattened {
            StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
            other => vec![other.clone()],
        };
        let mut skip: HashSet<usize> = HashSet::new();
        for index in 0..statements.len() {
            if skip.contains(&index) {
                continue;
            }
            let Some((local, alloc_type, evidence, allocated_exactly)) =
                Self::try_alloc(&statements[index])
            else {
                continue;
            };
            let local_id = match &local.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => continue,
            };

            let mut aliases: HashSet<i32> = HashSet::new();
            aliases.insert(local_id);
            let mut copies: Vec<usize> = Vec::new();
            for cursor in index + 1..statements.len() {
                let mut dest = 0i32;
                let mut source = 0i32;
                if Self::try_copy(&statements[cursor], &mut dest, &mut source)
                    && aliases.contains(&source)
                {
                    aliases.insert(dest);
                    copies.push(cursor);
                    continue;
                }

                if Self::assigns(&statements[cursor], &aliases) {
                    break;
                }

                let Some((ctor_local, mut arguments, ctor_type, mut parameter_types)) =
                    Self::try_ctor(&statements[cursor], &aliases)
                else {
                    continue;
                };

                // 分配的就是对象的运行时类型（object_new 的 klass）：派生类的无参构造只调 base() 被内联掉时，调用点上剩的是基类的 .ctor
                // （UIButton 的 `m_OnClick = new UIButtonClickedEvent()` 曾写成 `new UnityEvent()`，类型不符）。类型是按局部猜的才让 .ctor 的声明类型说了算。
                let constructed = (if allocated_exactly {
                    alloc_type.clone()
                } else {
                    None
                })
                .or_else(|| ctor_type.clone())
                .or_else(|| alloc_type.clone())
                .or_else(|| Self::type_of(&ctor_local.ty));
                let Some(constructed) = constructed else {
                    break;
                };

                if allocated_exactly
                    && AllocationCtorFolding::inlined_parameterless_constructor(
                        &constructed,
                        ctor_type.as_ref(),
                        arguments.len() as i32,
                        constructors,
                    )
                {
                    arguments = Vec::new();
                    parameter_types = Arc::from(Vec::<TypeConstraint>::new());
                }

                statements[cursor] = StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: ctor_local.clone(),
                            value: Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::NewObject {
                                    object_type: constructed.clone(),
                                    arguments: Arc::from(arguments),
                                    parameter_types,
                                    members: Arc::from(Vec::new()),
                                    collection_items: Arc::from(Vec::new()),
                                },
                                Self::result_type(&ctor_local.ty, &constructed, &evidence),
                                evidence.clone(),
                            )),
                        },
                        evidence: evidence.clone(),
                    },
                    evidence,
                };
                skip.insert(index);
                for copy in &copies {
                    skip.insert(*copy);
                }

                break;
            }
        }

        StructuredStatementFactory::block(
            statements
                .into_iter()
                .enumerate()
                .filter(|(index, _)| !skip.contains(index))
                .map(|(_, statement)| Self::on_existing_storage(&statement)),
        )
    }

    /// 值类型的 `.ctor` 直接打在已有的存储上（形参 `Vector3? axis` 的栈格：`mov x0, sp; bl Nullable<Vector3>..ctor`）：前面没有分配可并，这一句就是 `axis = new Vector3?(v)`。
    /// 值类型构造器里的 `this..ctor(…)` 是构造器链，不在此列。
    fn on_existing_storage(statement: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Expression { value },
                    ..
                },
            evidence,
        } = statement
        else {
            return statement.clone();
        };
        let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            arguments,
            parameter_types,
            ..
        } = &value.kind
        else {
            return statement.clone();
        };
        let receiver_ok = match &receiver.kind {
            SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Parameter { index, .. } => *index >= 0,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. } => {
                true
            }
            _ => false,
        };
        let TypeConstraint::ManagedValue { ty: type_key, .. } = &receiver.ty else {
            return statement.clone();
        };
        if !receiver_ok || !Self::is_ctor(value) {
            return statement.clone();
        }
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: receiver.clone(),
                    value: Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::NewObject {
                            object_type: type_key.clone(),
                            arguments: arguments.clone(),
                            parameter_types: parameter_types.clone(),
                            members: Arc::from(Vec::new()),
                            collection_items: Arc::from(Vec::new()),
                        },
                        receiver.ty.clone(),
                        evidence.clone(),
                    )),
                },
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }
    }

    fn rewrite_nested(
        statement: &StructuredStatement,
        constructors: Option<&dyn IConstructorSignatureLookup>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, constructors),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, constructors)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise, constructors))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, constructors)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, constructors)),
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
                body: Box::new(Self::rewrite_block(body, constructors)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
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
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body, constructors)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, constructors)),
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
                body: Box::new(Self::rewrite_block(body, constructors)),
                handler: Box::new(Self::rewrite_block(handler, constructors)),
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

    fn try_alloc(
        statement: &StructuredStatement,
    ) -> Option<(Arc<SemanticExpression>, Option<TypeKey>, EvidenceSet, bool)> {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            evidence,
        } = statement
        else {
            return None;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        let local = target.clone();
        let value = Self::peel(value);
        match &value.kind {
            SemanticExpressionKind::NewObject { object_type, .. } => {
                // object_new 分配的引用类型对象：类型就是那次分配的 klass。值类型的 `new T(…占位…)` 可能是按 HFA 形状猜的类型，不算。
                let exact = matches!(value.ty, TypeConstraint::ManagedReference { .. });
                Some((local, Some(object_type.clone()), evidence.clone(), exact))
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized") =>
            {
                Some((local, Self::type_of(&target.ty), evidence.clone(), false))
            }
            // object_new 常落成无类型的 call.unknown；局部若已有声明类型
            // （委托、用户类），.ctor 实参仍按下面那次调用收。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.unknown" | "object_new" | "object.new")
                && arguments.len() <= 1 =>
            {
                Some((local, Self::type_of(&target.ty), evidence.clone(), false))
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(
                display_name.as_ref(),
                "call.unknown" | "object_new" | "object.new"
            ) && arguments.len() <= 1 =>
            {
                Some((local, Self::type_of(&target.ty), evidence.clone(), false))
            }
            _ => None,
        }
    }

    fn result_type(
        local: &TypeConstraint,
        constructed: &TypeKey,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        if matches!(
            local,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
        ) {
            local.clone()
        } else {
            TypeConstraint::ManagedValue {
                ty: constructed.clone(),
                evidence: evidence.clone(),
            }
        }
    }

    fn try_ctor(
        statement: &StructuredStatement,
        aliases: &HashSet<i32>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Vec<SemanticExpression>,
        Option<TypeKey>,
        Arc<[TypeConstraint]>,
    )> {
        let StructuredStatement::Semantic { statement, .. } = statement else {
            return None;
        };
        let call = Self::try_call(statement, aliases)?;
        if !Self::is_ctor(&call) {
            return None;
        }
        let SemanticExpressionKind::Call {
            receiver: call_receiver,
            arguments: call_arguments,
            parameter_types: call_parameter_types,
            ..
        } = &call.kind
        else {
            return None;
        };

        if let Some(receiver) = call_receiver
            && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && aliases.contains(id)
        {
            let type_key = Self::constructed_by(&call).or_else(|| Self::type_of(&receiver.ty));
            return Some((
                receiver.clone(),
                call_arguments.iter().cloned().collect(),
                type_key,
                call_parameter_types.clone(),
            ));
        }

        if call_receiver.is_none()
            && !call_arguments.is_empty()
            && let SemanticExpressionKind::Local { id, .. } = &call_arguments[0].kind
            && aliases.contains(id)
        {
            let first = Arc::new(call_arguments[0].clone());
            let mut parameter_types = call_parameter_types.clone();
            if !parameter_types.is_empty() && parameter_types.len() == call_arguments.len() {
                parameter_types = Arc::from(parameter_types[1..].to_vec());
            }
            let type_key = Self::constructed_by(&call).or_else(|| Self::type_of(&first.ty));
            return Some((
                first,
                call_arguments[1..].to_vec(),
                type_key,
                parameter_types,
            ));
        }

        None
    }

    /// 这次 `.ctor` 造的是哪个类型：调用点的隐藏 MethodInfo 说的那份实例（`SemanticExpression.Call.DeclaringInstance`）。
    /// 共享代码的方法键只到泛型定义 / 共享实例，按它写出来的 `new` 丢了类型实参，和接它的局部、形参都对不上；
    /// 调用没带实例时就是方法键的声明类型。
    fn constructed_by(call: &SemanticExpression) -> Option<TypeKey> {
        if disabled_call_site_instance() {
            match &call.kind {
                SemanticExpressionKind::Call {
                    method: Some(method),
                    ..
                } => Some(method.declaring_type.clone()),
                _ => None,
            }
        } else {
            call.declaring_instance()
        }
    }

    fn try_call(
        statement: &SemanticStatement,
        aliases: &HashSet<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                Some(value.clone())
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if aliases.contains(id))
                    && matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                Some(value.clone())
            }
            _ => None,
        }
    }

    fn try_copy(statement: &StructuredStatement, dest: &mut i32, source: &mut i32) -> bool {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return false;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            return false;
        };
        let value = Self::peel(value);
        let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind else {
            return false;
        };
        *dest = *target_id;
        *source = *source_id;
        *dest != *source
    }

    fn assigns(statement: &StructuredStatement, aliases: &HashSet<i32>) -> bool {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return false;
        };
        aliases.contains(id)
            && (!matches!(value.kind, SemanticExpressionKind::Call { .. }) || !Self::is_ctor(value))
    }

    fn peel(expression: &SemanticExpression) -> &SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "truncate"
                        | "zero_extend"
                        | "sign_extend"
                        | "int_convert"
                        | "uint_convert"
                        | "float_convert"
                        | "cast"
                ) =>
            {
                Self::peel(operand)
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(
                display_name.as_ref(),
                "op_Implicit" | "op_Explicit" | "int_convert" | "float_convert" | "abi.return_cast"
            ) && arguments.len() == 1 =>
            {
                Self::peel(&arguments[0])
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "op_Implicit" | "op_Explicit" | "int_convert" | "uint_convert" | "cast"
            ) && arguments.len() == 1 =>
            {
                Self::peel(&arguments[0])
            }
            _ => expression,
        }
    }

    fn is_ctor(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        let name: &str = match method {
            Some(method) => &method.name,
            None => display_name,
        };
        name.ends_with(".ctor") || name == "ctor" || name == "_ctor"
    }

    fn type_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            _ => None,
        }
    }
}

impl IStructuredResugaringPass for StructuredValueCtorReplayPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body, context.constructor_lookup()))
    }
}
