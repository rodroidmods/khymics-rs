//! Port of `Khymics.Decompiler/Semantics/RegisterLanes.cs`.
//!
//! 9–16 字节的非 HFA 值类型按 AAPCS64 用两个 8 字节通用寄存器（`x0`/`x1`）
//! 传递。这里的 lane 是 8 字节的寄存器字，与 HFA 的 `load.compound_part`
//! （4 字节 float lane）刻意分开命名——那套折叠按 float 步长算偏移，混用会把
//! 第 1 个寄存器字当成偏移 4 的字段。libil2cpp 2020–6000 生成的值类型都走这套 ABI。
//!
//! `FactDbSemanticAdapters.IsBareTypeParameter` (F8) is inlined with a NOTE
//! at its single use site; `is_primitive_value_type` comes from
//! `semantic_resolvers`.
//!
//! NOTE(port): `keep_*` take `Arc<dyn IInstanceFieldLookup>` (not
//! `Option<&dyn …>`) because F1's `AccessPathResolver::new` consumes an
//! `Arc`; callers with a borrowed lookup must wrap it.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_resolver::AccessPathResolver;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, is_primitive_value_type};

pub const LOAD: &str = "load.register_lane";
pub const INSERT: &str = "insert.register_lane";
pub const LANE_BYTES: i32 = 8;

pub struct RegisterLanes;

impl RegisterLanes {
    pub fn load_lane(
        aggregate: &Arc<SemanticExpression>,
        lane: i32,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(LOAD),
                arguments: Arc::from(vec![
                    (**aggregate).clone(),
                    Self::lane_index(lane, evidence),
                ]),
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
            ty: TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Unknown,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: evidence.clone(),
        })
    }

    pub fn insert_lane(
        aggregate: &Arc<SemanticExpression>,
        lane: i32,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(INSERT),
                arguments: Arc::from(vec![
                    (**aggregate).clone(),
                    Self::lane_index(lane, evidence),
                    value.clone(),
                ]),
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
            ty: aggregate.ty.clone(),
            evidence: evidence.clone(),
        })
    }

    /// `load.register_lane(V, k)`：返回 V 与 k。
    pub fn try_load_lane(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != LOAD || arguments.len() != 2 {
            return None;
        }
        let value = SemanticConstants::try_int64(&arguments[1])?;
        if !(0..=1).contains(&value) {
            return None;
        }
        Some((Arc::new(arguments[0].clone()), value as i32))
    }

    /// 运行时 helper 的对象实参（IsInst / Castclass / UnBox / UnBox_Any 的第一个实参是 `Il2CppObject*`）是一枚寄存器字。
    /// 交进来的若是一颗非基元值类型的值，那是提升把装着它的寄存器记成了整颗值（x0:x1 返回的 9–16 字节结构体，结果局部代表整颗、
    /// 第二格另记成 lane 1）：寄存器里只有它的 [0, 8)。Newtonsoft DictionaryWrapper.CopyTo 的 `(TKey)entry.Key`：`e.Entry` 经 x0:x1
    /// 返回，castclass / UnBox_Any 收的是 x0，以前写成 `(T)entry`。装箱另有 `Unary("box")`，值类型的值本身不会直接当对象交给 helper。
    /// 这一格是哪个字段由 lane 读的折叠按布局定（首字段是引用时就是它）。
    pub fn object_word(
        argument: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let TypeConstraint::ManagedValue { ty, .. } = &argument.ty else {
            return argument.clone();
        };
        if is_primitive_value_type(ty)
            // NOTE(port): FactDbSemanticAdapters.IsBareTypeParameter (F8,
            // FactDbSemanticAdapters.GenericConstraints.cs:34) inlined:
            // key with only a name (no assembly/namespace/args, no '.'/'`').
            || Self::is_bare_type_parameter(ty)
            || ty.name.starts_with("__Il2CppFullyShared")
        {
            return argument.clone();
        }
        let mut word = (*Self::load_lane(argument, 0, evidence)).clone();
        word.ty = TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
            evidence: evidence.clone(),
        };
        Arc::new(word)
    }

    fn is_bare_type_parameter(key: &TypeKey) -> bool {
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && key.generic_arguments.is_empty()
            && !key.name.is_empty()
            && !key.name.contains('.')
            && !key.name.contains('`')
    }

    fn lane_index(lane: i32, evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(lane as i64),
                written_to_register: false,
            },
            ty: TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: evidence.clone(),
        }
    }

    /// 只做「读走一整个寄存器字 / 开头几条 lane 的读还是那颗值」这一步：
    /// 成对写认整颗（`RegisterLaneStoreFolding`）要先看得见两格各是哪颗值的第几格。
    pub fn keep_register_word_reads(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> SemanticMethod {
        match lookup {
            None => method,
            Some(lookup) => Self::keep_lane_prefix_reads(method, lookup).0,
        }
    }

    /// C# takes `ref int folded`; Rust returns `(SemanticMethod, i32)`.
    pub fn keep_lane_prefix_reads(
        method: SemanticMethod,
        lookup: Arc<dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        let mut folded = 0i32;
        let mut paths = AccessPathResolver::new(
            Arc::clone(&lookup),
            Some(method.method.declaring_type.clone()),
        );
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let replacement = Self::keep_lane_prefix_statement(
                    statement,
                    &mut paths,
                    &*lookup,
                    &method.method.declaring_type,
                );
                if let Some(new_statement) = replacement {
                    let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                    builder[index] = new_statement;
                    folded += 1;
                }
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
        if rewritten.is_empty() {
            (method, folded)
        } else {
            (
                SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            )
        }
    }

    fn keep_lane_prefix_statement(
        statement: &SemanticStatement,
        paths: &mut AccessPathResolver,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: wanted, .. } = &target.ty else {
            return Self::register_word_read(statement, paths, lookup, context);
        };
        let whole_prefix = (|| -> Option<Arc<SemanticExpression>> {
            if name.as_ref() != "load.unknown" || *access_width <= 0 || arguments.is_empty() {
                return None;
            }
            if !matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. }) {
                return None;
            }
            let TypeConstraint::ManagedValue { ty: held, .. } = &arguments[0].ty else {
                return None;
            };
            if !(arguments.len() == 1
                || (arguments.len() >= 2
                    && SemanticConstants::try_int64(&arguments[1]).is_some_and(|at| at == 0)))
            {
                return None;
            }
            if !TypeKey::same_definition(wanted, held) {
                return None;
            }
            if paths.pieces_in_span(held, 0, *access_width, 0)?.len() < 2 {
                return None;
            }
            Some(Arc::new(arguments[0].clone()))
        })();
        match whole_prefix {
            Some(whole) => Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: whole,
                },
                evidence: statement.evidence.clone(),
            }),
            None => Self::register_word_read(statement, paths, lookup, context),
        }
    }

    fn register_word_read(
        statement: &SemanticStatement,
        paths: &mut AccessPathResolver,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Local {
            preferred_name: target_name,
            ..
        } = &target.kind
        else {
            return None;
        };
        if matches!(&target.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
        else {
            return None;
        };
        let load_evidence = value.evidence.clone();
        if !matches!(name.as_ref(), "load.unknown" | "load.compound_part")
            || matches!(&value.ty, TypeConstraint::Float { .. })
            || arguments.is_empty()
            || arguments.len() > 2
        {
            return None;
        }
        if !matches!(
            &arguments[0].kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: held, .. } = &arguments[0].ty else {
            return None;
        };
        let whole = Arc::new(arguments[0].clone());
        if !Self::is_general_register_name(target_name.as_deref()) {
            return None;
        }
        if let TypeConstraint::ManagedValue { ty: wanted, .. } = &target.ty
            && !TypeKey::same_definition(wanted, held)
        {
            return None;
        }
        let mut at: i64 = 0;
        if name.as_ref() == "load.compound_part" {
            if arguments.len() != 2 || !matches!(access_width, 0 | 8) {
                return None;
            }
            let lane =
                SemanticConstants::try_int64(&arguments[1]).filter(|l| matches!(l, 0 | 1))?;
            at = lane * LANE_BYTES as i64;
        } else {
            if *access_width != LANE_BYTES {
                return None;
            }
            if arguments.len() == 2 {
                at = SemanticConstants::try_int64(&arguments[1])?;
            }
        }
        if !matches!(at, 0 | 8) {
            return None;
        }
        let size = lookup.unboxed_instance_size(held, Some(context))?;
        if size <= LANE_BYTES || size > 2 * LANE_BYTES || at >= size as i64 {
            return None;
        }
        let width = (LANE_BYTES as i64).min(size as i64 - at) as i32;
        if paths.pieces_in_span(held, at, width, 0)?.len() < 2 {
            return None;
        }
        if at != 0 && matches!(&target.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: if at == 0 {
                    whole
                } else {
                    Self::load_lane(&whole, 1, &load_evidence)
                },
            },
            evidence: statement.evidence.clone(),
        })
    }

    fn is_general_register_name(name: Option<&str>) -> bool {
        let Some(name) = name else {
            return false;
        };
        let bytes = name.as_bytes();
        bytes.len() >= 2
            && matches!(bytes[0], b'x' | b'w')
            && bytes[1..].iter().all(|b| b.is_ascii_digit())
    }
}
