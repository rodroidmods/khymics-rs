//! Port of `Khymics.Decompiler/Semantics/LaneSplatConstruction.cs`.
//!
//! 向量寄存器整颗装着同一个标量（`fmov v0.2s, #1.0` / `movi` / `dup v0.4s, w8`，降层记成 `arm64.lane_splat(s)`，
//! 结果宽度记下几条 lane：64 位两条、128 位四条）。局部是 n 个单精度分量的同构聚合（按 ABI 分类，不看类型名）时，
//! 按 lane 写成构造：前几个分量是那个标量，其余是 0。标量是整数位型的常量时按 IEEE 单精度还原。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

use super::hfa_value_packing::HfaValuePacking;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::AbiLayoutClassifier;

pub struct LaneSplatConstruction;

impl LaneSplatConstruction {
    pub fn apply(method: SemanticMethod, abi: Option<&dyn AbiLayoutClassifier>) -> SemanticMethod {
        let Some(abi) = abi else {
            return method;
        };
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, khymics_core::ir::SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign {
                    target,
                    value: assigned,
                } = &statement.kind
                else {
                    continue;
                };
                let TypeConstraint::ManagedValue { ty: aggregate, .. } = &target.ty else {
                    continue;
                };
                if !matches!(
                    &target.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                ) {
                    continue;
                }
                // 值也可以是只赋值一次、定义就是这次广播的局部（`v0 = lane_splat(60f); this.m_cameraClampValue = v0`）。
                let effective = if let SemanticExpressionKind::Local { id, .. } = &assigned.kind {
                    definitions
                        .get(id)
                        .cloned()
                        .unwrap_or_else(|| assigned.clone())
                } else {
                    assigned.clone()
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &effective.kind
                else {
                    continue;
                };
                let splat_evidence = effective.evidence.clone();
                if name.as_ref() != "arm64.lane_splat"
                    || arguments.len() != 1
                    || !matches!(
                        &effective.ty,
                        TypeConstraint::Float {
                            width: 64 | 128,
                            ..
                        }
                    )
                {
                    continue;
                }
                let count = HfaValuePacking::homogeneous_count(&target.ty, Some(abi));
                if count <= 1 {
                    continue;
                }
                if abi.classify(&target.ty).homogeneous_element_kind
                    != Some(Aapcs64TypeKind::Float32)
                {
                    continue;
                }
                let Some(lane) = Self::lane(&arguments[0], &splat_evidence) else {
                    continue;
                };
                let width_bits = match &effective.ty {
                    TypeConstraint::Float { width, .. } => *width,
                    _ => unreachable!(),
                };
                let lanes = width_bits / 32;
                let zero = SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::F32(0.0),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Float {
                        width: 32,
                        evidence: splat_evidence.clone(),
                    },
                    evidence: splat_evidence.clone(),
                };
                let components: Vec<SemanticExpression> = (0..count)
                    .map(|component| {
                        if component < lanes {
                            (*lane).clone()
                        } else {
                            zero.clone()
                        }
                    })
                    .collect();
                let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                builder[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::NewObject {
                                object_type: aggregate.clone(),
                                arguments: Arc::from(components),
                                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                                members: Arc::from(Vec::new()),
                                collection_items: Arc::from(Vec::new()),
                            },
                            ty: target.ty.clone(),
                            evidence: splat_evidence.clone(),
                        }),
                    },
                    evidence: statement.evidence.clone(),
                };
            }
            if let Some(statements) = statements {
                rewritten.insert(
                    block.id,
                    khymics_core::ir::SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// 每条 lane 上的那个单精度值：浮点式子原样用；整数常量是位型（`movi` 的立即数、literal pool 的那四个字节）。
    fn lane(
        scalar: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::Constant {
            value: ConstValue::F32(_),
            ..
        } = &scalar.kind
        {
            return Some(Arc::new(scalar.clone()));
        }
        if matches!(&scalar.kind, SemanticExpressionKind::Constant { .. })
            && let Some(bits) = SemanticConstants::try_int64(scalar)
            && bits >= i32::MIN as i64
            && bits <= u32::MAX as i64
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F32(f32::from_bits(bits as i32 as u32)),
                    written_to_register: false,
                },
                ty: TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            }));
        }
        if matches!(&scalar.ty, TypeConstraint::Float { width: 32, .. }) {
            return Some(Arc::new(scalar.clone()));
        }
        None
    }
}
