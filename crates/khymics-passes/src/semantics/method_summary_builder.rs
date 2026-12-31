//! Port of `Khymics.Decompiler/Semantics/MethodSummaryBuilder.cs`（中心文件）。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::{EvidenceConfidence, EvidenceSet};
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind,
};

use super::method_summary::{
    MethodSummary, OrderedMethodEffect, SummaryAllocationEffect, SummaryCallEffect,
    SummaryMemoryEffect, SummaryParameter, SummaryParameterUse, SummaryThrowEffect, SummaryValue,
};

pub struct MethodSummaryBuilder {
    require_fact_evidence: bool,
}

impl Default for MethodSummaryBuilder {
    fn default() -> Self {
        Self::new(true)
    }
}

impl MethodSummaryBuilder {
    pub fn new(require_fact_evidence: bool) -> Self {
        Self {
            require_fact_evidence,
        }
    }

    pub fn build(&self, method: &SemanticMethod) -> MethodSummary {
        SummaryBuildSession::new(method, self.require_fact_evidence).build()
    }
}

/// C# `internal sealed partial class SummaryBuildSession` 的中心状态；
/// 其余 partial 文件是本类型的附加 `impl` 块（见 sibling 模块）。
pub struct SummaryBuildSession<'a> {
    pub(crate) method: &'a SemanticMethod,
    pub(crate) require_fact_evidence: bool,
    pub(crate) parameter_uses: IndexMap<i32, SummaryParameterUse>,
    pub(crate) local_origins: IndexMap<i32, SummaryValue>,
    pub(crate) returns: Vec<SummaryValue>,
    pub(crate) reads: Vec<SummaryMemoryEffect>,
    pub(crate) writes: Vec<SummaryMemoryEffect>,
    pub(crate) allocations: Vec<SummaryAllocationEffect>,
    pub(crate) throws: Vec<SummaryThrowEffect>,
    pub(crate) calls: Vec<SummaryCallEffect>,
    pub(crate) ordered: Vec<OrderedMethodEffect>,
    pub(crate) evidence: EvidenceSet,
    pub(crate) exact: bool,
    pub(crate) order: i32,
}

impl<'a> SummaryBuildSession<'a> {
    pub fn new(method: &'a SemanticMethod, require_fact_evidence: bool) -> Self {
        let mut parameter_uses: IndexMap<i32, SummaryParameterUse> = IndexMap::new();
        for parameter in method.parameters.iter() {
            if let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind {
                parameter_uses.insert(*index, SummaryParameterUse::NONE);
            }
        }
        Self {
            method,
            require_fact_evidence,
            parameter_uses,
            local_origins: IndexMap::new(),
            returns: Vec::new(),
            reads: Vec::new(),
            writes: Vec::new(),
            allocations: Vec::new(),
            throws: Vec::new(),
            calls: Vec::new(),
            ordered: Vec::new(),
            evidence: EvidenceSet::empty(),
            exact: method.blocks.len() == 1,
            order: 0,
        }
    }

    pub fn build(mut self) -> MethodSummary {
        let mut blocks: Vec<_> = self.method.blocks.iter().collect();
        blocks.sort_by_key(|block| block.id);
        for block in blocks {
            for statement in block.statements.iter() {
                self.visit_statement(statement);
            }
        }

        let parameters: Vec<SummaryParameter> = self
            .method
            .parameters
            .iter()
            .filter_map(|parameter| {
                let SemanticExpressionKind::Parameter { index, name } = &parameter.kind else {
                    return None;
                };
                Some(SummaryParameter {
                    index: *index,
                    name: name.clone(),
                    ty: parameter.ty.clone(),
                    uses: self
                        .parameter_uses
                        .get(index)
                        .copied()
                        .unwrap_or(SummaryParameterUse::NONE),
                })
            })
            .collect();
        MethodSummary::new(
            self.method.method.clone(),
            parameters,
            std::mem::take(&mut self.returns),
            std::mem::take(&mut self.reads),
            std::mem::take(&mut self.writes),
            std::mem::take(&mut self.allocations),
            std::mem::take(&mut self.throws),
            std::mem::take(&mut self.calls),
            std::mem::take(&mut self.ordered),
            self.exact,
            self.evidence.clone(),
            Some(self.method.is_static),
            Some(self.method.return_type.clone()),
        )
    }

    pub(crate) fn visit_statement(&mut self, statement: &SemanticStatement) {
        self.observe(&statement.evidence);
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                self.visit_assignment(target, value);
            }
            SemanticStatementKind::Expression { value } => {
                self.visit_expression(value);
            }
            SemanticStatementKind::Return { value } => {
                self.visit_return(value.as_deref());
            }
            SemanticStatementKind::Throw { value, .. } => {
                self.visit_expression(value);
                let throw_type = Self::type_from(&value.ty);
                let described = self.describe_value(value);
                self.add_throw(throw_type, "throw", Some(described));
                self.mark_parameters(value, SummaryParameterUse::ESCAPES);
            }
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } => {
                for argument in arguments.iter() {
                    self.visit_expression(argument);
                    self.mark_parameters(argument, SummaryParameterUse::ESCAPES);
                }
                let label = format!("store:{name}");
                self.add_unknown(&label);
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                self.visit_expression(condition);
                self.exact = false;
            }
            SemanticStatementKind::Branch { .. } => {
                self.exact = false;
            }
            SemanticStatementKind::IndirectBranch { target } => {
                self.visit_expression(target);
                self.add_unknown("control:indirect");
                self.exact = false;
            }
            SemanticStatementKind::MemoryFence { .. } => {
                self.exact = false;
            }
        }
    }

    fn visit_assignment(&mut self, target: &SemanticExpression, value: &SemanticExpression) {
        self.observe(&target.evidence);
        self.visit_lvalue_prelude(target);
        self.visit_expression(value);
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => {
                let origin = self.describe_value(value);
                self.local_origins.insert(*id, origin);
            }
            SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => {
                let index = *index;
                self.mark_parameter(index, SummaryParameterUse::WRITTEN);
            }
            SemanticExpressionKind::Field { .. } => {
                let location = self.location_for_field(target);
                let described = self.describe_value(value);
                self.add_write(location, Some(described));
                self.mark_parameters(value, SummaryParameterUse::ESCAPES);
            }
            SemanticExpressionKind::ArrayElement { .. } => {
                let location = self.location_for_array(target);
                let described = self.describe_value(value);
                self.add_write(location, Some(described));
                self.mark_parameters(value, SummaryParameterUse::ESCAPES);
            }
            SemanticExpressionKind::Unknown { .. }
            | SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                self.add_unknown("assign-target");
            }
            _ => {}
        }
    }

    fn visit_lvalue_prelude(&mut self, target: &SemanticExpression) {
        match &target.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let receiver = receiver.clone();
                self.visit_expression(&receiver);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let (array, index, second) = (array.clone(), index.clone(), second.clone());
                self.visit_expression(&array);
                self.visit_expression(&index);
                if let Some(trailing) = &second {
                    self.visit_expression(trailing);
                }
            }
            SemanticExpressionKind::Unknown { .. }
            | SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                self.visit_expression(target);
            }
            _ => {}
        }
    }

    fn visit_return(&mut self, value: Option<&SemanticExpression>) {
        let Some(value) = value else {
            return;
        };
        let value_arc = Arc::new(value.clone());
        self.visit_expression(&value_arc);
        let return_value = self.describe_value(&value_arc);
        if return_value.kind == super::method_summary::SummaryValueKind::Unknown {
            self.exact = false;
        }
        let escapes = SummaryParameterUse::RETURNED | SummaryParameterUse::ESCAPES;
        self.mark_parameters(&value_arc, escapes);
        self.returns.push(return_value);
    }

    pub(crate) fn observe(&mut self, evidence: &EvidenceSet) {
        self.evidence = self.evidence.union(evidence);
        if self.require_fact_evidence && evidence.confidence() != EvidenceConfidence::Fact {
            self.exact = false;
        }
    }
}
