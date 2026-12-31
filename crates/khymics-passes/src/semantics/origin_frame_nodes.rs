//! Port of `Khymics.Decompiler/Semantics/OriginFrameNodes.cs`.
//!
//! 语义层的读结点对回机器事实：这颗结点是哪条读指令执行时读的、读的是帧上哪几个字节。
//!
//! NOTE(port): C# 用引用相等认「同一个 MemorySite」；Rust 的 `sites_at` 返回克隆，按
//! (块, 指令地址, 源操作) 认同一处访存（与 origin_scope 的 loaded_form 同法）。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::FxIndexMap as IndexMap;
use khymics_core::evidence::EvidenceSourceKind;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, SsaOperation,
};

use super::semantic_constants::SemanticConstants;
use crate::analysis::origins::frame_contents::FrameContents;
use crate::analysis::origins::linear_form::LinearForm;
use crate::analysis::origins::origin_analysis::{AddressKind, MemorySite, OriginFacts};
use crate::analysis::origins::origin_scope::OriginScope;

pub struct OriginFrameNodes {
    facts: OriginFacts,
    frame: Option<FrameContents<'static>>,
    tokens: IndexMap<i32, SemanticExpression>,
    /// 每颗局部被赋值的次数。
    pub assignments: IndexMap<i32, i32>,
}

impl OriginFrameNodes {
    pub fn new(
        facts: OriginFacts,
        method: &SemanticMethod,
        frame: Option<FrameContents<'static>>,
    ) -> Self {
        let mut assignments: IndexMap<i32, i32> = IndexMap::default();
        let mut tokens: IndexMap<i32, SemanticExpression> = IndexMap::default();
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
            *assignments.entry(*id).or_insert(0) += 1;
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.compound" | "load.unknown"))
            {
                tokens.insert(*id, (**value).clone());
            }
        }
        let token_ids: Vec<i32> = tokens
            .keys()
            .filter(|id| assignments.get(*id).copied().unwrap_or(0) != 1)
            .copied()
            .collect();
        for id in token_ids {
            tokens.shift_remove(&id);
        }
        Self {
            facts,
            frame,
            tokens,
            assignments,
        }
    }

    /// 这颗局部是一次读的令牌（只赋值一次）：那次读的结点。
    pub fn token_of(&self, local: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return None;
        };
        self.tokens.get(id).cloned()
    }

    /// 宿主方法自己的一次帧上的读：给出读指令（位置）和读到的字节范围。
    pub fn read(&self, node: &SemanticExpression) -> Option<(SsaOperation, i64, i64)> {
        match &node.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if name.as_ref() == "load.compound_part" && arguments.len() == 2 => {
                let number = SemanticConstants::try_int64(&arguments[1])?;
                if number < 0 {
                    return None;
                }
                let token = match &arguments[0].kind {
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "load.compound" | "load.unknown") =>
                    {
                        Some(arguments[0].clone())
                    }
                    SemanticExpressionKind::Local { .. } => self.token_of(&arguments[0]),
                    _ => None,
                }?;
                let site = self.site(&token)?;
                if number as usize >= site.values.len() {
                    return None;
                }
                let address = Self::address_of_expr(&token)?;
                if address != site.address {
                    return None;
                }
                Some(self.lane(&site, number as usize))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, access_width, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                let site = self.site(node)?;
                let address = Self::address_of_expr(node)?;
                let low = self.start_of_site(&site)?;
                let start = self.start_of_address(&address, &site, low)?;
                // 结点没记宽度时只认「就是那条指令的那一次读」（地址相同、读出一颗值）。
                let width = if *access_width > 0 {
                    i64::from(*access_width)
                } else if address == site.address && site.values.len() == 1 {
                    i64::from(site.size)
                } else {
                    0
                };
                if width <= 0 || start < low || start + width > low + i64::from(site.size) {
                    return None;
                }
                // 成对读：结点得落在其中一路之内，横跨两路的是「那一对」。
                let lane_width = i64::from(site.size) / site.values.len() as i64;
                if site.values.len() == 1
                    || (start - low) / lane_width == (start + width - 1 - low) / lane_width
                {
                    Some((site.operation.clone(), start, start + width))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 令牌局部直接赋给一颗寄存器局部（`x8 = 令牌`），那颗局部正好是那次读的第 0 个输出：第 0 路。
    pub fn first_lane(
        &self,
        target: &SemanticExpression,
        source: &SemanticExpression,
    ) -> Option<(SsaOperation, i64, i64)> {
        let token = self.token_of(source)?;
        let site = self.site(&token)?;
        if site.values.len() <= 1 {
            return None;
        }
        let address = Self::address_of_expr(&token)?;
        if address != site.address {
            return None;
        }
        let (_, output) = OriginScope::try_value(target)?;
        if site.values.first().copied() != Some(output) {
            return None;
        }
        Some(self.lane(&site, 0))
    }

    fn lane(&self, site: &MemorySite, lane: usize) -> (SsaOperation, i64, i64) {
        let width = i64::from(site.size) / site.values.len() as i64;
        let start = self.start_of_site(site).expect("site on frame") + lane as i64 * width;
        (site.operation.clone(), start, start + width)
    }

    /// 这处访存落在帧上的起点：地址字面上是帧地址，或经必然等于某个帧地址的指针。
    fn start_of_site(&self, site: &MemorySite) -> Option<i64> {
        let classified = self.facts.classify(&site.address);
        if classified.kind == AddressKind::Frame {
            return Some(classified.offset);
        }
        if let Some(frame) = &self.frame
            && frame.is_usable
            && frame.is_through_pointer(&site.operation)
            && let Some(access) = frame.access_of(&site.operation)
            && let Some(first) = access.first()
        {
            return Some(first.0);
        }
        None
    }

    fn start_of_address(
        &self,
        address: &LinearForm,
        site: &MemorySite,
        site_start: i64,
    ) -> Option<i64> {
        let classified = self.facts.classify(address);
        if classified.kind == AddressKind::Frame {
            return Some(classified.offset);
        }
        if address.width() == site.address.width() {
            let delta_form = address.minus(&site.address);
            if delta_form.is_constant() {
                return Some(site_start + delta_form.constant());
            }
        }
        None
    }

    /// 读结点的证据对上的那处帧上的读：指令地址上正好一处读访存、落在帧上、每路等宽。
    fn site(&self, load: &SemanticExpression) -> Option<MemorySite> {
        let found = unique_site(&self.facts, &load.evidence, false)?;
        if found.size > 0
            && !found.values.is_empty()
            && found.size % found.values.len() as i32 == 0
            && self.start_of_site(&found).is_some()
        {
            Some(found)
        } else {
            None
        }
    }

    /// 一句帧上的写（`store.*`）落在哪几个字节上。
    pub fn stored_range(facts: &OriginFacts, statement: &SemanticStatement) -> Option<(i64, i64)> {
        if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            return None;
        }
        let found = unique_site(facts, &statement.evidence, true)?;
        if found.size > 0 {
            let classified = facts.classify(&found.address);
            if classified.kind == AddressKind::Frame {
                return Some((classified.offset, classified.offset + i64::from(found.size)));
            }
        }
        None
    }

    /// 一句帧上的写（`store.*`）对上的那条存储指令。
    pub fn store_operation(
        facts: &OriginFacts,
        statement: &SemanticStatement,
    ) -> Option<SsaOperation> {
        if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            return None;
        }
        unique_site(facts, &statement.evidence, true).map(|site| site.operation)
    }

    /// 语义方法里还按「经指针」的写法留着的读对上的读指令。
    pub fn pointer_form_reads(
        facts: &OriginFacts,
        method: &SemanticMethod,
    ) -> HashSet<crate::analysis::specialization::runtime_specializer::OperationMatchKey> {
        // NOTE(port): C# 返回 HashSet<SsaOperation>（引用相等）；Rust 返回 operation_match_key 集。
        let mut result = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                    let is_candidate = match &expression.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if matches!(name.as_ref(), "load.unknown" | "load.compound") =>
                        {
                            match Self::address_of_expr(expression) {
                                Some(address)
                                    if facts.classify(&address).kind == AddressKind::Frame =>
                                {
                                    return;
                                }
                                _ => true,
                            }
                        }
                        SemanticExpressionKind::Field {
                            is_static: false, ..
                        } => true,
                        _ => return,
                    };
                    if !is_candidate {
                        return;
                    }
                    for item in expression.evidence.items() {
                        if item.source_kind != EvidenceSourceKind::Instruction {
                            continue;
                        }
                        let Some(at) = item.address_start else {
                            continue;
                        };
                        for site in facts.sites_at(at) {
                            if !site.is_store
                                && facts.classify(&site.address).kind != AddressKind::Frame
                            {
                                result.insert(
                                    crate::analysis::specialization::runtime_specializer::operation_match_key(
                                        &site.operation,
                                    ),
                                );
                            }
                        }
                    }
                });
            }
        }
        result
    }

    /// 读结点的地址线性形：`(基址[, 常数位移])`。
    pub fn address(&self, load: &SemanticExpression) -> Option<LinearForm> {
        Self::address_of_expr(load)
    }

    pub fn address_of_expr(load: &SemanticExpression) -> Option<LinearForm> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        if arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let mut form = OriginScope::form_of(&arguments[0])?;
        if arguments.len() == 2 {
            let displacement = SemanticConstants::try_int64(&arguments[1])?;
            form = form.offset(displacement);
        }
        Some(form)
    }
}

fn same_site(left: &MemorySite, right: &MemorySite) -> bool {
    left.block == right.block
        && left.operation.address == right.operation.address
        && left.operation.source_operation == right.operation.source_operation
}

/// 证据里的指令地址上正好一处（读/写）访存点；多于一处为空。
fn unique_site(
    facts: &OriginFacts,
    evidence: &khymics_core::evidence::EvidenceSet,
    store: bool,
) -> Option<MemorySite> {
    let mut found: Option<MemorySite> = None;
    for item in evidence.items() {
        if item.source_kind != EvidenceSourceKind::Instruction {
            continue;
        }
        let Some(address) = item.address_start else {
            continue;
        };
        for site in facts.sites_at(address) {
            if site.is_store != store {
                continue;
            }
            if let Some(existing) = &found
                && !same_site(existing, &site)
            {
                return None;
            }
            found = Some(site);
        }
    }
    found
}

#[allow(dead_code)]
fn _arc_marker(_: &Arc<SemanticExpression>) {}
