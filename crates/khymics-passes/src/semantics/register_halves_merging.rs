//! Port of `Khymics.Decompiler/Semantics/RegisterHalvesMerging.cs`.
//!
//! 一颗 8 字节值在寄存器里被拆成两半、汇合之后又拼回去。
//! 掩码互补（HIGH = ~LOW）、每个给 y 赋值的块里 y 的终值恰是 `x & HIGH`（或 x、y 在那块的终值都是 0）、x 只在这些块里赋值、
//! 汇合语句前本块不再改 x 和 y 时，沿任何一条路到汇合点都有 y = x & HIGH，`(x & LOW) | y` 就是 x。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

/// C# `record RegisterHalvesMergingResult(SemanticMethod Method, int Merged)`.
#[derive(Debug)]
pub struct RegisterHalvesMergingResult {
    pub method: SemanticMethod,
    pub merged: i32,
}

struct Halves {
    whole: Arc<SemanticExpression>,
    high: Arc<SemanticExpression>,
    high_mask: u64,
}

struct Site {
    block: i32,
    index: usize,
    value: Arc<SemanticExpression>,
}

pub struct RegisterHalvesMerging;

impl RegisterHalvesMerging {
    pub fn apply(method: SemanticMethod) -> RegisterHalvesMergingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let mut sites: HashMap<i32, Vec<Site>> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                sites.entry(*id).or_default().push(Site {
                    block: block.id,
                    index,
                    value: value.clone(),
                });
            }
        }

        let mut merged = 0i32;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                if !matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "|")
                {
                    continue;
                }
                let Some(halves) = Self::split(value, &definitions) else {
                    continue;
                };
                if !Self::holds(&halves, block, index, &sites) {
                    continue;
                }
                let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                builder[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: halves.whole.clone(),
                    },
                    evidence: statement.evidence.clone(),
                };
                merged += 1;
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

        if merged == 0 {
            RegisterHalvesMergingResult { method, merged: 0 }
        } else {
            RegisterHalvesMergingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                merged,
            }
        }
    }

    /// `(x & LOW) | y`（两边可交换，`x & LOW` 也可以是只赋值一次的局部）。
    fn split(
        or_expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Halves> {
        let SemanticExpressionKind::Binary { left, right, .. } = &or_expression.kind else {
            return None;
        };
        for (masked, other) in [(left, right), (right, left)] {
            if let SemanticExpressionKind::Local { id: high_id, .. } = &other.kind {
                let derefed = SemanticDefinitions::deref(masked, definitions);
                if let Some((value, mask)) = Self::masked(&derefed)
                    && local_id(&value) != Some(*high_id)
                    && mask != 0
                    && mask != u64::MAX
                {
                    return Some(Halves {
                        whole: value,
                        high: other.clone(),
                        high_mask: !mask,
                    });
                }
            }
        }
        None
    }

    fn masked(expression: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, u64)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        if matches!(&left.kind, SemanticExpressionKind::Local { .. })
            && let Some(right_bits) = Self::bits(right)
        {
            return Some((left.clone(), right_bits));
        }
        if matches!(&right.kind, SemanticExpressionKind::Local { .. })
            && let Some(left_bits) = Self::bits(left)
        {
            return Some((right.clone(), left_bits));
        }
        None
    }

    fn bits(expression: &Arc<SemanticExpression>) -> Option<u64> {
        SemanticConstants::try_int64(expression).map(|value| value as u64)
    }

    fn holds(
        halves: &Halves,
        merge: &SemanticBlock,
        merge_index: usize,
        sites: &HashMap<i32, Vec<Site>>,
    ) -> bool {
        let (Some(high_id), Some(whole_id)) = (local_id(&halves.high), local_id(&halves.whole))
        else {
            return false;
        };
        let (Some(high_sites), Some(whole_sites)) = (sites.get(&high_id), sites.get(&whole_id))
        else {
            return false;
        };
        let high_blocks: HashSet<i32> = high_sites.iter().map(|site| site.block).collect();
        if high_blocks.contains(&merge.id)
            || whole_sites
                .iter()
                .any(|site| !high_blocks.contains(&site.block))
        {
            return false;
        }

        for block_id in &high_blocks {
            let last_high = high_sites
                .iter()
                .filter(|site| site.block == *block_id)
                .max_by_key(|site| site.index);
            let last_whole = whole_sites
                .iter()
                .filter(|site| site.block == *block_id)
                .max_by_key(|site| site.index);
            let Some(last_high) = last_high else {
                return false;
            };
            let fine = match Self::masked(&last_high.value) {
                Some((value, mask)) => {
                    local_id(&value) == Some(whole_id)
                        && mask == halves.high_mask
                        && last_whole.is_none_or(|site| site.index < last_high.index)
                }
                None => {
                    Self::bits(&last_high.value) == Some(0)
                        && last_whole.is_some_and(|site| Self::bits(&site.value) == Some(0))
                }
            };
            if !fine {
                return false;
            }
        }

        // 汇合语句之前，汇合块里不再改 x、y。
        merge.statements[..merge_index].iter().all(|statement| {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *id != whole_id && *id != high_id
            } else {
                true
            }
        })
    }
}

fn local_id(expression: &Arc<SemanticExpression>) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}
