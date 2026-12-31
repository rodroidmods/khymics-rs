//! Port of `Khymics.Decompiler/Structuring/StructuredDefaultCaseSplitPass.cs` (136 lines):
//! switch 的 default 节开头又按选择子与一个常量比了一次时拆出一个 case。
//!
//! clang 把稀疏 switch 拆成跳转表加比较，表外的值留到 default 里逐个比
//! （sa RagdollBuilder 内联的 Vector3 下标 `case 0: … case 2: … default: if (i != 1) throw …; 其余`，
//! g3 GameObjectVisibility.Reset 的 `default: if (filter != LevelTNT) return; 其余`）。
//! `if (x != c) { D } 其余` 里 D 不会落到下一句（return / throw / break 出 switch / continue / goto）时，「其余」只在 x == c 时执行：
//! 就是 `case c: 其余`、`default: D`。一般地，x == c 那一侧（!= 的 else、== 的 then）成为 case 体，另一侧成为 default 体；
//! if 后面还有语句时，它们接到能落下去的那一侧后面；两侧都能落下去时只抄短尾巴（几句简单语句）进两侧，长的不拆。
//! c 必须是常量、不在已有标签里；选择子要能重读（纯的读，比较里那次与 switch 那次是同一个值）；default 里有标签的不动（别处的 goto 还要跳进来）。
//! 反复做到 default 开头不再比选择子（HindiFixer 的三层 `!=` 链）。只看 AST 与 C# 语义，跟脚本、Unity 版本无关。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind};

use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::FlowEquivalence;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_equality::StructuredEquality as StructuredEqualityLocal;
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredDefaultCaseSplitPass : IStructuredResugaringPass`。
pub struct StructuredDefaultCaseSplitPass;

/// 一个 switch 最多拆出的 case 数：每拆一个重看一次 default 开头。
const MAX_SPLITS: i32 = 64;

/// 两侧都能落到 if 后面的语句时，最多抄几句简单语句进两侧（再长就留着不拆）。
const MAX_COPIED_TAIL: usize = 4;

impl IStructuredResugaringPass for StructuredDefaultCaseSplitPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::block(&body))
    }
}

impl StructuredDefaultCaseSplitPass {
    fn block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        StructuredStatement::Block {
            statements: Arc::from(statements.iter().map(Self::statement).collect::<Vec<_>>()),
            evidence: evidence.clone(),
        }
    }

    fn statement(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::block(body)),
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
                body: Box::new(Self::block(body)),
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
                body: Box::new(Self::block(body)),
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
                body: Box::new(Self::block(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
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
                body: Box::new(Self::block(body)),
                handler: Box::new(Self::block(handler)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => Self::split(StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::block(body)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::block(default)),
                evidence: evidence.clone(),
            }),
            _ => statement.clone(),
        }
    }

    fn split(selection: StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Switch {
            selector, cases, ..
        } = &selection
        else {
            return selection;
        };
        // default 与别的标签同节时 default 不单独成节；选择子不纯时 default 里那次比较是另一次求值。
        if cases.iter().any(|item| {
            matches!(
                item,
                StructuredStatement::SwitchCase {
                    includes_default: true,
                    ..
                }
            )
        }) || !FlowEquivalence::is_pure(selector)
        {
            return selection;
        }
        let mut selection = selection;
        for _split in 0..MAX_SPLITS {
            match Self::peel(&selection) {
                Some(next) => selection = next,
                None => break,
            }
        }

        selection
    }

    fn peel(selection: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } = selection
        else {
            return None;
        };
        let statements = statements_of(default);
        if statements.is_empty() {
            return None;
        }
        let StructuredStatement::If {
            condition: test,
            then,
            otherwise,
            evidence: conditional_evidence,
        } = &statements[0]
        else {
            return None;
        };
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
        let matched = Self::tested(left, right, selector)?;
        let value = SemanticConstants::try_int64(&matched)?;
        if cases.iter().any(|item| {
            let StructuredStatement::SwitchCase { matches, .. } = item else {
                return false;
            };
            matches.iter().any(|label| {
                SemanticConstants::try_int64(label).is_some_and(|taken| taken == value)
            })
        }) || StructuredLabels::contains_label(default)
        {
            return None;
        }

        let empty = StructuredStatementFactory::block(Vec::<StructuredStatement>::new());
        let (equal, other) = if operator.as_ref() == "==" {
            (
                (**then).clone(),
                otherwise.as_ref().map(|b| (**b).clone()).unwrap_or(empty),
            )
        } else {
            (
                otherwise.as_ref().map(|b| (**b).clone()).unwrap_or(empty),
                (**then).clone(),
            )
        };
        let tail: Vec<StructuredStatement> = statements[1..].to_vec();
        let (matched_body, fallback) = if tail.is_empty() {
            (equal, other)
        } else if !StructuredContinuation::can_complete_normally(&other) {
            let mut body = statements_of(&equal).to_vec();
            body.extend(tail.iter().cloned());
            (StructuredStatementFactory::block(body), other)
        } else if !StructuredContinuation::can_complete_normally(&equal) {
            let mut body = statements_of(&other).to_vec();
            body.extend(tail.iter().cloned());
            (equal, StructuredStatementFactory::block(body))
        } else if tail.len() <= MAX_COPIED_TAIL
            && tail.iter().all(|statement| {
                matches!(
                    statement,
                    StructuredStatement::Semantic { .. }
                        | StructuredStatement::Break { .. }
                        | StructuredStatement::Continue { .. }
                )
            })
        {
            // 两侧都落到同一段短尾巴（HindiFixer 的 `character2 = array[num]; flag3 = true; break;`）：各抄一份，每条路照样只执行一次。
            let mut matched_body = statements_of(&equal).to_vec();
            matched_body.extend(tail.iter().cloned());
            let mut fallback_body = statements_of(&other).to_vec();
            fallback_body.extend(tail.iter().cloned());
            (
                StructuredStatementFactory::block(matched_body),
                StructuredStatementFactory::block(fallback_body),
            )
        } else {
            return None;
        };

        let mut new_cases: Vec<StructuredStatement> = cases.to_vec();
        new_cases.push(StructuredStatement::SwitchCase {
            matches: Arc::from(vec![(*matched).clone()]),
            body: Box::new(Self::terminated(&matched_body)),
            evidence: conditional_evidence.clone(),
            includes_default: false,
        });
        Some(StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(new_cases),
            default: Box::new(Self::terminated(&fallback)),
            evidence: evidence.clone(),
        })
    }

    /// 比较的一侧是选择子、另一侧是常量时的那个常量。
    fn tested(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        selector: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        if StructuredEqualityLocal::same(Some(left), Some(selector))
            && SemanticConstants::try_int64(right).is_some()
        {
            return Some(right.clone());
        }
        if StructuredEqualityLocal::same(Some(right), Some(selector))
            && SemanticConstants::try_int64(left).is_some()
        {
            return Some(left.clone());
        }
        None
    }

    /// switch 节不能落到下一节：体能落下去时末尾补 break（原来那个 if 之后的语句里本就有，挪过来的一侧可能没有）。
    /// 空体也补：空的 case 节在 C# 里和下一节的标签叠成同一节（`case c: default:`），x == c 就会执行 default。
    fn terminated(body: &StructuredStatement) -> StructuredStatement {
        if StructuredContinuation::can_complete_normally(body) {
            let mut statements = statements_of(body).to_vec();
            statements.push(StructuredStatement::Break {
                evidence: body.evidence().clone(),
            });
            StructuredStatementFactory::block(statements)
        } else {
            body.clone()
        }
    }
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}
