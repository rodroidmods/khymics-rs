//! Port of `Khymics.Decompiler/Structuring/StructuredRedundantCasePass.cs` (186 lines):
//! 去掉 switch 里 jump table 的空号标签——表里没用到的值与越界值跳到同一块，结构化把它们写成一组独立的 case，
//! 体是 default 那块的又一份翻译。匹配它们与落到 default 执行同一段代码：
//! - 和 default 同一节的标签（`case (FadeType)4: default: return;`，g3 RFReset.ResetFade）；
//! - 体与 default 体逐句相同的 case（sa Vehicle.GetLight 的 `case (VehicleLight)5: … return null; … default: return null;`）；
//! - 没有 default（未匹配就落到 switch 后面）时体只有 `break` 的 case。
//!
//! 只去掉没有成员名的值：枚举选择子上有名字的成员是源码写出来的 case（g3 IAPSystem 的 `case IAPTypes.rewarddouble:` 与 default 同体也留着）；
//! 不是枚举的选择子没有名字可依，同体的 case 都按空号处理。跟 Unity / metadata 版本无关。
//! 只搬动标签、不靠值推理，改写之后由结构化的控制流核对把关（default 与别的标签同节时曾误删只 break 的 case）。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, TypeConstraint};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_equality::StructuredEquality as StructuredEqualityLocal;
use super::structured_labels::StructuredLabels;
use super::structuring_options::{
    IControlFlowRewrite, IEnumMemberNamer, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredRedundantCasePass : IControlFlowRewrite`。
pub struct StructuredRedundantCasePass;

impl IStructuredResugaringPass for StructuredRedundantCasePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let rewriter = Rewriter {
            enums: context.enums.clone(),
        };
        Box::new(rewriter.block(&body))
    }
}

impl IControlFlowRewrite for StructuredRedundantCasePass {}

/// C# 私有 `Rewriter(IEnumMemberNamer? enums)`。
struct Rewriter {
    enums: Option<Arc<dyn IEnumMemberNamer>>,
}

impl Rewriter {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        StructuredStatement::Block {
            statements: Arc::from(
                statements
                    .iter()
                    .map(|statement| self.statement(statement))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        }
    }

    fn statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
                handler: Box::new(self.block(handler)),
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
            } => self.switch(StructuredStatement::Switch {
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
                                body: Box::new(self.block(body)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.block(default)),
                evidence: evidence.clone(),
            }),
            _ => statement.clone(),
        }
    }

    fn switch(&self, selection: StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } = &selection
        else {
            return selection;
        };
        let enum_type = self.enum_type(&selection);
        let named = |matched: &SemanticExpression| -> bool {
            let Some(ty) = &enum_type else {
                return false;
            };
            let Some(value) = SemanticConstants::try_int64(matched) else {
                return false;
            };
            self.enums
                .as_ref()
                .is_some_and(|enums| enums.try_name(ty, value as u64).is_some())
        };

        let fallback_block = (**default).clone();
        let merged: Vec<&StructuredStatement> = cases
            .iter()
            .filter(|item| case_includes_default(item))
            .collect();
        if merged.len() > 1 || (merged.len() == 1 && !visible(&fallback_block).is_empty()) {
            return selection;
        }

        // default 和别的标签同节时 Default 块是空的，default 的体是那一节的体：不能当成「没有 default、未匹配就落出 switch」
        // （随机图 seed=12：`case 0: break;` 被当成与空 default 同而删掉，0 就落进了与 default 同节的 `t = true`）。
        let effective = if merged.len() == 1 {
            case_body_of(merged[0]).clone()
        } else {
            fallback_block.clone()
        };
        let mut fallback = fallback_block;
        let mut out_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
        let mut changed = false;
        for item in cases.iter() {
            // 和 default 同一节、或体与 default 同：空号标签多余。体里有标签的不动（别处的 goto 还要跳进来）。
            let redundant = case_includes_default(item)
                || (same_as_default(case_body_of(item), &effective, merged.len() == 1)
                    && !has_label(case_body_of(item)));
            if !redundant || case_matches_of(item).iter().all(|matched| named(matched)) {
                out_cases.push(item.clone());
                continue;
            }

            changed = true;
            let named_matches: Vec<SemanticExpression> = case_matches_of(item)
                .iter()
                .filter(|matched| named(matched))
                .cloned()
                .collect();
            if !named_matches.is_empty() {
                out_cases.push(make_case_with_matches(item, named_matches));
            } else if case_includes_default(item) {
                // 整节只剩 default：体挪进 default。
                fallback = case_body_of(item).clone();
            }
        }

        // 一个 case 都不剩时保留原样：只剩 default 的 switch 读起来不像源码。
        let result = if !changed || out_cases.is_empty() {
            selection
        } else {
            StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(out_cases),
                default: Box::new(fallback),
                evidence: evidence.clone(),
            }
        };
        merge_identical_cases(&result)
    }

    fn enum_type(&self, selection: &StructuredStatement) -> Option<TypeKey> {
        if self.enums.is_none() {
            return None;
        }
        let StructuredStatement::Switch {
            selector, cases, ..
        } = selection
        else {
            return None;
        };
        if let Some(key) = self.enum_key(&selector.ty) {
            return Some(key);
        }
        for item in cases.iter() {
            for matched in case_matches_of(item).iter() {
                if let Some(key) = self.enum_key(&matched.ty) {
                    return Some(key);
                }
            }
        }
        None
    }

    fn enum_key(&self, ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedValue { ty, .. }
                if self.enums.as_ref().is_some_and(|enums| enums.is_enum(ty)) =>
            {
                Some(ty.clone())
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if self.enums.as_ref().is_some_and(|enums| enums.is_enum(key)) =>
            {
                Some(key.clone())
            }
            _ => None,
        }
    }
}

/// <summary>
/// 体逐句相同、以转移收尾（break / return / throw / continue / goto）、体里没有标签的几个 case 合成一节多标签：
/// 常量 case 之间没有贯穿、先后与语义无关，合并只搬标签。几个标签落到同一段收尾时，尾巴复制按前驱各抄一份，
/// 归约之后就是几节相同的体（g2 LocaleFontSwitcher.GetFallbacksForLocale 的 "zh-TW" / "zh-Hant" / "zh-HK"、"zh-Hans" / "zh-CN"）。
/// </summary>
fn merge_identical_cases(selection: &StructuredStatement) -> StructuredStatement {
    let StructuredStatement::Switch {
        selector,
        cases,
        default,
        evidence,
    } = selection
    else {
        return selection.clone();
    };
    let mut merged: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
    let mut changed = false;
    for item in cases.iter() {
        let index = if case_includes_default(item)
            || has_label(case_body_of(item))
            || !StructuredContinuation::ends_with_transfer(case_body_of(item))
        {
            None
        } else {
            merged.iter().position(|existing| {
                !case_includes_default(existing)
                    && !has_label(case_body_of(existing))
                    && same_body(case_body_of(existing), case_body_of(item))
            })
        };
        let Some(index) = index else {
            merged.push(item.clone());
            continue;
        };

        let mut matches: Vec<SemanticExpression> = case_matches_of(&merged[index]).to_vec();
        matches.extend(case_matches_of(item).iter().cloned());
        merged[index] = make_case_with_matches(&merged[index], matches);
        changed = true;
    }

    if changed {
        StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(merged),
            default: default.clone(),
            evidence: evidence.clone(),
        }
    } else {
        selection.clone()
    }
}

/// case 体执行起来与 default 相同：逐句相同；或没有 default（空的 Default 块、也没有与 default 同节的标签）、体只有 break（或什么都没有）。
fn same_as_default(
    body: &StructuredStatement,
    fallback: &StructuredStatement,
    has_default: bool,
) -> bool {
    let statements = visible(body);
    let otherwise = visible(fallback);
    if otherwise.is_empty() && !has_default {
        return statements.is_empty()
            || (statements.len() == 1
                && matches!(statements[0], StructuredStatement::Break { .. }));
    }

    statements.len() == otherwise.len()
        && statements
            .iter()
            .zip(otherwise.iter())
            .all(|(a, b)| StructuredEqualityLocal::same_statement(a, b))
}

fn same_body(left: &StructuredStatement, right: &StructuredStatement) -> bool {
    let first = visible(left);
    let second = visible(right);
    first.len() == second.len()
        && first
            .iter()
            .zip(second.iter())
            .all(|(a, b)| StructuredEqualityLocal::same_statement(a, b))
}

fn has_label(block: &StructuredStatement) -> bool {
    let mut labels: Vec<Arc<str>> = Vec::new();
    StructuredLabels::collect_labels(block, &mut labels);
    !labels.is_empty()
}

fn visible(block: &StructuredStatement) -> Vec<StructuredStatement> {
    statements_of(block)
        .iter()
        .filter(|statement| {
            !matches!(statement, StructuredStatement::Label { .. })
                && !StructuredContinuation::is_invisible(statement)
        })
        .cloned()
        .collect()
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn case_matches_of(case: &StructuredStatement) -> &[SemanticExpression] {
    match case {
        StructuredStatement::SwitchCase { matches, .. } => matches,
        _ => &[],
    }
}

fn case_body_of(case: &StructuredStatement) -> &StructuredStatement {
    match case {
        StructuredStatement::SwitchCase { body, .. } => body,
        _ => unreachable!("Switch.cases 恒为 SwitchCase 变体"),
    }
}

fn case_includes_default(case: &StructuredStatement) -> bool {
    matches!(
        case,
        StructuredStatement::SwitchCase {
            includes_default: true,
            ..
        }
    )
}

fn make_case_with_matches(
    original: &StructuredStatement,
    matches: Vec<SemanticExpression>,
) -> StructuredStatement {
    match original {
        StructuredStatement::SwitchCase {
            body,
            evidence,
            includes_default,
            ..
        } => StructuredStatement::SwitchCase {
            matches: Arc::from(matches),
            body: body.clone(),
            evidence: evidence.clone(),
            includes_default: *includes_default,
        },
        other => other.clone(),
    }
}
