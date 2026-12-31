//! Port of `Khymics.Decompiler/Structuring/StructuredAst.cs` (204 lines):
//! 结构化语句 AST（区域归约的产物形状）。
//!
//! C# 用 `abstract record` 层次（`StructuredStatement` 基记录 + 一族 sealed
//! 子记录）；Rust 按既定口径用封闭枚举 `StructuredStatement` 表达，变体字段
//! 与 C# 逐字对应。每条语句自带 `evidence`（C# 基记录属性）。
//!
//! 本类型族住在 core（原在 khymics-passes 的 structuring 模块）：
//! `SemanticExpression.Lambda.StructuredBody` 需要它，而 core 不能反向依赖
//! passes。passes 侧 `structured_ast` 模块再导出本类型，并保留仍依赖 passes
//! 边覆盖报告的 `StructuredMethod` 记录。

use std::sync::Arc;

use crate::evidence::EvidenceSet;

use super::semantic_ir::{SemanticExpression, SemanticStatement};
use super::type_constraints::TypeConstraint;

/// C# `StructuringFallback` 枚举。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructuringFallback {
    /// 区域归约成功。
    Structured,
    /// 显式 goto 摊平。
    Goto,
    /// 区域归约失败的可约图按支配树结构化（`DominatorTreeStructurer`）：
    /// 循环与单入口分支照常嵌套，合流点以 goto 进入。
    DominatorTree,
}

/// C# `StructuredStatement`（基记录）与其 sealed 子记录族的封闭枚举等价面。
#[derive(Clone, Debug, PartialEq, Hash)]
pub enum StructuredStatement {
    /// `Semantic(SemanticStatement)`。
    Semantic {
        statement: SemanticStatement,
        evidence: EvidenceSet,
    },
    /// `Block(ImmutableArray<StructuredStatement>)`。
    Block {
        statements: Arc<[StructuredStatement]>,
        evidence: EvidenceSet,
    },
    /// `If(Condition, Then, Else?)`。
    If {
        condition: Arc<SemanticExpression>,
        then: Box<StructuredStatement>,
        otherwise: Option<Box<StructuredStatement>>,
        evidence: EvidenceSet,
    },
    /// `While(Condition, Body)`。
    While {
        condition: Arc<SemanticExpression>,
        body: Box<StructuredStatement>,
        evidence: EvidenceSet,
    },
    /// `DoWhile(Body, Condition)`。
    DoWhile {
        body: Box<StructuredStatement>,
        condition: Arc<SemanticExpression>,
        evidence: EvidenceSet,
    },
    /// `For(Initializer, Condition, Iterator, Body)`；附加初始化/步进各一份数组。
    For {
        initializer: SemanticStatement,
        condition: Arc<SemanticExpression>,
        iterator: SemanticStatement,
        body: Box<StructuredStatement>,
        evidence: EvidenceSet,
        /// 支持多初始化器（`for (int i = 0, j = n - 1; ...)`）的附加初始化赋值。
        extra_initializers: Arc<[SemanticStatement]>,
        /// 支持多步进器（`for (...; ...; i++, j--)`）的附加步进赋值。
        extra_iterators: Arc<[SemanticStatement]>,
    },
    /// `ForEach(Item?, Collection, Body, TypedItem)`。
    /// `Item` 为空表示体里没读 Current。
    ForEach {
        item: Option<Arc<SemanticExpression>>,
        collection: Arc<SemanticExpression>,
        body: Box<StructuredStatement>,
        evidence: EvidenceSet,
        typed_item: bool,
    },
    /// `Using(Resource, Initializer, Body, IsLock)`：资源局部由语句自己声明。
    Using {
        resource: Arc<SemanticExpression>,
        initializer: Arc<SemanticExpression>,
        body: Box<StructuredStatement>,
        evidence: EvidenceSet,
        is_lock: bool,
    },
    /// `Break`。
    Break { evidence: EvidenceSet },
    /// `Continue`。
    Continue { evidence: EvidenceSet },
    /// `Label(Name)`。
    Label {
        name: Arc<str>,
        evidence: EvidenceSet,
    },
    /// `Goto(TargetLabel)`。
    Goto {
        target_label: Arc<str>,
        evidence: EvidenceSet,
    },
    /// `GotoCase(CaseValue?)`：switch 内跳转到另一分支（`goto case C;` 或 `goto default;`）。
    GotoCase {
        case_value: Option<Arc<SemanticExpression>>,
        evidence: EvidenceSet,
    },
    /// `SwitchCase(Matches, Body, IncludesDefault)`。
    SwitchCase {
        matches: Arc<[SemanticExpression]>,
        body: Box<StructuredStatement>,
        evidence: EvidenceSet,
        includes_default: bool,
    },
    /// `Switch(Selector, Cases, Default)`。
    Switch {
        selector: Arc<SemanticExpression>,
        cases: Arc<[StructuredStatement]>,
        default: Box<StructuredStatement>,
        evidence: EvidenceSet,
    },
    /// `Try(Body, Handler, Exception?, CatchType?, IsFinally)`，
    /// 附 `Catches` / `Finally` / `IsFault` init 面（多 catch、过滤器、finally 与 CLR fault）。
    Try {
        body: Box<StructuredStatement>,
        handler: Box<StructuredStatement>,
        evidence: EvidenceSet,
        exception: Option<Arc<SemanticExpression>>,
        catch_type: Option<TypeConstraint>,
        is_finally: bool,
        /// init 面：多 catch 子句（为空时按旧口径由 Handler 合成单 catch）。
        catches: Arc<[CatchClause]>,
        /// init 面：显式 finally 块（优先于 `IsFinally` 旧口径）。
        finally: Option<Box<StructuredStatement>>,
        /// init 面：CLR fault（`fault {}`，出栈不吞异常）。
        is_fault: bool,
    },
}

/// C# `CatchClause(Body, Evidence, Exception?, CatchType?, Filter?)`
/// （`catch (CatchType Exception) when (Filter) { Body }` 的单个子句）。
#[derive(Clone, Debug, PartialEq, Hash)]
pub struct CatchClause {
    pub body: Box<StructuredStatement>,
    pub evidence: EvidenceSet,
    pub exception: Option<Arc<SemanticExpression>>,
    pub catch_type: Option<TypeConstraint>,
    pub filter: Option<Arc<SemanticExpression>>,
}

impl StructuredStatement {
    /// 本语句的证据集（C# 基记录 `Evidence`）。
    pub fn evidence(&self) -> &EvidenceSet {
        match self {
            StructuredStatement::Semantic { evidence, .. }
            | StructuredStatement::Block { evidence, .. }
            | StructuredStatement::If { evidence, .. }
            | StructuredStatement::While { evidence, .. }
            | StructuredStatement::DoWhile { evidence, .. }
            | StructuredStatement::For { evidence, .. }
            | StructuredStatement::ForEach { evidence, .. }
            | StructuredStatement::Using { evidence, .. }
            | StructuredStatement::Break { evidence }
            | StructuredStatement::Continue { evidence }
            | StructuredStatement::Label { evidence, .. }
            | StructuredStatement::Goto { evidence, .. }
            | StructuredStatement::GotoCase { evidence, .. }
            | StructuredStatement::SwitchCase { evidence, .. }
            | StructuredStatement::Switch { evidence, .. }
            | StructuredStatement::Try { evidence, .. } => evidence,
        }
    }

    /// 前序遍历本语句与所有嵌套语句，遇第一个让 `predicate` 返回真的语句即停。
    pub fn any_statement(&self, predicate: &mut impl FnMut(&StructuredStatement) -> bool) -> bool {
        if predicate(self) {
            return true;
        }
        match self {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(|item| item.any_statement(predicate))
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                then.any_statement(predicate)
                    || otherwise
                        .as_deref()
                        .is_some_and(|otherwise| otherwise.any_statement(predicate))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. }
            | StructuredStatement::SwitchCase { body, .. } => body.any_statement(predicate),
            StructuredStatement::Switch {
                cases, default, ..
            } => {
                cases.iter().any(|case| case.any_statement(predicate))
                    || default.any_statement(predicate)
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                body.any_statement(predicate)
                    || handler.any_statement(predicate)
                    || catches
                        .iter()
                        .any(|clause| clause.body.any_statement(predicate))
                    || finally
                        .as_deref()
                        .is_some_and(|finally| finally.any_statement(predicate))
            }
            _ => false,
        }
    }

    /// C# `SwitchCase.Match`（首个匹配值；无匹配值时抛 `InvalidOperationException`）。
    pub fn switch_case_match(matches: &[SemanticExpression]) -> &SemanticExpression {
        matches.first().expect("switch 分支没有匹配值。")
    }

    /// C# `Try.AllCatches()`：`Catches` 非空用之；否则按旧口径合成
    /// （`IsFinally` 时为空，否则单 `catch (CatchType Exception) { Handler }`）。
    pub fn try_all_catches(&self) -> Vec<CatchClause> {
        let StructuredStatement::Try {
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            ..
        } = self
        else {
            return Vec::new();
        };
        if !catches.is_empty() {
            return catches.to_vec();
        }
        if *is_finally {
            Vec::new()
        } else {
            vec![CatchClause {
                body: handler.clone(),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                filter: None,
            }]
        }
    }

    /// C# `Try.EffectiveFinally`：显式 `Finally` 优先；旧口径下 `IsFinally` 时即 `Handler`。
    pub fn try_effective_finally(&self) -> Option<Box<StructuredStatement>> {
        let StructuredStatement::Try {
            handler,
            is_finally,
            finally,
            ..
        } = self
        else {
            return None;
        };
        if let Some(finally) = finally {
            Some(finally.clone())
        } else if *is_finally {
            Some(handler.clone())
        } else {
            None
        }
    }

    /// 是否是裸块（C# `is StructuredStatement.Block`）。
    pub fn is_block(&self) -> bool {
        matches!(self, StructuredStatement::Block { .. })
    }
}
