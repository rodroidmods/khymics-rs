//! Port of `Khymics.Decompiler/Structuring/GotoLabelScope.cs` (387 lines):
//! C# 标签作用域核对（CS0159 / CS0157）与标签外提修复。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::SemanticStatementKind;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;

/// C# 的标签作用域：`goto` 只能跳到它所在块或外层块里的标签（CS0159），也不能跳出
/// `finally`（CS0157）。归约和 resugaring 在 CFG 上都讲得通的树，写成 C# 可能违反这条规则。
///
/// `count_violations` 按发射时的花括号核对；`repair` 把标签连同它后面的
/// 语句提到外层，直到所有 goto 都看得见它。只跨 if 臂和普通块：循环体、switch 段、try / catch /
/// finally、foreach / using 的边界不跨——跨了会改变 break / continue 的目标，或造成多入口循环。
/// 判据只看树形，与 Unity 版本、类型名无关。
pub struct GotoLabelScope;

const MAXIMUM_REPAIR_STEPS: i32 = 256;

impl GotoLabelScope {
    pub fn has_goto(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Goto { .. } => true,
            StructuredStatement::Block { statements, .. } => statements.iter().any(Self::has_goto),
            _ => StructuredBlocks::child_refs(statement)
                .iter()
                .any(|child| Self::has_goto(child)),
        }
    }

    /// 作用域外的 goto 条数。switch 各段按各自的块算（比 C# 保守）。
    pub fn count_violations(body: &StructuredStatement) -> i32 {
        Self::violations(body).values().sum()
    }

    /// 把作用域外 goto 的目标标签逐层外提。每次只提一个标签，提完总违规数必须下降，
    /// 否则撤回这一次。提不动的标签原样保留，调用方再按违规数决定取舍。
    pub fn repair(body: &StructuredStatement) -> StructuredStatement {
        let mut current = body.clone();
        let mut total = Self::count_violations(&current);
        if total == 0 || Self::has_duplicate_labels(&current) {
            return body.clone();
        }

        let mut used = Self::label_names(&current);
        let mut steps: i32 = 0;
        while total > 0 && steps < MAXIMUM_REPAIR_STEPS {
            let mut progressed = false;
            let mut labels: Vec<Arc<str>> = Self::violations(&current).keys().cloned().collect();
            labels.sort();
            for label in &labels {
                let mut candidate = current.clone();
                while steps < MAXIMUM_REPAIR_STEPS
                    && Self::violations(&candidate).contains_key(&**label)
                {
                    match Self::hoist_step(&candidate, label, &mut used, true) {
                        Some(next) => {
                            candidate = next;
                            steps += 1;
                        }
                        None => break,
                    }
                }

                let remaining = Self::count_violations(&candidate);
                // NOTE(port): C# 的 `!ReferenceEquals(candidate, current)` 在 Rust 值语义下以结构不等判。
                if candidate != current && remaining < total {
                    current = candidate;
                    total = remaining;
                    progressed = true;
                    break;
                }
            }

            if !progressed {
                break;
            }
        }

        current
    }

    fn violations(body: &StructuredStatement) -> IndexMap<Arc<str>, i32> {
        let mut found: IndexMap<Arc<str>, i32> = IndexMap::new();
        Self::visit(body, &HashSet::new(), &mut found);
        found
    }

    fn visit(
        statement: &StructuredStatement,
        visible: &HashSet<Arc<str>>,
        found: &mut IndexMap<Arc<str>, i32>,
    ) {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                let mut inner = visible.clone();
                for item in statements.iter() {
                    if let StructuredStatement::Label { name, .. } = item {
                        inner.insert(name.clone());
                    }
                }
                for child in statements.iter() {
                    Self::visit(child, &inner, found);
                }
            }
            StructuredStatement::Goto { target_label, .. } => {
                if !visible.contains(target_label) {
                    *found.entry(target_label.clone()).or_insert(0) += 1;
                }
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                is_finally,
                ..
            } => {
                Self::visit(body, visible, found);
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        Self::visit(&clause.body, visible, found);
                    }
                } else if !*is_finally {
                    Self::visit(handler, visible, found);
                }

                // 控制不能离开 finally（CS0157）：finally 体内的 goto 只看得见 finally 自己的标签。
                if let Some(finally_block) = statement.try_effective_finally() {
                    Self::visit(&finally_block, &HashSet::new(), found);
                }
            }
            _ => {
                for child in StructuredBlocks::child_refs(statement) {
                    Self::visit(child, visible, found);
                }
            }
        }
    }

    /// 语句直属的块；普通块就是它自己。
    fn nested_refs<'a>(block: &'a StructuredStatement) -> Vec<&'a StructuredStatement> {
        match block {
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .flat_map(StructuredBlocks::child_refs)
                .collect(),
            _ => Vec::new(),
        }
    }

    fn has_duplicate_labels(body: &StructuredStatement) -> bool {
        let mut seen: HashSet<Arc<str>> = HashSet::new();
        let mut pending: Vec<&StructuredStatement> = vec![body];
        while let Some(block) = pending.pop() {
            if let StructuredStatement::Block { statements, .. } = block {
                for statement in statements.iter() {
                    if let StructuredStatement::Label { name, .. } = statement
                        && !seen.insert(name.clone())
                    {
                        return true;
                    }
                }
            }

            for child in Self::nested_refs(block) {
                pending.push(child);
            }
        }

        false
    }

    fn label_names(body: &StructuredStatement) -> HashSet<Arc<str>> {
        let mut names: HashSet<Arc<str>> = HashSet::new();
        let mut pending: Vec<&StructuredStatement> = vec![body];
        while let Some(block) = pending.pop() {
            if let StructuredStatement::Block { statements, .. } = block {
                for statement in statements.iter() {
                    if let StructuredStatement::Label { name, .. } = statement {
                        names.insert(name.clone());
                    }
                }
            }

            for child in Self::nested_refs(block) {
                pending.push(child);
            }
        }

        names
    }

    fn direct_index(block: &StructuredStatement, label: &str) -> i32 {
        let StructuredStatement::Block { statements, .. } = block else {
            return -1;
        };
        for (index, statement) in statements.iter().enumerate() {
            if let StructuredStatement::Label { name, .. } = statement
                && &**name == label
            {
                return index as i32;
            }
        }

        -1
    }

    fn contains(block: &StructuredStatement, label: &str) -> bool {
        Self::direct_index(block, label) >= 0
            || Self::nested_refs(block)
                .iter()
                .any(|child| Self::contains(child, label))
    }

    /// 标签往外提一层。`parent` 里第 j 句是 if / 普通块、它的某个直属块 B 里
    /// 直接放着标签 L 时，把 B 中从 L 起的后缀挪到第 j 句之后：
    /// B 的前缀落空时照样经块尾落进 L；后缀落空时照样接第 j+1 句。
    /// if 的另一臂（含没写出的空 else）若会正常走完，原本接第 j+1 句，现在会掉进 L，
    /// 给它补一条跳过后缀的 goto 和紧接后缀的新标签。
    /// 标签在循环体、switch 段、try / finally、foreach / using 里时不提。
    /// 返回 None 表示 L 不在这棵树里、已在最外层或不能再提。
    fn hoist_step(
        parent: &StructuredStatement,
        label: &str,
        used: &mut HashSet<Arc<str>>,
        is_root: bool,
    ) -> Option<StructuredStatement> {
        if is_root && Self::direct_index(parent, label) >= 0 {
            return None;
        }

        let StructuredStatement::Block { statements, .. } = parent else {
            return None;
        };
        for index in 0..statements.len() {
            let statement = &statements[index];
            // C# 三条 switch 臂（普通块直属 / if 的 then 臂直属 / if 的 else 臂直属）按序判。
            let direct_at = Self::direct_index(statement, label);
            if matches!(statement, StructuredStatement::Block { .. }) && direct_at >= 0 {
                let at = direct_at as usize;
                let nested_statements = block_statements(statement);
                return Some(Self::splice(
                    parent,
                    index,
                    if at == 0 {
                        None
                    } else {
                        Some(StructuredStatementFactory::block(
                            nested_statements[..at].iter().cloned(),
                        ))
                    },
                    nested_statements[at..].iter().cloned().collect(),
                    None,
                ));
            }
            if let StructuredStatement::If { then, .. } = statement {
                let at = Self::direct_index(then, label);
                if at >= 0 {
                    return Some(Self::hoist_out_of_arm(
                        parent,
                        index,
                        statement,
                        then,
                        at as usize,
                        true,
                        used,
                    ));
                }
            }
            if let StructuredStatement::If {
                otherwise: Some(otherwise),
                ..
            } = statement
            {
                let at = Self::direct_index(otherwise, label);
                if at >= 0 {
                    return Some(Self::hoist_out_of_arm(
                        parent,
                        index,
                        statement,
                        otherwise,
                        at as usize,
                        false,
                        used,
                    ));
                }
            }

            let children = StructuredBlocks::child_refs(statement);
            if matches!(
                statement,
                StructuredStatement::Block { .. } | StructuredStatement::If { .. }
            ) {
                for child in &children {
                    if !Self::contains(child, label) {
                        continue;
                    }

                    let rewritten = Self::hoist_step(child, label, used, false)?;
                    return Some(Self::replace_statement(
                        parent,
                        index,
                        Self::replace_child(statement, child, rewritten),
                    ));
                }
            } else if children.iter().any(|child| Self::contains(child, label)) {
                // 循环体、switch 段、try、foreach / using 的边界不跨；在它们内部提也帮不了外面的 goto。
                return None;
            }
        }

        None
    }

    fn hoist_out_of_arm(
        parent: &StructuredStatement,
        index: usize,
        conditional: &StructuredStatement,
        arm: &StructuredStatement,
        at: usize,
        in_then: bool,
        used: &mut HashSet<Arc<str>>,
    ) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = conditional
        else {
            return parent.clone();
        };
        let arm_statements = block_statements(arm);
        let prefix = StructuredStatementFactory::block(arm_statements[..at].iter().cloned());
        let mut other: Option<StructuredStatement> = if in_then {
            otherwise.as_ref().map(|otherwise| (**otherwise).clone())
        } else {
            Some((**then).clone())
        };
        let mut skip: Option<Arc<str>> = None;
        let needs_skip = match &other {
            None => true,
            Some(other_block) => !Self::ends_never_completing(other_block, false),
        };
        if needs_skip {
            let basis = match &arm_statements[at] {
                StructuredStatement::Label { name, .. } => name.clone(),
                _ => Arc::from(""),
            };
            let fresh = Self::fresh_label(used, &basis);
            let evidence = other
                .as_ref()
                .map(|other_block| other_block.evidence().clone())
                .unwrap_or_else(|| arm.evidence().clone());
            let mut statements: Vec<StructuredStatement> = other
                .as_ref()
                .map(|other_block| block_statements(other_block).to_vec())
                .unwrap_or_default();
            statements.push(StructuredStatement::Goto {
                target_label: fresh.clone(),
                evidence,
            });
            other = Some(StructuredStatementFactory::block(statements));
            skip = Some(fresh);
        }

        let (then_new, else_new): (Box<StructuredStatement>, Option<Box<StructuredStatement>>) =
            if in_then {
                (Box::new(prefix), other.map(Box::new))
            } else {
                (
                    Box::new(other.expect("HoistOutOfArm 的另一臂恒存在。")),
                    Some(Box::new(prefix)),
                )
            };
        let rewritten = StructuredStatement::If {
            condition: condition.clone(),
            then: then_new,
            otherwise: else_new,
            evidence: evidence.clone(),
        };
        Self::splice(
            parent,
            index,
            Some(rewritten),
            arm_statements[at..].iter().cloned().collect(),
            skip,
        )
    }

    /// 块的最后一句不会正常走完：goto / break / continue / return / throw，两臂都走不完的 if，
    /// 带 default、每段都走不完的 switch，两边都走不完的 try / catch。switch 段里的 break
    /// 是走完 switch，在段里不算。
    fn ends_never_completing(block: &StructuredStatement, in_switch: bool) -> bool {
        let statements = block_statements(block);
        let last = StructuredContinuation::previous_visible(statements, statements.len() as i32);
        last >= 0 && Self::never_completes(&statements[last as usize], in_switch)
    }

    fn never_completes(statement: &StructuredStatement, in_switch: bool) -> bool {
        match statement {
            StructuredStatement::Break { .. } => !in_switch,
            StructuredStatement::Goto { .. } | StructuredStatement::Continue { .. } => true,
            StructuredStatement::Semantic { statement, .. }
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                ) =>
            {
                true
            }
            StructuredStatement::Block { .. } => Self::ends_never_completing(statement, in_switch),
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => {
                Self::ends_never_completing(then, in_switch)
                    && Self::ends_never_completing(otherwise, in_switch)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                let default_ok = if !block_statements(default).is_empty() {
                    Self::ends_never_completing(default, true)
                } else {
                    cases.iter().any(|item| {
                        matches!(
                            item,
                            StructuredStatement::SwitchCase {
                                includes_default: true,
                                ..
                            }
                        )
                    })
                };
                default_ok
                    && cases.iter().all(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return false;
                        };
                        Self::ends_never_completing(body, true)
                    })
            }
            StructuredStatement::Try {
                body,
                handler,
                is_finally: false,
                ..
            } => {
                Self::ends_never_completing(body, in_switch)
                    && Self::ends_never_completing(handler, in_switch)
            }
            _ => false,
        }
    }

    fn splice(
        parent: &StructuredStatement,
        index: usize,
        replacement: Option<StructuredStatement>,
        suffix: Vec<StructuredStatement>,
        skip: Option<Arc<str>>,
    ) -> StructuredStatement {
        let statements = block_statements(parent);
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len() + 8);
        output.extend(statements[..index].iter().cloned());
        if let Some(replacement) = replacement {
            output.push(replacement);
        }

        output.extend(suffix);
        if let Some(skip) = skip {
            output.push(StructuredStatement::Label {
                name: skip,
                evidence: parent.evidence().clone(),
            });
        }

        output.extend(statements[index + 1..].iter().cloned());
        StructuredStatementFactory::block(output)
    }

    fn fresh_label(used: &mut HashSet<Arc<str>>, basis: &str) -> Arc<str> {
        for suffix in 1.. {
            let name: Arc<str> = Arc::from(format!("{basis}_{suffix}"));
            if used.insert(name.clone()) {
                return name;
            }
        }
        unreachable!("后缀无限，不会走到")
    }

    fn replace_statement(
        parent: &StructuredStatement,
        index: usize,
        replacement: StructuredStatement,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = parent
        else {
            return parent.clone();
        };
        let mut replaced: Vec<StructuredStatement> = statements.iter().cloned().collect();
        replaced[index] = replacement;
        StructuredStatement::Block {
            statements: Arc::from(replaced),
            evidence: evidence.clone(),
        }
    }

    fn replace_child(
        statement: &StructuredStatement,
        child: &StructuredStatement,
        rewritten: StructuredStatement,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => rewritten,
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } if **then == *child => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(rewritten),
                otherwise: otherwise.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::If {
                condition,
                then,
                otherwise: _,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: then.clone(),
                otherwise: Some(Box::new(rewritten)),
                evidence: evidence.clone(),
            },
            _ => statement.clone(),
        }
    }
}

/// 块的语句切片（非块语句视作空块；C# 形参类型恒为 Block）。
fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}
