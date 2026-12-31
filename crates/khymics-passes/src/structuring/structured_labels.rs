//! Port of `Khymics.Decompiler/Structuring/StructuredLabels.cs` (204 lines):
//! goto 落点对按语句顺序做数据流的 pass 的影响面（foreign label 活跃局部、外向 goto 目标）。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind,
};

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_expression_map::StructuredExpressionMap;

/// C# `StructuredLabels`（internal static）。
///
/// 标签是别的路径的汇合点：从那里进来的路径没走过标签之前的语句。按「同一块里前面的语句」
/// 推出来的拷贝、改名，过了标签就不成立；块里留着 goto 的方法（退回显式控制流、抄尾巴额度用完）
/// 都会碰到。判据只看语句结构，跟 Unity / metadata 版本无关。
pub struct StructuredLabels;

impl StructuredLabels {
    /// 块里每一句之后、所有「有段外 goto 进来」的落点处可能活着的局部之并；后面没有这样的落点时为空。
    /// 在第 i 句起改名的局部一直改到块尾，若落在这个集合里，从其中某个落点进来的路径会读到旧局部里的值。
    ///
    /// 「段外」指不在第 i 句之后这段语句里：goto 全在这段里的落点，进来的路径都走过第 i 句。
    /// 「活着」按块内直线保守求：从块尾往回，顶层整句给局部赋值（右边不读它）才算杀死，
    /// 其余任何提及都当读。改名只管到块尾，块尾之后各条路径用的都是旧局部，所以块尾处按死算。
    /// 过了落点先被整句覆盖的局部，旧值没人读，改名不影响。
    pub fn live_at_later_foreign_labels(
        block: &StructuredStatement,
        gotos: &IndexMap<Arc<str>, i32>,
    ) -> Vec<Option<HashSet<i32>>> {
        let StructuredStatement::Block { statements, .. } = block else {
            return Vec::new();
        };
        let mut result: Vec<Option<HashSet<i32>>> = vec![None; statements.len()];
        let mut bearing: Vec<(usize, Vec<Arc<str>>)> = Vec::new();
        for (index, statement) in statements.iter().enumerate() {
            let mut labels = Vec::new();
            Self::collect_labels(statement, &mut labels);
            if !labels.is_empty() {
                bearing.push((index, labels));
            }
        }

        if bearing.is_empty() {
            return result;
        }

        // 各含落点语句处的活跃集合。
        let mut live_at: HashMap<usize, HashSet<i32>> = HashMap::new();
        let mut live: HashSet<i32> = HashSet::new();
        for index in (bearing[0].0..statements.len()).rev() {
            let statement = &statements[index];
            let killed_target = match statement {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Some((*id, value.clone())),
                    _ => None,
                },
                _ => None,
            };
            if let Some((target_id, value)) = killed_target {
                live.remove(&target_id);
                for node in SemanticExpressionWalk::all(Some(&value)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        live.insert(*id);
                    }
                }
            } else {
                Self::collect_locals(statement, &mut live);
            }

            if bearing.iter().any(|(at, _)| *at == index) {
                live_at.insert(index, live.clone());
            }
        }

        // 后缀 statements[i+1..] 里的 goto 计数，i 从块尾往前推。
        let mut inside: IndexMap<Arc<str>, i32> = IndexMap::new();
        for index in (0..statements.len()).rev() {
            let mut union: Option<HashSet<i32>> = None;
            for (at, labels) in &bearing {
                if *at > index
                    && labels.iter().any(|label| {
                        inside.get(&**label).copied().unwrap_or(0)
                            != gotos.get(&**label).copied().unwrap_or(0)
                    })
                {
                    union.get_or_insert_with(HashSet::new).extend(
                        live_at
                            .get(at)
                            .expect("各含落点语句处的活跃集合已求出")
                            .iter()
                            .copied(),
                    );
                }
            }
            result[index] = union;
            Self::count_gotos(&statements[index], &mut inside);
        }

        result
    }

    /// 块里每一句之后那段语句（statements[i+1..]）里跳到段外标签的 goto 目标；没有时为空。
    /// 从第 i 句起改了名的局部，沿这些 goto 出去之后落点读的还是旧局部。
    pub fn outgoing_targets_after(block: &StructuredStatement) -> Vec<Option<HashSet<Arc<str>>>> {
        let StructuredStatement::Block { statements, .. } = block else {
            return Vec::new();
        };
        let mut result: Vec<Option<HashSet<Arc<str>>>> = vec![None; statements.len()];
        let mut targets: IndexMap<Arc<str>, i32> = IndexMap::new();
        let mut defined: Vec<Arc<str>> = Vec::new();
        for index in (0..statements.len()).rev() {
            let outgoing: HashSet<Arc<str>> = targets
                .keys()
                .filter(|target| !defined.contains(&**target))
                .cloned()
                .collect();
            result[index] = if outgoing.is_empty() {
                None
            } else {
                Some(outgoing)
            };
            Self::count_gotos(&statements[index], &mut targets);
            Self::collect_labels(&statements[index], &mut defined);
        }
        result
    }

    /// 语句里（任意深处）每个 goto 目标出现的次数，累加进 `counts`。
    pub fn count_gotos(statement: &StructuredStatement, counts: &mut IndexMap<Arc<str>, i32>) {
        match statement {
            StructuredStatement::Goto { target_label, .. } => {
                *counts.entry(target_label.clone()).or_insert(0) += 1;
                return;
            }
            StructuredStatement::Label { .. } => return,
            _ => {}
        }

        for child in StructuredBlocks::children(statement) {
            if let StructuredStatement::Block { statements, .. } = &child {
                for item in statements.iter() {
                    Self::count_gotos(item, counts);
                }
            }
        }
    }

    /// 语句里（任意深处）定义的标签名。
    pub fn collect_labels(statement: &StructuredStatement, labels: &mut Vec<Arc<str>>) {
        if let StructuredStatement::Label { name, .. } = statement {
            labels.push(name.clone());
            return;
        }

        for child in StructuredBlocks::children(statement) {
            if let StructuredStatement::Block { statements, .. } = &child {
                for item in statements.iter() {
                    Self::collect_labels(item, labels);
                }
            }
        }
    }

    /// 语句里（任意深处）定义了标签：别的路径可能从那里跳进来。
    pub fn contains_label(statement: &StructuredStatement) -> bool {
        if matches!(statement, StructuredStatement::Label { .. }) {
            return true;
        }
        StructuredBlocks::children(statement).iter().any(|child| {
            matches!(child, StructuredStatement::Block { statements, .. }
                if statements.iter().any(Self::contains_label))
        })
    }

    /// 语句里（任意深处）有 goto 或标签。按块内直线顺序推出来的“被覆盖前没人读”“写必先于读”，
    /// 越过这样的语句就不成立：goto 可以跳过中间的覆盖，标签可以让别的路径绕开前面的写。
    pub fn contains_jump_or_label(statement: &StructuredStatement) -> bool {
        if matches!(
            statement,
            StructuredStatement::Label { .. } | StructuredStatement::Goto { .. }
        ) {
            return true;
        }

        for child in StructuredBlocks::children(statement) {
            if let StructuredStatement::Block { statements, .. } = &child {
                for item in statements.iter() {
                    if Self::contains_jump_or_label(item) {
                        return true;
                    }
                }
            }
        }

        false
    }

    fn collect_locals(statement: &StructuredStatement, locals: &mut HashSet<i32>) {
        // `StructuredExpressionMap::map` 的 map 是 `Fn`（不能捕获 &mut），用 RefCell 装累积集镜像 C# 的闭包副作用。
        let collected: RefCell<HashSet<i32>> = RefCell::new(HashSet::new());
        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        StructuredExpressionMap::map(
            statement,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    collected.borrow_mut().insert(*id);
                }
                expression
            },
            none,
        );
        locals.extend(collected.into_inner());
    }
}
