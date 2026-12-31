//! Port of `Khymics/Khymics.Decompiler/Structuring/ExpressionInliningPass.cs` (1866 lines):
//! 把「只用一次」的局部代入它的使用处。语义层已经做过一遍
//! （`SingleUseForwardSubstitution`），但那时定义与使用常常还分在两个基本块里——
//! IL2CPP 的空检查、边界检查把它们隔开了。检查折掉之后块并不会合并，语句要等结构化把块
//! 串成语句序列才真正挨在一起，所以同一条规则在这一层还能再收一大批。
//!
//! 判据与语义层相同，只多一条对结构的限制：
//! 1. 定义紧邻使用点，且局部是使用点求值序里的第一个叶子——前后副作用顺序不变；
//! 2. 使用点必须是恰好求值一次的位置：普通语句、`if` 的条件、`switch` 的选择器、`for` 的初值
//!    （进循环时求值一次：倒序遍历的 `int count = list.Count; for (int i = count - 1; …)` →
//!    `for (int i = list.Count - 1; …)`）、`foreach` 的集合、`using` 的初值。
//!    循环条件不行，那里每轮都要重算一次，代入就把"算一次"变成了"算 n 次"。
//!
//! NOTE(port): C# `context.FieldLookup as ITrivialConstructorLookup` 在 Rust 无 trait 对象向下
//! 转型（同 `per_field_phi_reassembly` 口径），`rewrite` 里取 `context.trivial_constructors`
//! 面（管道装配把同一适配器的该面单独传入）；缺面时 `project` 的平凡构造投影不触发，与 C#
//! `constructors is null` 同口径。
//! NOTE(port): C# `For.Initializer`/`For.Iterator` 是强类型 `Assign`（`.Value`/`.Target` 直取），
//! Rust 侧是 `SemanticStatement`，取 `.Value` 时以 `assign_value_of` 助手读 `Assign` 的右值，
//! 非 `Assign` 时无读（结构化产物里这两个字段恒为 `Assign`）。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticLocalRenumbering, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::by_ref_field_address_folding::ByRefFieldAddressFolding;
use crate::semantics::frame_variable_recovery::FrameVariableRecovery;
use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::managed_aliasing::ManagedAliasing;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::ITrivialConstructorLookup;
use crate::semantics::semantic_substitution::SemanticSubstitution;
use crate::semantics::semantic_variable_writes::SemanticVariableWrites;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `ExpressionInliningPass`（`public sealed class : IStructuredResugaringPass`）。
#[derive(Default)]
pub struct ExpressionInliningPass {
    /// 这一次改写里，lambda / 局部函数体写过的外层局部。
    captured: Option<HashSet<i32>>,
    /// 整个方法体内被赋值或经 ref/out 改写过的形参下标集合（不可视为稳定非空）。
    written_parameters: HashSet<i32>,
}

/// C# 嵌套的 `UseCounts : Dictionary<int, int>`（多一个 `Guarded` 集）。
struct UseCounts {
    map: IndexMap<i32, i32>,
    /// 在 try 体里赋值的局部——try 里抛出时，catch 与之后的代码看得到它们赋没赋上，
    /// 有副作用的值不能越过给它们赋值的语句（`is_inert`）。
    guarded: HashSet<i32>,
}

impl Default for UseCounts {
    fn default() -> Self {
        Self {
            map: IndexMap::new(),
            guarded: HashSet::new(),
        }
    }
}

impl UseCounts {
    fn get(&self, id: i32) -> i32 {
        self.map.get(&id).copied().unwrap_or(0)
    }
}

impl ExpressionInliningPass {
    pub fn new() -> Self {
        Self::default()
    }
}

impl IStructuredResugaringPass for ExpressionInliningPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut uses = UseCounts::default();
        Self::count_block(&body, &mut uses.map);
        for guarded in Self::structured_statements(&body) {
            let StructuredStatement::Try { body: try_body, .. } = &guarded else {
                continue;
            };
            let try_body = (**try_body).clone();
            for statement in Self::structured_statements(&try_body) {
                if let Some(id) = Self::defined_local_id(&statement) {
                    uses.guarded.insert(id);
                }
            }
        }

        // lambda / 局部函数体里写过的外层局部是按引用捕获的变量：体在调用时、回调时执行，
        // 它随时可能被改写。不代进它的使用点，读它的值也不越过调用（与读内存同等对待）。
        let captured_writes = Self::captured_writes(&body);
        for id in &captured_writes {
            let entry = uses.map.entry(*id).or_insert(0);
            *entry += 2;
        }

        let run = ExpressionInliningPass {
            captured: Some(captured_writes),
            written_parameters: Self::collect_written_parameters(&body),
        };
        // C# `context.FieldLookup as ITrivialConstructorLookup`：Rust 无向下转型，
        // 由管道装配把同一适配器的该面经 `context.trivial_constructors` 传入；
        // `project` 收到 None 时原样返回（与 C# `constructors is null` 同）。
        let constructors: Option<&dyn ITrivialConstructorLookup> = context
            .trivial_constructors
            .as_ref()
            .map(|arc| &**arc as &dyn ITrivialConstructorLookup);
        let rewritten = run.rewrite_block(&body, &uses, &HashSet::new());
        Box::new(run.project(Self::inline_lambda_locals(rewritten, &uses), constructors))
    }
}

impl ExpressionInliningPass {
    /// 代进字段读的值类型构造就是对应的那个实参：`v = new Vector2(a, b); … v.x` 代成
    /// `new Vector2(a, b).x` 之后写回 `a`。平凡构造器（`ITrivialConstructorLookup`）按布局
    /// 顺序逐个写字段；其余实参没有副作用，丢掉看不出来。
    fn project(
        &self,
        body: StructuredStatement,
        constructors: Option<&dyn ITrivialConstructorLookup>,
    ) -> StructuredStatement {
        let Some(constructors) = constructors else {
            return body;
        };
        let changed = Cell::new(false);
        let result = StructuredExpressionMap::map(
            &body,
            &|expression: Arc<SemanticExpression>| {
                let SemanticExpressionKind::Field {
                    is_static: false,
                    key,
                    receiver: Some(receiver),
                } = &expression.kind
                else {
                    return expression;
                };
                let SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    members,
                    ..
                } = &receiver.kind
                else {
                    return expression;
                };
                // C# `Members.IsDefault`（字段初始化器表为空）且实参非空。
                if !members.is_empty() || arguments.is_empty() {
                    return expression;
                }
                let Some(assigned) =
                    constructors.trivial_constructor_fields(object_type, arguments.len() as i32)
                else {
                    return expression;
                };
                let Some(slot) = assigned.iter().position(|field| field.name == key.name) else {
                    return expression;
                };
                if arguments
                    .iter()
                    .enumerate()
                    .any(|(index, argument)| index != slot && !Self::is_pure(argument, false))
                {
                    return expression;
                }
                changed.set(true);
                Arc::new(arguments[slot].clone())
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        if changed.get() { result } else { body }
    }

    /// 方法体里各 lambda（局部函数声明也是）的体给外层编号段的局部赋过值、取址、++ / --、
    /// ref/out 传参或修改值类型字段的那些局部。
    pub fn captured_writes(body: &StructuredStatement) -> HashSet<i32> {
        let mut written: HashSet<i32> = HashSet::new();
        for lambda in StructuredExpressionWalk::all(body) {
            let SemanticExpressionKind::Lambda { structured_body, .. } = &lambda.kind else {
                continue;
            };
            // C# 先看 `lambda.StructuredBody`（结构化体）：体里写过的外层局部按
            // `StructuredLocalWrites::Writes(structured, id)` 收集；随后直线体照常收一遍。
            if let Some(structured) = structured_body.as_deref() {
                for local in StructuredExpressionWalk::all(structured) {
                    let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                        continue;
                    };
                    if *id < SemanticLocalRenumbering::NESTED_BASE
                        && !written.contains(id)
                        && StructuredLocalWrites::writes(structured, *id)
                    {
                        written.insert(*id);
                    }
                }
            }
            for statement in lambda.body_statements() {
                for id in SemanticVariableWrites::of(statement).locals.iter() {
                    if *id < SemanticLocalRenumbering::NESTED_BASE {
                        written.insert(*id);
                    }
                }
            }
        }
        written
    }

    fn reads_captured(&self, value: &SemanticExpression) -> bool {
        let Some(set) = &self.captured else {
            return false;
        };
        if set.is_empty() {
            return false;
        }
        let wrapped = Arc::new(value.clone());
        SemanticExpressionWalk::all(Some(&wrapped))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => set.contains(id),
                _ => false,
            })
    }

    /// `Action action = () => {…}; Foo(action);` → `Foo(() => {…});`。lambda 的创建没有副作用、
    /// 也不读任何东西（捕获的是变量不是值），所以不受"紧邻"与"最左叶子"限制：只用一次、
    /// 只定义一次就能代进使用点，中间隔着什么语句都行。方法组委托 `new D(this, M)` 同理。
    fn inline_lambda_locals(body: StructuredStatement, uses: &UseCounts) -> StructuredStatement {
        let mut definitions: HashMap<i32, i32> = HashMap::new();
        Self::count_definitions(&body, &mut definitions);
        let mut def_loop_depth: HashMap<i32, i32> = HashMap::new();
        let mut use_loop_depth: HashMap<i32, i32> = HashMap::new();
        Self::collect_loop_depths(&body, 0, &mut def_loop_depth, &mut use_loop_depth);
        let mut lambdas: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for statement in Self::structured_statements(&body) {
            let StructuredStatement::Semantic { statement: sem, .. } = &statement else {
                continue;
            };
            let SemanticStatementKind::Assign {
                target,
                value: created,
            } = &sem.kind
            else {
                continue;
            };
            let Some(local_id) = local_id_of(target) else {
                continue;
            };
            // 绝不把循环外分配的委托/闭包下沉进循环体（否则从单次分配变成每圈重复分配且破坏引用相等性）。
            if (matches!(created.kind, SemanticExpressionKind::Lambda { .. })
                || Self::is_method_group_delegate(created))
                && uses.get(local_id) == 1
                && definitions.get(&local_id).copied().unwrap_or(0) == 1
                && def_loop_depth.get(&local_id).copied().unwrap_or(0)
                    == use_loop_depth.get(&local_id).copied().unwrap_or(0)
            {
                lambdas.insert(local_id, created.clone());
            }
        }

        if lambdas.is_empty() {
            return body;
        }

        let keys: HashSet<i32> = lambdas.keys().copied().collect();
        let stripped = Self::remove_definitions(&body, &keys);
        StructuredExpressionMap::map(
            &stripped,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && let Some(lambda) = lambdas.get(id)
                {
                    return lambda.clone();
                }
                expression
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        )
    }

    fn collect_loop_depths(
        statement: &StructuredStatement,
        loop_depth: i32,
        def_depth: &mut HashMap<i32, i32>,
        use_depth: &mut HashMap<i32, i32>,
    ) {
        if let StructuredStatement::Block { statements, .. } = statement {
            for item in statements.iter() {
                Self::collect_loop_depths(item, loop_depth, def_depth, use_depth);
            }
            return;
        }

        if let StructuredStatement::Semantic { statement: sem, .. } = statement {
            if let SemanticStatementKind::Assign { target, value: val } = &sem.kind
                && let Some(target_id) = local_id_of(target)
            {
                def_depth.insert(target_id, loop_depth);
                for node in SemanticExpressionWalk::all(Some(val)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        Self::mark_read(use_depth, *id, loop_depth);
                    }
                }
            } else {
                for node in SemanticExpressionWalk::all_statement(sem) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        Self::mark_read(use_depth, *id, loop_depth);
                    }
                }
            }
            return;
        }

        let next_depth = if matches!(
            statement,
            StructuredStatement::While { .. }
                | StructuredStatement::DoWhile { .. }
                | StructuredStatement::For { .. }
                | StructuredStatement::ForEach { .. }
        ) {
            loop_depth + 1
        } else {
            loop_depth
        };
        match statement {
            StructuredStatement::If { condition, .. } => {
                Self::mark_reads_in(condition, loop_depth, use_depth);
            }
            StructuredStatement::While { condition, .. } => {
                Self::mark_reads_in(condition, next_depth, use_depth);
            }
            StructuredStatement::DoWhile { condition, .. } => {
                Self::mark_reads_in(condition, next_depth, use_depth);
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                ..
            } => {
                if let Some(value) = assign_value_of(initializer) {
                    Self::mark_reads_in(value, loop_depth, use_depth);
                }
                Self::mark_reads_in(condition, next_depth, use_depth);
                if let Some(value) = assign_value_of(iterator) {
                    Self::mark_reads_in(value, next_depth, use_depth);
                }
            }
            StructuredStatement::ForEach { collection, .. } => {
                Self::mark_reads_in(collection, loop_depth, use_depth);
            }
            StructuredStatement::Using { initializer, .. } => {
                Self::mark_reads_in(initializer, loop_depth, use_depth);
            }
            StructuredStatement::Switch { selector, .. } => {
                Self::mark_reads_in(selector, loop_depth, use_depth);
            }
            StructuredStatement::Try { catches, .. } if !catches.is_empty() => {
                for clause in catches.iter() {
                    if let Some(filter) = &clause.filter {
                        Self::mark_reads_in(filter, loop_depth, use_depth);
                    }
                }
            }
            _ => {}
        }

        for child in StructuredBlocks::children(statement) {
            Self::collect_loop_depths(&child, next_depth, def_depth, use_depth);
        }
    }

    fn mark_read(map: &mut HashMap<i32, i32>, id: i32, depth: i32) {
        let entry = map.entry(id).or_insert(0);
        *entry = (*entry).max(depth);
    }

    fn mark_reads_in(
        expression: &Arc<SemanticExpression>,
        depth: i32,
        map: &mut HashMap<i32, i32>,
    ) {
        for node in SemanticExpressionWalk::all(Some(expression)) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                Self::mark_read(map, *id, depth);
            }
        }
    }

    /// 方法组委托的创建：两个实参，目标是 `this` 或 null，第二个是 `metadata.method:` 方法令牌。
    fn is_method_group_delegate(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind else {
            return false;
        };
        if arguments.len() != 2 {
            return false;
        }
        let target = &arguments[0];
        let SemanticExpressionKind::RuntimeIntrinsic { name: token, .. } = &arguments[1].kind
        else {
            return false;
        };
        if !token.starts_with("metadata.method:") {
            return false;
        }
        matches!(
            target.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) || matches!(
            &target.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(target) == Some(0)
    }

    /// C# `StructuredStatements(statement)`：自身 + 全部后代语句（先序）。
    fn structured_statements(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        let mut result: Vec<StructuredStatement> = vec![statement.clone()];
        let children: Vec<StructuredStatement> = match statement {
            StructuredStatement::Block { statements, .. } => statements.to_vec(),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut children = vec![(**then).clone()];
                if let Some(otherwise) = otherwise {
                    children.push((**otherwise).clone());
                }
                children
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
            StructuredStatement::Switch { cases, default, .. } => {
                let mut children: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase { body, .. } = case else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        (**body).clone()
                    })
                    .collect();
                children.push((**default).clone());
                children
            }
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement),
            _ => Vec::new(),
        };
        for child in &children {
            result.extend(Self::structured_statements(child));
        }
        result
    }

    fn count_definitions(body: &StructuredStatement, definitions: &mut HashMap<i32, i32>) {
        for statement in Self::structured_statements(body) {
            if let Some(id) = Self::defined_local_id(&statement) {
                *definitions.entry(id).or_insert(0) += 1;
            }
        }
    }

    /// 这一句（不含它里面的子语句）赋值的局部。
    fn defined_local_id(statement: &StructuredStatement) -> Option<i32> {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                let SemanticStatementKind::Assign { target, .. } = &sem.kind else {
                    return None;
                };
                local_id_of(target)
            }
            StructuredStatement::For { initializer, .. } => {
                let SemanticStatementKind::Assign { target, .. } = &initializer.kind else {
                    return None;
                };
                local_id_of(target)
            }
            StructuredStatement::ForEach {
                item: Some(item), ..
            } => local_id_of(item),
            StructuredStatement::Using { resource, .. } => local_id_of(resource),
            StructuredStatement::Try {
                exception: Some(exception),
                ..
            } => local_id_of(exception),
            _ => None,
        }
    }

    fn remove_definitions(
        statement: &StructuredStatement,
        locals: &HashSet<i32>,
    ) -> StructuredStatement {
        let mut out = statement.clone();
        match &mut out {
            StructuredStatement::Block { statements, .. } => {
                let kept: Vec<StructuredStatement> = statements
                    .iter()
                    .filter(|item| {
                        let StructuredStatement::Semantic { statement: sem, .. } = item else {
                            return true;
                        };
                        let SemanticStatementKind::Assign { target, .. } = &sem.kind else {
                            return true;
                        };
                        match local_id_of(target) {
                            Some(id) => !locals.contains(&id),
                            None => true,
                        }
                    })
                    .map(|item| Self::remove_definitions(item, locals))
                    .collect();
                *statements = Arc::from(kept);
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                **then = Self::remove_definitions(then, locals);
                if let Some(otherwise) = otherwise {
                    **otherwise = Self::remove_definitions(otherwise, locals);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => {
                **body = Self::remove_definitions(body, locals);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                let new_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|case| {
                        let mut case_out = case.clone();
                        if let StructuredStatement::SwitchCase { body, .. } = &mut case_out {
                            **body = Self::remove_definitions(body, locals);
                        }
                        case_out
                    })
                    .collect();
                *cases = Arc::from(new_cases);
                **default = Self::remove_definitions(default, locals);
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                **body = Self::remove_definitions(body, locals);
                **handler = Self::remove_definitions(handler, locals);
                if !catches.is_empty() {
                    let new_catches: Vec<_> = catches
                        .iter()
                        .map(|clause| {
                            let mut clause_out = clause.clone();
                            clause_out.body =
                                Box::new(Self::remove_definitions(&clause.body, locals));
                            clause_out
                        })
                        .collect();
                    *catches = Arc::from(new_catches);
                }
                if let Some(fin) = finally {
                    **fin = Self::remove_definitions(fin, locals);
                }
            }
            _ => {}
        }
        out
    }

    fn rewrite_block(
        &self,
        block: &StructuredStatement,
        uses: &UseCounts,
        non_null_parameters: &HashSet<i32>,
    ) -> StructuredStatement {
        let original: Vec<StructuredStatement> = match block {
            StructuredStatement::Block { statements, .. } => statements.to_vec(),
            // C# 形参是强类型 Block；非 Block 时按单句块处理（结构化产物恒为 Block）。
            other => vec![other.clone()],
        };
        let mut non_null: HashSet<i32> = non_null_parameters.clone();
        let mut stmt_non_null: Vec<HashSet<i32>> = Vec::with_capacity(original.len());
        let mut statements: Vec<StructuredStatement> = Vec::with_capacity(original.len());
        for statement in &original {
            stmt_non_null.push(non_null.clone());
            statements.push(self.rewrite_nested(statement, uses, &non_null));
            non_null = self.add_dereferenced_parameters(&non_null, statement);
        }

        // 循环旋转留下的条件预载（latched_condition）。
        let mut index: i32 = 0;
        while index < statements.len() as i32 {
            let at = index as usize;
            let latched = if let StructuredStatement::While { .. } = &statements[at] {
                self.latched_condition(&statements, at, uses, &statements[at].clone())
            } else {
                None
            };
            if let Some((preload, folded)) = latched {
                statements[at] = folded;
                statements.remove(preload);
                stmt_non_null.remove(preload);
                index -= 1;
            }
            index += 1;
        }

        // IL2CPP 在 try 块末尾调用后紧跟无异常表项的纯字段写入，导致结构化在调用处提前结束
        // try；当无 finally、所有 catch 均无条件离开、且 tmp 仅在这条紧邻纯字段写里用一次时，
        // 将其吸回 try 体末尾并内联。
        let mut index: i32 = 0;
        while index + 1 < statements.len() as i32 {
            let at = index as usize;
            let absorbed = if matches!(statements[at], StructuredStatement::Try { .. }) {
                let guarded = statements[at].clone();
                let next = statements[at + 1].clone();
                self.try_absorb_trailing_store_into_try(
                    &guarded,
                    &next,
                    uses,
                    &stmt_non_null[at].clone(),
                )
            } else {
                None
            };
            if let Some(absorbed_try) = absorbed {
                statements[at] = absorbed_try;
                statements.remove(at + 1);
                stmt_non_null.remove(at + 1);
                index -= 1;
            }
            index += 1;
        }

        // 代入一次会造出新的相邻关系，扫到不动为止。
        let mut index: i32 = 0;
        while index + 1 < statements.len() as i32 {
            let at = index as usize;
            let Some((local_id, local_expr, assigned_value)) = (|| {
                let StructuredStatement::Semantic { statement: sem, .. } = &statements[at] else {
                    return None;
                };
                let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                    return None;
                };
                let id = local_id_of(target)?;
                Some((id, (**target).clone(), value.clone()))
            })() else {
                index += 1;
                continue;
            };
            if uses.get(local_id) != 1 || Self::narrows_object(&local_expr, &assigned_value) {
                index += 1;
                continue;
            }
            let Some(use_index) =
                self.try_find_use(&statements, at, local_id, &assigned_value, &uses.guarded)
            else {
                index += 1;
                continue;
            };
            if Self::integer_receiver(&statements[use_index], local_id, &assigned_value)
                || Self::copied_value_receiver(&statements[use_index], &local_expr, &assigned_value)
                || Self::assigned_through_temporary(&statements[use_index], &local_expr)
                || Self::passed_by_ref(&statements[use_index], &local_expr, &assigned_value)
                || Self::writes_into_fresh_object(
                    &statements[use_index],
                    &assigned_value,
                    &local_expr,
                )
            {
                index += 1;
                continue;
            }
            let use_statement = statements[use_index].clone();
            let folded =
                Self::try_substitute(&use_statement, local_id, &assigned_value).or_else(|| {
                    self.try_sink(
                        &use_statement,
                        &statements[at].clone(),
                        local_id,
                        &assigned_value,
                        uses,
                        &stmt_non_null[at].clone(),
                    )
                });
            let Some(folded) = folded else {
                index += 1;
                continue;
            };
            statements[use_index] = folded;
            statements.remove(at);
            stmt_non_null.remove(at);
            // 退回一步：定义消失后，它前面那条语句与新的使用点又成了相邻的一对。
            index -= 2;
            index = index.max(-1);
            index += 1;
        }

        // 属性的复合赋值（`transform.position += v`）：局部只在这一句里当 setter 与同名
        // getter 的接收者时，把接收者代回两处，发射端写成复合赋值。
        let mut index: i32 = 0;
        while index + 1 < statements.len() as i32 {
            let at = index as usize;
            let composite = (|| -> Option<(i32, Arc<SemanticExpression>)> {
                let StructuredStatement::Semantic { statement: sem, .. } = &statements[at] else {
                    return None;
                };
                let SemanticStatementKind::Assign {
                    target,
                    value: receiver,
                } = &sem.kind
                else {
                    return None;
                };
                let local_id = local_id_of(target)?;
                if !matches!(target.ty, TypeConstraint::ManagedReference { .. }) {
                    return None;
                }
                if uses.get(local_id) != 2 || !Self::is_pure(receiver, true) {
                    return None;
                }
                let StructuredStatement::Semantic {
                    statement: use_sem, ..
                } = &statements[at + 1]
                else {
                    return None;
                };
                let SemanticStatementKind::Expression { value: use_value } = &use_sem.kind else {
                    return None;
                };
                let SemanticExpressionKind::Call {
                    receiver: Some(setter_receiver),
                    method: Some(setter_method),
                    arguments,
                    ..
                } = &use_value.kind
                else {
                    return None;
                };
                if arguments.len() != 1 {
                    return None;
                }
                let setter_receiver_id = local_id_of(setter_receiver)?;
                let setter = setter_method.name.clone();
                if setter_receiver_id != local_id || !setter.starts_with("set_") {
                    return None;
                }
                let updated = &arguments[0];
                let getter_call = Self::leftmost_getter(Arc::new(updated.clone()))?;
                let SemanticExpressionKind::Call {
                    receiver: Some(getter_receiver),
                    method: Some(getter_method),
                    arguments: getter_args,
                    ..
                } = &getter_call.kind
                else {
                    return None;
                };
                if !getter_args.is_empty() {
                    return None;
                }
                if local_id_of(getter_receiver)? != local_id {
                    return None;
                }
                let expected_getter = format!("get_{}", &setter[4..]);
                if getter_method.name.as_ref() != expected_getter.as_str() {
                    return None;
                }
                Some((local_id, receiver.clone()))
            })();
            if let Some((local_id, receiver)) = composite {
                let receiver_arc = receiver.clone();
                let use_statement = statements[at + 1].clone();
                statements[at + 1] = StructuredExpressionMap::map(
                    &use_statement,
                    &|node: Arc<SemanticExpression>| {
                        if local_id_of(&node) == Some(local_id) {
                            receiver_arc.clone()
                        } else {
                            node
                        }
                    },
                    None::<&fn(&SemanticStatement) -> SemanticStatement>,
                );
                statements.remove(at);
                index -= 1;
            }
            index += 1;
        }

        StructuredStatementFactory::block(statements)
    }

    /// 仅当更新式是发射端能收成复合赋值（`r.P += v`，只求值一次接收者）的运算时返回其最左
    /// 取值调用；避免把 `GetComponent<T>()` 这类调用盲目复制进一般双参函数导致重复求值。
    fn leftmost_getter(value: Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &value.kind {
            SemanticExpressionKind::Call {
                receiver: None,
                method: Some(method),
                arguments,
                ..
            } if matches!(
                method.name.as_ref(),
                "op_Addition"
                    | "op_Subtraction"
                    | "op_Multiply"
                    | "op_Division"
                    | "op_BitwiseAnd"
                    | "op_BitwiseOr"
                    | "op_ExclusiveOr"
            ) && arguments.len() == 2 =>
            {
                Some(Arc::new(arguments[0].clone()))
            }
            SemanticExpressionKind::Binary { operator, left, .. }
                if matches!(
                    operator.as_ref(),
                    "+" | "-" | "*" | "/" | "+f" | "-f" | "*f" | "/f" | "&" | "|" | "^"
                ) =>
            {
                Some(left.clone())
            }
            _ => None,
        }
    }

    /// 局部声明成比 object 更具体的类型、值却是 object（`Match m = en.Current`）：那是
    /// castclass / unbox.any 的结果。代进使用点类型就丢了。
    fn narrows_object(local: &SemanticExpression, value: &SemanticExpression) -> bool {
        let TypeConstraint::ManagedReference {
            ty: Some(owner), ..
        } = &value.ty
        else {
            return false;
        };
        if owner.namespace.as_ref() != "System" || owner.name.as_ref() != "Object" {
            return false;
        }
        match &local.ty {
            TypeConstraint::ManagedReference {
                ty: Some(owner), ..
            } => !(owner.namespace.as_ref() == "System" && owner.name.as_ref() == "Object"),
            TypeConstraint::ManagedReference { ty: None, .. }
            | TypeConstraint::ManagedValue { .. }
            | TypeConstraint::Enum { .. } => true,
            _ => false,
        }
    }

    /// 值类型局部是另一个变量的拷贝，又被当成实例方法的接收者或写的基址：拷贝是语义的一部分，
    /// 留着；值是调用结果这类临时值、调用的是属性取值时照常代。
    fn copied_value_receiver(
        use_statement: &StructuredStatement,
        local: &SemanticExpression,
        value: &SemanticExpression,
    ) -> bool {
        if !matches!(local.ty, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        if !matches!(
            value.kind,
            SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
        ) {
            return false;
        }
        let local_id = local_id_of(local);
        let called_on_local = StructuredExpressionWalk::all(use_statement)
            .iter()
            .any(|node| {
                let SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    inlined_accessor,
                    ..
                } = &node.kind
                else {
                    return false;
                };
                if *inlined_accessor == InlinedAccessorKind::Getter {
                    return false;
                }
                if ByRefFieldAddressFolding::is_read_only_instance_method(node) {
                    return false;
                }
                local_id_of(&Self::written_base(receiver)) == local_id && local_id.is_some()
            });
        if called_on_local {
            return true;
        }
        let StructuredStatement::Semantic { statement: sem, .. } = use_statement else {
            return false;
        };
        let SemanticStatementKind::Assign {
            target: written, ..
        } = &sem.kind
        else {
            return false;
        };
        if !matches!(written.kind, SemanticExpressionKind::Field { .. }) {
            return false;
        }
        local_id_of(&Self::written_base(written)) == local_id && local_id.is_some()
    }

    /// 值类型的临时值当写的基址或属性 setter 的接收者：C# 不许给非变量的成员赋值（CS1612），留着局部。
    fn assigned_through_temporary(
        use_statement: &StructuredStatement,
        local: &SemanticExpression,
    ) -> bool {
        if !matches!(local.ty, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        let local_id = local_id_of(local);
        let field_write =
            if let StructuredStatement::Semantic { statement: sem, .. } = use_statement {
                if let SemanticStatementKind::Assign {
                    target: written, ..
                } = &sem.kind
                    && matches!(written.kind, SemanticExpressionKind::Field { .. })
                {
                    local_id_of(&Self::written_base(written)) == local_id && local_id.is_some()
                } else {
                    false
                }
            } else {
                false
            };
        field_write
            || StructuredExpressionWalk::all(use_statement)
                .iter()
                .any(|node| {
                    let SemanticExpressionKind::Call {
                        receiver: Some(receiver),
                        method,
                        inlined_accessor,
                        ..
                    } = &node.kind
                    else {
                        return false;
                    };
                    local_id_of(receiver) == local_id
                        && local_id.is_some()
                        && (method.as_ref().is_some_and(|m| m.name.starts_with("set_"))
                            || *inlined_accessor == InlinedAccessorKind::Setter)
                })
    }

    /// 局部按 `ref` / `out` 传给调用：不能把右值代进去；栈格恢复出的真实栈拷贝也不能代回原存储。
    fn passed_by_ref(
        use_statement: &StructuredStatement,
        local: &SemanticExpression,
        value: &SemanticExpression,
    ) -> bool {
        let is_frame_copy = local
            .evidence
            .items()
            .iter()
            .any(|item| item.rule_id.as_ref() == FrameVariableRecovery::FRAME_VARIABLE_RULE);
        if !is_frame_copy && Self::is_addressable_storage(value) {
            return false;
        }
        let local_id = match local_id_of(local) {
            Some(id) => id,
            None => return false,
        };
        StructuredExpressionWalk::all(use_statement)
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } if !parameter_types.is_empty() => {
                    Self::contains_by_ref_local(arguments, parameter_types, local_id)
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } if !parameter_types.is_empty() => {
                    Self::contains_by_ref_local(arguments, parameter_types, local_id)
                }
                _ => false,
            })
    }

    fn is_addressable_storage(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::ArrayElement { .. } => true,
            SemanticExpressionKind::Field {
                is_static: true, ..
            } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => {
                matches!(receiver.ty, TypeConstraint::ManagedReference { .. })
                    || Self::is_addressable_storage(receiver)
            }
            _ => false,
        }
    }

    fn contains_by_ref_local(
        arguments: &[SemanticExpression],
        parameters: &[TypeConstraint],
        local_id: i32,
    ) -> bool {
        let count = arguments.len().min(parameters.len());
        (0..count).any(|index| {
            matches!(
                &parameters[index],
                TypeConstraint::ManagedByRef {
                    direction: ByRefDirection::Ref | ByRefDirection::Out,
                    ..
                }
            ) && local_id_of(&arguments[index]) == Some(local_id)
        })
    }

    /// 刚分配的对象是这次写的基址：写的是一个还要留着的变量，留着局部。
    fn writes_into_fresh_object(
        use_statement: &StructuredStatement,
        value: &SemanticExpression,
        local: &SemanticExpression,
    ) -> bool {
        if !matches!(
            value.kind,
            SemanticExpressionKind::NewArray { .. } | SemanticExpressionKind::NewObject { .. }
        ) {
            return false;
        }
        let StructuredStatement::Semantic { statement: sem, .. } = use_statement else {
            return false;
        };
        let SemanticStatementKind::Assign { target, .. } = &sem.kind else {
            return false;
        };
        let mut current: &SemanticExpression = target;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => {
                    current = receiver;
                }
                SemanticExpressionKind::ArrayElement { array, .. } => {
                    current = array;
                }
                _ => return local_id_of(current) == local_id_of(local),
            }
        }
    }

    fn written_base(target: &SemanticExpression) -> SemanticExpression {
        let mut current = target.clone();
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &current.kind
        {
            current = (**receiver).clone();
        }
        current
    }

    /// 整数值代进调用 / 字段 / 数组访问的接收者位置：留着局部，发射端还能按用法给它定型。
    fn integer_receiver(
        use_statement: &StructuredStatement,
        local_id: i32,
        value: &SemanticExpression,
    ) -> bool {
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || !matches!(value.ty, TypeConstraint::Integer { .. })
        {
            return false;
        }
        StructuredExpressionWalk::all(use_statement)
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    method,
                    ..
                } if local_id_of(receiver) == Some(local_id) => {
                    !(matches!(
                        value.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Local { .. }
                    ) || (matches!(
                        value.kind,
                        SemanticExpressionKind::Call {
                            method: Some(_),
                            ..
                        }
                    ) && Self::is_primitive_owner(
                        method.as_ref().map(|key| &key.declaring_type),
                    )))
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => local_id_of(receiver) == Some(local_id),
                SemanticExpressionKind::ArrayElement { array, .. } => {
                    local_id_of(array) == Some(local_id)
                }
                _ => false,
            })
    }

    fn is_primitive_owner(owner: Option<&TypeKey>) -> bool {
        let Some(owner) = owner else {
            return false;
        };
        owner.namespace.as_ref() == "System"
            && matches!(
                owner.name.as_ref(),
                "Boolean"
                    | "Char"
                    | "SByte"
                    | "Byte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "IntPtr"
                    | "UIntPtr"
            )
    }

    fn rewrite_nested(
        &self,
        statement: &StructuredStatement,
        uses: &UseCounts,
        non_null_parameters: &HashSet<i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => {
                self.rewrite_block(statement, uses, non_null_parameters)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                let after_cond =
                    self.add_dereferenced_parameters_in_expr(non_null_parameters, condition);
                let mut out = statement.clone();
                if let StructuredStatement::If {
                    then: new_then,
                    otherwise: new_otherwise,
                    ..
                } = &mut out
                {
                    **new_then = self.rewrite_block(then, uses, &after_cond);
                    if let Some(otherwise_block) = otherwise {
                        *new_otherwise = Some(Box::new(self.rewrite_block(
                            otherwise_block,
                            uses,
                            &after_cond,
                        )));
                    }
                }
                out
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                let after_cond =
                    self.add_dereferenced_parameters_in_expr(non_null_parameters, condition);
                let mut out = statement.clone();
                if let StructuredStatement::While { body: new_body, .. } = &mut out {
                    **new_body = self.rewrite_block(body, uses, &after_cond);
                }
                out
            }
            StructuredStatement::DoWhile { body, .. } => {
                let mut out = statement.clone();
                if let StructuredStatement::DoWhile { body: new_body, .. } = &mut out {
                    **new_body = self.rewrite_block(body, uses, non_null_parameters);
                }
                Self::into_condition(&out, &|id| uses.get(id) == 1)
            }
            StructuredStatement::For { body, .. } => {
                let mut out = statement.clone();
                if let StructuredStatement::For { body: new_body, .. } = &mut out {
                    **new_body = self.rewrite_block(body, uses, non_null_parameters);
                }
                out
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                let after_collection =
                    self.add_dereferenced_parameters_in_expr(non_null_parameters, collection);
                let mut out = statement.clone();
                if let StructuredStatement::ForEach { body: new_body, .. } = &mut out {
                    **new_body = self.rewrite_block(body, uses, &after_collection);
                }
                out
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                let after_initializer =
                    self.add_dereferenced_parameters_in_expr(non_null_parameters, initializer);
                let mut out = statement.clone();
                if let StructuredStatement::Using { body: new_body, .. } = &mut out {
                    **new_body = self.rewrite_block(body, uses, &after_initializer);
                }
                out
            }
            StructuredStatement::Switch { selector, .. } => {
                let after_selector =
                    self.add_dereferenced_parameters_in_expr(non_null_parameters, selector);
                let mut out = statement.clone();
                if let StructuredStatement::Switch { cases, default, .. } = &mut out {
                    let new_cases: Vec<StructuredStatement> = cases
                        .iter()
                        .map(|case| {
                            let mut case_out = case.clone();
                            if let StructuredStatement::SwitchCase { body, .. } = &mut case_out {
                                **body = self.rewrite_block(body, uses, &after_selector);
                            }
                            case_out
                        })
                        .collect();
                    *cases = Arc::from(new_cases);
                    **default = self.rewrite_block(default, uses, &after_selector);
                }
                out
            }
            StructuredStatement::Try { .. } => {
                let mut out = statement.clone();
                if let StructuredStatement::Try {
                    body,
                    handler,
                    catches,
                    finally,
                    ..
                } = &mut out
                {
                    **body = self.rewrite_block(body, uses, non_null_parameters);
                    **handler = self.rewrite_block(handler, uses, non_null_parameters);
                    if !catches.is_empty() {
                        let new_catches: Vec<_> = catches
                            .iter()
                            .map(|clause| {
                                let mut clause_out = clause.clone();
                                clause_out.body = Box::new(self.rewrite_block(
                                    &clause.body,
                                    uses,
                                    non_null_parameters,
                                ));
                                clause_out
                            })
                            .collect();
                        *catches = Arc::from(new_catches);
                    }
                    if let Some(fin) = finally {
                        **fin = self.rewrite_block(fin, uses, non_null_parameters);
                    }
                }
                out
            }
            other => other.clone(),
        }
    }

    /// 紧邻的使用点仍按原规则代入（调用也可以，副作用顺序不变）。值本身无副作用时，
    /// 还可以隔过不改它依赖的语句。
    fn try_find_use(
        &self,
        statements: &[StructuredStatement],
        definition: usize,
        local_id: i32,
        value: &SemanticExpression,
        guarded: &HashSet<i32>,
    ) -> Option<usize> {
        let first = definition + 1;
        if Self::uses_local(&statements[first], local_id) {
            return Some(first);
        }

        if !Self::is_pure(value, true) {
            for index in (definition + 1)..statements.len() {
                if Self::uses_local(&statements[index], local_id) {
                    return Some(index);
                }
                if !self.is_inert(&statements[index], value, local_id, guarded) {
                    return None;
                }
            }
            return None;
        }

        for index in (definition + 1)..statements.len() {
            if Self::uses_local(&statements[index], local_id) {
                return Some(index);
            }
            let StructuredStatement::Semantic { statement: sem, .. } = &statements[index] else {
                // 只在寄存器上算的值也能越过复合语句；读内存的纯值还要复合语句改不了它读的内存。
                if self.touches(&statements[index], value, local_id)
                    || (!Self::is_register_value(value)
                        && !self.preserves(&statements[index], value, local_id, false))
                {
                    return None;
                }
                continue;
            };
            if self.clobbers(sem, value, local_id) {
                return None;
            }
        }
        None
    }
    /// 唯一的使用点在复合语句里面：把定义挪进去，在那一层接着代。只有不会抛、读到的东西在
    /// 那里不会变的值才可以，复合语句里不改写这个局部和它读的局部 / 形参、不改写它读的 this 字段。
    fn try_sink(
        &self,
        use_statement: &StructuredStatement,
        definition: &StructuredStatement,
        local_id: i32,
        value: &SemanticExpression,
        uses: &UseCounts,
        non_null_parameters: &HashSet<i32>,
    ) -> Option<StructuredStatement> {
        if matches!(use_statement, StructuredStatement::Semantic { .. }) {
            return None;
        }

        // 将紧邻 try 块之前的已知非空对象字段预读安全下沉到 try 体首句最左求值位。
        if let StructuredStatement::Try {
            is_finally,
            finally,
            body,
            ..
        } = use_statement
        {
            let body_statements: Vec<StructuredStatement> = match &**body {
                StructuredStatement::Block { statements, .. } => statements.to_vec(),
                _ => Vec::new(),
            };
            let first_folded = if !body_statements.is_empty() {
                Self::try_substitute(&body_statements[0], local_id, value)
            } else {
                None
            };
            let catches_use_local = use_statement.try_all_catches().iter().any(|clause| {
                Self::uses_local(&clause.body, local_id)
                    || clause.filter.as_ref().is_some_and(|filter| {
                        SemanticExpressionWalk::all(Some(filter))
                            .iter()
                            .any(|n| local_id_of(n) == Some(local_id))
                    })
            });
            if *is_finally
                || finally.is_some()
                || body_statements.is_empty()
                || !Self::uses_local(body, local_id)
                || catches_use_local
                || !self.can_safely_sink_into_try(value, non_null_parameters)
                || self.touches(use_statement, value, local_id)
                || first_folded.is_none()
            {
                return None;
            }
            let first_folded = first_folded.expect("checked above");
            let mut out = use_statement.clone();
            if let StructuredStatement::Try { body: new_body, .. } = &mut out {
                let mut new_statements = body_statements;
                new_statements[0] = first_folded;
                let evidence = match &**new_body {
                    StructuredStatement::Block { evidence, .. } => evidence.clone(),
                    _ => new_statements
                        .first()
                        .map(|s| s.evidence().clone())
                        .unwrap_or_else(EvidenceSet::empty),
                };
                **new_body = StructuredStatement::Block {
                    statements: Arc::from(new_statements),
                    evidence,
                };
            }
            return Some(out);
        }

        if !SemanticSubstitution::cannot_throw(value)
            || self.touches(use_statement, value, local_id)
            || Self::may_write_read_fields(use_statement, value)
        {
            return None;
        }

        if matches!(
            use_statement,
            StructuredStatement::While { .. }
                | StructuredStatement::DoWhile { .. }
                | StructuredStatement::For { .. }
                | StructuredStatement::ForEach { .. }
        ) && !Self::is_atomic_read(value)
            && !Self::is_single_operation(value)
        {
            return None;
        }

        // Into(block)：把定义放进块开头，由那一层的代入接着收。
        let into = |block: &StructuredStatement| -> StructuredStatement {
            let mut items: Vec<StructuredStatement> = vec![definition.clone()];
            match block {
                StructuredStatement::Block { statements, .. } => items.extend(statements.to_vec()),
                other => items.push(other.clone()),
            }
            let extended = StructuredStatementFactory::block(items);
            self.rewrite_block(&extended, uses, non_null_parameters)
        };
        let in_block = |block: Option<&StructuredStatement>| -> bool {
            block.is_some_and(|block| Self::uses_local(block, local_id))
        };
        let in_expression = |expression: &Arc<SemanticExpression>| -> bool {
            SemanticExpressionWalk::all(Some(expression))
                .iter()
                .any(|node| local_id_of(node) == Some(local_id))
        };
        let substituted =
            |expression: &Arc<SemanticExpression>| -> Option<Arc<SemanticExpression>> {
                SemanticSubstitution::try_leftmost_expression(
                    expression,
                    local_id,
                    &Arc::new(value.clone()),
                    true,
                )
            };

        match use_statement {
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                if in_block(Some(then)) {
                    let mut out = use_statement.clone();
                    if let StructuredStatement::If { then: new_then, .. } = &mut out {
                        **new_then = into(then);
                    }
                    return Some(out);
                }
                if in_block(otherwise.as_deref()) {
                    let mut out = use_statement.clone();
                    if let StructuredStatement::If {
                        otherwise: new_otherwise,
                        ..
                    } = &mut out
                    {
                        if let Some(otherwise_block) = otherwise {
                            *new_otherwise = Some(Box::new(into(otherwise_block)));
                        }
                    }
                    return Some(out);
                }
                None
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                if in_expression(condition) {
                    let while_condition = substituted(condition)?;
                    let mut out = use_statement.clone();
                    if let StructuredStatement::While {
                        condition: new_condition,
                        ..
                    } = &mut out
                    {
                        *new_condition = while_condition;
                    }
                    return Some(out);
                }
                if in_block(Some(body)) {
                    let mut out = use_statement.clone();
                    if let StructuredStatement::While { body: new_body, .. } = &mut out {
                        **new_body = into(body);
                    }
                    return Some(out);
                }
                None
            }
            StructuredStatement::DoWhile {
                condition, body, ..
            } => {
                if in_expression(condition) {
                    let do_condition = substituted(condition)?;
                    let mut out = use_statement.clone();
                    if let StructuredStatement::DoWhile {
                        condition: new_condition,
                        ..
                    } = &mut out
                    {
                        *new_condition = do_condition;
                    }
                    return Some(out);
                }
                if in_block(Some(body)) {
                    let mut out = use_statement.clone();
                    if let StructuredStatement::DoWhile { body: new_body, .. } = &mut out {
                        **new_body = into(body);
                    }
                    return Some(out);
                }
                None
            }
            StructuredStatement::For {
                condition, body, ..
            } => {
                if in_expression(condition) {
                    let for_condition = substituted(condition)?;
                    let mut out = use_statement.clone();
                    if let StructuredStatement::For {
                        condition: new_condition,
                        ..
                    } = &mut out
                    {
                        *new_condition = for_condition;
                    }
                    return Some(out);
                }
                if in_block(Some(body)) {
                    let mut out = use_statement.clone();
                    if let StructuredStatement::For { body: new_body, .. } = &mut out {
                        **new_body = into(body);
                    }
                    return Some(out);
                }
                None
            }
            StructuredStatement::ForEach { body, .. } => {
                if in_block(Some(body)) {
                    let mut out = use_statement.clone();
                    if let StructuredStatement::ForEach { body: new_body, .. } = &mut out {
                        **new_body = into(body);
                    }
                    return Some(out);
                }
                None
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for (case_index, case) in cases.iter().enumerate() {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        continue;
                    };
                    if in_block(Some(body)) {
                        let mut out = use_statement.clone();
                        if let StructuredStatement::Switch {
                            cases: new_cases, ..
                        } = &mut out
                        {
                            let mut new_cases_vec: Vec<StructuredStatement> = new_cases.to_vec();
                            if let StructuredStatement::SwitchCase { body: new_body, .. } =
                                &mut new_cases_vec[case_index]
                            {
                                **new_body = into(body);
                            }
                            *new_cases = Arc::from(new_cases_vec);
                        }
                        return Some(out);
                    }
                }
                if in_block(Some(default)) {
                    let mut out = use_statement.clone();
                    if let StructuredStatement::Switch {
                        default: new_default,
                        ..
                    } = &mut out
                    {
                        **new_default = into(default);
                    }
                    return Some(out);
                }
                None
            }
            _ => None,
        }
    }

    /// 值读的 this 字段可能在复合语句里被改写：有调用（按契约无副作用的库函数、转换除外）、
    /// 分配、未知的内建 / 存储，或者写了同名字段（不管接收者是谁）。
    fn may_write_read_fields(statement: &StructuredStatement, value: &SemanticExpression) -> bool {
        let wrapped = Arc::new(value.clone());
        let fields: HashSet<_> = SemanticExpressionWalk::all(Some(&wrapped))
            .iter()
            .filter_map(|node| {
                let SemanticExpressionKind::Field { key, receiver, .. } = &node.kind else {
                    return None;
                };
                match receiver.as_deref() {
                    Some(receiver)
                        if matches!(
                            &receiver.kind,
                            SemanticExpressionKind::Parameter { index: -1, .. }
                        ) =>
                    {
                        Some(key.clone())
                    }
                    _ => None,
                }
            })
            .collect();
        if fields.is_empty() {
            return false;
        }

        let assignment_clobbers = Self::structured_statements(statement)
            .iter()
            .flat_map(|item| Self::assignments(item))
            .any(|item| {
                matches!(item.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    || (matches!(
                        &item.kind,
                        SemanticStatementKind::Assign { target, .. }
                            if matches!(
                                target.kind,
                                SemanticExpressionKind::Field { .. }
                                    | SemanticExpressionKind::ArrayElement { .. }
                            )
                    ) && {
                        let SemanticStatementKind::Assign { target, .. } = &item.kind else {
                            return false;
                        };
                        ManagedAliasing::may_change(target, &wrapped)
                    })
            });
        assignment_clobbers
            || StructuredExpressionWalk::all(statement)
                .iter()
                .any(|node| match &node.kind {
                    SemanticExpressionKind::Call {
                        inlined_accessor, ..
                    } => {
                        !KnownPureCalls::is_pure(node)
                            && !KnownPureCalls::is_read_only(node)
                            && !Self::is_conversion_operator(node)
                            && *inlined_accessor != InlinedAccessorKind::Getter
                    }
                    SemanticExpressionKind::NewObject { .. } => {
                        !KnownPureCalls::is_pure_new_object(node)
                    }
                    SemanticExpressionKind::NewArray { .. }
                    | SemanticExpressionKind::Await { .. } => true,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                        !SemanticSubstitution::is_select(name) && !Self::is_conversion_name(name)
                    }
                    _ => false,
                })
    }

    /// 这一句自己的语义语句（for 的初值、步进也算）；子语句由调用方另走。
    fn assignments(statement: &StructuredStatement) -> Vec<SemanticStatement> {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => vec![sem.clone()],
            StructuredStatement::For {
                initializer,
                iterator,
                ..
            } => vec![initializer.clone(), iterator.clone()],
            _ => Vec::new(),
        }
    }

    /// 一次运算、操作数都是不带运算的读：二元运算或一次调用。
    fn is_single_operation(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_atomic_read(left) && Self::is_atomic_read(right)
            }
            SemanticExpressionKind::Call { arguments, .. } => arguments
                .iter()
                .all(|argument| Self::is_atomic_read(argument)),
            _ => false,
        }
    }

    /// 不带运算的读：常数、局部、形参、字段，及它们的数值转换。
    fn is_atomic_read(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. } => true,
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "int_convert"
                        | "uint_convert"
                        | "float_convert"
                        | "truncate"
                        | "zero_extend"
                        | "sign_extend"
                ) =>
            {
                Self::is_atomic_read(operand)
            }
            _ => false,
        }
    }

    /// do-while 的条件紧接着体末求值：体末一句 `t = E`、t 只在条件里读这一次时代进条件。
    /// E 有副作用（调用）也一样；体里没有本循环的 continue。
    fn into_condition(
        loop_statement: &StructuredStatement,
        read_once: &dyn Fn(i32) -> bool,
    ) -> StructuredStatement {
        let StructuredStatement::DoWhile {
            body, condition, ..
        } = loop_statement
        else {
            return loop_statement.clone();
        };
        let StructuredStatement::Block { statements, .. } = &**body else {
            return loop_statement.clone();
        };
        let last = StructuredContinuation::previous_visible(statements, statements.len() as i32);
        if last < 0 {
            return loop_statement.clone();
        }
        let last_statement = &statements[last as usize];
        let StructuredStatement::Semantic { statement: sem, .. } = last_statement else {
            return loop_statement.clone();
        };
        let SemanticStatementKind::Assign { target, value } = &sem.kind else {
            return loop_statement.clone();
        };
        let Some(local_id) = local_id_of(target) else {
            return loop_statement.clone();
        };
        if !read_once(local_id)
            || Self::narrows_object(target, value)
            || statements.iter().any(Self::continues_here)
        {
            return loop_statement.clone();
        }
        let Some(new_condition) =
            SemanticSubstitution::try_leftmost_expression(condition, local_id, value, true)
        else {
            return loop_statement.clone();
        };
        let mut remaining: Vec<StructuredStatement> = Vec::new();
        for (index, item) in statements.iter().enumerate() {
            if index != last as usize {
                remaining.push(item.clone());
            }
        }
        let mut out = loop_statement.clone();
        if let StructuredStatement::DoWhile {
            body: new_body,
            condition: new_condition_field,
            ..
        } = &mut out
        {
            **new_body = StructuredStatementFactory::block(remaining);
            *new_condition_field = new_condition;
        }
        out
    }

    /// 循环旋转留下的条件预载：`v = E; while (C(v)) { …; v = E; }` 写回条件 `while (C(E))`，
    /// 求值的次数与时刻都不变。返回循环前那份的位置与改好的循环。
    fn latched_condition(
        &self,
        statements: &[StructuredStatement],
        at: usize,
        uses: &UseCounts,
        loop_statement: &StructuredStatement,
    ) -> Option<(usize, StructuredStatement)> {
        let StructuredStatement::While {
            condition, body, ..
        } = loop_statement
        else {
            return None;
        };
        let StructuredStatement::Block {
            statements: body_statements,
            ..
        } = &**body
        else {
            return None;
        };
        let body_items: Vec<StructuredStatement> = body_statements.to_vec();
        let trailing = !body_items.is_empty()
            && matches!(
                body_items.last(),
                Some(StructuredStatement::Continue { .. })
            );

        let mut condition_locals: Vec<i32> = Vec::new();
        for node in SemanticExpressionWalk::all(Some(condition)) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && !condition_locals.contains(id)
            {
                condition_locals.push(*id);
            }
        }

        for id in condition_locals {
            let latch_end = if trailing {
                body_items.len() - 1
            } else {
                body_items.len()
            };
            let latch = self.reaching(&body_items, latch_end, id, &uses.guarded);
            let preload = self.reaching(statements, at, id, &uses.guarded);
            if uses.get(id) != 1 || latch < 0 || preload < 0 {
                continue;
            }
            let (local_expr, value) = {
                let StructuredStatement::Semantic { statement: sem, .. } =
                    &statements[preload as usize]
                else {
                    continue;
                };
                let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                    continue;
                };
                (target.clone(), value.clone())
            };
            let again = {
                let StructuredStatement::Semantic { statement: sem, .. } =
                    &body_items[latch as usize]
                else {
                    continue;
                };
                let SemanticStatementKind::Assign { value, .. } = &sem.kind else {
                    continue;
                };
                value.clone()
            };
            if !StructuralEquality::equal_expression(&value, &again)
                || Self::narrows_object(&local_expr, &value)
            {
                continue;
            }

            // rest 是去掉 latch 的体（尾随 continue 还在里面，C# 的返回体保留它）。
            let mut rest: Vec<StructuredStatement> = Vec::new();
            for (index, item) in body_items.iter().enumerate() {
                if index != latch as usize {
                    rest.push(item.clone());
                }
            }
            let mut rest_without_trailing = rest.clone();
            if trailing && !rest_without_trailing.is_empty() {
                rest_without_trailing.pop();
            }
            if rest_without_trailing.iter().any(Self::continues_here)
                || StructuredLabels::contains_jump_or_label(loop_statement)
                || StructuredLocalWrites::writes(
                    &StructuredStatementFactory::block(rest.clone()),
                    id,
                )
            {
                continue;
            }
            let Some(new_condition) =
                SemanticSubstitution::try_leftmost_expression(condition, id, &value, true)
            else {
                continue;
            };
            let mut out = loop_statement.clone();
            if let StructuredStatement::While {
                condition: new_condition_field,
                body: new_body,
                ..
            } = &mut out
            {
                *new_condition_field = new_condition;
                **new_body = StructuredStatementFactory::block(rest);
            }
            return Some((preload as usize, out));
        }
        None
    }

    /// `end` 之前最近一句给局部 `id` 赋值的 `v = E` 的位置：它与 end 之间的语句都不提到 v、
    /// 对 E 惰性；没有这样一句为 -1。
    fn reaching(
        &self,
        items: &[StructuredStatement],
        end: usize,
        id: i32,
        guarded: &HashSet<i32>,
    ) -> i32 {
        let mut index = end as i32 - 1;
        while index >= 0
            && !StructuredExpressionWalk::all(&items[index as usize])
                .iter()
                .any(|node| local_id_of(node) == Some(id))
        {
            index -= 1;
        }
        if index < 0 {
            return -1;
        }
        let value = {
            let StructuredStatement::Semantic { statement: sem, .. } = &items[index as usize]
            else {
                return -1;
            };
            let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                return -1;
            };
            if local_id_of(target) != Some(id) {
                return -1;
            }
            value.clone()
        };
        for between in (index as usize + 1)..end {
            if !self.is_inert(&items[between], &value, id, guarded) {
                return -1;
            }
        }
        index
    }

    /// 本循环的 continue：内层循环里的属于它们自己，switch 里的仍是本循环的。
    fn continues_here(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Continue { .. } => true,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::continues_here)
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::continues_here(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::continues_here(otherwise))
            }
            StructuredStatement::Using { body, .. } => Self::continues_here(body),
            StructuredStatement::Try { body, handler, .. } => {
                Self::continues_here(body) || Self::continues_here(handler)
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return false;
                    };
                    Self::continues_here(body)
                }) || Self::continues_here(default)
            }
            _ => false,
        }
    }

    /// 只在寄存器上算：局部、形参、常数与它们的运算 / 转换 / 选择，以及按契约无副作用的库函数，
    /// 不读内存、不调用有副作用的东西。
    fn is_register_value(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { .. } => {
                if KnownPureCalls::is_constant_field(expression) {
                    return true;
                }
                match ManagedAliasing::projected_value(expression) {
                    Some(projected) => Self::is_register_value(&projected),
                    None => false,
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                    && !matches!(expression.ty, TypeConstraint::Float { .. })
                {
                    return false;
                }
                Self::is_register_value(left) && Self::is_register_value(right)
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "unbox"
                        | "box"
                ) && (operator.as_ref() != "cast"
                    || matches!(
                        expression.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    ))
                    && Self::is_register_value(operand)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if SemanticSubstitution::is_select(name) => {
                arguments.iter().all(Self::is_register_value)
            }
            SemanticExpressionKind::Call { arguments, .. }
                if KnownPureCalls::is_pure(expression) =>
            {
                arguments.iter().all(Self::is_register_value)
            }
            _ => false,
        }
    }

    /// 复合语句可能改到 `value` 读的局部 / 形参或被代的局部：写（含 ref / out）、跳转 / 标签、
    /// 提到它们的 lambda。
    fn touches(
        &self,
        statement: &StructuredStatement,
        value: &SemanticExpression,
        local_id: i32,
    ) -> bool {
        let wrapped = Arc::new(value.clone());
        let reads = SemanticExpressionWalk::all(Some(&wrapped));
        let mut locals: HashSet<i32> = HashSet::new();
        let mut parameters: HashSet<i32> = HashSet::new();
        for node in &reads {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    parameters.insert(*index);
                }
                _ => {}
            }
        }
        locals.insert(local_id);
        StructuredLabels::contains_jump_or_label(statement)
            || (self.reads_captured(value)
                && StructuredExpressionWalk::all(statement)
                    .iter()
                    .any(|node| matches!(node.kind, SemanticExpressionKind::Call { .. })))
            || locals
                .iter()
                .any(|id| StructuredLocalWrites::writes(statement, *id))
            || parameters.iter().any(|index| {
                Self::structured_statements(statement)
                    .iter()
                    .any(|item| match item {
                        StructuredStatement::Semantic { statement: sem, .. } => {
                            Self::writes_parameter(sem, *index)
                        }
                        StructuredStatement::For {
                            initializer,
                            iterator,
                            ..
                        } => {
                            Self::writes_parameter(initializer, *index)
                                || Self::writes_parameter(iterator, *index)
                        }
                        _ => false,
                    })
                    || StructuredExpressionWalk::all(statement).iter().any(|node| {
                        matches!(node.kind, SemanticExpressionKind::Call { .. })
                            && Self::passes_parameter(node, *index)
                    })
            })
            || StructuredExpressionWalk::all(statement)
                .iter()
                .filter(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
                .any(|lambda| {
                    SemanticExpressionWalk::all(Some(lambda))
                        .iter()
                        .any(|node| match &node.kind {
                            SemanticExpressionKind::Local { id, .. } => locals.contains(id),
                            SemanticExpressionKind::Parameter { index, .. } => {
                                parameters.contains(index)
                            }
                            _ => false,
                        })
                })
    }

    /// 语句写 `value` 读的局部 / 形参：整句赋值的目标，或经 ref / out（值类型局部按地址）交给调用。
    fn writes_read(statement: &SemanticStatement, value: &SemanticExpression) -> bool {
        let wrapped = Arc::new(value.clone());
        SemanticExpressionWalk::all(Some(&wrapped))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    StructuredLocalWrites::writes_statement(statement, *id)
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    Self::writes_parameter(statement, *index)
                }
                _ => false,
            })
    }

    fn writes_parameter(statement: &SemanticStatement, index: i32) -> bool {
        let assigned_to_parameter =
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                Self::rooted_at_parameter(target, index)
            } else {
                false
            };
        assigned_to_parameter
            || SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|node| {
                    matches!(node.kind, SemanticExpressionKind::Call { .. })
                        && Self::passes_parameter(node, index)
                })
    }

    /// 写到这个位置就是改写形参 `index`：形参本身，或按值传入的值类型形参里的字段（逐层）。
    fn rooted_at_parameter(target: &SemanticExpression, index: i32) -> bool {
        match &target.kind {
            SemanticExpressionKind::Parameter { index: found, .. } => *found == index,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                Self::rooted_at_parameter(receiver, index)
            }
            _ => false,
        }
    }

    /// 形参 `index` 按 ref / out 交给这次调用（签名已知时按形参类型）。
    fn passes_parameter(call: &SemanticExpression, index: i32) -> bool {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };
        !parameter_types.is_empty()
            && arguments.iter().enumerate().any(|(position, argument)| {
                matches!(
                    &argument.kind,
                    SemanticExpressionKind::Parameter { index: passed, .. } if *passed == index
                ) && position < parameter_types.len()
                    && matches!(
                        parameter_types[position],
                        TypeConstraint::ManagedByRef { .. }
                    )
            })
    }

    fn uses_local(statement: &StructuredStatement, local_id: i32) -> bool {
        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        Self::count_statement(statement, &mut uses);
        uses.get(&local_id).copied().unwrap_or(0) > 0
    }
    /// `read_only_calls`：只读的引擎调用（`KnownPureCalls::is_read_only`）也算——它不写，但读引擎状态。
    fn is_pure(expression: &SemanticExpression, read_only_calls: bool) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_pure(receiver, read_only_calls),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::is_pure(array, read_only_calls)
                    && Self::is_pure(index, read_only_calls)
                    && second
                        .as_ref()
                        .map_or(true, |second| Self::is_pure(second, read_only_calls))
                    && (extra_indices.is_empty()
                        || extra_indices
                            .iter()
                            .all(|extra| Self::is_pure(extra, read_only_calls)))
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_pure(left, read_only_calls) && Self::is_pure(right, read_only_calls)
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ) && Self::is_pure(operand, read_only_calls)
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } if Self::is_conversion_operator(expression) => {
                receiver
                    .as_ref()
                    .map_or(true, |receiver| Self::is_pure(receiver, read_only_calls))
                    && arguments
                        .iter()
                        .all(|argument| Self::is_pure(argument, read_only_calls))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_conversion_name(name) => arguments
                .iter()
                .all(|argument| Self::is_pure(argument, read_only_calls)),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if SemanticSubstitution::is_select(name) => arguments
                .iter()
                .all(|argument| Self::is_pure(argument, read_only_calls)),
            SemanticExpressionKind::Call { arguments, .. }
                if KnownPureCalls::is_pure(expression) =>
            {
                arguments
                    .iter()
                    .all(|argument| Self::is_pure(argument, read_only_calls))
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } if KnownPureCalls::is_pure_value_query(expression) => {
                receiver
                    .as_ref()
                    .is_some_and(|receiver| Self::is_pure(receiver, read_only_calls))
                    && arguments
                        .iter()
                        .all(|argument| Self::is_pure(argument, read_only_calls))
            }
            // 内联访问器折回的取值（二进制里只是一次实例字段读）与字段读一样。
            SemanticExpressionKind::Call { receiver, .. }
                if InlinedAccessorPurity::is_pure_load(expression) =>
            {
                receiver
                    .as_ref()
                    .is_some_and(|receiver| Self::is_pure(receiver, read_only_calls))
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } if read_only_calls && KnownPureCalls::is_read_only(expression) => {
                receiver
                    .as_ref()
                    .map_or(true, |receiver| Self::is_pure(receiver, read_only_calls))
                    && arguments
                        .iter()
                        .all(|argument| Self::is_pure(argument, read_only_calls))
            }
            // Unity 数学值类型的构造：就地构造、不分配，构造器只写这颗新值的字段。
            SemanticExpressionKind::NewObject { arguments, .. }
                if KnownPureCalls::is_pure_new_object(expression) =>
            {
                arguments
                    .iter()
                    .all(|argument| Self::is_pure(argument, read_only_calls))
            }
            _ => false,
        }
    }

    /// 仅把已知无副作用的 BCL / Unity 数学值类型转换运算符和内建 IR 转换视作纯转换；
    /// 任意用户自定义的 `op_Implicit`/`op_Explicit` 可能抛异常、写状态或读可变字段，绝不盲目当成纯调用！
    fn is_conversion_operator(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        let name: &str = match method {
            Some(method) => &method.name,
            None => display_name,
        };
        let simple = match name.rfind('.') {
            Some(dot) => &name[dot + 1..],
            None => name,
        };
        if matches!(simple, "int_convert" | "float_convert" | "abi.return_cast") {
            return true;
        }
        if !matches!(
            simple,
            "op_Implicit" | "op_Explicit" | "op_CheckedExplicit" | "op_UncheckedExplicit"
        ) {
            return false;
        }
        let Some(method) = method else {
            return false;
        };
        let owner = &method.declaring_type;
        if (owner.namespace.as_ref() == "UnityEngine"
            && matches!(
                owner.name.as_ref(),
                "Vector2"
                    | "Vector3"
                    | "Vector4"
                    | "Color"
                    | "Color32"
                    | "Vector2Int"
                    | "Vector3Int"
                    | "LayerMask"
            ))
            || (owner.namespace.as_ref() == "System"
                && matches!(
                    owner.name.as_ref(),
                    "Decimal"
                        | "IntPtr"
                        | "UIntPtr"
                        | "Index"
                        | "Range"
                        | "Half"
                        | "Int128"
                        | "UInt128"
                ))
        {
            return true;
        }

        // 值类型包装与基元或值类型之间的单实参转换运算符：只做按值解码/封装；
        // 引用类型用户自定义转换（可能读堆/抛 NRE）绝不放行。
        receiver.is_none()
            && arguments.len() == 1
            && matches!(
                call.ty,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            )
            && (matches!(call.ty, TypeConstraint::ManagedValue { .. })
                || matches!(arguments[0].ty, TypeConstraint::ManagedValue { .. }))
    }

    fn is_conversion_name(name: &str) -> bool {
        let simple = match name.rfind('.') {
            Some(dot) => &name[dot + 1..],
            None => name,
        };
        matches!(simple, "int_convert" | "float_convert" | "abi.return_cast")
    }

    fn clobbers(
        &self,
        statement: &SemanticStatement,
        value: &SemanticExpression,
        local_id: i32,
    ) -> bool {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let Some(target_id) = local_id_of(target)
            && (target_id == local_id || Self::reads_local(value, target_id))
        {
            return true;
        }

        if Self::writes_read(statement, value) {
            return true;
        }

        let value_arc = Arc::new(value.clone());
        let heap_write =
            (matches!(
                &statement.kind,
                SemanticStatementKind::Assign { target, .. }
                    if matches!(
                        target.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    )
            ) && {
                let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                    return false;
                };
                ManagedAliasing::may_change(target, &value_arc)
            }) || (matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && Self::touches_heap(value));
        if heap_write {
            return true;
        }

        ((Self::touches_heap(value) || self.reads_captured(value)) && Self::has_call(statement))
            || {
                let wrapped = Arc::new(value.clone());
                SemanticExpressionWalk::all(Some(&wrapped))
                    .iter()
                    .any(|node| {
                        StructuredLocalWrites::stack_root(node)
                            .is_some_and(|root| StructuredLocalWrites::hands_out(statement, &root))
                    })
            }
    }

    /// 复合语句改不了纯值 `value` 读的内存：每句都不 Clobbers 它、条件里没有调用；走不到后面
    /// 的臂（以 return / throw 结尾，不在内层循环里时以 break / continue 结尾）不用管。
    fn preserves(
        &self,
        statement: &StructuredStatement,
        value: &SemanticExpression,
        local_id: i32,
        in_loop: bool,
    ) -> bool {
        let quiet = |condition: &Arc<SemanticExpression>| -> bool {
            !Self::has_call(&SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: condition.clone(),
                },
                evidence: condition.evidence.clone(),
            })
        };
        let arm = |block: &StructuredStatement| -> bool {
            (Self::leaves(block, in_loop) && SemanticSubstitution::cannot_throw(value))
                || self.preserves(block, value, local_id, in_loop)
        };
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                !self.clobbers(sem, value, local_id)
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .all(|item| self.preserves(item, value, local_id, in_loop)),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence: _,
            } => {
                quiet(condition)
                    && arm(then)
                    && otherwise.as_ref().map_or(true, |otherwise| arm(otherwise))
            }
            StructuredStatement::While {
                condition, body, ..
            } => quiet(condition) && self.preserves(body, value, local_id, true),
            StructuredStatement::DoWhile {
                body, condition, ..
            } => quiet(condition) && self.preserves(body, value, local_id, true),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                !self.clobbers(initializer, value, local_id)
                    && !self.clobbers(iterator, value, local_id)
                    && quiet(condition)
                    && self.preserves(body, value, local_id, true)
            }
            StructuredStatement::Break { .. } | StructuredStatement::Continue { .. } => true,
            _ => false,
        }
    }

    /// 块走不到后面：末句是 return / throw；不在内层循环里时 break / continue 也是。
    fn leaves(block: &StructuredStatement, in_loop: bool) -> bool {
        let StructuredStatement::Block { statements, .. } = block else {
            return false;
        };
        let Some(last) = statements.last() else {
            return false;
        };
        match last {
            StructuredStatement::Semantic { statement: sem, .. } => matches!(
                sem.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::Break { .. } | StructuredStatement::Continue { .. } => !in_loop,
            StructuredStatement::Block { .. } => Self::leaves(last, in_loop),
            _ => false,
        }
    }

    /// 有副作用的值挪到它后面求值也看不出差别的语句：给一个局部赋只在寄存器上算、不会抛的值，
    /// 值不读这个局部，值也不经 ref / out 改写这句读的局部 / 形参；这个局部不在 try 体里赋值。
    /// 赋的正是被代的局部时不行：后面读到的是这次的新值。
    fn is_inert(
        &self,
        statement: &StructuredStatement,
        value: &SemanticExpression,
        local_id: i32,
        guarded: &HashSet<i32>,
    ) -> bool {
        let StructuredStatement::Semantic { statement: sem, .. } = statement else {
            return false;
        };
        let SemanticStatementKind::Assign {
            target,
            value: assigned,
        } = &sem.kind
        else {
            return false;
        };
        let Some(target_id) = local_id_of(target) else {
            return false;
        };
        if target_id == local_id
            || guarded.contains(&target_id)
            || self
                .captured
                .as_ref()
                .is_some_and(|captured| !captured.is_empty() && captured.contains(&target_id))
            || !Self::is_register_value(assigned)
            || !SemanticSubstitution::cannot_throw(assigned)
        {
            return false;
        }
        // 值经 ref / out 写这个局部也得提到它：ReadsLocal 一并挡住。
        !Self::reads_local(value, target_id)
            && !Self::writes_read(
                &SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(value.clone()),
                    },
                    evidence: value.evidence.clone(),
                },
                assigned,
            )
    }

    fn reads_local(expression: &SemanticExpression, local_id: i32) -> bool {
        let wrapped = Arc::new(expression.clone());
        SemanticExpressionWalk::all(Some(&wrapped))
            .iter()
            .any(|item| local_id_of(item) == Some(local_id))
    }

    /// 读内存的求值。按值存放的值类型局部 / 形参里的字段不算，读的东西不会变的字段读也不算。
    fn touches_heap(expression: &SemanticExpression) -> bool {
        let wrapped = Arc::new(expression.clone());
        SemanticExpressionWalk::all(Some(&wrapped))
            .iter()
            .any(|item| {
                matches!(
                    item.kind,
                    SemanticExpressionKind::ArrayElement { .. }
                        | SemanticExpressionKind::NewArray { .. }
                ) || (matches!(item.kind, SemanticExpressionKind::Field { .. })
                    && StructuredLocalWrites::stack_root(item).is_none()
                    && ManagedAliasing::projected_value(item).is_none())
                    || (matches!(item.kind, SemanticExpressionKind::NewObject { .. })
                        && !KnownPureCalls::is_pure_new_object(item))
                    || (matches!(item.kind, SemanticExpressionKind::Call { .. })
                        && !KnownPureCalls::is_pure(item))
                    || (matches!(
                        &item.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.as_ref() != "Default"
                    ) && !SemanticSubstitution::is_select(match &item.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref(),
                        _ => "",
                    }))
            })
    }

    /// 语句里有可能改写状态的求值：调用（按契约无副作用的库函数、只读的引擎取值、内联访问器
    /// 折回的取值除外）、分配、lambda、未建模的内建（选择、Default 除外）。
    fn has_call(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|item| {
                let non_getter_call = matches!(&item.kind, SemanticExpressionKind::Call { inlined_accessor, .. } if *inlined_accessor != InlinedAccessorKind::Getter);
                matches!(
                    item.kind,
                    SemanticExpressionKind::NewArray { .. } | SemanticExpressionKind::Lambda { .. }
                ) || (matches!(item.kind, SemanticExpressionKind::NewObject { .. })
                    && !KnownPureCalls::is_pure_new_object(item))
                    || (non_getter_call
                        && !KnownPureCalls::is_pure(item)
                        && !KnownPureCalls::is_read_only(item))
                    || (matches!(
                        &item.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.as_ref() != "Default"
                    ) && !SemanticSubstitution::is_select(match &item.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref(),
                        _ => "",
                    }))
            })
    }

    fn try_substitute(
        statement: &StructuredStatement,
        local_id: i32,
        value: &SemanticExpression,
    ) -> Option<StructuredStatement> {
        let value_arc = Arc::new(value.clone());
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                let rewritten =
                    SemanticSubstitution::try_leftmost_statement(sem, local_id, &value_arc, true)?;
                let mut out = statement.clone();
                if let StructuredStatement::Semantic {
                    statement: new_sem, ..
                } = &mut out
                {
                    *new_sem = rewritten;
                }
                Some(out)
            }
            StructuredStatement::If { condition, .. } => {
                let new_condition = SemanticSubstitution::try_leftmost_expression(
                    condition, local_id, &value_arc, true,
                )?;
                let mut out = statement.clone();
                if let StructuredStatement::If {
                    condition: new_condition_field,
                    ..
                } = &mut out
                {
                    *new_condition_field = new_condition;
                }
                Some(out)
            }
            StructuredStatement::Switch { selector, .. } => {
                let new_selector = SemanticSubstitution::try_leftmost_expression(
                    selector, local_id, &value_arc, true,
                )?;
                let mut out = statement.clone();
                if let StructuredStatement::Switch {
                    selector: new_selector_field,
                    ..
                } = &mut out
                {
                    *new_selector_field = new_selector;
                }
                Some(out)
            }
            StructuredStatement::For { initializer, .. } => {
                let rewritten = SemanticSubstitution::try_leftmost_statement(
                    initializer,
                    local_id,
                    &value_arc,
                    true,
                )?;
                if !matches!(rewritten.kind, SemanticStatementKind::Assign { .. }) {
                    return None;
                }
                let mut out = statement.clone();
                if let StructuredStatement::For {
                    initializer: new_initializer,
                    ..
                } = &mut out
                {
                    *new_initializer = rewritten;
                }
                Some(out)
            }
            // foreach 的集合、using 的初值都只在进入时求值一次，与 for 的初值同理。
            StructuredStatement::ForEach { collection, .. } => {
                let new_collection = SemanticSubstitution::try_leftmost_expression(
                    collection, local_id, &value_arc, true,
                )?;
                let mut out = statement.clone();
                if let StructuredStatement::ForEach {
                    collection: new_collection_field,
                    ..
                } = &mut out
                {
                    *new_collection_field = new_collection;
                }
                Some(out)
            }
            StructuredStatement::Using { initializer, .. } => {
                let new_initializer = SemanticSubstitution::try_leftmost_expression(
                    initializer,
                    local_id,
                    &value_arc,
                    true,
                )?;
                let mut out = statement.clone();
                if let StructuredStatement::Using {
                    initializer: new_initializer_field,
                    ..
                } = &mut out
                {
                    *new_initializer_field = new_initializer;
                }
                Some(out)
            }
            _ => None,
        }
    }

    fn count_block(block: &StructuredStatement, uses: &mut IndexMap<i32, i32>) {
        match block {
            StructuredStatement::Block { statements, .. } => {
                for statement in statements.iter() {
                    Self::count_statement(statement, uses);
                }
            }
            other => Self::count_statement(other, uses),
        }
    }

    fn count_statement(statement: &StructuredStatement, uses: &mut IndexMap<i32, i32>) {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                SemanticSubstitution::count_uses_statement(sem, uses);
            }
            StructuredStatement::Block { .. } => Self::count_block(statement, uses),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence: _,
            } => {
                SemanticSubstitution::count_uses_expression(condition, uses);
                Self::count_block(then, uses);
                if let Some(alternative) = otherwise {
                    Self::count_block(alternative, uses);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                SemanticSubstitution::count_uses_expression(condition, uses);
                Self::count_block(body, uses);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                SemanticSubstitution::count_uses_expression(condition, uses);
                Self::count_block(body, uses);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                SemanticSubstitution::count_uses_statement(initializer, uses);
                if !extra_initializers.is_empty() {
                    for extra in extra_initializers.iter() {
                        SemanticSubstitution::count_uses_statement(extra, uses);
                    }
                }
                SemanticSubstitution::count_uses_expression(condition, uses);
                SemanticSubstitution::count_uses_statement(iterator, uses);
                if !extra_iterators.is_empty() {
                    for extra in extra_iterators.iter() {
                        SemanticSubstitution::count_uses_statement(extra, uses);
                    }
                }
                Self::count_block(body, uses);
            }
            // foreach 的集合、using 的初值也是读（循环变量 / 资源局部由语句自己定义，不算）。
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                SemanticSubstitution::count_uses_expression(collection, uses);
                Self::count_block(body, uses);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                SemanticSubstitution::count_uses_expression(initializer, uses);
                Self::count_block(body, uses);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence: _,
            } => {
                SemanticSubstitution::count_uses_expression(selector, uses);
                for case in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = case else {
                        continue;
                    };
                    for matched in matches.iter() {
                        SemanticSubstitution::count_uses_expression(
                            &Arc::new(matched.clone()),
                            uses,
                        );
                    }
                    Self::count_block(body, uses);
                }
                Self::count_block(default, uses);
            }
            StructuredStatement::Try { .. } => {
                let StructuredStatement::Try {
                    body,
                    handler,
                    catches,
                    finally,
                    ..
                } = statement
                else {
                    unreachable!("matched Try above")
                };
                Self::count_block(body, uses);
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        if let Some(filter) = &clause.filter {
                            SemanticSubstitution::count_uses_expression(filter, uses);
                        }
                        Self::count_block(&clause.body, uses);
                    }
                    if let Some(fin) = statement.try_effective_finally() {
                        Self::count_block(&fin, uses);
                    }
                } else {
                    Self::count_block(handler, uses);
                    if let Some(extra_fin) = finally
                        && !std::ptr::eq(extra_fin.as_ref(), handler.as_ref())
                    {
                        Self::count_block(extra_fin, uses);
                    }
                }
            }
            _ => {}
        }
    }

    fn collect_written_parameters(body: &StructuredStatement) -> HashSet<i32> {
        let mut written: HashSet<i32> = HashSet::new();
        for statement in Self::structured_statements(body) {
            for semantic in Self::assignments(&statement) {
                written.extend(
                    SemanticVariableWrites::of(&semantic)
                        .parameters
                        .iter()
                        .copied(),
                );
            }
        }
        written
    }

    fn add_dereferenced_parameters(
        &self,
        non_null: &HashSet<i32>,
        statement: &StructuredStatement,
    ) -> HashSet<i32> {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                SemanticStatementKind::Assign { target, value } => {
                    let after_target = self.add_dereferenced_parameters_in_expr(non_null, target);
                    self.add_dereferenced_parameters_in_expr(&after_target, value)
                }
                SemanticStatementKind::Expression { value } => {
                    self.add_dereferenced_parameters_in_expr(non_null, value)
                }
                SemanticStatementKind::Return { value: Some(val) } => {
                    self.add_dereferenced_parameters_in_expr(non_null, val)
                }
                SemanticStatementKind::Throw { value, .. } => {
                    self.add_dereferenced_parameters_in_expr(non_null, value)
                }
                _ => non_null.clone(),
            },
            StructuredStatement::If { condition, .. } => {
                self.add_dereferenced_parameters_in_expr(non_null, condition)
            }
            StructuredStatement::Switch { selector, .. } => {
                self.add_dereferenced_parameters_in_expr(non_null, selector)
            }
            StructuredStatement::While { condition, .. } => {
                self.add_dereferenced_parameters_in_expr(non_null, condition)
            }
            StructuredStatement::ForEach { collection, .. } => {
                self.add_dereferenced_parameters_in_expr(non_null, collection)
            }
            StructuredStatement::Using { initializer, .. } => {
                self.add_dereferenced_parameters_in_expr(non_null, initializer)
            }
            _ => non_null.clone(),
        }
    }

    fn add_dereferenced_parameters_in_expr(
        &self,
        non_null: &HashSet<i32>,
        expression: &SemanticExpression,
    ) -> HashSet<i32> {
        match &expression.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => {
                let mut result = non_null.clone();
                if let SemanticExpressionKind::Parameter { index, .. } = &receiver.kind
                    && *index >= 0
                    && !self.written_parameters.contains(index)
                {
                    result.insert(*index);
                }
                self.add_dereferenced_parameters_in_expr(&result, receiver)
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut result = non_null.clone();
                if let Some(call_receiver) = receiver {
                    if let SemanticExpressionKind::Parameter { index, .. } = &call_receiver.kind
                        && *index >= 0
                        && matches!(call_receiver.ty, TypeConstraint::ManagedReference { .. })
                        && !self.written_parameters.contains(index)
                    {
                        result.insert(*index);
                    }
                    result = self.add_dereferenced_parameters_in_expr(&result, call_receiver);
                }
                for argument in arguments.iter() {
                    result = self.add_dereferenced_parameters_in_expr(&result, argument);
                }
                result
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                if matches!(operator.as_ref(), "&&" | "||") {
                    self.add_dereferenced_parameters_in_expr(non_null, left)
                } else {
                    let after_left = self.add_dereferenced_parameters_in_expr(non_null, left);
                    self.add_dereferenced_parameters_in_expr(&after_left, right)
                }
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                self.add_dereferenced_parameters_in_expr(non_null, operand)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if SemanticSubstitution::is_select(name) && arguments.len() == 3 => {
                self.add_dereferenced_parameters_in_expr(non_null, &arguments[0])
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut result = non_null.clone();
                for argument in arguments.iter() {
                    result = self.add_dereferenced_parameters_in_expr(&result, argument);
                }
                result
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut result = non_null.clone();
                for argument in arguments.iter() {
                    result = self.add_dereferenced_parameters_in_expr(&result, argument);
                }
                result
            }
            _ => non_null.clone(),
        }
    }

    fn try_absorb_trailing_store_into_try(
        &self,
        guarded: &StructuredStatement,
        next: &StructuredStatement,
        uses: &UseCounts,
        non_null_parameters: &HashSet<i32>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::Try {
            is_finally,
            finally,
            body,
            ..
        } = guarded
        else {
            return None;
        };
        if *is_finally || finally.is_some() {
            return None;
        }
        let body_statements: Vec<StructuredStatement> = match &**body {
            StructuredStatement::Block { statements, .. } => statements.to_vec(),
            _ => Vec::new(),
        };
        let Some(last) = body_statements.last() else {
            return None;
        };
        let tmp_id = {
            let StructuredStatement::Semantic { statement: sem, .. } = last else {
                return None;
            };
            let SemanticStatementKind::Assign { target, .. } = &sem.kind else {
                return None;
            };
            local_id_of(target)?
        };
        if uses.get(tmp_id) != 1 {
            return None;
        }
        let (target, rhs_id) = {
            let StructuredStatement::Semantic { statement: sem, .. } = next else {
                return None;
            };
            let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                return None;
            };
            (target.clone(), local_id_of(value)?)
        };
        if rhs_id != tmp_id || !Self::is_plain_store_target(&target) {
            return None;
        }

        let catches = guarded.try_all_catches();
        if catches.is_empty()
            || !catches
                .iter()
                .all(|clause| Self::always_exits(&clause.body))
            || catches.iter().any(|clause| {
                Self::uses_local(&clause.body, tmp_id)
                    || clause.filter.as_ref().is_some_and(|filter| {
                        SemanticExpressionWalk::all(Some(filter))
                            .iter()
                            .any(|n| local_id_of(n) == Some(tmp_id))
                    })
            })
        {
            return None;
        }

        let mut extended_items = body_statements;
        extended_items.push(next.clone());
        let extended_body = self.rewrite_block(
            &StructuredStatementFactory::block(extended_items),
            uses,
            non_null_parameters,
        );
        let mut out = guarded.clone();
        if let StructuredStatement::Try { body: new_body, .. } = &mut out {
            **new_body = extended_body;
        }
        Some(out)
    }

    fn always_exits(block: &StructuredStatement) -> bool {
        let StructuredStatement::Block { statements, .. } = block else {
            return false;
        };
        for statement in statements.iter() {
            match statement {
                StructuredStatement::Semantic { statement: sem, .. }
                    if matches!(
                        sem.kind,
                        SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                    ) =>
                {
                    return true;
                }
                StructuredStatement::Break { .. }
                | StructuredStatement::Continue { .. }
                | StructuredStatement::Goto { .. }
                | StructuredStatement::GotoCase { .. } => return true,
                StructuredStatement::Block { .. } if Self::always_exits(statement) => {
                    return true;
                }
                StructuredStatement::If {
                    then,
                    otherwise: Some(otherwise),
                    ..
                } if Self::always_exits(then) && Self::always_exits(otherwise) => {
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    fn is_plain_store_target(target: &SemanticExpression) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => Self::is_plain_store_receiver(receiver),
            _ => false,
        }
    }

    fn is_plain_store_receiver(receiver: &SemanticExpression) -> bool {
        match &receiver.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(inner),
                ..
            } => Self::is_plain_store_receiver(inner),
            _ => false,
        }
    }

    fn can_safely_sink_into_try(
        &self,
        value: &SemanticExpression,
        non_null_parameters: &HashSet<i32>,
    ) -> bool {
        SemanticSubstitution::cannot_throw(value)
            || (matches!(
                &value.kind,
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } if matches!(
                    &receiver.kind,
                    SemanticExpressionKind::Parameter { index, .. }
                        if *index == -1
                            || (*index >= 0
                                && non_null_parameters.contains(index)
                                && !self.written_parameters.contains(index))
                )
            ))
    }
}

/// 表达式是局部时它的编号（C# `SemanticExpression.Local.Id` 模式的等价面）。
fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// C# 强类型 `Assign.Value` 的等价面：非 `Assign` 时为 None（见文件头 NOTE）。
fn assign_value_of(statement: &SemanticStatement) -> Option<&Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => Some(value),
        _ => None,
    }
}
