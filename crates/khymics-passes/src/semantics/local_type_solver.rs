//! Port of `Khymics.Decompiler/Semantics/Types/LocalTypeSolver.cs`（中心文件，
//! `Solver` 本体在 `local_type_solver_solver.rs`，使用点索引/改写在
//! `local_type_solver_uses.rs`）。
//!
//! 引擎二：局部的托管引用类型按定义求解，一个局部一个类型事实。
//!
//! 语义 IR 里类型挂在每次出现上、由几百趟各自改写，同一局部常常这里是 `T[,]`、那里是 `System.Array`，
//! 调用结果停在 Unknown——按使用点类型查布局 / 派发的趟就各自失败，表现成形形色色的 invoke。
//! 这里只从硬来源取事实：形参签名、字段类型、`new T` / `new T[]`（数组类型按元素与维数重建）、
//! metadata 里已解析调用的返回类型、元素类型、以及已解出的局部（拷贝 / φ）。运行时 intrinsic 上的 `ref T`
//! （`metadata.type:T` 是 klass 指针）不算事实。各定义取最近公共基类，不动点迭代；定义里出现整数算术、
//! 浮点、值类型等确定不是引用的值就判冲突。没有定义事实时，才用使用点（已解析调用的 this / 实参声明类型）
//! 取最派生的那个——值必然可赋给这些声明类型，按它解布局是可靠的。
//! 只把弱的出现（Unknown、64 位整数、原生指针、object / Array）改成解；已有硬类型的出现不动。
//!
//! NOTE(port): 跨族约定签名（见报告）：
//! - F1 `AccessPathFoldingResult` / `AccessPathFolding.with_blocks(method, blocks)`
//! - Wave 0 `SemanticDefinitions.by_ref_arguments(method) -> HashSet<i32>`

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
};
use khymics_core::model::TypeKey;

use super::definition_coverage::DefinitionCoverage;
use super::local_type_solver_solver::LocalTypeSolverSolver;
use super::semantic_resolvers::{IInstanceFieldLookup, IMethodReturnTypeLookup};

pub struct LocalTypeSolver;

const MAX_ROUNDS: i32 = 32;

fn system_exception() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Exception")
}

fn is_begin_catch(expression: &SemanticExpression) -> bool {
    // NOTE(port): C# 经 `StructuredCxxPersonality.IsBeginCatch`；intrinsic 名以
    // `__cxa_begin_catch` 结尾即 begin_catch（与 C# 展开一致），Structuring 层落地后接线。
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.ends_with("__cxa_begin_catch"))
}

impl LocalTypeSolver {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        use_catch_fact: bool,
    ) -> super::access_path_folding::AccessPathFoldingResult {
        let context = method.method.declaring_type.clone();
        // C# `lookup as IMethodReturnTypeLookup`：同一适配器同时实现两个 trait；
        // Rust 侧以委托 shim 承担（适配器在 IInstanceFieldLookup 上的同名方法即其实现）。
        let shim = lookup.map(ReturnsFromFields);
        let returns: Option<&dyn IMethodReturnTypeLookup> = shim
            .as_ref()
            .map(|shim| shim as &dyn IMethodReturnTypeLookup);
        Self::apply_inner(&method, lookup, returns, use_catch_fact, &context)
    }

    /// 双 lookup 版本：`fields` 与 `returns` 同源于一个适配器（F8）。
    pub fn apply_with_returns(
        method: &SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
        returns: Option<&dyn IMethodReturnTypeLookup>,
        use_catch_fact: bool,
    ) -> super::access_path_folding::AccessPathFoldingResult {
        let context = method.method.declaring_type.clone();
        Self::apply_inner(method, fields, returns, use_catch_fact, &context)
    }

    fn apply_inner(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        returns: Option<&dyn IMethodReturnTypeLookup>,
        use_catch_fact: bool,
        context: &TypeKey,
    ) -> super::access_path_folding::AccessPathFoldingResult {
        let mut definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        let mut address_taken: HashSet<i32> = HashSet::new();
        for statement in Self::all_statements(method) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                definitions.entry(*id).or_default().push(value.clone());
            }

            for expr in SemanticExpressionWalk::all_statement(&statement) {
                match &expr.kind {
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            address_taken.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Unary { operator, operand }
                        if matches!(operand.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let lower = operator.to_ascii_lowercase();
                        if lower.contains("addr")
                            || matches!(operator.as_ref(), "&" | "ref" | "out")
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                                address_taken.insert(*id);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // 非严格 SSA：有使用没被定义覆盖的局部、out/ref 写入与取地址局部，不能按定义定型。
        let mut excluded = DefinitionCoverage::uncovered(method);
        excluded.extend(
            super::semantic_definitions::SemanticDefinitions::by_ref_arguments(method, None)
                .iter()
                .copied(),
        );
        excluded.extend(address_taken);

        // C++ 异常包装：il2cpp 2020–6000 都是 throw Il2CppExceptionWrapper(ex)，__cxa_begin_catch 返回包装地址，
        // 包装只有一个成员 Il2CppException* ex（偏移 0）。只由它定义的局部是包装指针。
        let wrappers: HashSet<i32> = definitions
            .iter()
            .filter(|(id, values)| {
                !excluded.contains(id)
                    && !values.is_empty()
                    && values.iter().all(|v| is_begin_catch(v))
            })
            .map(|(id, _)| *id)
            .collect();

        let mut solver = LocalTypeSolverSolver::new(lookup, returns, context.clone());
        solver.wrappers = wrappers;
        solver.use_catch_fact = use_catch_fact;
        solver.exclude(&excluded.iter().copied().collect::<Vec<_>>());
        for _round in 0..MAX_ROUNDS {
            let mut changed = false;
            let entries: Vec<(i32, Vec<Arc<SemanticExpression>>)> =
                definitions.iter().map(|(id, v)| (*id, v.clone())).collect();
            for (id, values) in &entries {
                changed |= solver.update(*id, values);
            }
            if !changed && !solver.verify(&definitions) {
                break;
            }
        }

        // 使用点（调用 this / 实参的声明类型）是软来源：早定型会改变后面解析 load 的路线
        // （Settings.lut 首字段投影被跳过，读成 model.settings.width）。只用定义上的硬事实。
        solver.index_use_constraints(method);
        let folded = std::cell::Cell::new(0i32);
        // `SemanticExpressionRewrite::statement` 要求 `Fn` 闭包；以 RefCell 桥接 `&mut Solver`。
        let solver_cell = std::cell::RefCell::new(solver);
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        SemanticExpressionRewrite::statement(
                            statement,
                            &|expression| solver_cell.borrow_mut().rewrite(expression, &folded),
                            true,
                        )
                    })
                    .collect();
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                )
            })
            .collect();

        if folded.get() == 0 {
            super::access_path_folding::AccessPathFoldingResult {
                method: method.clone(),
                folded: 0,
            }
        } else {
            super::access_path_folding::AccessPathFoldingResult {
                method: super::access_path_folding::AccessPathFolding::with_blocks(method, blocks),
                folded: folded.get(),
            }
        }
    }

    pub(crate) fn all_statements(method: &SemanticMethod) -> Vec<SemanticStatement> {
        let mut result = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                result.push(statement.clone());
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Lambda { body, graph, .. } = &expr.kind {
                        for body_stmt in body.iter() {
                            result.push(body_stmt.clone());
                        }
                        if let Some(graph) = graph {
                            for graph_block in &graph.blocks {
                                for graph_stmt in graph_block.statements.iter() {
                                    result.push(graph_stmt.clone());
                                }
                            }
                        }
                    }
                }
            }
        }
        result
    }
}

// 保留 C# `AllStatements` 对 lambda 体内语句的暴露语义给 sibling 文件。
#[allow(dead_code)]
fn _marker(_m: &SemanticMethod) -> IndexMap<i32, i32> {
    IndexMap::new()
}

#[allow(dead_code)]
fn _system_exception() -> TypeKey {
    system_exception()
}

/// `lookup as IMethodReturnTypeLookup` 的 Rust 承担：委托到同一对象的
/// `IInstanceFieldLookup` 同名方法（F8 适配器即在该 trait 上提供实现）。
struct ReturnsFromFields<'a>(&'a dyn IInstanceFieldLookup);

impl IMethodReturnTypeLookup for ReturnsFromFields<'_> {
    fn method_return_type(
        &self,
        method: &khymics_core::model::MethodKey,
    ) -> Option<khymics_core::ir::TypeConstraint> {
        self.0.method_return_type(method)
    }

    fn method_return_type_in_scope(
        &self,
        method: &khymics_core::model::MethodKey,
    ) -> Option<khymics_core::ir::TypeConstraint> {
        self.0.method_return_type_in_scope(method)
    }

    fn method_parameter_types(
        &self,
        method: &khymics_core::model::MethodKey,
    ) -> Option<Arc<[khymics_core::ir::TypeConstraint]>> {
        self.0.method_parameter_types(method)
    }

    fn method_parameter_types_in_scope(
        &self,
        method: &khymics_core::model::MethodKey,
    ) -> Option<Arc<[khymics_core::ir::TypeConstraint]>> {
        self.0.method_parameter_types_in_scope(method)
    }

    fn method_is_static(&self, method: &khymics_core::model::MethodKey) -> Option<bool> {
        self.0.method_is_static(method)
    }
}
