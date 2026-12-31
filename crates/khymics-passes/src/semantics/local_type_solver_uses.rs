//! Port of `Khymics.Decompiler/Semantics/Types/LocalTypeSolver.Uses.cs`。
//! （`Solver` 的 partial 另一半：使用点约束索引、出现改写与过期类型判定。）
//!
//! NOTE(port): 跨族约定签名（见报告）：
//! - F3 `DisplayClassLambdaFolding.is_display_class_name(name)`
//! - F8 `FactDbSemanticAdapters.is_bare_type_parameter(key)`
//!   （该静态辅助在本族 `fact_db_semantic_adapters_generic_constraints.rs` 中以
//!   `SemanticMethodContext::is_bare_type_parameter` 同名落地，lead 接线时对齐。）

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::same_type as same_type_key;
use super::local_type_solver::LocalTypeSolver;
use super::local_type_solver_solver::{FactKind, LocalTypeSolverSolver};

impl<'a> LocalTypeSolverSolver<'a> {
    pub fn index_use_constraints(&mut self, method: &SemanticMethod) {
        self.required_use_types.clear();
        self.opaque_use_locals.clear();
        for statement in LocalTypeSolver::all_statements(method) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(value.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    self.walk(&value.clone(), true);
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    self.walk(&value.clone(), false);
                }
                SemanticStatementKind::Assign { target, value } => {
                    self.walk(&target.clone(), false);
                    if matches!(value.kind, SemanticExpressionKind::Local { .. })
                        && let TypeConstraint::ManagedReference {
                            ty: Some(dst_type), ..
                        } = &target.ty
                    {
                        let dst_type = dst_type.clone();
                        self.record_use(value, Some(&dst_type));
                    } else {
                        self.walk(&value.clone(), false);
                    }
                }
                SemanticStatementKind::Return {
                    value: Some(returned),
                } => {
                    if matches!(returned.kind, SemanticExpressionKind::Local { .. })
                        && let TypeConstraint::ManagedReference {
                            ty: Some(ret_type), ..
                        } = &method.return_type
                    {
                        let ret_type = ret_type.clone();
                        self.record_use(returned, Some(&ret_type));
                    } else {
                        self.walk(&returned.clone(), false);
                    }
                }
                _ => {
                    for root in SemanticExpressionWalk::roots(&statement) {
                        self.walk(&root, false);
                    }
                }
            }
        }
    }

    fn record_use(&mut self, expr: &SemanticExpression, required: Option<&TypeKey>) {
        let SemanticExpressionKind::Local { id, .. } = &expr.kind else {
            return;
        };
        if !self.solved.contains_key(id) {
            return;
        }
        let Some(req) = required else {
            return;
        };
        if Self::is_root(req, "System.Object") {
            return;
        }
        self.required_use_types
            .entry(*id)
            .or_default()
            .push(req.clone());
    }

    fn walk(&mut self, expr: &Arc<SemanticExpression>, safe_direct: bool) {
        match &expr.kind {
            SemanticExpressionKind::Local { id, .. }
                if !safe_direct && self.solved.contains_key(id) =>
            {
                self.opaque_use_locals.insert(*id);
            }
            SemanticExpressionKind::Call {
                method: call_method,
                receiver,
                arguments,
                parameter_types,
                structure_return,
                hidden_method_info,
                ..
            } => {
                if let Some(rec) = receiver {
                    if matches!(rec.kind, SemanticExpressionKind::Local { .. })
                        && let Some(callee) = call_method
                    {
                        let decl = callee.declaring_type.clone();
                        self.record_use(rec, Some(&decl));
                    } else {
                        self.walk(rec, false);
                    }
                }
                for (i, arg) in arguments.iter().enumerate() {
                    let arg_arc = Arc::new(arg.clone());
                    if matches!(arg.kind, SemanticExpressionKind::Local { .. }) {
                        if !parameter_types.is_empty() && i < parameter_types.len() {
                            match &parameter_types[i] {
                                TypeConstraint::ManagedReference {
                                    ty: Some(param_type),
                                    ..
                                } => {
                                    let param_type = param_type.clone();
                                    self.record_use(&arg_arc, Some(&param_type));
                                }
                                TypeConstraint::Unknown { .. } => {}
                                _ => {
                                    if let SemanticExpressionKind::Local { id, .. } = &arg.kind {
                                        self.opaque_use_locals.insert(*id);
                                    }
                                }
                            }
                        } else if let SemanticExpressionKind::Local { id, .. } = &arg.kind
                            && self.solved.contains_key(id)
                        {
                            self.opaque_use_locals.insert(*id);
                        }
                    } else {
                        self.walk(&arg_arc, false);
                    }
                }
                if let Some(sret) = structure_return {
                    self.walk(sret, false);
                }
                if let Some(hm) = hidden_method_info {
                    self.walk(hm, false);
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(owner),
                is_static: false,
            } => {
                if matches!(owner.kind, SemanticExpressionKind::Local { .. }) {
                    let owner_type = key.declaring_type.clone();
                    self.record_use(owner, Some(&owner_type));
                } else {
                    self.walk(owner, false);
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "==" || operator.as_ref() == "!=" => {
                let left_safe = matches!(left.kind, SemanticExpressionKind::Local { .. });
                let right_safe = matches!(right.kind, SemanticExpressionKind::Local { .. });
                self.walk(left, left_safe);
                self.walk(right, right_safe);
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "cast" | "as" | "is" | "!") =>
            {
                let safe = matches!(operand.kind, SemanticExpressionKind::Local { .. });
                self.walk(operand, safe);
            }
            _ => {
                for child in SemanticExpressionWalk::children(expr) {
                    self.walk(&child, false);
                }
            }
        }
    }

    /// 把弱的出现改成解；调用结果按 metadata 返回类型补上（引用、bool）。
    pub fn rewrite(
        &mut self,
        expression: Arc<SemanticExpression>,
        count: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            // 值类型局部：只改完全没有类型的出现（Unknown / 无键 ref），64 位整数可能是指向它的地址，不碰。
            SemanticExpressionKind::Local { id, .. }
                if self.value_locals.contains(id)
                    && self.solved.contains_key(id)
                    && matches!(
                        &expression.ty,
                        TypeConstraint::Unknown { .. }
                            | TypeConstraint::ManagedReference { ty: None, .. }
                    ) =>
            {
                let value_type = self.solved[id].clone();
                count.set(count.get() + 1);
                Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: TypeConstraint::ManagedValue {
                        ty: value_type,
                        evidence: expression.evidence.clone(),
                    },
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Local { id, .. } if self.value_locals.contains(id) => {
                expression
            }
            // 强枚举局部：将 Unknown 或同宽弱整数的出现收拢为具体枚举类型。
            SemanticExpressionKind::Local { id, .. }
                if self.solved_enums.contains_key(id)
                    && (matches!(expression.ty, TypeConstraint::Unknown { .. })
                        || matches!(&expression.ty, TypeConstraint::Integer { width, .. }
                            if Some(*width) == Self::enum_underlying_width(&self.solved_enums[id]))) =>
            {
                let solved_enum = self.solved_enums[id].clone();
                count.set(count.get() + 1);
                Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: solved_enum.with_evidence(expression.evidence.clone()),
                    evidence: expression.evidence.clone(),
                })
            }
            // 带指向类型的原生指针局部（含 void*）：将 Unknown、64 位整数或（当解出 T* 时）无类型指针的出现收拢为精确指针类型。
            SemanticExpressionKind::Local { id, .. }
                if self.solved_pointers.contains_key(id)
                    && !TypeConstraintShape::same(
                        Some(&expression.ty),
                        Some(&self.solved_pointers[id].clone()),
                    )
                    && (matches!(expression.ty, TypeConstraint::Unknown { .. })
                        || matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. })
                        || (matches!(
                            &self.solved_pointers[id],
                            TypeConstraint::NativePointer {
                                pointee: Some(_),
                                ..
                            }
                        ) && matches!(
                            &expression.ty,
                            TypeConstraint::NativePointer { pointee: None, .. }
                        ))) =>
            {
                let solved_ptr = self.solved_pointers[id].clone();
                count.set(count.get() + 1);
                Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: solved_ptr.with_evidence(expression.evidence.clone()),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Local { id, .. }
                if self.solved.contains_key(id)
                    && !Self::is_root(&self.solved[id], "System.Object")
                    && !Self::is_root(&self.solved[id], "System.Array") =>
            {
                let solved = self.solved[id].clone();
                if self.is_weak(&expression.ty)
                    || self.is_strict_base_of(&expression.ty, &solved)
                    || self.is_stale_contradiction(*id, &expression.ty, &solved)
                {
                    count.set(count.get() + 1);
                    return Arc::new(SemanticExpression {
                        kind: expression.kind.clone(),
                        ty: TypeConstraint::ManagedReference {
                            ty: Some(solved),
                            evidence: expression.evidence.clone(),
                        },
                        evidence: expression.evidence.clone(),
                    });
                }
                expression
            }
            SemanticExpressionKind::Call {
                method: Some(callee),
                ..
            } if self.is_weak(&expression.ty) => {
                let call_method = callee.clone();
                if let Some(generic_return) = self.generic_interface_return(&expression) {
                    count.set(count.get() + 1);
                    return Arc::new(SemanticExpression {
                        kind: expression.kind.clone(),
                        ty: generic_return,
                        evidence: expression.evidence.clone(),
                    });
                }
                if let Some(declared) = self.declared_return_pub(&call_method)
                    && (matches!(&declared, TypeConstraint::Integer { width: 1, .. })
                        || matches!(&declared, TypeConstraint::ManagedValue { ty, .. }
                            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean")
                        || matches!(&declared, TypeConstraint::ManagedReference { ty: Some(key), .. }
                            if !self.is_value_key(key)))
                {
                    count.set(count.get() + 1);
                    return Arc::new(SemanticExpression {
                        kind: expression.kind.clone(),
                        ty: declared,
                        evidence: expression.evidence.clone(),
                    });
                }
                expression
            }
            // 条件选择本身两臂均为托管引用、能合并出共同引用类型时，同步修正 select 节点的弱类型（如 i64/Unknown）。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
                && arguments.len() == 3
                && self.is_weak(&expression.ty) =>
            {
                let fact = self.fact_of(&expression);
                if fact.kind == FactKind::Strong
                    && let Some(select_type) = fact.ty.clone()
                {
                    count.set(count.get() + 1);
                    return Arc::new(SemanticExpression {
                        kind: expression.kind.clone(),
                        ty: TypeConstraint::ManagedReference {
                            ty: Some(select_type),
                            evidence: expression.evidence.clone(),
                        },
                        evidence: expression.evidence.clone(),
                    });
                }
                expression
            }
            _ => expression,
        }
    }

    fn enum_underlying_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some(*width),
                _ => None,
            },
            _ => None,
        }
    }

    fn declared_return_pub(
        &mut self,
        method: &khymics_core::model::MethodKey,
    ) -> Option<TypeConstraint> {
        // 与 Solver.cs 的 DeclaredReturn 同源（缓存表在 solver 文件）。
        self.declared_return(method)
    }

    /// 出现上的类型是定义解的严格基类（定义都是 `GetSoundData()` 返回的 SoundDataSO，出现却按某次
    /// `op_Equality(Object, Object)` 的形参定成了 UnityEngine.Object）：换成更派生的解。值确实是那个派生类型，
    /// 接受基类的每一处使用都接受它；只在 metadata 证明可赋值时才换。
    fn is_strict_base_of(&mut self, current: &TypeConstraint, solved: &TypeKey) -> bool {
        let TypeConstraint::ManagedReference { ty: Some(key), .. } = current else {
            return false;
        };
        if same_type_key(Some(key), Some(solved)) || self.is_value_key(key) {
            return false;
        }
        let forward = self.lookup.is_some_and(|lookup| {
            lookup.is_assignable_to(solved, key, Some(&self.context)) == Some(true)
        });
        let backward = self.lookup.is_some_and(|lookup| {
            lookup.is_assignable_to(key, solved, Some(&self.context)) == Some(true)
        });
        forward && !backward
    }

    /// 所有定义共同证明局部是具体托管引用 `solved`，但旧节点仍残留着与它互不可赋的引用类型
    /// （例如 φ 拆分 / 间接派发还原前的旧寄存器类型 `IDictionary` 对 `IEnumerable`）或已标量替换的值类型显示类：
    /// 该旧类型不可能合法承载任何定义值，必须刷新为定义解，避免发射出运行时必抛的 `(Stale)((object)expr)`。
    fn is_stale_contradiction(
        &mut self,
        id: i32,
        current: &TypeConstraint,
        solved: &TypeKey,
    ) -> bool {
        if let TypeConstraint::ManagedValue { ty: value_key, .. } = current
            && !self.is_value_key(solved)
            && super::display_class_lambda_folding::DisplayClassLambdaFolding::is_display_class_name(
                Some(value_key.name.as_ref()),
            )
        {
            return true;
        }

        let TypeConstraint::ManagedReference { ty: Some(key), .. } = current else {
            return false;
        };
        if self.is_value_key(key) || same_type_key(Some(key), Some(solved)) {
            return false;
        }
        let key = key.clone();

        let solved_to_key = self
            .lookup
            .and_then(|lookup| lookup.is_assignable_to(solved, &key, Some(&self.context)));
        if solved_to_key == Some(true) {
            return false;
        }

        let required = self.required_use_types.get(&id);
        let has_required = required.is_some_and(|r| !r.is_empty());
        let all_uses_accept_solved = !has_required
            || required.is_some_and(|required| {
                required.iter().all(|req| {
                    same_type_key(Some(solved), Some(req))
                        || self.lookup.is_some_and(|lookup| {
                            lookup.is_assignable_to(solved, req, Some(&self.context)) == Some(true)
                        })
                })
            });
        if !all_uses_accept_solved {
            return false;
        }

        let key_to_solved = self
            .lookup
            .and_then(|lookup| lookup.is_assignable_to(&key, solved, Some(&self.context)));
        if solved_to_key == Some(false) && key_to_solved == Some(false) {
            // 两个具体非接口类互相不可赋值（如 DescriptionAttribute 与 Enum）：
            // 即使存在尚未解开的动态使用点（load.unknown / call.indirect，处于 _opaqueUseLocals），
            // 旧类标注在 CLR 类型系统下绝无可能合法承载 solved，必须刷新为定义解，避免后续虚派发按错类查 vtable（静默错码）。
            let key_is_interface = self
                .lookup
                .and_then(|lookup| lookup.is_interface(&key, Some(&self.context)));
            let solved_is_interface = self
                .lookup
                .and_then(|lookup| lookup.is_interface(solved, Some(&self.context)));
            if !self.opaque_use_locals.contains(&id)
                || (key_is_interface != Some(true) && solved_is_interface != Some(true))
            {
                return true;
            }
            return false;
        }

        if self.opaque_use_locals.contains(&id) {
            return false;
        }

        // 接口或更派生的旧寄存器类型（如 IDictionary`2 对 IEnumerable`1、IReadOnlyDictionary`2 对 ICollection）：
        // 定义解 solved 无法赋给旧类型 key，且全部使用点都能直接接受 solved（没有任何使用点依赖 key 的专有成员），
        // 说明 key 是拆分/间接派发前的过期寄存器标注，应刷新为定义解 solved。
        has_required
    }

    fn is_weak(&mut self, ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Unknown { .. } | TypeConstraint::NativePointer { .. } => true,
            TypeConstraint::Integer { width: 64, .. } => true,
            TypeConstraint::ManagedReference { ty: None, .. } => true,
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_root(key, "System.Object")
                    || Self::is_root(key, "System.Array")
                    || matches!(key.name.as_ref(), "T" | "T1" | "T2")
                    || (super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::is_bare_type_parameter(key)
                        && self
                            .lookup
                            .is_some_and(|lookup| lookup.is_value_type(key, Some(&self.context)).is_none())
                        && self
                            .lookup
                            .is_some_and(|lookup| lookup.is_interface(key, Some(&self.context)).is_none()))
                    || (key.name.contains('`') && key.arguments().is_empty())
            }
            _ => false,
        }
    }
}
