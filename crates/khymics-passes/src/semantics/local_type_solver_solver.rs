//! Port of `Khymics.Decompiler/Semantics/Types/LocalTypeSolver.Solver.cs`.
//! （`LocalTypeSolver` 的嵌套 `Solver` 类即本文件的 `LocalTypeSolverSolver`；
//! 使用点部分在 `local_type_solver_uses.rs` 以 impl 块续写。）

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind, TypeConstraint,
    TypeConstraintShape,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::access_path_facts::same_type as same_type_key;
use super::semantic_resolvers::{IInstanceFieldLookup, IMethodReturnTypeLookup};

/// 说明不了什么（Unknown 读、软 intrinsic、null）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactKind {
    None,
    /// 硬托管引用类型。
    Strong,
    /// 确定不是托管引用（整数算术、浮点、基元、内部指针、byref）。
    Blocking,
    /// 硬的非基元值类型（结构体）。
    Value,
    /// 强枚举类型（附带底层整数约束）。
    Enum,
    /// 带指向类型的非托管指针（如 `byte*`、`int*`、`MyStruct*`）。
    Pointer,
}

#[derive(Clone, Debug)]
pub struct Fact {
    pub kind: FactKind,
    pub ty: Option<TypeKey>,
    pub raw_constraint: Option<TypeConstraint>,
}

impl Fact {
    pub fn new(kind: FactKind) -> Self {
        Self {
            kind,
            ty: None,
            raw_constraint: None,
        }
    }

    pub fn with_type(kind: FactKind, ty: TypeKey) -> Self {
        Self {
            kind,
            ty: Some(ty),
            raw_constraint: None,
        }
    }

    pub fn system_exception() -> TypeKey {
        TypeKey::new("mscorlib.dll", "System", "Exception")
    }
}

fn try_integer(expression: &SemanticExpression) -> Option<i64> {
    // NOTE(port): `AccessPathFacts.TryInteger` 仅 `SameType` 已移植；本地等价（精确整数常量）。
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return None;
    };
    match value {
        ConstValue::I8(v) => Some(*v as i64),
        ConstValue::I16(v) => Some(*v as i64),
        ConstValue::I32(v) => Some(*v as i64),
        ConstValue::I64(v) => Some(*v),
        ConstValue::U8(v) => Some(*v as i64),
        ConstValue::U16(v) => Some(*v as i64),
        ConstValue::U32(v) => Some(*v as i64),
        ConstValue::U64(v) => Some(*v as i64),
        ConstValue::Char(v) => Some(*v as u32 as i64),
        _ => None,
    }
}

fn is_null_constant(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || (try_integer(expression) == Some(0)
        && matches!(expression.kind, SemanticExpressionKind::Constant { .. }))
}

fn is_begin_catch(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.ends_with("__cxa_begin_catch"))
}

/// 引擎二的求解器状态：已解局部、冲突集合与每轮缓存。一轮 `update` 只合并
/// 本轮事实，跨轮不动点由 `LocalTypeSolver.apply` 驱动，`verify` 撤销乐观假设。
pub struct LocalTypeSolverSolver<'a> {
    pub lookup: Option<&'a dyn IInstanceFieldLookup>,
    pub returns: Option<&'a dyn IMethodReturnTypeLookup>,
    pub context: TypeKey,
    pub solved: HashMap<i32, TypeKey>,
    pub solved_enums: HashMap<i32, TypeConstraint>,
    pub solved_pointers: HashMap<i32, TypeConstraint>,
    pub conflicted: HashSet<i32>,
    pub value_locals: HashSet<i32>,
    return_types: HashMap<MethodKey, Option<TypeConstraint>>,
    value_types: HashMap<TypeKey, bool>,
    /// 使用点索引（`local_type_solver_uses.rs` 的 partial 另一半状态）。
    pub required_use_types: HashMap<i32, Vec<TypeKey>>,
    pub opaque_use_locals: HashSet<i32>,
    /// 是否使用 catch 异常事实（语义早期太早定型会让 rethrow 收不掉；只在末尾那次求解里用）。
    pub use_catch_fact: bool,
    /// 只由 `__cxa_begin_catch` 定义的局部（Il2CppExceptionWrapper*）。
    pub wrappers: HashSet<i32>,
}

impl<'a> LocalTypeSolverSolver<'a> {
    pub fn new(
        lookup: Option<&'a dyn IInstanceFieldLookup>,
        returns: Option<&'a dyn IMethodReturnTypeLookup>,
        context: TypeKey,
    ) -> Self {
        Self {
            lookup,
            returns,
            context,
            solved: HashMap::new(),
            solved_enums: HashMap::new(),
            solved_pointers: HashMap::new(),
            conflicted: HashSet::new(),
            value_locals: HashSet::new(),
            return_types: HashMap::new(),
            value_types: HashMap::new(),
            required_use_types: HashMap::new(),
            opaque_use_locals: HashSet::new(),
            use_catch_fact: true,
            wrappers: HashSet::new(),
        }
    }

    pub(crate) fn declared_return(&mut self, method: &MethodKey) -> Option<TypeConstraint> {
        if let Some(cached) = self.return_types.get(method) {
            return cached.clone();
        }
        // 不动点每轮都对同一批定义重算事实，metadata 返回类型在一个方法里不变：按键记下来。
        let resolved = self.returns.and_then(|r| r.method_return_type(method));
        self.return_types.insert(method.clone(), resolved.clone());
        resolved
    }

    fn is_value_type(&mut self, key: &TypeKey) -> bool {
        if let Some(cached) = self.value_types.get(key) {
            return *cached;
        }
        let value = self
            .lookup
            .is_some_and(|lookup| lookup.is_value_type(key, Some(&self.context)) == Some(true));
        self.value_types.insert(key.clone(), value);
        value
    }

    /// `load(wrapper, 0)` = wrapper->ex：被捕获的托管异常，至少是 System.Exception。
    fn is_wrapper_deref(&self, load: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return false;
        };
        if arguments.len() != 1 && arguments.len() != 2 {
            return false;
        }
        if arguments.len() == 2 && try_integer(&arguments[1]) != Some(0) {
            return false;
        }
        match &arguments[0].kind {
            SemanticExpressionKind::Local { id, .. } => self.wrappers.contains(id),
            _ => is_begin_catch(&arguments[0]),
        }
    }

    fn is_neutral(&self, value: &SemanticExpression, seen_kind: Option<FactKind>) -> bool {
        match &value.kind {
            SemanticExpressionKind::Constant { .. } => is_null_constant(value),
            SemanticExpressionKind::Local { id, .. } => !self.conflicted.contains(id),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
                && arguments.len() == 3 =>
            {
                self.is_neutral_select_arm(&arguments[1])
                    && self.is_neutral_select_arm(&arguments[2])
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if (operator.as_ref() == "+" || operator.as_ref() == "-")
                && (seen_kind.is_none() || seen_kind == Some(FactKind::Pointer)) =>
            {
                self.is_pending_pointer_arithmetic(operator.as_ref() == "+", left, right)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
            ) && arguments.len() == 2
                && (seen_kind.is_none() || seen_kind == Some(FactKind::Pointer)) =>
            {
                self.is_pending_pointer_arithmetic(
                    matches!(name.as_ref(), "ptr.add" | "arm64.add"),
                    &arguments[0],
                    &arguments[1],
                )
            }
            _ => false,
        }
    }

    fn is_neutral_select_arm(&self, arm: &SemanticExpression) -> bool {
        match &arm.kind {
            SemanticExpressionKind::Constant { .. } => is_null_constant(arm),
            SemanticExpressionKind::Local { id, .. } => !self.conflicted.contains(id),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
                && arguments.len() == 3 =>
            {
                self.is_neutral_select_arm(&arguments[1])
                    && self.is_neutral_select_arm(&arguments[2])
            }
            _ => false,
        }
    }

    fn is_pending_pointer_arithmetic(
        &self,
        commutative: bool,
        left: &SemanticExpression,
        right: &SemanticExpression,
    ) -> bool {
        let left_ok = matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if !self.conflicted.contains(id))
            && Self::is_pointer_offset(right);
        let right_ok = commutative
            && matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if !self.conflicted.contains(id))
            && Self::is_pointer_offset(left);
        left_ok || right_ok
    }

    fn has_unsolved_source(&self, value: &SemanticExpression, self_id: i32) -> bool {
        match &value.kind {
            SemanticExpressionKind::Local { id, .. } => {
                *id != self_id
                    && (self.conflicted.contains(id)
                        || (!self.solved.contains_key(id)
                            && !self.solved_enums.contains_key(id)
                            && !self.solved_pointers.contains_key(id)))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
                && arguments.len() == 3 =>
            {
                self.has_unsolved_source(&arguments[1], self_id)
                    || self.has_unsolved_source(&arguments[2], self_id)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" || operator.as_ref() == "-" => {
                !self.solved_pointers.contains_key(&self_id)
                    || self.has_unsolved_pointer_operand(operator.as_ref() == "+", left, right)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
            ) && arguments.len() == 2 =>
            {
                !self.solved_pointers.contains_key(&self_id)
                    || self.has_unsolved_pointer_operand(
                        matches!(name.as_ref(), "ptr.add" | "arm64.add"),
                        &arguments[0],
                        &arguments[1],
                    )
            }
            _ => false,
        }
    }

    fn has_unsolved_pointer_operand(
        &self,
        commutative: bool,
        left: &SemanticExpression,
        right: &SemanticExpression,
    ) -> bool {
        // 注：FactOf 需要 &mut（缓存），这里按 C# 语义用只读近似：直接读已解表。
        let left_fact = self.fact_of_readonly(left);
        let right_fact = self.fact_of_readonly(right);
        let left_is_ptr = left_fact.kind == FactKind::Pointer
            && matches!(
                &left_fact.raw_constraint,
                Some(TypeConstraint::NativePointer {
                    pointee: Some(_),
                    ..
                })
            );
        let right_is_ptr = right_fact.kind == FactKind::Pointer
            && matches!(
                &right_fact.raw_constraint,
                Some(TypeConstraint::NativePointer {
                    pointee: Some(_),
                    ..
                })
            );
        if left_is_ptr && right_fact.kind != FactKind::Pointer && Self::is_pointer_offset(right) {
            return false;
        }
        if commutative
            && right_is_ptr
            && left_fact.kind != FactKind::Pointer
            && Self::is_pointer_offset(left)
        {
            return false;
        }
        true
    }

    fn fact_of_readonly(&self, expression: &SemanticExpression) -> Fact {
        // 校验路径专用：与 fact_of 同构但不更新值类型缓存（is_value_type 只依赖 lookup 事实）。
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if self.conflicted.contains(id) {
                    Fact::new(FactKind::Blocking)
                } else if let Some(solved) = self.solved.get(id) {
                    Fact::with_type(
                        if self.value_locals.contains(id) {
                            FactKind::Value
                        } else {
                            FactKind::Strong
                        },
                        solved.clone(),
                    )
                } else if let Some(solved_enum) = self.solved_enums.get(id) {
                    let ty = match solved_enum {
                        TypeConstraint::Enum { ty, .. } => ty.clone(),
                        _ => TypeKey::default(),
                    };
                    Fact {
                        kind: FactKind::Enum,
                        ty: Some(ty),
                        raw_constraint: Some(solved_enum.clone()),
                    }
                } else if let Some(solved_ptr) = self.solved_pointers.get(id) {
                    Fact {
                        kind: FactKind::Pointer,
                        ty: None,
                        raw_constraint: Some(solved_ptr.clone()),
                    }
                } else {
                    Fact::new(FactKind::None)
                }
            }
            _ => Fact::new(FactKind::None),
        }
    }

    /// 乐观假设的校验：已定型局部若有一次定义（含 `ssa.select`/`cselect` 臂与指针算术）依赖最终没解出（或冲突）的局部，撤销它。返回是否有变化。
    pub fn verify(&mut self, definitions: &IndexMap<i32, Vec<Arc<SemanticExpression>>>) -> bool {
        let mut changed = false;
        let entries: Vec<(i32, Vec<Arc<SemanticExpression>>)> =
            definitions.iter().map(|(id, v)| (*id, v.clone())).collect();
        for (id, values) in &entries {
            let has_any = self.solved.contains_key(id)
                || self.solved_enums.contains_key(id)
                || self.solved_pointers.contains_key(id);
            if !has_any {
                continue;
            }
            if values
                .iter()
                .any(|value| self.has_unsolved_source(value, *id))
            {
                self.solved.remove(id);
                self.solved_enums.remove(id);
                self.solved_pointers.remove(id);
                self.value_locals.remove(id);
                self.conflicted.insert(*id);
                changed = true;
            }
        }
        changed
    }

    /// 这些局部从一开始就不定型（有使用没被定义覆盖）。
    pub fn exclude(&mut self, ids: &[i32]) {
        self.conflicted.extend(ids.iter().copied());
    }

    pub fn update(&mut self, id: i32, values: &[Arc<SemanticExpression>]) -> bool {
        if self.conflicted.contains(&id) {
            return false;
        }

        let mut joined: Option<TypeKey> = None;
        let mut joined_enum: Option<TypeConstraint> = None;
        let mut joined_pointer: Option<TypeConstraint> = None;
        let mut seen_kind: Option<FactKind> = None;

        for value in values {
            let fact = self.fact_of(value);
            if fact.kind == FactKind::None {
                // 只有 null / 0、"拷贝/选择/指针步进一个还没解出的局部"（乐观，事后校验）算中性；
                // 别的说不清的定义（没解开的读、没解析的调用、intrinsic）在非严格 SSA 下可能是另一个值。
                if self.is_neutral(value, seen_kind) {
                    continue;
                }
                self.invalidate(id);
                return true;
            }

            let mut conflict = fact.kind == FactKind::Blocking
                || seen_kind.is_some_and(|existing| existing != fact.kind);
            if !conflict {
                match fact.kind {
                    FactKind::Value => {
                        joined = match (&joined, &fact.ty) {
                            (None, ty) => ty.clone(),
                            (Some(seen), Some(next)) => {
                                if same_type_key(Some(seen), Some(next)) {
                                    Some(seen.clone())
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        conflict = joined.is_none();
                    }
                    FactKind::Strong => {
                        joined = match (&joined, &fact.ty) {
                            (None, ty) => ty.clone(),
                            (Some(seen), Some(next)) => self.join(seen, next),
                            _ => None,
                        };
                        conflict = joined.is_none();
                    }
                    FactKind::Enum => {
                        if let Some(enum_fact) = &fact.raw_constraint {
                            joined_enum = match (&joined_enum, enum_fact) {
                                (None, _) => Some(enum_fact.clone()),
                                (Some(current), next) => {
                                    let current_ty = match current {
                                        TypeConstraint::Enum { ty, .. } => Some(ty),
                                        _ => None,
                                    };
                                    let next_ty = match next {
                                        TypeConstraint::Enum { ty, .. } => Some(ty),
                                        _ => None,
                                    };
                                    if same_type_key(current_ty, next_ty) {
                                        Some(current.clone())
                                    } else {
                                        None
                                    }
                                }
                            };
                            conflict = joined_enum.is_none();
                        } else {
                            conflict = true;
                        }
                    }
                    FactKind::Pointer => {
                        if let Some(ptr_fact) = &fact.raw_constraint {
                            joined_pointer = match (&joined_pointer, ptr_fact) {
                                (None, _) => Some(ptr_fact.clone()),
                                (Some(current), next) => {
                                    if TypeConstraintShape::same(Some(current), Some(next)) {
                                        Some(current.clone())
                                    } else {
                                        None
                                    }
                                }
                            };
                            conflict = joined_pointer.is_none();
                        } else {
                            conflict = true;
                        }
                    }
                    _ => {
                        conflict = true;
                    }
                }
                seen_kind = Some(fact.kind);
            }

            if conflict {
                self.invalidate(id);
                return true;
            }
        }

        match seen_kind {
            Some(FactKind::Enum) if joined_enum.is_some() => {
                let next = joined_enum.unwrap();
                if let Some(old) = self.solved_enums.get(&id) {
                    let old_ty = match old {
                        TypeConstraint::Enum { ty, .. } => Some(ty),
                        _ => None,
                    };
                    let next_ty = match &next {
                        TypeConstraint::Enum { ty, .. } => Some(ty),
                        _ => None,
                    };
                    if same_type_key(old_ty, next_ty) {
                        return false;
                    }
                }
                self.solved_enums.insert(id, next);
                true
            }
            Some(FactKind::Pointer) if joined_pointer.is_some() => {
                let next = joined_pointer.unwrap();
                if let Some(old) = self.solved_pointers.get(&id)
                    && TypeConstraintShape::same(Some(old), Some(&next))
                {
                    return false;
                }
                self.solved_pointers.insert(id, next);
                true
            }
            Some(FactKind::Value) | Some(FactKind::Strong) if joined.is_some() => {
                let result = joined.unwrap();
                if let Some(old) = self.solved.get(&id)
                    && same_type_key(Some(old), Some(&result))
                {
                    return false;
                }
                let was_value = seen_kind == Some(FactKind::Value);
                self.solved.insert(id, result);
                if was_value {
                    self.value_locals.insert(id);
                }
                true
            }
            _ => false,
        }
    }

    fn invalidate(&mut self, id: i32) {
        self.conflicted.insert(id);
        self.solved.remove(&id);
        self.solved_enums.remove(&id);
        self.solved_pointers.remove(&id);
        self.value_locals.remove(&id);
    }

    pub(crate) fn fact_of(&mut self, expression: &SemanticExpression) -> Fact {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if self.conflicted.contains(id) {
                    Fact::new(FactKind::Blocking)
                } else if let Some(solved) = self.solved.get(id).cloned() {
                    // 方法的 this（即便宿主是结构体，在 ARM64 与语义 IR 里始终是指向宿主的引用/指针而非值副本）：
                    // 从溢出槽读回的 `x = this` 必须保持引用身份，绝不可降格成 ManagedValue。
                    Fact::with_type(
                        if self.value_locals.contains(id) {
                            FactKind::Value
                        } else {
                            FactKind::Strong
                        },
                        solved,
                    )
                } else if let Some(solved_enum) = self.solved_enums.get(id).cloned() {
                    let ty = match &solved_enum {
                        TypeConstraint::Enum { ty, .. } => ty.clone(),
                        _ => TypeKey::default(),
                    };
                    Fact {
                        kind: FactKind::Enum,
                        ty: Some(ty),
                        raw_constraint: Some(solved_enum),
                    }
                } else if let Some(solved_ptr) = self.solved_pointers.get(id).cloned() {
                    Fact {
                        kind: FactKind::Pointer,
                        ty: None,
                        raw_constraint: Some(solved_ptr),
                    }
                } else {
                    Fact::new(FactKind::None)
                }
            }
            SemanticExpressionKind::Parameter { index: -1, .. } => match &expression.ty {
                TypeConstraint::ManagedReference {
                    ty: Some(self_key), ..
                } => Fact::with_type(FactKind::Strong, self_key.clone()),
                other => self.of_declared(other),
            },
            SemanticExpressionKind::Parameter { .. } => self.of_declared(&expression.ty),
            SemanticExpressionKind::Field { .. } => self.of_declared(&expression.ty),
            SemanticExpressionKind::ArrayElement { .. } => self.of_declared(&expression.ty),
            SemanticExpressionKind::NewObject { object_type, .. } => {
                if self.is_value_type(object_type) {
                    if Self::is_primitive_key(object_type) {
                        Fact::new(FactKind::Blocking)
                    } else {
                        Fact::with_type(FactKind::Value, object_type.clone())
                    }
                } else {
                    Fact::with_type(FactKind::Strong, object_type.clone())
                }
            }
            SemanticExpressionKind::NewArray { element_type, .. } => {
                match Self::array_key(expression) {
                    Some(array_key) => Fact::with_type(FactKind::Strong, array_key),
                    None => {
                        let _ = element_type;
                        Fact::new(FactKind::None)
                    }
                }
            }
            SemanticExpressionKind::Call { .. } => self.of_call(expression),
            SemanticExpressionKind::Lambda {
                delegate_type: Some(delegate_type),
                ..
            } => Fact::with_type(FactKind::Strong, delegate_type.clone()),
            SemanticExpressionKind::Constant { value, .. } => {
                if matches!(value, ConstValue::Str(_)) {
                    match &expression.ty {
                        TypeConstraint::ManagedReference {
                            ty: Some(string_key),
                            ..
                        } => Fact::with_type(FactKind::Strong, string_key.clone()),
                        _ => Fact::new(FactKind::Blocking),
                    }
                } else if matches!(value, ConstValue::Null) || try_integer(expression) == Some(0) {
                    Fact::new(FactKind::None)
                } else {
                    Fact::new(FactKind::Blocking)
                }
            }
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as" => {
                match &expression.ty {
                    TypeConstraint::ManagedReference { ty: Some(cast), .. } => {
                        Fact::with_type(FactKind::Strong, cast.clone())
                    }
                    _ => Fact::new(FactKind::Blocking),
                }
            }
            // 引用类型的显式转换 `(T)x`：成功就是 T（失败抛 InvalidCastException，到不了这里）。
            SemanticExpressionKind::Unary {
                operator,
                operand: _,
            } if operator.as_ref() == "cast" => match &expression.ty {
                TypeConstraint::ManagedReference {
                    ty: Some(converted),
                    ..
                } if !self.is_value_key(converted) => {
                    Fact::with_type(FactKind::Strong, converted.clone())
                }
                _ => Fact::new(FactKind::Blocking),
            },
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" || operator.as_ref() == "-" => {
                let commutative = operator.as_ref() == "+";
                self.of_pointer_arithmetic(commutative, left, right)
            }
            SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. } => {
                Fact::new(FactKind::Blocking)
            }
            // caught.exception（CaughtExceptionLoadFolding / 落地点趟产出）就是被捕获的托管异常。
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == super::caught_exception_load_folding::CAUGHT_EXCEPTION_NAME =>
            {
                Fact::with_type(FactKind::Strong, Fact::system_exception())
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown" && self.use_catch_fact => {
                let _ = arguments;
                if self.is_wrapper_deref(expression) {
                    Fact::with_type(FactKind::Strong, Fact::system_exception())
                } else {
                    Fact::new(FactKind::None)
                }
            }
            // csel 降层成 cselect（循环里「上次非空的那个」：`x = (y == null) ? x : y`），与 ssa.select 同理。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
                && arguments.len() == 3 =>
            {
                let a = Arc::new(arguments[1].clone());
                let b = Arc::new(arguments[2].clone());
                self.merge_select_arms(&a, &b)
            }
            // 指针算术：已定型非托管指针 T* +/- 整数仍是 T*；其他（托管对象或未知基址）仍是内部指针/阻塞。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ptr.add" || name.as_ref() == "arm64.add")
                && arguments.len() == 2 =>
            {
                self.of_pointer_arithmetic(true, &arguments[0], &arguments[1])
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ptr.subtract" || name.as_ref() == "arm64.sub")
                && arguments.len() == 2 =>
            {
                self.of_pointer_arithmetic(false, &arguments[0], &arguments[1])
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
                ) =>
            {
                Fact::new(FactKind::Blocking)
            }
            _ => Fact::new(FactKind::None),
        }
    }

    fn merge_select_arms(&mut self, a: &SemanticExpression, b: &SemanticExpression) -> Fact {
        let mut left = self.fact_of(a);
        if left.kind == FactKind::None && !self.is_neutral_select_arm(a) {
            left = Fact::new(FactKind::Blocking);
        }
        let mut right = self.fact_of(b);
        if right.kind == FactKind::None && !self.is_neutral_select_arm(b) {
            right = Fact::new(FactKind::Blocking);
        }
        self.merge_facts(left, right)
    }

    fn of_pointer_arithmetic(
        &mut self,
        commutative: bool,
        left: &SemanticExpression,
        right: &SemanticExpression,
    ) -> Fact {
        let left_fact = self.fact_of(left);
        let right_fact = self.fact_of(right);
        let left_is_ptr = left_fact.kind == FactKind::Pointer
            && matches!(
                &left_fact.raw_constraint,
                Some(TypeConstraint::NativePointer {
                    pointee: Some(_),
                    ..
                })
            );
        let right_is_ptr = right_fact.kind == FactKind::Pointer
            && matches!(
                &right_fact.raw_constraint,
                Some(TypeConstraint::NativePointer {
                    pointee: Some(_),
                    ..
                })
            );
        if left_is_ptr && right_fact.kind != FactKind::Pointer && Self::is_pointer_offset(right) {
            return left_fact;
        }
        if commutative
            && right_is_ptr
            && left_fact.kind != FactKind::Pointer
            && Self::is_pointer_offset(left)
        {
            return right_fact;
        }
        let left_pending = left_fact.kind == FactKind::None
            && matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if !self.conflicted.contains(id))
            && Self::is_pointer_offset(right);
        let right_pending = commutative
            && right_fact.kind == FactKind::None
            && matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if !self.conflicted.contains(id))
            && Self::is_pointer_offset(left);
        if left_pending || right_pending {
            return Fact::new(FactKind::None);
        }
        Fact::new(FactKind::Blocking)
    }

    fn is_pointer_offset(operand: &SemanticExpression) -> bool {
        matches!(
            operand.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Unknown { .. }
                | TypeConstraint::Enum { .. }
        )
    }

    fn of_declared(&mut self, ty: &TypeConstraint) -> Fact {
        match ty {
            TypeConstraint::Enum { ty: enum_ty, .. } => Fact {
                kind: FactKind::Enum,
                ty: Some(enum_ty.clone()),
                raw_constraint: Some(ty.clone()),
            },
            TypeConstraint::NativePointer { .. } => Fact {
                kind: FactKind::Pointer,
                ty: None,
                raw_constraint: Some(ty.clone()),
            },
            TypeConstraint::ManagedReference { ty: Some(key), .. } if !self.is_value_key(key) => {
                Fact::with_type(FactKind::Strong, key.clone())
            }
            // metadata 说是值类型（元数据侧偶尔把结构体标成 ref）：按值类型事实。
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !Self::is_primitive_key(key) =>
            {
                Fact::with_type(FactKind::Value, key.clone())
            }
            TypeConstraint::ManagedValue { ty: value_key, .. }
                if !Self::is_primitive_key(value_key)
                    && !ManagedArrayType::is_array_key(value_key) =>
            {
                Fact::with_type(FactKind::Value, value_key.clone())
            }
            TypeConstraint::Unknown { .. } | TypeConstraint::ManagedReference { ty: None, .. } => {
                Fact::new(FactKind::None)
            }
            _ => Fact::new(FactKind::Blocking),
        }
    }

    fn of_call(&mut self, call_expression: &SemanticExpression) -> Fact {
        // Prefer a closed collection interface's substituted return over
        // the metadata declaration, which is often the open parameter T
        // after IL2CPP shared-generic lowering.
        if let Some(generic_return) = self.generic_interface_return(call_expression) {
            return self.of_declared(&generic_return);
        }

        if let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call_expression.kind
        {
            let method = method.clone();
            if let Some(declared) = self.declared_return(&method) {
                return self.of_declared(&declared);
            }
        }

        // Generic interface calls often lose MethodInfo during IL2CPP's shared-generic
        // invoker lowering. The receiver still carries the closed interface type.
        match &call_expression.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } if !self.is_value_key(key) => {
                Fact::with_type(FactKind::Strong, key.clone())
            }
            _ => Fact::new(FactKind::None),
        }
    }

    pub(crate) fn generic_interface_return(
        &mut self,
        call_expression: &SemanticExpression,
    ) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Call {
            display_name,
            receiver,
            arguments,
            ..
        } = &call_expression.kind
        else {
            return None;
        };
        let receiver_key: Option<TypeKey> = receiver.as_ref().and_then(|recv| match &recv.ty {
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            TypeConstraint::ManagedByRef { ty, .. } => ty.clone(),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        });
        let receiver_key = receiver_key?;
        if receiver_key.arguments().is_empty() {
            return None;
        }
        let stem_full = receiver_key.name.as_ref();
        let stem = stem_full.split('`').next().unwrap_or(stem_full);
        let evidence = call_expression.evidence.clone();
        let lookup = self.lookup;
        let context = self.context.clone();
        let is_value_query =
            |key: &TypeKey| lookup.and_then(|lookup| lookup.is_value_type(key, Some(&context)));
        let args = receiver_key.arguments();

        if args.len() == 1 && arguments.is_empty() {
            let argument = &args[0];
            if matches!(
                stem,
                "IEnumerable" | "IReadOnlyCollection" | "IReadOnlyList"
            ) && display_name.as_ref() == "GetEnumerator"
            {
                return Some(TypeConstraint::ManagedReference {
                    ty: Some(TypeKey::with_generic_arguments(
                        receiver_key.assembly.clone(),
                        "System.Collections.Generic",
                        "IEnumerator`1",
                        Arc::from(vec![argument.clone()]),
                    )),
                    evidence,
                });
            }
            if (matches!(stem, "IEnumerator" | "IAsyncEnumerator")
                && matches!(display_name.as_ref(), "get_Current" | "Current"))
                || (Self::is_known_awaiter(&receiver_key, stem)
                    && display_name.as_ref() == "GetResult")
            {
                return Some(ManagedArrayType::constraint_of_with(
                    argument,
                    &evidence,
                    Some(&is_value_query),
                ));
            }
        }

        if args.len() == 1
            && arguments.len() == 1
            && matches!(stem, "IList" | "IReadOnlyList")
            && matches!(display_name.as_ref(), "get_Item" | "Item")
        {
            return Some(ManagedArrayType::constraint_of_with(
                &args[0],
                &evidence,
                Some(&is_value_query),
            ));
        }

        if args.len() == 2
            && arguments.len() == 1
            && matches!(stem, "IDictionary" | "IReadOnlyDictionary")
            && matches!(display_name.as_ref(), "get_Item" | "Item")
        {
            return Some(ManagedArrayType::constraint_of_with(
                &args[1],
                &evidence,
                Some(&is_value_query),
            ));
        }

        None
    }

    pub(crate) fn merge_facts(&self, left: Fact, right: Fact) -> Fact {
        if left.kind == FactKind::Blocking || right.kind == FactKind::Blocking {
            return Fact::new(FactKind::Blocking);
        }
        if left.kind == FactKind::None {
            return right;
        }
        if right.kind == FactKind::None {
            return left;
        }
        if left.kind != right.kind {
            return Fact::new(FactKind::Blocking);
        }
        match left.kind {
            FactKind::Value | FactKind::Enum => {
                if same_type_key(left.ty.as_ref(), right.ty.as_ref()) {
                    left
                } else {
                    Fact::new(FactKind::Blocking)
                }
            }
            FactKind::Pointer => {
                if TypeConstraintShape::same(
                    left.raw_constraint.as_ref(),
                    right.raw_constraint.as_ref(),
                ) {
                    left
                } else {
                    Fact::new(FactKind::Blocking)
                }
            }
            FactKind::Strong => match (left.ty.clone(), right.ty.clone()) {
                (Some(a), Some(b)) => match self.join(&a, &b) {
                    Some(joined) => Fact::with_type(FactKind::Strong, joined),
                    None => Fact::new(FactKind::Blocking),
                },
                _ => Fact::new(FactKind::Blocking),
            },
            _ => Fact::new(FactKind::Blocking),
        }
    }

    /// 两种引用类型的最近公共类型：相同、一方是 object、数组遇到 System.Array、或沿继承链可赋值；
    /// 互不可赋（兄弟类）取最小公共超类型。都不成立才冲突。
    pub(crate) fn join(&self, left: &TypeKey, right: &TypeKey) -> Option<TypeKey> {
        if same_type_key(Some(left), Some(right)) {
            return Some(left.clone());
        }
        if Self::is_root(left, "System.Object") || Self::is_root(right, "System.Object") {
            return Some(if Self::is_root(left, "System.Object") {
                left.clone()
            } else {
                right.clone()
            });
        }
        if (Self::is_root(left, "System.Array") && ManagedArrayType::is_array_key(right))
            || (Self::is_root(right, "System.Array") && ManagedArrayType::is_array_key(left))
        {
            return Some(if Self::is_root(left, "System.Array") {
                left.clone()
            } else {
                right.clone()
            });
        }
        if self.lookup.is_some_and(|lookup| {
            lookup.is_assignable_to(left, right, Some(&self.context)) == Some(true)
        }) {
            return Some(right.clone());
        }
        if self.lookup.is_some_and(|lookup| {
            lookup.is_assignable_to(right, left, Some(&self.context)) == Some(true)
        }) {
            return Some(left.clone());
        }
        self.lookup.and_then(|lookup| {
            lookup.common_supertype(&[left.clone(), right.clone()], Some(&self.context))
        })
    }

    pub(crate) fn is_value_key(&mut self, key: &TypeKey) -> bool {
        !ManagedArrayType::is_array_key(key) && self.is_value_type(key)
    }

    pub(crate) fn is_root(key: &TypeKey, full_name: &str) -> bool {
        key.full_name() == full_name && key.arguments().is_empty()
    }

    fn is_known_awaiter(receiver: &TypeKey, stem: &str) -> bool {
        if matches!(
            stem,
            "TaskAwaiter"
                | "ConfiguredTaskAwaiter"
                | "ValueTaskAwaiter"
                | "ConfiguredValueTaskAwaiter"
        ) {
            return receiver.namespace.as_ref() == "System.Runtime.CompilerServices"
                || receiver.name.contains("TaskAwaitable");
        }
        if stem == "Awaiter" {
            return matches!(
                receiver.namespace.as_ref(),
                "System.Runtime.CompilerServices" | "Cysharp.Threading.Tasks"
            );
        }
        false
    }

    fn is_primitive_key(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Single"
                    | "Double"
                    | "Int32"
                    | "Int64"
                    | "UInt32"
                    | "UInt64"
                    | "Int16"
                    | "UInt16"
                    | "Byte"
                    | "SByte"
                    | "Boolean"
                    | "Char"
            )
    }

    fn array_key(array_expression: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::NewArray { element_type, .. } = &array_expression.kind else {
            return None;
        };
        let rank = array_expression.new_array_rank();
        if let TypeConstraint::ManagedReference { ty: Some(key), .. } = &array_expression.ty
            && ManagedArrayType::is_array_key(key)
            && ManagedArrayType::rank_of_name(&key.name) == rank
        {
            return Some(key.clone());
        }
        ManagedArrayType::try_create_rank(
            &TypeConstraint::ManagedReference {
                ty: Some(element_type.clone()),
                evidence: array_expression.evidence.clone(),
            },
            rank,
        )
    }
}
