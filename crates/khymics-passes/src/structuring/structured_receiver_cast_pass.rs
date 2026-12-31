//! Port of `Khymics.Decompiler/Structuring/StructuredReceiverCastPass.cs` (224 lines):
//! 接收者写出来的类型放不下成员时补一次转换（成员访问套在三元选择上时分发到两臂）。
//!
//! NOTE(port): C# `lookup as IMethodReturnTypeLookup` 的面在 Rust 先取
//! `context.return_types` 槽位（管道把同一适配器的该面单独装入），缺位时回落到
//! `IInstanceFieldLookup::method_return_type`（trait 自带合并面）；
//! `lookup as IStaticFieldLookup` 无对应面，以 `with_lookups` 槽位持有
//! （默认 `None` 时静态字段 written-type 回落到节点自身类型，与 C# 转型失败一致）。
//! `Emit.DeclaredMemberCollector.LocalTypes` 与 `CSharpTypeRenderer.RenderName`
//! 尚未落地：前者以 `structured_word_projection_pass` 同口径的本地观察面镜像
//! （见 `local_types`），后者暂用 `semantic_dump::type_name` 桩。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, ManagedArrayType, SemanticExpression, SemanticExpressionKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::printed_generic_type_keys::PrintedGenericTypeKeys;
use crate::semantics::semantic_resolvers::{
    IInstanceFieldLookup, IMethodReturnTypeLookup, IStaticFieldLookup,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

fn type_render_name(ty: &TypeConstraint) -> String {
    crate::semantics::semantic_dump::type_name(ty)
}

/// C# `StructuredReceiverCastPass : IStructuredResugaringPass`。
pub struct StructuredReceiverCastPass {
    statics: Option<Arc<dyn IStaticFieldLookup + Send + Sync>>,
}

impl Default for StructuredReceiverCastPass {
    fn default() -> Self {
        Self { statics: None }
    }
}

impl StructuredReceiverCastPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// 槽位装配（见文件头 NOTE(port)）。
    pub fn with_lookups(
        mut self,
        statics: Option<Arc<dyn IStaticFieldLookup + Send + Sync>>,
    ) -> Self {
        self.statics = statics;
        self
    }

    /// C# `internal static TypeKey OpenInstance(TypeKey own)`。
    pub fn open_instance(own: &TypeKey) -> TypeKey {
        let normalized = PrintedGenericTypeKeys::normalize(own.clone());
        if normalized.is_constructed() {
            let arguments: Vec<TypeKey> = (0..normalized.generic_arguments.len())
                .map(|position| {
                    TypeKey::new(
                        "",
                        "",
                        if position == 0 {
                            "T".to_string()
                        } else {
                            format!("T{position}")
                        },
                    )
                })
                .collect();
            // C# `normalized with { GenericArguments = … }`：保留 assembly/namespace/name。
            let stripped_name = {
                let name = normalized.name.as_ref();
                match name.rfind('<') {
                    Some(open) if name.ends_with('>') => name[..open].to_string(),
                    _ => name.to_string(),
                }
            };
            TypeKey::with_generic_arguments(
                normalized.assembly.clone(),
                normalized.namespace.clone(),
                stripped_name,
                arguments,
            )
        } else {
            own.clone()
        }
    }
}

impl IStructuredResugaringPass for StructuredReceiverCastPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let Some(lookup) = context.field_lookup.as_ref() else {
            return body;
        };
        let caller = context.semantic.method.declaring_type.clone();
        let locals = local_types(&body, &context.semantic);
        let mut parameters: HashMap<i32, TypeConstraint> = HashMap::new();
        for parameter in context.semantic.parameters.iter() {
            if let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind
                && *index >= 0
            {
                parameters
                    .entry(*index)
                    .or_insert_with(|| parameter.ty.clone());
            }
        }
        let lookup_ref: &dyn IInstanceFieldLookup = lookup.as_ref();
        let statics_face = self.statics.clone().or_else(|| context.statics.clone());
        let statics_ref = statics_face.as_deref();
        // C# `lookup as IMethodReturnTypeLookup`：Rust 优先 `context.return_types`
        // 槽位，缺位时回落到字段查找面的合并 `method_return_type`。
        let return_types_face = context.return_types.clone();
        let helper = Helper {
            lookup: lookup_ref,
            statics: statics_ref,
            return_types: return_types_face.as_deref(),
            caller: &caller,
            locals: &locals,
            parameters: &parameters,
        };
        Box::new(StructuredExpressionMap::map(
            &body,
            &|node: Arc<SemanticExpression>| helper.map_node(node),
            None::<&fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement>,
        ))
    }
}

struct Helper<'a> {
    lookup: &'a dyn IInstanceFieldLookup,
    statics: Option<&'a (dyn IStaticFieldLookup + Send + Sync)>,
    return_types: Option<&'a (dyn IMethodReturnTypeLookup + Send + Sync)>,
    caller: &'a TypeKey,
    locals: &'a HashMap<i32, TypeConstraint>,
    parameters: &'a HashMap<i32, TypeConstraint>,
}

impl Helper<'_> {
    /// C# 本地 `Written(receiver)`。
    fn written(&self, receiver: &SemanticExpression) -> Option<TypeKey> {
        match &receiver.kind {
            SemanticExpressionKind::Local { id, .. } => match self.locals.get(id) {
                Some(TypeConstraint::ManagedReference {
                    ty: Some(declared), ..
                }) => Some(declared.clone()),
                _ => None,
            },
            SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => {
                match self.parameters.get(index) {
                    Some(TypeConstraint::ManagedReference {
                        ty: Some(declared), ..
                    }) => Some(declared.clone()),
                    _ => None,
                }
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                ..
            } => match self
                .return_types
                .and_then(|face| face.method_return_type(method))
                .or_else(|| self.lookup.method_return_type(method))
            {
                Some(TypeConstraint::ManagedReference {
                    ty: Some(returned), ..
                }) => Some(returned),
                _ => None,
            },
            SemanticExpressionKind::Field {
                key,
                receiver: owner,
                is_static: false,
            } => {
                let offset = self.lookup.instance_field_offset(key)?;
                let holder_key = Self::holder(owner.as_deref(), self.caller, |o| self.written(o))
                    .unwrap_or_else(|| key.declaring_type.clone());
                let binding =
                    self.lookup
                        .find_instance_field(&holder_key, offset, Some(self.caller))?;
                match binding.ty {
                    TypeConstraint::ManagedReference {
                        ty: Some(stored), ..
                    } => Some(stored),
                    _ => None,
                }
            }
            SemanticExpressionKind::Field {
                key,
                is_static: true,
                ..
            } => {
                if let Some(statics) = self.statics
                    && let Some(static_offset) = statics.static_field_offset(key)
                    && let Some(binding) =
                        statics.find_static_field(&key.declaring_type, static_offset)
                {
                    if let TypeConstraint::ManagedReference {
                        ty: Some(static_stored),
                        ..
                    } = binding.ty
                    {
                        return Some(static_stored);
                    }
                }
                match &receiver.ty {
                    TypeConstraint::ManagedReference {
                        ty: Some(static_type),
                        ..
                    } => Some(static_type.clone()),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn holder(
        owner: Option<&SemanticExpression>,
        caller: &TypeKey,
        written: impl Fn(&SemanticExpression) -> Option<TypeKey>,
    ) -> Option<TypeKey> {
        match owner {
            Some(expr) => {
                if let SemanticExpressionKind::Parameter { index, .. } = &expr.kind
                    && *index == -1
                {
                    if let TypeConstraint::ManagedReference { ty: Some(own), .. } = &expr.ty {
                        return Some(StructuredReceiverCastPass::open_instance(own));
                    }
                    return Some(StructuredReceiverCastPass::open_instance(caller));
                }
                written(expr)
            }
            None => None,
        }
    }

    /// C# 本地 `Cast(receiver, declaring)`。
    fn cast(
        &self,
        receiver: &Arc<SemanticExpression>,
        declaring: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let held = self.written(receiver)?;
        if TypeKey::same_definition(&held, declaring) {
            return None;
        }
        // ManagedArrayType.IsArray(held)：held 是 TypeKey 面。
        if ManagedArrayType::is_array_key(&held) {
            return None;
        }
        if self
            .lookup
            .is_assignable_to(&held, declaring, Some(self.caller))
            == Some(true)
        {
            return None;
        }
        let stated = matches!(&receiver.ty, TypeConstraint::ManagedReference { ty: Some(own), .. } if TypeKey::same_definition(own, declaring));
        let held_is_object_system =
            held.namespace.as_ref() == "System" && held.name.as_ref() == "Object";
        if !stated
            && !held_is_object_system
            && self
                .lookup
                .is_assignable_to(declaring, &held, Some(self.caller))
                == Some(false)
            && !(self.lookup.is_interface(&held, Some(self.caller)) == Some(true)
                && self.lookup.is_interface(declaring, Some(self.caller)) != Some(true))
        {
            return None;
        }
        let target = if stated {
            match &receiver.ty {
                TypeConstraint::ManagedReference { ty: Some(own), .. } => own.clone(),
                _ => declaring.clone(),
            }
        } else {
            declaring.clone()
        };
        let operand = if let SemanticExpressionKind::Field { .. } = &receiver.kind {
            let mut rebuilt = (**receiver).clone();
            rebuilt.ty = TypeConstraint::ManagedReference {
                ty: Some(held.clone()),
                evidence: receiver.evidence.clone(),
            };
            Arc::new(rebuilt)
        } else {
            receiver.clone()
        };
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand,
            },
            TypeConstraint::ManagedReference {
                ty: Some(target),
                evidence: receiver.evidence.clone(),
            },
            receiver.evidence.clone(),
        )))
    }

    fn declared_type_of(&self, expression: &SemanticExpression) -> TypeConstraint {
        match self.written(expression) {
            Some(written) => TypeConstraint::ManagedReference {
                ty: Some(written),
                evidence: expression.evidence.clone(),
            },
            None => expression.ty.clone(),
        }
    }

    /// C# 本地 `DistributeOverSelect`。
    fn distribute_over_select<F>(
        &self,
        receiver: &Arc<SemanticExpression>,
        declaring: &TypeKey,
        result_type: &TypeConstraint,
        apply_to_arm: F,
    ) -> Option<Arc<SemanticExpression>>
    where
        F: Fn(Arc<SemanticExpression>, TypeKey) -> Arc<SemanticExpression>,
    {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &receiver.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
            return None;
        }
        let cond = Arc::new(arguments[0].clone());
        let when_true = Arc::new(arguments[1].clone());
        let when_false = Arc::new(arguments[2].clone());
        let true_type = self.declared_type_of(&when_true);
        let false_type = self.declared_type_of(&when_false);
        let (Some(true_key), Some(false_key)) = (type_key_of(&true_type), type_key_of(&false_type))
        else {
            return None;
        };
        let true_name = type_render_name(&true_type);
        let false_name = type_render_name(&false_type);
        if true_name == false_name {
            return None;
        }
        if !TypeKey::same_definition(&true_key, &false_key)
            && (self
                .lookup
                .is_assignable_to(&true_key, &false_key, Some(self.caller))
                == Some(true)
                || self
                    .lookup
                    .is_assignable_to(&false_key, &true_key, Some(self.caller))
                    == Some(true))
        {
            return None;
        }
        let true_matches = TypeKey::same_definition(&true_key, declaring)
            || self
                .lookup
                .is_assignable_to(&true_key, declaring, Some(self.caller))
                == Some(true);
        let false_matches = TypeKey::same_definition(&false_key, declaring)
            || self
                .lookup
                .is_assignable_to(&false_key, declaring, Some(self.caller))
                == Some(true);
        let rebuild = |args: Vec<SemanticExpression>, ty: TypeConstraint| {
            let mut rebuilt = (**receiver).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: slot, ..
            } = &mut rebuilt.kind
            {
                *slot = Arc::from(args);
            }
            rebuilt.ty = ty;
            Arc::new(rebuilt)
        };
        if true_matches && false_matches {
            return Some(rebuild(
                vec![
                    (*cond).clone(),
                    (*apply_to_arm(when_true, true_key.clone())).clone(),
                    (*apply_to_arm(when_false, false_key.clone())).clone(),
                ],
                result_type.clone(),
            ));
        }
        let result_key = type_key_of(result_type);
        let already_result = |arm_type: &TypeConstraint, arm_key: &TypeKey| {
            result_key.as_ref().is_some_and(|rk| {
                TypeKey::same_definition(arm_key, rk)
                    || (rk.namespace.as_ref() == "System"
                        && rk.name.as_ref() == "Object"
                        && matches!(arm_type, TypeConstraint::ManagedReference { .. }))
            })
        };
        if true_matches && !false_matches && already_result(&false_type, &false_key) {
            let select_type = if result_key
                .as_ref()
                .is_some_and(|rk| rk.namespace.as_ref() == "System" && rk.name.as_ref() == "Object")
            {
                false_type.clone()
            } else {
                result_type.clone()
            };
            return Some(rebuild(
                vec![
                    (*cond).clone(),
                    (*apply_to_arm(when_true, true_key.clone())).clone(),
                    (*when_false).clone(),
                ],
                select_type,
            ));
        }
        if false_matches && !true_matches && already_result(&true_type, &true_key) {
            let select_type = if result_key
                .as_ref()
                .is_some_and(|rk| rk.namespace.as_ref() == "System" && rk.name.as_ref() == "Object")
            {
                true_type.clone()
            } else {
                result_type.clone()
            };
            return Some(rebuild(
                vec![
                    (*cond).clone(),
                    (*when_true).clone(),
                    (*apply_to_arm(when_false, false_key.clone())).clone(),
                ],
                select_type,
            ));
        }
        None
    }

    fn map_node(&self, node: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        // Unary cast over Field：按声明改 operand 类型。
        if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
            && operator.as_ref() == "cast"
            && let SemanticExpressionKind::Field { .. } = &operand.kind
            && let Some(stored) = self.written(operand)
            && type_render_name(&operand.ty)
                != type_render_name(&TypeConstraint::ManagedReference {
                    ty: Some(stored.clone()),
                    evidence: operand.evidence.clone(),
                })
        {
            let mut new_operand = (**operand).clone();
            new_operand.ty = TypeConstraint::ManagedReference {
                ty: Some(stored),
                evidence: operand.evidence.clone(),
            };
            let mut rebuilt = (*node).clone();
            if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                *slot = Arc::new(new_operand);
            }
            return Arc::new(rebuilt);
        }
        // Field 分发 / Cast。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &node.kind
        {
            let declaring = key.declaring_type.clone();
            let field_ty = node.ty.clone();
            let field_key = key.clone();
            if let Some(distributed) =
                self.distribute_over_select(receiver, &declaring, &field_ty, |arm, arm_key| {
                    let mut rebuilt = (*node).clone();
                    if let SemanticExpressionKind::Field {
                        key: slot_key,
                        receiver: slot_recv,
                        ..
                    } = &mut rebuilt.kind
                    {
                        let mut new_key = slot_key.clone();
                        new_key.declaring_type = arm_key;
                        *slot_key = new_key;
                        *slot_recv = Some(arm);
                    }
                    Arc::new(rebuilt)
                })
            {
                return distributed;
            }
            if let Some(cast) = self.cast(receiver, &declaring) {
                let mut rebuilt = (*node).clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut rebuilt.kind {
                    *slot = Some(cast);
                }
                let _ = field_key;
                return Arc::new(rebuilt);
            }
            return node;
        }
        // Call 分发 / Cast。
        if let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            arguments,
            method: Some(method),
            dispatch,
            ..
        } = &node.kind
            && arguments.is_empty()
            && *dispatch != CallDispatch::Base
        {
            let declaring = method.declaring_type.clone();
            let call_ty = node.ty.clone();
            let method_key = method.clone();
            if let Some(distributed) =
                self.distribute_over_select(receiver, &declaring, &call_ty, |arm, arm_key| {
                    let mut rebuilt = (*node).clone();
                    if let SemanticExpressionKind::Call {
                        receiver: slot,
                        method: slot_m,
                        ..
                    } = &mut rebuilt.kind
                    {
                        *slot = Some(arm);
                        let mut new_method = method_key.clone();
                        new_method.declaring_type = arm_key;
                        *slot_m = Some(new_method);
                    }
                    Arc::new(rebuilt)
                })
            {
                return distributed;
            }
            let _ = method_key;
        }
        if let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            method: Some(method),
            dispatch,
            ..
        } = &node.kind
            && !matches!(
                method.name.as_ref(),
                "ToString" | "Equals" | "GetHashCode" | "GetType"
            )
            && *dispatch != CallDispatch::Base
        {
            let declaring = method.declaring_type.clone();
            if let Some(cast) = self.cast(receiver, &declaring) {
                let mut rebuilt = (*node).clone();
                if let SemanticExpressionKind::Call { receiver: slot, .. } = &mut rebuilt.kind {
                    *slot = Some(cast);
                }
                return Arc::new(rebuilt);
            }
        }
        node
    }
}

fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(r), .. } => Some(r.clone()),
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

/// NOTE(port): `DeclaredMemberCollector.LocalTypes` 本地镜像（口径同
/// `structured_word_projection_pass::local_types` 前两步；Emit 收集器落地后归位）。
fn local_types(
    body: &StructuredStatement,
    method: &khymics_core::ir::SemanticMethod,
) -> HashMap<i32, TypeConstraint> {
    fn observe(
        joined: &mut HashMap<i32, TypeConstraint>,
        conflicting: &mut std::collections::HashSet<i32>,
        id: i32,
        ty: &TypeConstraint,
    ) {
        if conflicting.contains(&id) {
            return;
        }
        match joined.get(&id) {
            None => {
                joined.insert(id, ty.clone());
            }
            Some(existing) if existing == ty => {}
            Some(existing) => {
                let conflict = TypeConstraint::Conflict {
                    left: Box::new(existing.clone()),
                    right: Box::new(ty.clone()),
                    evidence: ty.evidence().clone(),
                };
                joined.insert(id, conflict);
                conflicting.insert(id);
            }
        }
    }
    let mut joined: HashMap<i32, TypeConstraint> = HashMap::new();
    let mut conflicting: std::collections::HashSet<i32> = std::collections::HashSet::new();
    for node in StructuredExpressionWalk::all(body) {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            let id = *id;
            if matches!(node.ty, TypeConstraint::Conflict { .. }) {
                if let Some(symbol) = method.locals.try_get(id)
                    && !matches!(
                        symbol.declared_type,
                        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                    )
                {
                    let seeded = symbol.declared_type.clone();
                    observe(&mut joined, &mut conflicting, id, &seeded);
                }
            } else {
                observe(&mut joined, &mut conflicting, id, &node.ty.clone());
            }
        }
    }
    for (id, symbol) in method.locals.symbols().iter() {
        if !matches!(
            symbol.declared_type,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) && matches!(joined.get(id), Some(TypeConstraint::Unknown { .. }))
        {
            joined.insert(*id, symbol.declared_type.clone());
        }
    }
    joined
}
