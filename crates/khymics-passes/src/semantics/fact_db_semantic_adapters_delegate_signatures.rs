//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.DelegateSignatures.cs`
//! (additional `impl FactDbSemanticAdapters` block).
//!
//! 委托 `Invoke` 的签名按 metadata 里的那个方法定义取：运行时实现的委托，
//! `Invoke` 仍是委托类型上的普通方法定义。形参/返回值是类型形参时按委托实例的
//! 类型实参代换（位置取元数据形参的 `num`）；实参还是形参或共享占位时整份不给。
//!
//! NOTE(port): C# 的 `invoke.Evidence` 用作 `ResolveType` 的证据；Rust 与
//! `type_from_index` 的口径一致，用 `invoke.evidence` 直传。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{ManagedArrayType, TypeConstraint};
use khymics_core::model::TypeKey;

use super::fact_db_semantic_adapters::{
    FactDbSemanticAdapters, managed_type_of, substitute_type_parameters as substitute_tc,
    wrap_by_ref,
};
use super::fully_shared_generic_abi;
use super::shared_generic_use_folding;

/// 委托 `Invoke` 的元数据签名（形参 + 返回）。
#[derive(Clone, Debug)]
pub struct MetadataDelegateInvokeSignature {
    pub parameters: Arc<[TypeConstraint]>,
    pub return_type: Option<TypeConstraint>,
}

impl FactDbSemanticAdapters {
    /// NOTE(port): 旧 F3 stand-in 型保留为空壳别名面（见文件尾）；正式入口在此。
    pub fn metadata_delegate_invoke(
        &self,
        delegate_type: &TypeKey,
    ) -> Option<MetadataDelegateInvokeSignature> {
        // 带着实参查：打印形的键去掉实参就和同名的非泛型委托成了同一把键。
        let definition = self.match_unique_type(delegate_type).or_else(|| {
            delegate_type
                .is_constructed()
                .then(|| self.match_unique_type(&delegate_type.definition()))
                .flatten()
        })?;

        let invokes: Vec<_> = self
            .facts()
            .methods()
            .values()
            .filter(|method| {
                method.can_rewrite()
                    && method.value.declaring_type_index == definition.value.index
                    && method.value.name == "Invoke"
            })
            .collect();
        let [invoke] = invokes.as_slice() else {
            return None;
        };

        let arguments: Vec<TypeKey> = if delegate_type
            .arguments()
            .iter()
            .all(|argument| self.is_concrete_type_argument(argument, 0))
        {
            delegate_type.arguments().to_vec()
        } else {
            Vec::new()
        };

        let evidence = &invoke.evidence;
        let close = |type_index: i32| -> TypeConstraint {
            self.close_delegate_type(type_index, invoke, &arguments, evidence)
        };

        // C# `indices.Length != Math.Max(0, Parameters.Count)` 时整份不给。
        if invoke.value.parameter_type_indices.len()
            != invoke.value.parameters.count.max(0) as usize
        {
            return None;
        }

        let parameters: Vec<TypeConstraint> = invoke
            .value
            .parameter_type_indices
            .iter()
            .map(|index| close(*index))
            .collect();
        if parameters
            .iter()
            .any(|p| matches!(p, TypeConstraint::Unknown { .. }))
        {
            return None;
        }

        let returned = invoke.value.return_type_index.map(&close);
        if matches!(returned, Some(TypeConstraint::Unknown { .. })) {
            return None;
        }

        let return_type = match &returned {
            Some(TypeConstraint::ManagedValue { ty, .. })
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void" =>
            {
                None
            }
            other => other.clone(),
        };

        Some(MetadataDelegateInvokeSignature {
            parameters: Arc::from(parameters),
            return_type,
        })
    }

    fn close_delegate_type(
        &self,
        type_index: i32,
        _invoke: &khymics_core::evidence::ProvenFact<
            khymics_frontend::metadata::fact_models::MethodDefinition,
        >,
        arguments: &[TypeKey],
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        let Some(model) = self.type_model(type_index).filter(|m| m.can_rewrite()) else {
            return self.type_from_index(type_index, evidence.clone());
        };
        let model = &model.value;

        if matches!(model.kind, 0x13 | 0x1E) {
            // VAR 落到实例第几个实参由 num 定；MVAR 不该出现。
            if model.kind != 0x13 {
                return TypeConstraint::unknown(evidence.clone());
            }
            let Some(slot) = self.type_parameter_position(model) else {
                return TypeConstraint::unknown(evidence.clone());
            };
            if slot < 0 || slot as usize >= arguments.len() {
                return TypeConstraint::unknown(evidence.clone());
            }
            let closed = self.closed_constraint(&arguments[slot as usize], evidence);
            return if model.by_ref {
                wrap_by_ref(closed, model.attributes, evidence)
            } else {
                closed
            };
        }

        // 嵌在泛型实例 / 数组里的（`Nullable<T>`、`List<T>`、`T[]`）：按位置代换。
        if !arguments.is_empty() && self.model_mentions_type_parameter(model, 0) {
            let substituted = substitute_tc(
                &self.type_from_index(type_index, evidence.clone()),
                arguments,
            );
            if managed_type_of(&substituted).is_some_and(|key| mentions_type_parameter_key(&key, 0))
            {
                return TypeConstraint::unknown(evidence.clone());
            }
            return substituted;
        }

        self.type_from_index(type_index, evidence.clone())
    }

    fn closed_constraint(&self, key: &TypeKey, evidence: &EvidenceSet) -> TypeConstraint {
        // C# `ClosedConstraint`：基元直接落标量；查得到定义按值/引用分。
        // `constraint_of` 返回基元约束或 `ManagedReference`（C# 的 `is not ManagedReference` 支）。
        let primitive = ManagedArrayType::constraint_of(key, evidence);
        if !matches!(primitive, TypeConstraint::ManagedReference { .. }) {
            return primitive;
        }
        if let Some(definition) = self.match_unique_type(key)
            && self.is_value_type_definition(&definition.value)
        {
            return TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            };
        }
        TypeConstraint::ManagedReference {
            ty: Some(key.clone()),
            evidence: evidence.clone(),
        }
    }

    /// 实参是查得到定义的具体类型（数组看元素、泛型实例看各实参）；形参、共享占位、
    /// 认不出的名字都不算（`IsConcreteTypeArgument`）。
    pub(crate) fn is_concrete_type_argument(&self, key: &TypeKey, depth: usize) -> bool {
        if depth >= 8
            || fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(key)
        {
            return false;
        }
        let rank = ManagedArrayType::rank_of_name(&key.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let element_name = key.name.strip_suffix(&suffix).unwrap_or(&key.name);
            let mut element = key.clone();
            element.name = Arc::from(element_name);
            return self.is_concrete_type_argument(&element, depth + 1);
        }
        self.type_definition_of(key).is_some()
            && key
                .arguments()
                .iter()
                .all(|argument| self.is_concrete_type_argument(argument, depth + 1))
    }

    /// 委托：父类链上有 `System.MulticastDelegate`（ECMA-335 II.14.6）。走到
    /// `System.Object` 还没有就不是；类型或链上某环查不到为 `None`
    /// （C# `IsDelegate`，FactDbSemanticAdapters.cs:605–634）。
    pub fn is_delegate(&self, ty: &TypeKey) -> Option<bool> {
        let mut current = self
            .match_unique_type(&ty.definition())
            .or_else(|| self.match_unique_type(ty))?;
        let mut seen: HashSet<i32> = HashSet::new();
        loop {
            if !seen.insert(current.value.index) {
                return None;
            }
            if current.value.namespace == "System" && current.value.name == "MulticastDelegate" {
                return Some(true);
            }
            let Some(parent) = current.value.parent_type_index else {
                return Some(false);
            };
            current = self.type_definition(parent)?;
        }
    }

    /// 委托的 `Invoke` 方法的形参个数（C# `InvokeParameterCount`，
    /// FactDbSemanticAdapters.cs:637–654）。
    pub fn invoke_parameter_count(&self, ty: &TypeKey) -> Option<i32> {
        if FactDbSemanticAdapters::is_delegate(self, ty) != Some(true) {
            return None;
        }
        let definition = self
            .match_unique_type(&ty.definition())
            .or_else(|| self.match_unique_type(ty))?;
        let mut index = definition.value.methods.start;
        let end = definition.value.methods.start + definition.value.methods.count;
        while index < end {
            if let Some(method) = self.method_definition(index)
                && method.value.name == "Invoke"
            {
                return Some(method.value.parameters.count.max(0));
            }
            index += 1;
        }
        None
    }

    fn model_mentions_type_parameter(
        &self,
        model: &khymics_frontend::metadata::fact_models::TypeModel,
        depth: usize,
    ) -> bool {
        if matches!(model.kind, 0x13 | 0x1E) {
            return true;
        }
        if depth >= 8 {
            return false;
        }
        let mut indices = model.generic_argument_type_indices.clone();
        if let Some(element) = model.element_type_index {
            indices.push(element);
        }
        indices.iter().any(|index| {
            self.type_model(*index)
                .is_some_and(|part| self.model_mentions_type_parameter(&part.value, depth + 1))
        })
    }
}

impl super::delegate_types::IDelegateTypeLookup for FactDbSemanticAdapters {
    fn is_delegate(&self, ty: &TypeKey) -> Option<bool> {
        FactDbSemanticAdapters::is_delegate(self, ty)
    }

    fn invoke_parameter_count(&self, ty: &TypeKey) -> Option<i32> {
        FactDbSemanticAdapters::invoke_parameter_count(self, ty)
    }
}

fn mentions_type_parameter_key(key: &TypeKey, depth: usize) -> bool {
    if depth >= 8 {
        return true;
    }
    let rank = ManagedArrayType::rank_of_name(&key.name);
    if rank >= 1 {
        let suffix = ManagedArrayType::rank_suffix(rank);
        let element_name = key.name.strip_suffix(&suffix).unwrap_or(&key.name);
        let mut element = key.clone();
        element.name = Arc::from(element_name);
        return mentions_type_parameter_key(&element, depth + 1);
    }
    shared_generic_use_folding::SharedGenericUseFolding::is_type_parameter(key)
        || key
            .arguments()
            .iter()
            .any(|argument| mentions_type_parameter_key(argument, depth + 1))
}

impl super::delegate_types::IRuntimeDelegateLookup for FactDbSemanticAdapters {
    /// 近似 C# `IRuntimeDelegateLookup.IsRuntimeDelegateMethod`：Rust 的 metadata
    /// 事实模型没有 `ImplementationFlags`，因此按方法名、token、静态性与委托
    /// 签名形状判定（运行时委托的 `.ctor` / `BeginInvoke` / `EndInvoke`）。
    fn is_runtime_delegate_method(&self, method: &khymics_core::model::MethodKey) -> bool {
        if !matches!(method.name.as_ref(), ".ctor" | "BeginInvoke" | "EndInvoke")
            || method.token.is_none()
            || method.generic_arity != 0
            || FactDbSemanticAdapters::is_delegate(self, &method.declaring_type) != Some(true)
        {
            return false;
        }
        let Some(definition) = self.find_method(method) else {
            return false;
        };
        if !definition.can_rewrite() {
            return false;
        }
        let definition = &definition.value;
        if definition.is_static == Some(true)
            || definition.generic_arity != 0
            || definition.token != method.token
            || definition.name != method.name.as_ref()
        {
            return false;
        }
        let parameter_count = definition.parameters.count.max(0) as usize;
        if definition.parameter_type_indices.len() != parameter_count
            || definition.return_type_index.is_none()
        {
            return false;
        }
        match method.name.as_ref() {
            "BeginInvoke" => {
                parameter_count >= 2
                    && definition
                        .parameter_type_indices
                        .iter()
                        .all(|index| !self.is_byref_type_model(*index))
                    && self.metadata_delegate_invoke(&method.declaring_type).is_some_and(
                        |signature| signature.parameters.len() + 2 == parameter_count,
                    )
            }
            "EndInvoke" => {
                parameter_count == 1
                    && !self.is_byref_type_model(definition.parameter_type_indices[0])
            }
            ".ctor" => {
                parameter_count == 2
                    && definition
                        .parameter_type_indices
                        .iter()
                        .all(|index| !self.is_byref_type_model(*index))
            }
            _ => false,
        }
    }

    fn method_info_member(&self, offset: i64, bytes: i32) -> Option<Arc<str>> {
        let facts = <Self as super::semantic_resolvers::IInstanceFieldLookup>::runtime_structure_facts_lookup(self)?;
        let layout = facts.runtime_layout()?;
        let method_info = layout.structures.as_ref()?.find("MethodInfo")?;
        method_info
            .at(offset, bytes)
            .map(|member| Arc::from(member.name.as_str()))
    }
}

impl FactDbSemanticAdapters {
    fn is_byref_type_model(&self, index: i32) -> bool {
        self.type_model_ref(index)
            .is_some_and(|model| model.value.by_ref)
    }
}
