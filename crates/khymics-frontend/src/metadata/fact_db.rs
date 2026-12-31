//! Port of `Khymics.Decompiler/Metadata/FactDb.cs`.
//!
//! Mutable fact store with read-only views. C# `Dictionary`/`HashSet` iteration
//! order is observable in exported reports, so every map/set here is an
//! `IndexMap`/`IndexSet`. `FactConflict.ExistingValue`/`IncomingValue` are a
//! closed [`FactValue`] enum instead of `object`.

use std::hash::Hash;

use khymics_core::{FxIndexMap as IndexMap, FxIndexSet as IndexSet};
use khymics_core::FxIndexMap;

use khymics_core::evidence::{EvidenceConfidence, EvidenceSet, ProvenFact};
use khymics_core::model::{
    DecompilerDiagnostic, DiagnosticBag, DiagnosticSeverity, MethodKey, TypeKey,
};

use super::BinaryImageError;
use super::fact_models::{
    CodeGenModule, CodeRegistration, FieldDefinition, GenericInst, MetadataRegistration,
    MethodDefinition, MethodSpec, RgctxSlot, TypeDefinition, TypeModel,
};
use super::metadata_members::MetadataImage;
use super::metadata_usage::MetadataUsage;

/// A fact value captured in a conflict record. C# stores `object`.
#[derive(Clone, Debug, PartialEq)]
pub enum FactValue {
    TypeModel(TypeModel),
    TypeDefinition(TypeDefinition),
    MethodDefinition(MethodDefinition),
    FieldDefinition(FieldDefinition),
    MetadataUsage(MetadataUsage),
    MethodSpec(MethodSpec),
    GenericInst(GenericInst),
    Rgctx(Vec<RgctxSlot>),
    CodeGenModule(CodeGenModule),
    CodeRegistration(CodeRegistration),
    MetadataRegistration(MetadataRegistration),
}

/// Conversion into [`FactValue`] for conflict recording.
pub trait ToFactValue {
    fn to_fact_value(&self) -> FactValue;
}

macro_rules! impl_to_fact_value {
    ($ty:ty, $variant:ident) => {
        impl ToFactValue for $ty {
            fn to_fact_value(&self) -> FactValue {
                FactValue::$variant(self.clone())
            }
        }
    };
}

impl_to_fact_value!(TypeModel, TypeModel);
impl_to_fact_value!(TypeDefinition, TypeDefinition);
impl_to_fact_value!(MethodDefinition, MethodDefinition);
impl_to_fact_value!(FieldDefinition, FieldDefinition);
impl_to_fact_value!(MetadataUsage, MetadataUsage);
impl_to_fact_value!(MethodSpec, MethodSpec);
impl_to_fact_value!(GenericInst, GenericInst);
impl_to_fact_value!(CodeGenModule, CodeGenModule);
impl_to_fact_value!(CodeRegistration, CodeRegistration);
impl_to_fact_value!(MetadataRegistration, MetadataRegistration);

impl ToFactValue for Vec<RgctxSlot> {
    fn to_fact_value(&self) -> FactValue {
        FactValue::Rgctx(self.clone())
    }
}

/// `FactConflict`.
#[derive(Clone, Debug, PartialEq)]
pub struct FactConflict {
    pub domain: String,
    pub key: String,
    pub existing_value: FactValue,
    pub incoming_value: FactValue,
    pub evidence: EvidenceSet,
}

/// `FactDb.GenericParameterInfo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenericParameterInfo {
    pub is_method: bool,
    pub owner_index: i32,
    pub position: i32,
    pub name: String,
}

/// `FactDb`.
#[derive(Debug, Default)]
pub struct FactDb {
    type_models: FxIndexMap<i32, ProvenFact<TypeModel>>,
    types: FxIndexMap<i32, ProvenFact<TypeDefinition>>,
    methods: FxIndexMap<i32, ProvenFact<MethodDefinition>>,
    method_identity_index: FxIndexMap<(Option<u32>, String), IndexSet<i32>>,
    fields: FxIndexMap<i32, ProvenFact<FieldDefinition>>,
    usages: FxIndexMap<u64, ProvenFact<MetadataUsage>>,
    method_specs: FxIndexMap<i32, ProvenFact<MethodSpec>>,
    generic_insts: FxIndexMap<i32, ProvenFact<GenericInst>>,
    rgctx: IndexMap<(String, u32), ProvenFact<Vec<RgctxSlot>>>,
    modules: IndexMap<String, ProvenFact<CodeGenModule>>,
    generic_parameter_positions: IndexMap<i32, i32>,
    generic_parameters: IndexMap<i32, GenericParameterInfo>,
    generic_type_owners: IndexSet<i32>,
    generic_parameter_flags: IndexMap<(bool, i32, i32), i32>,
    generic_constraints: IndexMap<(bool, i32), IndexMap<String, Vec<i32>>>,
    conflicts: Vec<FactConflict>,
    vtable_method_tokens: Vec<u32>,
    metadata_version: i32,
    code_registration: Option<ProvenFact<CodeRegistration>>,
    metadata_registration: Option<ProvenFact<MetadataRegistration>>,
    diagnostics: DiagnosticBag,
}

impl FactDb {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn generic_parameter_positions(&self) -> &IndexMap<i32, i32> {
        &self.generic_parameter_positions
    }

    pub fn generic_parameters(&self) -> &IndexMap<i32, GenericParameterInfo> {
        &self.generic_parameters
    }

    pub fn set_generic_parameter_position(&mut self, generic_parameter_index: i32, position: i32) {
        self.generic_parameter_positions
            .insert(generic_parameter_index, position);
    }

    pub fn set_generic_parameter_info(
        &mut self,
        generic_parameter_index: i32,
        is_method: bool,
        owner_index: i32,
        position: i32,
        name: String,
    ) {
        self.generic_parameter_positions
            .insert(generic_parameter_index, position);
        self.generic_parameters.insert(
            generic_parameter_index,
            GenericParameterInfo {
                is_method,
                owner_index,
                position,
                name,
            },
        );
        if !is_method {
            self.generic_type_owners.insert(owner_index);
        }
    }

    pub fn has_type_generic_parameters(&self, type_definition_index: i32) -> bool {
        self.generic_type_owners.contains(&type_definition_index)
    }

    pub fn set_generic_parameter_flags(
        &mut self,
        is_method: bool,
        owner_index: i32,
        position: i32,
        flags: i32,
    ) {
        self.generic_parameter_flags
            .insert((is_method, owner_index, position), flags);
    }

    pub fn try_get_generic_parameter_flags(
        &self,
        is_method: bool,
        owner_index: i32,
        position: i32,
    ) -> Option<i32> {
        self.generic_parameter_flags
            .get(&(is_method, owner_index, position))
            .copied()
    }

    pub fn set_type_generic_parameter_flags(
        &mut self,
        type_definition_index: i32,
        position: i32,
        flags: i32,
    ) {
        self.set_generic_parameter_flags(false, type_definition_index, position, flags);
    }

    pub fn try_get_type_generic_parameter_flags(
        &self,
        type_definition_index: i32,
        position: i32,
    ) -> Option<i32> {
        self.try_get_generic_parameter_flags(false, type_definition_index, position)
    }

    pub fn generic_constraints(
        &self,
        method: bool,
        owner: i32,
    ) -> Option<&IndexMap<String, Vec<i32>>> {
        self.generic_constraints.get(&(method, owner))
    }

    pub fn positional_parameter_key(position: i32) -> String {
        format!("#{position}")
    }

    pub fn add_generic_constraints(
        &mut self,
        method: bool,
        owner: i32,
        parameter: String,
        constraint_types: Vec<i32>,
    ) {
        self.generic_constraints
            .entry((method, owner))
            .or_default()
            .insert(parameter, constraint_types);
    }

    pub fn type_models(&self) -> &FxIndexMap<i32, ProvenFact<TypeModel>> {
        &self.type_models
    }

    pub fn types(&self) -> &FxIndexMap<i32, ProvenFact<TypeDefinition>> {
        &self.types
    }

    pub fn methods(&self) -> &FxIndexMap<i32, ProvenFact<MethodDefinition>> {
        &self.methods
    }

    pub fn fields(&self) -> &FxIndexMap<i32, ProvenFact<FieldDefinition>> {
        &self.fields
    }

    pub fn metadata_usages(&self) -> &FxIndexMap<u64, ProvenFact<MetadataUsage>> {
        &self.usages
    }

    pub fn method_specs(&self) -> &FxIndexMap<i32, ProvenFact<MethodSpec>> {
        &self.method_specs
    }

    pub fn generic_insts(&self) -> &FxIndexMap<i32, ProvenFact<GenericInst>> {
        &self.generic_insts
    }

    pub fn rgctx(&self) -> &IndexMap<(String, u32), ProvenFact<Vec<RgctxSlot>>> {
        &self.rgctx
    }

    pub fn vtable_method_tokens(&self) -> &[u32] {
        &self.vtable_method_tokens
    }

    pub fn metadata_version(&self) -> i32 {
        self.metadata_version
    }

    pub fn set_vtable_methods(&mut self, tokens: Vec<u32>, metadata_version: i32) {
        self.vtable_method_tokens = tokens;
        self.metadata_version = metadata_version;
    }

    pub fn code_gen_modules(&self) -> &IndexMap<String, ProvenFact<CodeGenModule>> {
        &self.modules
    }

    pub fn code_registration(&self) -> Option<&ProvenFact<CodeRegistration>> {
        self.code_registration.as_ref()
    }

    pub fn metadata_registration(&self) -> Option<&ProvenFact<MetadataRegistration>> {
        self.metadata_registration.as_ref()
    }

    pub fn conflicts(&self) -> &[FactConflict] {
        &self.conflicts
    }

    pub fn diagnostics(&self) -> &DiagnosticBag {
        &self.diagnostics
    }

    pub fn add_type_model(&mut self, fact: ProvenFact<TypeModel>) -> bool {
        let key = fact.value.index;
        let key_string = key.to_string();
        Self::merge(
            &mut self.type_models,
            key,
            key_string,
            fact,
            "TypeModel",
            Some(|left: &TypeModel, right: &TypeModel| {
                left.index == right.index
                    && left.kind == right.kind
                    && left.type_definition_index == right.type_definition_index
                    && left.generic_definition_index == right.generic_definition_index
                    && left.element_type_index == right.element_type_index
                    && left.attributes == right.attributes
                    && left.by_ref == right.by_ref
                    && left.generic_parameter_index == right.generic_parameter_index
                    && left.array_rank == right.array_rank
                    && left.generic_argument_type_indices == right.generic_argument_type_indices
            }),
            &mut self.conflicts,
            &self.diagnostics,
        )
    }

    pub fn add_type_definition(&mut self, fact: ProvenFact<TypeDefinition>) -> bool {
        let key = fact.value.index;
        let key_string = key.to_string();
        Self::merge(
            &mut self.types,
            key,
            key_string,
            fact,
            "TypeDefinition",
            None,
            &mut self.conflicts,
            &self.diagnostics,
        )
    }

    pub fn add_method_definition(&mut self, fact: ProvenFact<MethodDefinition>) -> bool {
        let is_new = !self.methods.contains_key(&fact.value.index);
        let index = fact.value.index;
        let key_string = index.to_string();
        let merged = Self::merge(
            &mut self.methods,
            index,
            key_string,
            fact.clone(),
            "MethodDefinition",
            None,
            &mut self.conflicts,
            &self.diagnostics,
        );
        if is_new && self.methods.contains_key(&index) {
            let key = (fact.value.token, fact.value.name.clone());
            self.method_identity_index
                .entry(key)
                .or_default()
                .insert(index);
        }
        merged
    }

    pub fn find_methods(
        &self,
        token: Option<u32>,
        name: &str,
    ) -> Vec<ProvenFact<MethodDefinition>> {
        let Some(indexes) = self.method_identity_index.get(&(token, name.to_string())) else {
            return Vec::new();
        };
        let mut sorted: Vec<i32> = indexes.iter().copied().collect();
        sorted.sort_unstable();
        sorted
            .into_iter()
            .filter_map(|index| self.methods.get(&index).cloned())
            .collect()
    }

    pub fn bind_method_native_address(
        &mut self,
        method: &MethodKey,
        address: u64,
        evidence: &EvidenceSet,
        assembly_name: Option<&str>,
    ) -> bool {
        let identity_candidates: Vec<(i32, ProvenFact<MethodDefinition>)> = self
            .method_identity_index
            .get(&(method.token, method.name.to_string()))
            .map(|indexes| {
                indexes
                    .iter()
                    .filter_map(|index| self.methods.get(index).map(|fact| (*index, fact.clone())))
                    .collect()
            })
            .unwrap_or_default();

        let owner_candidates: Vec<(i32, ProvenFact<MethodDefinition>)> = identity_candidates
            .iter()
            .filter(|(_, item)| {
                let owner_index = item.value.declaring_type_index;
                self.types
                    .get(&owner_index)
                    .map(|owner| Self::owner_matches(&method.declaring_type, &owner.value))
                    .unwrap_or(false)
            })
            .cloned()
            .collect();

        let mut owner_candidates = owner_candidates;
        if owner_candidates.len() > 1 {
            if let Some(assembly) = assembly_name.filter(|value| !value.trim().is_empty()) {
                let same_assembly: Vec<(i32, ProvenFact<MethodDefinition>)> = owner_candidates
                    .iter()
                    .filter(|(_, item)| {
                        self.types
                            .get(&item.value.declaring_type_index)
                            .map(|owner| owner.value.assembly_name == assembly)
                            .unwrap_or(false)
                    })
                    .cloned()
                    .collect();
                if !same_assembly.is_empty() {
                    owner_candidates = same_assembly;
                }
            }
        }

        let fallback_candidates: Vec<(i32, ProvenFact<MethodDefinition>)> =
            if identity_candidates.len() == 1 {
                let only = &identity_candidates[0].1;
                let ok = match assembly_name {
                    None => true,
                    Some(assembly) if assembly.trim().is_empty() => true,
                    Some(assembly) => match self.types.get(&only.value.declaring_type_index) {
                        None => true,
                        Some(owner) if owner.value.assembly_name.trim().is_empty() => true,
                        Some(owner) => Self::same_module_name(&owner.value.assembly_name, assembly),
                    },
                };
                if ok {
                    identity_candidates.clone()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

        let candidates = if !owner_candidates.is_empty() {
            owner_candidates
        } else {
            fallback_candidates
        };
        if candidates.len() != 1 {
            return false;
        }

        let (index, _) = &candidates[0];
        self.bind_method_native_address_by_index(*index, address, evidence, assembly_name)
    }

    pub fn bind_method_native_address_by_index(
        &mut self,
        method_index: i32,
        address: u64,
        evidence: &EvidenceSet,
        assembly_name: Option<&str>,
    ) -> bool {
        let Some(existing) = self.methods.get(&method_index).cloned() else {
            return false;
        };

        if let Some(current) = existing.value.native_address {
            if current != address {
                let mut updated = existing.clone();
                updated.evidence = existing.evidence.union(evidence);
                self.methods.insert(method_index, updated);
                return false;
            }
        }

        let mut updated = existing.clone();
        updated.value.native_address = Some(address);
        updated.evidence = existing.evidence.union(evidence);
        self.methods.insert(method_index, updated);
        if let Some(assembly) = assembly_name.filter(|value| !value.trim().is_empty()) {
            let _ =
                self.bind_type_assembly(existing.value.declaring_type_index, assembly, evidence);
        }

        self.methods
            .get(&method_index)
            .map(|fact| fact.can_rewrite())
            .unwrap_or(false)
    }

    fn owner_matches(script_type: &TypeKey, metadata_type: &TypeDefinition) -> bool {
        if metadata_type.namespace.as_str() == &*script_type.namespace
            && metadata_type.name.as_str() == &*script_type.name
        {
            return true;
        }

        let script_name = if script_type.namespace.trim().is_empty() {
            script_type.name.to_string()
        } else {
            format!("{}.{}", script_type.namespace, script_type.name)
        };
        let metadata_name = if metadata_type.namespace.trim().is_empty() {
            metadata_type.name.clone()
        } else {
            format!("{}.{}", metadata_type.namespace, metadata_type.name)
        };
        // Only nested types may suffix-match; never match a top-level `Foo.Bar` to
        // `MyGame.Foo.Bar`, nor a top-level `Node` to `Tree.Node`.
        metadata_type.declaring_type_index.is_some()
            && metadata_type.namespace.is_empty()
            && script_name.ends_with(&format!(".{metadata_name}"))
    }

    pub fn bind_type_assembly(
        &mut self,
        type_index: i32,
        assembly_name: &str,
        evidence: &EvidenceSet,
    ) -> bool {
        let Some(existing) = self.types.get(&type_index).cloned() else {
            return false;
        };

        if !existing.value.assembly_name.is_empty() && existing.value.assembly_name != assembly_name
        {
            let mut incoming_value = existing.value.clone();
            incoming_value.assembly_name = assembly_name.to_string();
            let incoming =
                ProvenFact::new(incoming_value, EvidenceConfidence::Fact, evidence.clone());
            Self::record_conflict(
                "TypeAssembly",
                &type_index.to_string(),
                &existing,
                &incoming,
                &mut self.conflicts,
                &self.diagnostics,
            );
            let mut updated = existing.clone();
            updated.confidence = EvidenceConfidence::Candidate;
            updated.evidence = existing.evidence.union(evidence);
            self.types.insert(type_index, updated);
            return false;
        }

        let mut updated = existing.clone();
        updated.value.assembly_name = assembly_name.to_string();
        updated.evidence = existing.evidence.union(evidence);
        self.types.insert(type_index, updated);
        self.types
            .get(&type_index)
            .map(|fact| fact.can_rewrite())
            .unwrap_or(false)
    }

    pub fn bind_type_assemblies_from_images(
        &mut self,
        images: &[MetadataImage],
        evidence: &EvidenceSet,
    ) -> usize {
        let mut bound = 0;
        for image in images {
            if image.name.trim().is_empty() || image.type_count <= 0 {
                continue;
            }
            let Some(end) = image.type_start.checked_add(image.type_count) else {
                continue;
            };
            let mut index = image.type_start;
            while index < end {
                if self.bind_type_assembly(index, &image.name, evidence) {
                    bound += 1;
                }
                index += 1;
            }
        }
        bound
    }

    pub fn add_field_definition(&mut self, fact: ProvenFact<FieldDefinition>) -> bool {
        let key = fact.value.index;
        let key_string = key.to_string();
        Self::merge(
            &mut self.fields,
            key,
            key_string,
            fact,
            "FieldDefinition",
            None,
            &mut self.conflicts,
            &self.diagnostics,
        )
    }

    pub fn bind_field_offset(
        &mut self,
        field_index: i32,
        offset: i32,
        evidence: &EvidenceSet,
    ) -> bool {
        let Some(existing) = self.fields.get(&field_index).cloned() else {
            return false;
        };

        if let Some(current) = existing.value.offset {
            if current != offset && (current != 0 || offset <= 0) {
                let mut incoming_value = existing.value.clone();
                incoming_value.offset = Some(offset);
                let incoming =
                    ProvenFact::new(incoming_value, EvidenceConfidence::Fact, evidence.clone());
                Self::record_conflict(
                    "FieldOffset",
                    &field_index.to_string(),
                    &existing,
                    &incoming,
                    &mut self.conflicts,
                    &self.diagnostics,
                );
                let mut updated = existing.clone();
                updated.confidence = EvidenceConfidence::Candidate;
                updated.evidence = existing.evidence.union(evidence);
                self.fields.insert(field_index, updated);
                return false;
            }
        }

        let mut updated = existing.clone();
        updated.value.offset = Some(offset);
        updated.evidence = existing.evidence.union(evidence);
        self.fields.insert(field_index, updated);
        self.fields
            .get(&field_index)
            .map(|fact| fact.can_rewrite())
            .unwrap_or(false)
    }

    pub fn bind_instance_size(
        &mut self,
        type_index: i32,
        instance_size: i32,
        evidence: &EvidenceSet,
    ) -> bool {
        let Some(existing) = self.types.get(&type_index).cloned() else {
            return false;
        };
        if instance_size < 0 {
            return false;
        }

        if let Some(current) = existing.value.instance_size {
            if current != instance_size && (current != 0 || instance_size <= 0) {
                let mut incoming_value = existing.value.clone();
                incoming_value.instance_size = Some(instance_size);
                let incoming =
                    ProvenFact::new(incoming_value, EvidenceConfidence::Fact, evidence.clone());
                Self::record_conflict(
                    "TypeInstanceSize",
                    &type_index.to_string(),
                    &existing,
                    &incoming,
                    &mut self.conflicts,
                    &self.diagnostics,
                );
                let mut updated = existing.clone();
                updated.confidence = EvidenceConfidence::Candidate;
                updated.evidence = existing.evidence.union(evidence);
                self.types.insert(type_index, updated);
                return false;
            }
        }

        let mut updated = existing.clone();
        updated.value.instance_size = Some(instance_size);
        updated.evidence = existing.evidence.union(evidence);
        self.types.insert(type_index, updated);
        self.types
            .get(&type_index)
            .map(|fact| fact.can_rewrite())
            .unwrap_or(false)
    }

    pub fn add_metadata_usage(
        &mut self,
        slot_address: u64,
        fact: ProvenFact<MetadataUsage>,
    ) -> bool {
        let key_string = slot_address.to_string();
        Self::merge(
            &mut self.usages,
            slot_address,
            key_string,
            fact,
            "MetadataUsage",
            None,
            &mut self.conflicts,
            &self.diagnostics,
        )
    }

    pub fn add_method_spec(&mut self, fact: ProvenFact<MethodSpec>) -> bool {
        let key = fact.value.index;
        let key_string = key.to_string();
        Self::merge(
            &mut self.method_specs,
            key,
            key_string,
            fact,
            "MethodSpec",
            None,
            &mut self.conflicts,
            &self.diagnostics,
        )
    }

    pub fn add_generic_inst(&mut self, fact: ProvenFact<GenericInst>) -> bool {
        let key = fact.value.index;
        let key_string = key.to_string();
        Self::merge(
            &mut self.generic_insts,
            key,
            key_string,
            fact,
            "GenericInst",
            Some(|left: &GenericInst, right: &GenericInst| {
                left.index == right.index && left.type_indices == right.type_indices
            }),
            &mut self.conflicts,
            &self.diagnostics,
        )
    }

    pub fn add_rgctx(
        &mut self,
        module_name: &str,
        token: u32,
        slots: Vec<RgctxSlot>,
        evidence: &EvidenceSet,
        confidence: EvidenceConfidence,
    ) -> Result<bool, BinaryImageError> {
        if module_name.trim().is_empty() {
            return Err(BinaryImageError::argument_out_of_range(
                "RGCTX 模块名不能为空。",
            ));
        }
        let key = (module_name.to_string(), token);
        let key_string = format!("({module_name}, {token})");
        Ok(Self::merge(
            &mut self.rgctx,
            key,
            key_string,
            ProvenFact::new(slots, confidence, evidence.clone()),
            "Rgctx",
            Some(|left: &Vec<RgctxSlot>, right: &Vec<RgctxSlot>| left == right),
            &mut self.conflicts,
            &self.diagnostics,
        ))
    }

    pub fn try_get_rgctx(
        &self,
        module_name: Option<&str>,
        token: u32,
        slot: i32,
    ) -> Option<ProvenFact<RgctxSlot>> {
        let module_name = module_name.filter(|value| !value.trim().is_empty())?;
        if slot < 0 {
            return None;
        }

        let table = match self.rgctx.get(&(module_name.to_string(), token)) {
            Some(table) => table,
            None => self.try_find_rgctx_module(module_name, token)?,
        };

        if slot as usize >= table.value.len() || table.value[slot as usize].is_empty() {
            return None;
        }

        Some(ProvenFact::new(
            table.value[slot as usize],
            table.confidence,
            table.evidence.clone(),
        ))
    }

    pub fn rgctx_slot_count(&self, module_name: Option<&str>, token: u32) -> usize {
        let Some(module_name) = module_name.filter(|value| !value.trim().is_empty()) else {
            return 0;
        };
        let table = match self.rgctx.get(&(module_name.to_string(), token)) {
            Some(table) => table,
            None => match self.try_find_rgctx_module(module_name, token) {
                Some(table) => table,
                None => return 0,
            },
        };
        table.value.len()
    }

    fn try_find_rgctx_module(
        &self,
        module_name: &str,
        token: u32,
    ) -> Option<&ProvenFact<Vec<RgctxSlot>>> {
        let mut found: Option<&ProvenFact<Vec<RgctxSlot>>> = None;
        for ((key_module, key_token), value) in &self.rgctx {
            if *key_token != token || !Self::same_module_name(key_module, module_name) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(value);
        }
        found
    }

    fn same_module_name(left: &str, right: &str) -> bool {
        left == right || Self::trim_dll(left).eq_ignore_ascii_case(Self::trim_dll(right))
    }

    fn trim_dll(name: &str) -> &str {
        if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".dll") {
            &name[..name.len() - 4]
        } else {
            name
        }
    }

    pub fn add_code_gen_module(&mut self, fact: ProvenFact<CodeGenModule>) -> bool {
        let key = fact.value.name.clone();
        let key_string = key.clone();
        Self::merge(
            &mut self.modules,
            key,
            key_string,
            fact,
            "CodeGenModule",
            None,
            &mut self.conflicts,
            &self.diagnostics,
        )
    }

    pub fn set_code_registration(&mut self, fact: ProvenFact<CodeRegistration>) -> bool {
        let key = format!("0x{:X}", fact.value.address);
        Self::merge_singleton(
            &mut self.code_registration,
            fact,
            "CodeRegistration",
            &key,
            &mut self.conflicts,
            &self.diagnostics,
        )
    }

    pub fn set_metadata_registration(&mut self, fact: ProvenFact<MetadataRegistration>) -> bool {
        let key = format!("0x{:X}", fact.value.address);
        Self::merge_singleton(
            &mut self.metadata_registration,
            fact,
            "MetadataRegistration",
            &key,
            &mut self.conflicts,
            &self.diagnostics,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn merge<T, K, S>(
        destination: &mut indexmap::IndexMap<K, ProvenFact<T>, S>,
        key: K,
        key_string: String,
        incoming: ProvenFact<T>,
        domain: &str,
        equals: Option<fn(&T, &T) -> bool>,
        conflicts: &mut Vec<FactConflict>,
        diagnostics: &DiagnosticBag,
    ) -> bool
    where
        T: Clone + PartialEq + ToFactValue,
        K: Eq + Hash + Clone,
        S: std::hash::BuildHasher,
    {
        let Some(existing) = destination.get(&key).cloned() else {
            destination.insert(key, incoming);
            return true;
        };

        let same = match equals {
            Some(equals) => equals(&existing.value, &incoming.value),
            None => existing.value == incoming.value,
        };
        if same {
            let merged = Self::merge_evidence(&existing, &incoming);
            destination.insert(key, merged);
            return true;
        }

        Self::record_conflict(
            domain,
            &key_string,
            &existing,
            &incoming,
            conflicts,
            diagnostics,
        );
        if existing.confidence == EvidenceConfidence::Fact
            && incoming.confidence == EvidenceConfidence::Fact
        {
            let merged = ProvenFact::new(
                existing.value.clone(),
                EvidenceConfidence::Candidate,
                existing.evidence.union(&incoming.evidence),
            );
            destination.insert(key, merged);
        } else if incoming.confidence > existing.confidence {
            destination.insert(key, incoming);
        }

        false
    }

    fn merge_singleton<T>(
        destination: &mut Option<ProvenFact<T>>,
        incoming: ProvenFact<T>,
        domain: &str,
        key: &str,
        conflicts: &mut Vec<FactConflict>,
        diagnostics: &DiagnosticBag,
    ) -> bool
    where
        T: Clone + PartialEq + ToFactValue,
    {
        let Some(existing) = destination.clone() else {
            *destination = Some(incoming);
            return true;
        };

        if existing.value == incoming.value {
            *destination = Some(Self::merge_evidence(&existing, &incoming));
            return true;
        }

        Self::record_conflict(domain, key, &existing, &incoming, conflicts, diagnostics);
        if existing.confidence == EvidenceConfidence::Fact
            && incoming.confidence == EvidenceConfidence::Fact
        {
            *destination = Some(ProvenFact::new(
                existing.value.clone(),
                EvidenceConfidence::Candidate,
                existing.evidence.union(&incoming.evidence),
            ));
        } else if incoming.confidence > existing.confidence {
            *destination = Some(incoming);
        }

        false
    }

    fn merge_evidence<T: Clone>(
        existing: &ProvenFact<T>,
        incoming: &ProvenFact<T>,
    ) -> ProvenFact<T> {
        ProvenFact::new(
            existing.value.clone(),
            if existing.confidence >= incoming.confidence {
                existing.confidence
            } else {
                incoming.confidence
            },
            existing.evidence.union(&incoming.evidence),
        )
    }

    fn record_conflict<T>(
        domain: &str,
        key: &str,
        existing: &ProvenFact<T>,
        incoming: &ProvenFact<T>,
        conflicts: &mut Vec<FactConflict>,
        diagnostics: &DiagnosticBag,
    ) where
        T: ToFactValue,
    {
        let evidence = existing.evidence.union(&incoming.evidence);
        conflicts.push(FactConflict {
            domain: domain.to_string(),
            key: key.to_string(),
            existing_value: existing.value.to_fact_value(),
            incoming_value: incoming.value.to_fact_value(),
            evidence: evidence.clone(),
        });

        let severity = if existing.confidence == EvidenceConfidence::Fact
            && incoming.confidence == EvidenceConfidence::Fact
        {
            DiagnosticSeverity::Error
        } else {
            DiagnosticSeverity::Warning
        };
        let message = if severity == DiagnosticSeverity::Error {
            format!("{domain}[{key}] 出现互斥 Fact；已降级为 Candidate，完整冲突已记录。")
        } else {
            format!("{domain}[{key}] 出现互斥候选；仅保留置信度较高者，完整冲突已记录。")
        };
        diagnostics.add(
            DecompilerDiagnostic::new("FACT_CONFLICT", severity, message).with_evidence(evidence),
        );
    }
}
