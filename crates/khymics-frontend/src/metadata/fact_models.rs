//! Port of `Khymics.Decompiler/Metadata/FactModels.cs`.

use std::sync::Arc;

/// `TypeModel`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeModel {
    pub index: i32,
    pub kind: u8,
    pub type_definition_index: Option<i32>,
    pub generic_definition_index: Option<i32>,
    pub generic_argument_type_indices: Vec<i32>,
    pub element_type_index: Option<i32>,
    pub attributes: i32,
    pub by_ref: bool,
    pub generic_parameter_index: Option<i32>,
    pub array_rank: i32,
}

impl TypeModel {
    pub fn new(
        index: i32,
        kind: u8,
        type_definition_index: Option<i32>,
        generic_definition_index: Option<i32>,
        generic_argument_type_indices: Vec<i32>,
    ) -> Self {
        Self {
            index,
            kind,
            type_definition_index,
            generic_definition_index,
            generic_argument_type_indices,
            element_type_index: None,
            attributes: 0,
            by_ref: false,
            generic_parameter_index: None,
            array_rank: 0,
        }
    }
}

/// `TypeDefinition`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeDefinition {
    pub index: i32,
    pub name: String,
    pub namespace: String,
    pub assembly_name: String,
    pub token: Option<u32>,
    pub parent_type_index: Option<i32>,
    pub methods: super::DefinitionRange,
    pub fields: super::DefinitionRange,
    pub declaring_type_index: Option<i32>,
    pub instance_size: Option<i32>,
    pub is_value_type_flag: Option<bool>,
    pub parent_type_spec_index: Option<i32>,
    pub is_interface_flag: Option<bool>,
    pub visibility: Option<i32>,
    pub vtable_methods: super::DefinitionRange,
    pub is_by_ref_like: Option<bool>,
    pub inline_array_length: Option<i32>,
    pub is_explicit_layout: bool,
    pub is_sequential_layout: bool,
    pub packing_size: i32,
    pub is_abstract: bool,
}

impl TypeDefinition {
    pub fn new(
        index: i32,
        name: String,
        namespace: String,
        assembly_name: String,
        token: Option<u32>,
        parent_type_index: Option<i32>,
        methods: super::DefinitionRange,
        fields: super::DefinitionRange,
    ) -> Self {
        Self {
            index,
            name,
            namespace,
            assembly_name,
            token,
            parent_type_index,
            methods,
            fields,
            declaring_type_index: None,
            instance_size: None,
            is_value_type_flag: None,
            parent_type_spec_index: None,
            is_interface_flag: None,
            visibility: None,
            vtable_methods: super::DefinitionRange::default(),
            is_by_ref_like: None,
            inline_array_length: None,
            is_explicit_layout: false,
            is_sequential_layout: false,
            packing_size: 0,
            is_abstract: false,
        }
    }
}

/// `MethodDefinition`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodDefinition {
    pub index: i32,
    pub name: String,
    pub declaring_type_index: i32,
    pub token: Option<u32>,
    pub return_type_index: Option<i32>,
    pub parameters: super::DefinitionRange,
    pub native_address: Option<u64>,
    pub is_static: Option<bool>,
    pub parameter_type_indices: Arc<[i32]>,
    pub parameter_names: Arc<[String]>,
    pub slot: Option<u16>,
    pub generic_arity: i32,
    pub access: Option<i32>,
}

impl MethodDefinition {
    pub fn new(
        index: i32,
        name: String,
        declaring_type_index: i32,
        token: Option<u32>,
        return_type_index: Option<i32>,
        parameters: super::DefinitionRange,
        native_address: Option<u64>,
    ) -> Self {
        Self {
            index,
            name,
            declaring_type_index,
            token,
            return_type_index,
            parameters,
            native_address,
            is_static: None,
            parameter_type_indices: Arc::from(Vec::new()),
            parameter_names: Arc::from(Vec::new()),
            slot: None,
            generic_arity: 0,
            access: None,
        }
    }
}

/// `FieldDefinition`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldDefinition {
    pub index: i32,
    pub name: String,
    pub declaring_type_index: i32,
    pub token: Option<u32>,
    pub type_index: Option<i32>,
    pub offset: Option<i32>,
}

impl FieldDefinition {
    pub fn new(
        index: i32,
        name: String,
        declaring_type_index: i32,
        token: Option<u32>,
        type_index: Option<i32>,
        offset: Option<i32>,
    ) -> Self {
        Self {
            index,
            name,
            declaring_type_index,
            token,
            type_index,
            offset,
        }
    }
}

/// `MethodSpec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodSpec {
    pub index: i32,
    pub method_definition_index: i32,
    pub class_inst_index: i32,
    pub method_inst_index: i32,
}

impl MethodSpec {
    pub fn new(
        index: i32,
        method_definition_index: i32,
        class_inst_index: i32,
        method_inst_index: i32,
    ) -> Self {
        Self {
            index,
            method_definition_index,
            class_inst_index,
            method_inst_index,
        }
    }
}

/// `GenericInst`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenericInst {
    pub index: i32,
    pub type_indices: Vec<i32>,
}

impl GenericInst {
    pub fn new(index: i32, type_indices: Vec<i32>) -> Self {
        Self {
            index,
            type_indices,
        }
    }
}

/// `RgctxSlot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RgctxSlot {
    pub kind: i32,
    pub data_index: i32,
    pub constrained_type: i32,
}

impl RgctxSlot {
    pub fn new(kind: i32, data_index: i32, constrained_type: i32) -> Self {
        Self {
            kind,
            data_index,
            constrained_type,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.kind == 0
    }
}

impl Default for RgctxSlot {
    fn default() -> Self {
        Self {
            kind: 0,
            data_index: 0,
            constrained_type: -1,
        }
    }
}

/// `Il2CppRgctxDataType`.
pub mod il2cpp_rgctx_data_type {
    pub const INVALID: i32 = 0;
    pub const TYPE: i32 = 1;
    pub const CLASS: i32 = 2;
    pub const METHOD: i32 = 3;
    pub const ARRAY: i32 = 4;
    pub const CONSTRAINED: i32 = 5;
    pub const FIELD_OFFSET: i32 = 7;
}

/// `RegistrationTable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegistrationTable {
    pub count: u64,
    pub address: u64,
}

impl RegistrationTable {
    pub fn new(count: u64, address: u64) -> Self {
        Self { count, address }
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

impl Default for RegistrationTable {
    fn default() -> Self {
        Self {
            count: 0,
            address: 0,
        }
    }
}

/// `CodeRegistration`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeRegistration {
    pub address: u64,
    pub reverse_pinvoke_wrappers: Option<RegistrationTable>,
    pub generic_method_pointers: Option<RegistrationTable>,
    pub invoker_pointers: Option<RegistrationTable>,
    pub code_gen_modules: Option<RegistrationTable>,
    pub generic_adjustor_thunks: Option<RegistrationTable>,
}

impl CodeRegistration {
    pub fn new(
        address: u64,
        reverse_pinvoke_wrappers: Option<RegistrationTable>,
        generic_method_pointers: Option<RegistrationTable>,
        invoker_pointers: Option<RegistrationTable>,
        code_gen_modules: Option<RegistrationTable>,
    ) -> Self {
        Self {
            address,
            reverse_pinvoke_wrappers,
            generic_method_pointers,
            invoker_pointers,
            code_gen_modules,
            generic_adjustor_thunks: None,
        }
    }
}

/// `MetadataRegistration`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetadataRegistration {
    pub address: u64,
    pub generic_classes: Option<RegistrationTable>,
    pub generic_instantiations: Option<RegistrationTable>,
    pub generic_method_table: Option<RegistrationTable>,
    pub types: Option<RegistrationTable>,
    pub method_specs: Option<RegistrationTable>,
    pub field_offsets: Option<RegistrationTable>,
    pub type_definition_sizes: Option<RegistrationTable>,
    pub metadata_usages: Option<RegistrationTable>,
    pub always_init_metadata_usages: Option<RegistrationTable>,
}

impl MetadataRegistration {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        address: u64,
        generic_classes: Option<RegistrationTable>,
        generic_instantiations: Option<RegistrationTable>,
        generic_method_table: Option<RegistrationTable>,
        types: Option<RegistrationTable>,
        method_specs: Option<RegistrationTable>,
        field_offsets: Option<RegistrationTable>,
        type_definition_sizes: Option<RegistrationTable>,
        metadata_usages: Option<RegistrationTable>,
    ) -> Self {
        Self {
            address,
            generic_classes,
            generic_instantiations,
            generic_method_table,
            types,
            method_specs,
            field_offsets,
            type_definition_sizes,
            metadata_usages,
            always_init_metadata_usages: None,
        }
    }
}

/// `CodeGenModule`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeGenModule {
    pub address: u64,
    pub name: String,
    pub method_pointers: RegistrationTable,
    pub adjustor_thunks: Option<RegistrationTable>,
    pub invoker_indices: Option<RegistrationTable>,
    pub rgctx_ranges: Option<RegistrationTable>,
    pub rgctx_definitions: Option<RegistrationTable>,
}

impl CodeGenModule {
    pub fn new(
        address: u64,
        name: String,
        method_pointers: RegistrationTable,
        adjustor_thunks: Option<RegistrationTable>,
        invoker_indices: Option<RegistrationTable>,
        rgctx_ranges: Option<RegistrationTable>,
        rgctx_definitions: Option<RegistrationTable>,
    ) -> Self {
        Self {
            address,
            name,
            method_pointers,
            adjustor_thunks,
            invoker_indices,
            rgctx_ranges,
            rgctx_definitions,
        }
    }
}
