//! Emit-side adapter over the frontend `CustomAttributeCatalog`.
//!
//! The C# shell emitter consumes a `CustomAttributeCatalog` directly
//! (`CSharpTypeShellEmitter.cs` ctor parameter `attributes`). In Rust the
//! canonical catalog lives in `khymics-frontend`
//! (`metadata::custom_attribute_reader::CustomAttributeCatalog`) and cannot
//! implement this crate's trait there, so this module is the one-line bridge:
//! every [`IShellAttributeCatalog`] query forwards 1:1 to the catalog method
//! of the same name. The decoded shapes are field-for-field identical between
//! the two crates, so `get_struct_layout` / `get_fixed_buffer` /
//! `get_dll_import` / `get_async_method_builder` convert by direct field copy;
//! decimal constants are already invariant-culture `String` on both sides.
//!
//! The four catalog queries the shell trait did not originally carry
//! (`get_datetime_constant_ticks`, `get_parameter_datetime_constant_ticks`,
//! `get_internals_visible_to`, `get_flags_enums`) are exposed on the trait
//! with `None`/empty defaults (a `null` catalog) and forwarded here, so
//! session-side consumers (friend assemblies, `[Flags]` enum naming,
//! `DateTimeConstant` parameter defaults) can share the one adapter.
//! The adapter also implements `IParameterAttributeCatalog`
//! (`parameter_default_lookup`), the decimal/`DateTime` parameter face that
//! `ParameterDefaultLookup.FromMetadata` consumes in C#.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_frontend::metadata::custom_attribute_reader::CustomAttributeCatalog;

use super::csharp_type_shell_emitter::{
    CustomAttributeTypeRef, DecodedDllImport, DecodedFixedBuffer, DecodedStructLayout,
    IShellAttributeCatalog,
};
use super::parameter_default_lookup::IParameterAttributeCatalog;

/// Wraps an `Arc<CustomAttributeCatalog<'static>>` (the form
/// `CustomAttributeCatalog::read(metadata, model, None)` returns) as the
/// emit-side [`IShellAttributeCatalog`] the shell emitter takes.
pub struct ShellAttributeCatalogAdapter {
    catalog: Arc<CustomAttributeCatalog<'static>>,
}

impl ShellAttributeCatalogAdapter {
    pub fn new(catalog: Arc<CustomAttributeCatalog<'static>>) -> Self {
        Self { catalog }
    }

    /// The wrapped catalog (session-side consumers such as the
    /// `InternalsVisibleTo` / `[Flags]` queries read through the trait
    /// defaults above; this accessor keeps the raw face reachable).
    pub fn catalog(&self) -> &Arc<CustomAttributeCatalog<'static>> {
        &self.catalog
    }
}

impl IShellAttributeCatalog for ShellAttributeCatalogAdapter {
    fn has_type_attribute(&self, type_index: i32, namespace: &str, name: &str) -> bool {
        self.catalog.has_type_attribute(type_index, namespace, name)
    }
    fn is_by_ref_like(&self, type_index: i32) -> bool {
        self.catalog.is_by_ref_like(type_index)
    }
    fn is_read_only_struct(&self, type_index: i32) -> bool {
        self.catalog.is_read_only_struct(type_index)
    }
    fn is_read_only_method(&self, declaring_type_index: i32, method_token: u32) -> bool {
        self.catalog
            .is_read_only_method(declaring_type_index, method_token)
    }
    fn is_scoped_ref(&self, declaring_type_index: i32, parameter_token: u32) -> bool {
        self.catalog
            .is_scoped_ref(declaring_type_index, parameter_token)
    }
    fn is_required_member(&self, declaring_type_index: i32, member_token: u32) -> bool {
        self.catalog
            .is_required_member(declaring_type_index, member_token)
    }
    fn is_serialize_field(&self, declaring_type_index: i32, field_token: u32) -> bool {
        self.catalog
            .is_serialize_field(declaring_type_index, field_token)
    }
    fn is_serialize_reference(&self, declaring_type_index: i32, field_token: u32) -> bool {
        self.catalog
            .is_serialize_reference(declaring_type_index, field_token)
    }
    fn is_non_serialized(&self, declaring_type_index: i32, field_token: u32) -> bool {
        self.catalog
            .is_non_serialized(declaring_type_index, field_token)
    }
    fn is_thread_static(&self, declaring_type_index: i32, field_token: u32) -> bool {
        self.catalog
            .is_thread_static(declaring_type_index, field_token)
    }
    fn is_sets_required_members(&self, declaring_type_index: i32, method_token: u32) -> bool {
        self.catalog
            .is_sets_required_members(declaring_type_index, method_token)
    }
    fn is_preserve_base_overrides(&self, declaring_type_index: i32, method_token: u32) -> bool {
        self.catalog
            .is_preserve_base_overrides(declaring_type_index, method_token)
    }
    fn has_method_attribute(
        &self,
        declaring_type_index: i32,
        method_token: u32,
        namespace: &str,
        name: &str,
    ) -> bool {
        self.catalog
            .has_method_attribute(declaring_type_index, method_token, namespace, name)
    }
    fn has_field_attribute(
        &self,
        declaring_type_index: i32,
        field_token: u32,
        namespace: &str,
        name: &str,
    ) -> bool {
        self.catalog
            .has_field_attribute(declaring_type_index, field_token, namespace, name)
    }
    fn has_parameter_attribute(
        &self,
        declaring_type_index: i32,
        parameter_token: u32,
        namespace: &str,
        name: &str,
    ) -> bool {
        self.catalog
            .has_parameter_attribute(declaring_type_index, parameter_token, namespace, name)
    }
    fn is_unmanaged_generic_parameter(
        &self,
        declaring_type_index: i32,
        generic_parameter_index: i32,
    ) -> bool {
        self.catalog
            .is_unmanaged_generic_parameter(declaring_type_index, generic_parameter_index)
    }
    fn is_extension_method(&self, declaring_type_index: i32, method_token: u32) -> bool {
        self.catalog
            .is_extension_method(declaring_type_index, method_token)
    }
    fn is_param_array(&self, declaring_type_index: i32, parameter_token: u32) -> bool {
        self.catalog
            .is_param_array(declaring_type_index, parameter_token)
    }
    fn is_param_collection(&self, declaring_type_index: i32, parameter_token: u32) -> bool {
        self.catalog
            .is_param_collection(declaring_type_index, parameter_token)
    }
    fn get_obsolete(
        &self,
        declaring_type_index: i32,
        member_token: u32,
    ) -> Option<(Option<String>, bool)> {
        self.catalog
            .get_obsolete(declaring_type_index, member_token)
    }
    fn get_indexer_name(&self, declaring_type_index: i32, property_token: u32) -> Option<String> {
        self.catalog
            .get_indexer_name(declaring_type_index, property_token)
    }
    fn get_unmanaged_function_pointer_calling_convention(&self, type_index: i32) -> Option<i32> {
        self.catalog
            .get_unmanaged_function_pointer_calling_convention(type_index)
    }
    fn get_marshal_as_unmanaged_type(
        &self,
        declaring_type_index: i32,
        member_token: u32,
    ) -> Option<i32> {
        self.catalog
            .get_marshal_as_unmanaged_type(declaring_type_index, member_token)
    }
    fn get_field_offset(&self, declaring_type_index: i32, field_token: u32) -> Option<i32> {
        self.catalog
            .get_field_offset(declaring_type_index, field_token)
    }
    fn get_decimal_constant(&self, declaring_type_index: i32, field_token: u32) -> Option<String> {
        self.catalog
            .get_decimal_constant(declaring_type_index, field_token)
    }
    fn get_parameter_decimal_constant(
        &self,
        declaring_type_index: i32,
        parameter_token: u32,
    ) -> Option<String> {
        self.catalog
            .get_parameter_decimal_constant(declaring_type_index, parameter_token)
    }
    fn get_datetime_constant_ticks(
        &self,
        declaring_type_index: i32,
        field_token: u32,
    ) -> Option<i64> {
        self.catalog
            .get_datetime_constant_ticks(declaring_type_index, field_token)
    }
    fn get_parameter_datetime_constant_ticks(
        &self,
        declaring_type_index: i32,
        parameter_token: u32,
    ) -> Option<i64> {
        self.catalog
            .get_parameter_datetime_constant_ticks(declaring_type_index, parameter_token)
    }
    fn get_inline_array_length(&self, type_index: i32) -> Option<i32> {
        self.catalog.get_inline_array_length(type_index)
    }
    fn get_struct_layout(&self, type_index: i32) -> Option<DecodedStructLayout> {
        self.catalog
            .get_struct_layout(type_index)
            .map(|layout| DecodedStructLayout {
                layout_kind: layout.layout_kind,
                pack: layout.pack,
                size: layout.size,
                char_set: layout.char_set,
            })
    }
    fn get_fixed_buffer(
        &self,
        declaring_type_index: i32,
        field_token: u32,
    ) -> Option<DecodedFixedBuffer> {
        self.catalog
            .get_fixed_buffer(declaring_type_index, field_token)
            .map(|buffer| DecodedFixedBuffer {
                element_type_index: buffer.element_type_index,
                length: buffer.length,
            })
    }
    fn get_dll_import(
        &self,
        declaring_type_index: i32,
        method_token: u32,
    ) -> Option<DecodedDllImport> {
        self.catalog
            .get_dll_import(declaring_type_index, method_token)
            .map(|import| DecodedDllImport {
                dll_name: import.dll_name,
                entry_point: import.entry_point,
                calling_convention: import.calling_convention,
                char_set: import.char_set,
                exact_spelling: import.exact_spelling,
                set_last_error: import.set_last_error,
            })
    }
    fn get_async_method_builder(&self, type_index: i32) -> Option<CustomAttributeTypeRef> {
        self.catalog
            .get_async_method_builder(type_index)
            .map(|type_ref| CustomAttributeTypeRef {
                type_index: type_ref.type_index,
            })
    }
    fn get_conditional_symbols(&self, declaring_type_index: i32, method_token: u32) -> Vec<String> {
        self.catalog
            .get_conditional_symbols(declaring_type_index, method_token)
    }
    fn get_internals_visible_to(&self) -> IndexMap<i32, IndexSet<String>> {
        self.catalog.get_internals_visible_to()
    }
    fn get_flags_enums(&self) -> IndexSet<i32> {
        self.catalog.get_flags_enums()
    }
}

impl IParameterAttributeCatalog for ShellAttributeCatalogAdapter {
    fn get_parameter_decimal_constant(
        &self,
        declaring_type_index: i32,
        parameter_token: u32,
    ) -> Option<String> {
        self.catalog
            .get_parameter_decimal_constant(declaring_type_index, parameter_token)
    }
    fn get_parameter_date_time_constant_ticks(
        &self,
        declaring_type_index: i32,
        parameter_token: u32,
    ) -> Option<i64> {
        self.catalog
            .get_parameter_datetime_constant_ticks(declaring_type_index, parameter_token)
    }
}
