//! Port of `Khymics.Decompiler/Model/WellKnownBclMembers.cs`.

use super::symbol_keys::{FieldKey, MethodKey, TypeKey};

/// BCL fields that the compiler/runtime touch directly and whose source-level
/// form is a property.
pub struct WellKnownBclMembers;

impl WellKnownBclMembers {
    pub fn property_getter(key: &FieldKey) -> Option<MethodKey> {
        Self::property_name(key)
            .map(|name| MethodKey::new(key.declaring_type.clone(), format!("get_{name}")))
    }

    pub fn property_name(key: &FieldKey) -> Option<String> {
        if Self::is_system_string(&key.declaring_type) && Self::is_string_length_field(&key.name) {
            Some("Length".to_string())
        } else if Self::is_collection_count_field(key) {
            Some("Count".to_string())
        } else if Self::is_enumerator_current_field(key) {
            Some("Current".to_string())
        } else {
            Self::key_value_pair_property(key)
        }
    }

    /// Second C# overload of `PropertyName(TypeKey, string?)`.
    pub fn property_name_of(declaring_type: &TypeKey, field: Option<&str>) -> Option<String> {
        match field {
            Some(field) if !field.is_empty() => {
                Self::property_name(&FieldKey::new(declaring_type.clone(), field))
            }
            _ => None,
        }
    }

    pub fn is_dictionary(type_key: &TypeKey) -> bool {
        Self::is_bcl_collection_simple(type_key, "Dictionary")
    }

    pub fn is_enumerator(type_key: &TypeKey) -> bool {
        !type_key.name.is_empty() && Self::nested_simple_name(&type_key.name) == "Enumerator"
    }

    pub fn is_key_value_pair(type_key: &TypeKey) -> bool {
        !type_key.name.is_empty()
            && Self::nested_simple_name(&type_key.name) == "KeyValuePair"
            && (Self::is_collections_namespace(&type_key.namespace)
                || type_key.namespace.is_empty())
    }

    pub fn has_inlined_count_at_list_size_offset(type_key: &TypeKey) -> bool {
        Self::is_bcl_collection_simple(type_key, "List")
            || Self::is_bcl_collection_simple(type_key, "Stack")
    }

    pub fn is_bcl_collection(type_key: &TypeKey) -> bool {
        (Self::is_collections_namespace(&type_key.namespace)
            && Self::is_known_collection_name(&type_key.name))
            || (type_key.namespace.is_empty()
                && Self::has_generic_arity(&type_key.name)
                && Self::is_known_collection_name(&type_key.name))
    }

    pub fn items_element(collection: &TypeKey) -> Option<TypeKey> {
        if Self::is_bcl_collection(collection) && collection.arguments().len() == 1 {
            Some(collection.arguments()[0].clone())
        } else {
            None
        }
    }

    pub fn element_type(collection: &TypeKey, method: &str) -> Option<TypeKey> {
        if !Self::is_bcl_collection(collection) {
            return None;
        }

        let simple = Self::collection_simple_name(&collection.name);
        let arguments = collection.arguments();
        if method == "get_Item" {
            if arguments.len() == 1 {
                return Some(arguments[0].clone());
            }

            if arguments.len() == 2
                && matches!(
                    simple,
                    "Dictionary"
                        | "SortedDictionary"
                        | "SortedList"
                        | "ConcurrentDictionary"
                        | "ImmutableDictionary"
                )
            {
                return Some(arguments[1].clone());
            }

            return None;
        }

        if matches!(method, "Pop" | "Peek" | "Dequeue") && arguments.len() == 1 {
            return Some(arguments[0].clone());
        }

        None
    }

    fn is_bcl_collection_simple(type_key: &TypeKey, simple: &str) -> bool {
        Self::is_bcl_collection(type_key) && Self::collection_simple_name(&type_key.name) == simple
    }

    fn is_collection_count_field(key: &FieldKey) -> bool {
        Self::is_count_backing_field(&key.name) && Self::is_bcl_collection(&key.declaring_type)
    }

    fn is_count_backing_field(name: &str) -> bool {
        matches!(name, "_size" | "_count" | "m_size" | "m_count")
    }

    fn is_enumerator_current_field(key: &FieldKey) -> bool {
        Self::is_enumerator(&key.declaring_type)
            && matches!(
                &*key.name,
                "_current"
                    | "current"
                    | "m_current"
                    | "_currentValue"
                    | "currentValue"
                    | "m_currentValue"
                    | "_currentKey"
                    | "currentKey"
                    | "m_currentKey"
            )
    }

    fn key_value_pair_property(key: &FieldKey) -> Option<String> {
        if !Self::is_key_value_pair(&key.declaring_type) {
            return None;
        }

        match key.name.to_lowercase().as_str() {
            "key" | "_key" | "m_key" => Some("Key".to_string()),
            "value" | "_value" | "m_value" => Some("Value".to_string()),
            _ => None,
        }
    }

    fn nested_simple_name(name: &str) -> &str {
        let bytes = name.as_bytes();
        let mut depth: i32 = 0;
        let mut last_separator: Option<usize> = None;
        for (index, &byte) in bytes.iter().enumerate() {
            match byte {
                b'<' => depth += 1,
                b'>' => {
                    if depth > 0 {
                        depth -= 1;
                    }
                }
                b'.' | b'+' if depth == 0 => last_separator = Some(index),
                _ => {}
            }
        }

        let leaf = match last_separator {
            Some(separator) => &name[separator + 1..],
            None => name,
        };
        Self::collection_simple_name(leaf)
    }

    fn is_system_string(type_key: &TypeKey) -> bool {
        &*type_key.namespace == "System" && &*type_key.name == "String"
    }

    fn is_string_length_field(name: &str) -> bool {
        matches!(name, "_stringLength" | "m_stringLength" | "length")
    }

    fn is_collections_namespace(namespace: &str) -> bool {
        namespace == "System.Collections" || namespace.starts_with("System.Collections.")
    }

    fn is_known_collection_name(name: &str) -> bool {
        let simple = Self::collection_simple_name(name);
        matches!(
            simple,
            "List"
                | "Stack"
                | "Queue"
                | "HashSet"
                | "Dictionary"
                | "SortedList"
                | "SortedDictionary"
                | "SortedSet"
                | "LinkedList"
                | "Collection"
                | "KeyedCollection"
                | "ConcurrentQueue"
                | "ConcurrentStack"
                | "ConcurrentBag"
                | "ConcurrentDictionary"
                | "ReadOnlyCollection"
                | "ObservableCollection"
                | "ImmutableList"
                | "ImmutableHashSet"
                | "ImmutableDictionary"
                | "ImmutableQueue"
                | "ImmutableStack"
        )
    }

    fn collection_simple_name(name: &str) -> &str {
        let mut simple = name;
        if let Some(plus) = simple.rfind('+') {
            simple = &simple[plus + 1..];
        }

        if let Some(tick) = simple.find('`') {
            if tick > 0 {
                return &simple[..tick];
            }
        }

        if let Some(open) = simple.find('<') {
            if open > 0 {
                return &simple[..open];
            }
        }

        simple
    }

    fn has_generic_arity(name: &str) -> bool {
        name.contains('`') || name.contains('<')
    }
}
