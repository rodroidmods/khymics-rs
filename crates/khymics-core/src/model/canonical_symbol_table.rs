//! Port of `Khymics.Decompiler/Model/CanonicalSymbolTable.cs`.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use indexmap::IndexMap;

use super::symbol_keys::{FieldKey, MethodKey, TypeKey};

/// Interned type handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeId(pub i32);

impl TypeId {
    pub fn is_none(self) -> bool {
        self.0 <= 0
    }

    pub fn value(self) -> i32 {
        self.0
    }
}

impl fmt::Display for TypeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "T#{}", self.0)
    }
}

/// Interned field handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldId(pub i32);

impl FieldId {
    pub fn is_none(self) -> bool {
        self.0 <= 0
    }

    pub fn value(self) -> i32 {
        self.0
    }
}

impl fmt::Display for FieldId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "F#{}", self.0)
    }
}

/// Interned method handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MethodId(pub i32);

impl MethodId {
    pub fn is_none(self) -> bool {
        self.0 <= 0
    }

    pub fn value(self) -> i32 {
        self.0
    }
}

impl fmt::Display for MethodId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "M#{}", self.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FieldCanonicalKey {
    declaring_type: TypeId,
    name: Arc<str>,
}

#[derive(Clone, Debug)]
struct MethodCanonicalKey {
    declaring_type: TypeId,
    name: Arc<str>,
    generic_arity: i32,
    token: Option<u32>,
    generic_arguments: Arc<[TypeId]>,
}

impl PartialEq for MethodCanonicalKey {
    fn eq(&self, other: &Self) -> bool {
        self.declaring_type == other.declaring_type
            && self.name == other.name
            && self.generic_arity == other.generic_arity
            && self.token == other.token
            && self.generic_arguments == other.generic_arguments
    }
}

impl Eq for MethodCanonicalKey {}

impl Hash for MethodCanonicalKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.declaring_type.hash(state);
        self.name.hash(state);
        self.generic_arity.hash(state);
        self.token.hash(state);
        self.generic_arguments.len().hash(state);
    }
}

fn read_guard<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn write_guard<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Canonical symbol interning table.
///
/// Maps the various Unity 2020–6000 spellings of a symbol (assembly aliases,
/// constructed generics, `FieldKey` with and without a token) to transitively
/// equal integer handles. Thread safe; no global static state.
#[derive(Debug, Default)]
pub struct CanonicalSymbolTable {
    type_to_id: RwLock<IndexMap<TypeKey, TypeId>>,
    id_to_type: RwLock<IndexMap<TypeId, TypeKey>>,
    field_to_id: RwLock<IndexMap<FieldCanonicalKey, FieldId>>,
    id_to_field: RwLock<IndexMap<FieldId, FieldKey>>,
    method_to_id: RwLock<IndexMap<MethodCanonicalKey, MethodId>>,
    id_to_method: RwLock<IndexMap<MethodId, MethodKey>>,
    next_type_id: AtomicU64,
    next_field_id: AtomicU64,
    next_method_id: AtomicU64,
}

impl CanonicalSymbolTable {
    const CORE_LIB_CANONICAL_NAME: &'static str = "corlib";

    pub fn new() -> Self {
        Self::default()
    }

    pub fn normalize_assembly(assembly: &str) -> String {
        if assembly.trim().is_empty() {
            return String::new();
        }

        if TypeKey::is_core_lib_assembly(assembly) {
            return Self::CORE_LIB_CANONICAL_NAME.to_string();
        }

        let trimmed = assembly.trim();
        let stem = if let Some(tail) = trimmed.get(trimmed.len().saturating_sub(4)..) {
            if tail.eq_ignore_ascii_case(".dll") {
                &trimmed[..trimmed.len() - 4]
            } else {
                trimmed
            }
        } else {
            trimmed
        };
        stem.to_string()
    }

    pub fn normalize_type_key(type_key: &TypeKey) -> TypeKey {
        let assembly = Self::normalize_assembly(&type_key.assembly);
        let namespace = type_key.namespace.clone();
        let name = type_key.name.clone();
        if type_key.arguments().is_empty() {
            return TypeKey::new(assembly, namespace, name);
        }

        let arguments: Arc<[TypeKey]> = type_key
            .arguments()
            .iter()
            .map(Self::normalize_type_key)
            .collect::<Vec<_>>()
            .into();

        TypeKey::with_generic_arguments(assembly, namespace, name, arguments)
    }

    pub fn intern_type(&self, type_key: &TypeKey) -> TypeId {
        let normalized = Self::normalize_type_key(type_key);
        if let Some(&existing) = read_guard(&self.type_to_id).get(&normalized) {
            return existing;
        }

        let allocated = TypeId((self.next_type_id.fetch_add(1, Ordering::SeqCst) + 1) as i32);
        let mut map = write_guard(&self.type_to_id);
        if let Some(&existing) = map.get(&normalized) {
            return existing;
        }
        map.insert(normalized, allocated);
        drop(map);

        write_guard(&self.id_to_type).insert(allocated, type_key.clone());
        allocated
    }

    pub fn intern_field(&self, field: &FieldKey) -> FieldId {
        let declaring_id = self.intern_type(&field.declaring_type);
        let key = FieldCanonicalKey {
            declaring_type: declaring_id,
            name: field.name.clone(),
        };

        if let Some(&existing) = read_guard(&self.field_to_id).get(&key) {
            // Monotonically enrich an existing token-less entry with a token.
            if field.token.is_some() {
                let mut id_to_field = write_guard(&self.id_to_field);
                let should_update = id_to_field
                    .get(&existing)
                    .map(|previous| previous.token.is_none())
                    .unwrap_or(false);
                if should_update {
                    id_to_field.insert(existing, field.clone());
                }
            }

            return existing;
        }

        let allocated = FieldId((self.next_field_id.fetch_add(1, Ordering::SeqCst) + 1) as i32);
        let mut map = write_guard(&self.field_to_id);
        if let Some(&existing) = map.get(&key) {
            return existing;
        }
        map.insert(key, allocated);
        drop(map);

        write_guard(&self.id_to_field).insert(allocated, field.clone());
        allocated
    }

    pub fn intern_method(&self, method: &MethodKey) -> MethodId {
        let declaring_id = self.intern_type(&method.declaring_type);
        let argument_ids: Arc<[TypeId]> = if method.arguments().is_empty() {
            Arc::from(Vec::<TypeId>::new())
        } else {
            method
                .arguments()
                .iter()
                .map(|argument| self.intern_type(argument))
                .collect::<Vec<_>>()
                .into()
        };
        let key = MethodCanonicalKey {
            declaring_type: declaring_id,
            name: method.name.clone(),
            generic_arity: method.generic_arity,
            token: method.token,
            generic_arguments: argument_ids,
        };

        if let Some(&existing) = read_guard(&self.method_to_id).get(&key) {
            return existing;
        }

        let allocated = MethodId((self.next_method_id.fetch_add(1, Ordering::SeqCst) + 1) as i32);
        let mut map = write_guard(&self.method_to_id);
        if let Some(&existing) = map.get(&key) {
            return existing;
        }
        map.insert(key, allocated);
        drop(map);

        write_guard(&self.id_to_method).insert(allocated, method.clone());
        allocated
    }

    pub fn try_get_type(&self, id: TypeId) -> Option<TypeKey> {
        read_guard(&self.id_to_type).get(&id).cloned()
    }

    pub fn try_get_field(&self, id: FieldId) -> Option<FieldKey> {
        read_guard(&self.id_to_field).get(&id).cloned()
    }

    pub fn try_get_method(&self, id: MethodId) -> Option<MethodKey> {
        read_guard(&self.id_to_method).get(&id).cloned()
    }

    pub fn same_type(&self, left: &TypeKey, right: &TypeKey) -> bool {
        self.intern_type(left) == self.intern_type(right)
    }

    pub fn same_field(&self, left: &FieldKey, right: &FieldKey) -> bool {
        self.intern_field(left) == self.intern_field(right)
    }
}
