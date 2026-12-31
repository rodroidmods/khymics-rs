//! Cheap per-method feature scan used to skip passes that cannot apply.
//!
//! Several semantic passes only ever rewrite compiler-generated closure /
//! state-machine machinery, shared-generic plumbing, vector/quaternion math
//! calls, collection helpers, virtual/base dispatch, delegate invokes, etc.
//! On a method that mentions none of those constructs the pass is a no-op, yet
//! it still walks every statement and builds definition tables. One cheap walk
//! over the method's expressions (no fact lookups, no allocations) decides
//! whether the pass is worth running at all.
//!
//! Every bit is a conservative *superset* of what the gated pass can match: a
//! pass may run when its bit is set even if it ends up folding nothing, but it
//! is never skipped when a construct it could rewrite is present.

use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

pub(crate) const CLOSURE: u32 = 1 << 0;
pub(crate) const SHARED_GENERIC: u32 = 1 << 1;
pub(crate) const VIRTUAL_CALL: u32 = 1 << 2;
pub(crate) const BASE_CALL: u32 = 1 << 3;
pub(crate) const NEW_OBJECT: u32 = 1 << 4;
pub(crate) const NEW_ARRAY: u32 = 1 << 5;
pub(crate) const MATH_VECTOR: u32 = 1 << 6;
pub(crate) const COLLECTION: u32 = 1 << 7;
pub(crate) const TYPE_HANDLE: u32 = 1 << 8;
pub(crate) const CXX: u32 = 1 << 9;
pub(crate) const DELEGATE: u32 = 1 << 10;
pub(crate) const BOX: u32 = 1 << 11;
pub(crate) const MANAGED_VALUE: u32 = 1 << 12;
pub(crate) const UNKNOWN_CALL: u32 = 1 << 13;
pub(crate) const CALL: u32 = 1 << 14;
pub(crate) const FIELD: u32 = 1 << 15;
pub(crate) const INTRINSIC: u32 = 1 << 16;
pub(crate) const ARRAY: u32 = 1 << 17;
pub(crate) const STATIC_FIELD: u32 = 1 << 18;
pub(crate) const BYREF: u32 = 1 << 19;
pub(crate) const POINTER: u32 = 1 << 20;
pub(crate) const FLOAT: u32 = 1 << 21;
pub(crate) const ERASED_OR_SHARED: u32 = 1 << 22;

fn name_is_compiler_generated(name: &str) -> bool {
    name.contains("<>")
        || name.contains("b__")
        || name.contains("g__")
        || name.contains("d__")
        || name.contains("DisplayClass")
        || name.contains("c__")
}

fn type_is_shared_generic(ty: &TypeKey) -> bool {
    if ty.name.contains("Il2CppFullySharedGeneric")
        || ty.namespace.contains("Il2CppFullySharedGeneric")
    {
        return true;
    }
    ty.arguments().iter().any(type_is_shared_generic)
}

fn type_is_open_generic(ty: &TypeKey) -> bool {
    if ty.namespace.is_empty()
        && (ty.name.as_ref() == "T"
            || (ty.name.len() > 1
                && ty.name.as_bytes()[0] == b'T'
                && ty.name[1..].bytes().all(|byte| byte.is_ascii_digit())))
    {
        return true;
    }
    ty.arguments().iter().any(type_is_open_generic)
}

fn is_math_or_vector_owner(name: &str) -> bool {
    matches!(
        name,
        "Mathf"
            | "Math"
            | "MathF"
            | "Vector2"
            | "Vector3"
            | "Vector4"
            | "Quaternion"
            | "Ray"
            | "Color"
            | "Color32"
            | "Matrix4x4"
            | "Rect"
            | "Bounds"
            | "Vector2Int"
            | "Vector3Int"
    )
}

fn is_collection_method(name: &str) -> bool {
    matches!(
        name,
        "get_Count"
            | "get_Length"
            | "get_LongLength"
            | "Add"
            | "AddRange"
            | "Insert"
            | "InsertRange"
            | "Remove"
            | "RemoveAt"
            | "RemoveAll"
            | "Clear"
            | "Contains"
            | "ContainsKey"
            | "get_Item"
            | "set_Item"
            | "get_Values"
            | "get_Keys"
            | "Push"
            | "Pop"
            | "Enqueue"
            | "Dequeue"
            | "Peek"
            | "ToArray"
            | "CopyTo"
            | "Sort"
            | "Reverse"
            | "IndexOf"
            | "get_Capacity"
            | "set_Capacity"
    )
}

fn is_collection_owner(name: &str) -> bool {
    name.contains("List")
        || name.contains("Dictionary")
        || name.contains("HashSet")
        || name.contains("Queue")
        || name.contains("Stack")
        || name.contains("Collection")
        || name.contains("Enumerable")
        || name.contains("Array")
        || name.contains("LinkedList")
        || name.contains("SortedSet")
        || name.contains("SortedDictionary")
        || name.contains("ConcurrentDictionary")
}

fn is_delegate_type_name(name: &str) -> bool {
    name.contains("Action")
        || name.contains("Func")
        || name.contains("Delegate")
        || name.contains("Predicate")
        || name.contains("Comparison")
        || name.contains("EventHandler")
        || name.contains("Callback")
}

fn is_array_type(ty: &TypeKey) -> bool {
    ty.name.ends_with("[]") || ty.name.contains("[]")
}

fn scan_type(bits: &mut u32, ty: &TypeConstraint) {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => {
            *bits |= MANAGED_VALUE;
            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object" {
                *bits |= ERASED_OR_SHARED;
            }
            if is_math_or_vector_owner(&ty.name) {
                *bits |= MATH_VECTOR;
            }
            if type_is_shared_generic(ty) {
                *bits |= SHARED_GENERIC;
            }
            if type_is_open_generic(ty) {
                *bits |= SHARED_GENERIC | ERASED_OR_SHARED;
            }
            if name_is_compiler_generated(&ty.name) {
                *bits |= CLOSURE;
            }
        }
        TypeConstraint::ManagedReference { ty: Some(ty), .. } => {
            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object" {
                *bits |= ERASED_OR_SHARED;
            }
            if is_array_type(ty) {
                *bits |= ARRAY;
            }
            if type_is_shared_generic(ty) {
                *bits |= SHARED_GENERIC;
            }
            if type_is_open_generic(ty) {
                *bits |= SHARED_GENERIC | ERASED_OR_SHARED;
            }
            if name_is_compiler_generated(&ty.name) {
                *bits |= CLOSURE;
            }
        }
        TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. } => {
            *bits |= ERASED_OR_SHARED
        }
        TypeConstraint::ManagedReference { ty: None, .. } => *bits |= ERASED_OR_SHARED,
        TypeConstraint::ManagedByRef { .. } => *bits |= BYREF,
        TypeConstraint::NativePointer { .. } => *bits |= POINTER,
        TypeConstraint::Float { .. } => *bits |= FLOAT,
        TypeConstraint::Enum { ty, .. } => {
            if type_is_shared_generic(ty) {
                *bits |= SHARED_GENERIC;
            }
        }
        _ => {}
    }
}

/// One cheap walk over the method's expressions; returns the feature bitset.
pub(crate) fn scan(method: &SemanticMethod) -> u32 {
    let mut bits = 0u32;
    let current_declaring = &method.method.declaring_type;
    if name_is_compiler_generated(&method.method.declaring_type.name) {
        bits |= CLOSURE;
    }
    if type_is_shared_generic(&method.method.declaring_type)
        || method.method.name.contains("Il2CppFullySharedGeneric")
        || method
            .method
            .generic_arguments
            .iter()
            .any(type_is_shared_generic)
    {
        bits |= SHARED_GENERIC;
    }
    scan_type(&mut bits, &method.return_type);
    for parameter in method.parameters.iter() {
        scan_type(&mut bits, &parameter.ty);
    }
    for block in method.blocks.iter() {
        for statement in block.statements.iter() {
            SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
                scan_type(&mut bits, &node.ty);
                match &node.kind {
                    SemanticExpressionKind::Lambda { .. } => bits |= CLOSURE | ERASED_OR_SHARED,
                    SemanticExpressionKind::Call {
                        method,
                        display_name,
                        dispatch,
                        is_fully_shared_callee,
                        shared_generic_pointer_param_mask,
                        ..
                    } => {
                        bits |= CALL;
                        if name_is_compiler_generated(display_name) {
                            bits |= CLOSURE;
                        }
                        if display_name.as_ref() == "GetTypeFromHandle" {
                            bits |= TYPE_HANDLE;
                        }
                        if display_name.as_ref() == "Invoke" {
                            bits |= DELEGATE;
                        }
                        if matches!(display_name.as_ref(), "Box" | "Unbox" | "UnboxAny") {
                            bits |= BOX;
                        }
                        if display_name.as_ref() == "Empty" {
                            bits |= NEW_ARRAY;
                        }
                        if display_name.as_ref() == ".ctor" {
                            bits |= NEW_OBJECT | BASE_CALL;
                        }
                        if is_collection_method(display_name) {
                            bits |= COLLECTION;
                        }
                        if display_name.contains("cxa")
                            || display_name.contains("Unwind")
                            || display_name.contains("landingpad")
                            || display_name.contains("personality")
                            || display_name.contains("rethrow")
                            || display_name.contains("begin_catch")
                            || display_name.contains("end_catch")
                        {
                            bits |= CXX;
                        }
                        if matches!(
                            dispatch,
                            CallDispatch::Virtual | CallDispatch::Interface
                        ) {
                            bits |= VIRTUAL_CALL;
                        }
                        if matches!(dispatch, CallDispatch::Base) {
                            bits |= BASE_CALL;
                        }
                        if *is_fully_shared_callee || *shared_generic_pointer_param_mask != 0 {
                            bits |= SHARED_GENERIC | ERASED_OR_SHARED;
                        }
                        if let Some(method) = method {
                            if !matches!(method.name.as_ref(), ".ctor" | ".cctor")
                                && !TypeKey::same_definition(
                                    &method.declaring_type,
                                    current_declaring,
                                )
                            {
                                bits |= BASE_CALL;
                            }
                            if name_is_compiler_generated(&method.name)
                                || name_is_compiler_generated(&method.declaring_type.name)
                            {
                                bits |= CLOSURE;
                            }
                            if type_is_shared_generic(&method.declaring_type)
                                || method.name.contains("Il2CppFullySharedGeneric")
                                || method
                                    .generic_arguments
                                    .iter()
                                    .any(type_is_shared_generic)
                            {
                                bits |= SHARED_GENERIC;
                            }
                            if method.name.as_ref() == "GetTypeFromHandle" {
                                bits |= TYPE_HANDLE;
                            }
                            if method.name.as_ref() == "Invoke" {
                                bits |= DELEGATE;
                            }
                            if matches!(method.name.as_ref(), "Box" | "Unbox" | "UnboxAny") {
                                bits |= BOX;
                            }
                            if is_math_or_vector_owner(&method.declaring_type.name)
                                || method.name.contains("modf")
                                || method.name.contains("sin")
                                || method.name.contains("cos")
                            {
                                bits |= MATH_VECTOR;
                            }
                            if method.name.contains("cxa")
                                || method.name.contains("Unwind")
                                || method.name.contains("landingpad")
                                || method.name.contains("personality")
                                || method.name.contains("rethrow")
                                || method.name.contains("begin_catch")
                                || method.name.contains("end_catch")
                            {
                                bits |= CXX;
                            }
                            if is_collection_method(&method.name)
                                || is_collection_owner(&method.declaring_type.name)
                            {
                                bits |= COLLECTION;
                            }
                        }
                    }
                    SemanticExpressionKind::Field { key, is_static, .. } => {
                        bits |= FIELD;
                        if *is_static {
                            bits |= STATIC_FIELD;
                        }
                        if name_is_compiler_generated(&key.name)
                            || name_is_compiler_generated(&key.declaring_type.name)
                        {
                            bits |= CLOSURE;
                        }
                        if type_is_shared_generic(&key.declaring_type) {
                            bits |= SHARED_GENERIC;
                        }
                        if is_math_or_vector_owner(&key.declaring_type.name) {
                            bits |= MATH_VECTOR;
                        }
                        if *is_static
                            && (key.declaring_type.name.contains("EmptyArray")
                                || key.declaring_type.name.contains("EmptyInternalEnumerator"))
                        {
                            bits |= NEW_ARRAY;
                        }
                        if is_collection_owner(&key.declaring_type.name)
                            || matches!(key.name.as_ref(), "_size" | "_items" | "_version")
                        {
                            bits |= COLLECTION;
                        }
                        if matches!(
                            key.name.as_ref(),
                            "invoke_impl"
                                | "invoke_impl_this"
                                | "method_code"
                                | "method"
                                | "method_ptr"
                        ) {
                            bits |= DELEGATE;
                        }
                    }
                    SemanticExpressionKind::NewObject { object_type, .. } => {
                        bits |= NEW_OBJECT;
                        if name_is_compiler_generated(&object_type.name) {
                            bits |= CLOSURE;
                        }
                        if type_is_shared_generic(object_type) {
                            bits |= SHARED_GENERIC;
                        }
                        if is_delegate_type_name(&object_type.name) {
                            bits |= DELEGATE;
                        }
                        if is_math_or_vector_owner(&object_type.name) {
                            bits |= MATH_VECTOR;
                        }
                    }
                    SemanticExpressionKind::NewArray { .. } => bits |= NEW_ARRAY,
                    SemanticExpressionKind::ArrayElement { .. } => bits |= ARRAY,
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        usage_method,
                        usage_field,
                        ..
                    } => {
                        bits |= INTRINSIC;
                        if name.as_ref() == "call.unknown" || name.as_ref() == "call.indirect" {
                            bits |= UNKNOWN_CALL;
                        }
                        if name.as_ref() == "object_new" {
                            bits |= NEW_OBJECT;
                        }
                        if name.as_ref() == "call.indirect" {
                            bits |= VIRTUAL_CALL;
                        }
                        if name.contains("b__")
                            || name.contains("g__")
                            || name.contains("d__")
                            || name.contains("<>c")
                            || name.contains("DisplayClass")
                            || name.contains("<>9__")
                        {
                            bits |= CLOSURE;
                        }
                        if name.contains("metadata.method:") {
                            if name.contains(".ctor") || name.contains(".cctor") {
                                bits |= NEW_OBJECT | BASE_CALL;
                            }
                            if name.contains("::Empty") || name.ends_with("::Empty") {
                                bits |= NEW_ARRAY;
                            }
                            if name.contains("::Invoke") || name.ends_with("::Invoke") {
                                bits |= DELEGATE;
                            }
                            if name.contains("GetTypeFromHandle") {
                                bits |= TYPE_HANDLE;
                            }
                            if name.contains("::Box") || name.contains("::Unbox") {
                                bits |= BOX;
                            }
                            if name.contains("get_Count")
                                || name.contains("get_Length")
                                || name.contains("get_LongLength")
                                || name.contains("::Add")
                                || name.contains("::Clear")
                                || name.contains("get_Item")
                                || name.contains("set_Item")
                                || name.contains("::Contains")
                                || name.contains("::Remove")
                                || name.contains("::Insert")
                                || name.contains("::Push")
                                || name.contains("::Pop")
                                || name.contains("::Enqueue")
                                || name.contains("::Dequeue")
                                || name.contains("::Peek")
                                || name.contains("::ToArray")
                                || name.contains("::CopyTo")
                                || name.contains("::Sort")
                                || name.contains("::Reverse")
                                || name.contains("::IndexOf")
                                || name.contains("get_Capacity")
                                || name.contains("set_Capacity")
                                || name.contains("get_Values")
                                || name.contains("get_Keys")
                            {
                                bits |= COLLECTION;
                            }
                        }
                        if name.contains("metadata.type:") {
                            bits |= NEW_OBJECT | TYPE_HANDLE;
                        }
                        if name.contains("Empty") {
                            bits |= NEW_ARRAY;
                        }
                        if name.contains("Invoke") || name.contains("invoke_impl") {
                            bits |= DELEGATE;
                        }
                        if name.contains("Box")
                            || name.contains("Unbox")
                            || name.contains("isinst")
                            || name.contains("castclass")
                            || name.contains("typeof")
                        {
                            bits |= BOX;
                        }
                        if name.contains("GetTypeFromHandle") {
                            bits |= TYPE_HANDLE;
                        }
                        if matches!(name.as_ref(), "call.unknown" | "box")
                            && arguments.iter().any(|argument| {
                                matches!(&argument.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                                    if name.starts_with("metadata.type")
                                        || name.starts_with("metadata.candidate:")
                                        || name.as_ref() == "typeof")
                            })
                        {
                            bits |= BOX;
                        }
                        if name.contains("rgctx") {
                            bits |= TYPE_HANDLE | SHARED_GENERIC;
                        }
                        if name.contains("typehandle")
                            || name.contains("typeof")
                            || name.contains("type_of")
                        {
                            bits |= TYPE_HANDLE;
                        }
                        if name.contains("landingpad")
                            || name.contains("cxx")
                            || name.contains("personality")
                            || name.contains("rethrow")
                            || name.contains("begin_catch")
                            || name.contains("end_catch")
                        {
                            bits |= CXX;
                        }
                        if name.contains("box") {
                            bits |= BOX;
                        }
                        if let Some(method) = usage_method {
                            if name_is_compiler_generated(&method.name)
                                || name_is_compiler_generated(&method.declaring_type.name)
                            {
                                bits |= CLOSURE;
                            }
                            if method.name.as_ref() == "Invoke" {
                                bits |= DELEGATE;
                            }
                            if type_is_shared_generic(&method.declaring_type) {
                                bits |= SHARED_GENERIC;
                            }
                            if is_math_or_vector_owner(&method.declaring_type.name) {
                                bits |= MATH_VECTOR;
                            }
                            if is_collection_method(&method.name)
                                || is_collection_owner(&method.declaring_type.name)
                            {
                                bits |= COLLECTION;
                            }
                        }
                        if let Some(field) = usage_field {
                            if name_is_compiler_generated(&field.name)
                                || name_is_compiler_generated(&field.declaring_type.name)
                            {
                                bits |= CLOSURE;
                            }
                            if type_is_shared_generic(&field.declaring_type) {
                                bits |= SHARED_GENERIC;
                            }
                            if matches!(
                                field.name.as_ref(),
                                "invoke_impl"
                                    | "invoke_impl_this"
                                    | "method_code"
                                    | "method"
                                    | "method_ptr"
                            ) {
                                bits |= DELEGATE;
                            }
                            if is_collection_owner(&field.declaring_type.name)
                                || matches!(
                                    field.name.as_ref(),
                                    "_size" | "_items" | "_version"
                                )
                            {
                                bits |= COLLECTION;
                            }
                        }
                    }
                    SemanticExpressionKind::Constant { value, .. } => match value {
                        ConstValue::Str(text) => {
                            let text: &str = text;
                            if text.contains("b__")
                                || text.contains("g__")
                                || text.contains("DisplayClass")
                                || text.contains("<>c")
                                || text.contains("<>9__")
                                || text.contains("d__")
                            {
                                bits |= CLOSURE;
                            }
                        }
                        ConstValue::Other(text) => {
                            if text.contains("b__")
                                || text.contains("g__")
                                || text.contains("DisplayClass")
                                || text.contains("<>c")
                                || text.contains("<>9__")
                                || text.contains("d__")
                            {
                                bits |= CLOSURE;
                            }
                        }
                        ConstValue::Type(ty) => {
                            if name_is_compiler_generated(&ty.name) {
                                bits |= CLOSURE;
                            }
                            if type_is_shared_generic(ty) {
                                bits |= SHARED_GENERIC;
                            }
                        }
                        _ => {}
                    },
                    _ => {}
                }
            });
        }
    }
    bits
}

fn gate_mask() -> u32 {
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| match std::env::var("KHYMICS_GATE_BITS") {
        Ok(text) => {
            let trimmed = text.trim();
            if let Some(hex) = trimmed.strip_prefix("0x") {
                u32::from_str_radix(hex, 16).unwrap_or(u32::MAX)
            } else {
                trimmed.parse::<u32>().unwrap_or(u32::MAX)
            }
        }
        Err(_) => u32::MAX,
    })
}

fn method_fingerprint(method: &SemanticMethod) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(method.blocks.len() as u64);
    for block in method.blocks.iter() {
        mix(block.id as u64);
        mix(block.statements.len() as u64);
        mix(block.statements.as_ptr() as usize as u64);
    }
    hash
}

thread_local! {
    static SCAN_CACHE: std::cell::Cell<(u64, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// True when the method mentions any construct the gated pass could rewrite.
#[inline]
pub(crate) fn has(method: &SemanticMethod, required: u32) -> bool {
    let allowed = gate_mask();
    if required & !allowed != 0 {
        return true;
    }
    let key = method_fingerprint(method);
    let bits = SCAN_CACHE.with(|cache| {
        let (cached_key, cached_bits) = cache.get();
        if cached_key == key && cached_key != 0 {
            cached_bits
        } else {
            let bits = scan(method);
            cache.set((key, bits));
            bits
        }
    });
    bits & required != 0
}
