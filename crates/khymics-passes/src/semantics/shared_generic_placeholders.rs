//! Port of `Khymics.Decompiler/Semantics/SharedGenericPlaceholders.cs`.
//!
//! 共享泛型代码里顶替真实类型实参的占位。引用类型共享成 `System.Object`；枚举按底层整数共享成 il2cpp 自己的
//! `System.Int32Enum` 一族（libil2cpp vm/Runtime.cpp 的 `*_shared_enum`、metadata/GenericSharing.cpp）。
//! 它们只说明「这段代码是共用的」，不是值真正的类型。

use khymics_core::ir::{Signedness, TypeConstraint};
use khymics_core::model::TypeKey;

// NOTE(port): `PrintedGenericTypeKeys`（Wave 0 foundation）尚未落地时，
// `normalize` 走 `super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize`
// 的约定签名；Wave 0 落地后 lead 接线即可。

/// 枚举占位顶替的那一类枚举的底层整数；不是枚举占位时为空。
pub fn enum_underlying(key: &TypeKey) -> Option<(i32, Signedness)> {
    if !(key.namespace.is_empty() || key.namespace.as_ref() == "System") {
        return None;
    }
    match key.name.as_ref() {
        "SByteEnum" => Some((8, Signedness::Signed)),
        "ByteEnum" => Some((8, Signedness::Unsigned)),
        "Int16Enum" => Some((16, Signedness::Signed)),
        "UInt16Enum" => Some((16, Signedness::Unsigned)),
        "Int32Enum" => Some((32, Signedness::Signed)),
        "UInt32Enum" => Some((32, Signedness::Unsigned)),
        "Int64Enum" => Some((64, Signedness::Signed)),
        "UInt64Enum" => Some((64, Signedness::Unsigned)),
        _ => None,
    }
}

/// 占位实参：按引用类型共享的 `object`，或枚举占位。
pub fn is_placeholder_argument(argument: &TypeKey) -> bool {
    argument.namespace.as_ref() == "System" && argument.name.as_ref() == "Object"
        || enum_underlying(argument).is_some()
}

/// `written` 是共享实现的实例（实参结构化地带着，或写在名字里：`Nullable<Int32Enum>`），
/// `declared` 是同一个泛型定义的闭合实例（实参里没有占位），前者的实参是后者擦出来的（`erased_from`）：
/// 这颗值在声明的位置上就是那个闭合实例。
pub fn is_shared_instance_of(written: &TypeConstraint, declared: &TypeConstraint) -> bool {
    let TypeConstraint::ManagedValue { ty: closed, .. } = declared else {
        return false;
    };
    if !closed.is_constructed() || closed.arguments().iter().any(is_placeholder_argument) {
        return false;
    }
    let TypeConstraint::ManagedValue { ty: shared, .. } = written else {
        return false;
    };
    TypeKey::same_definition(shared, closed)
        && erased_from(&normalize(shared).generic_arguments, closed.arguments())
    // C# 语义：shared 先 Normalize 再比；上面一条已走 normalize 的实参表。
}

/// 共享形的实参表是不是这张闭合实参表擦出来的：个数相同，占位以外的各位原样留着、和闭合的那一位是同一个类型。
/// 值类型实参不擦（值类型各有各的代码），所以和引用实参混着的实例只在引用那几位上是占位：
/// `KeyValuePair<int, Foo>` 的共享形是 `KeyValuePair<int, object>`，不要求实参全是占位
/// （一位占位也没有、各位都相同的，是同一个实例换了拼法，也算）。
pub fn erased_from(shared: &[TypeKey], closed: &[TypeKey]) -> bool {
    shared.len() == closed.len()
        && shared.iter().zip(closed.iter()).all(|(first, second)| {
            is_placeholder_argument(first) || same_kept_argument(first, second)
        })
}

/// 共享形里原样留着的那一位和闭合实例的那一位是同一个类型（泛型的逐层比）。共享形多半来自转储的名字，实参只打印了短名——
/// 没有命名空间、没有程序集（`Dictionary.Enumerator<Vector3i, object>`）；闭合的那边是 metadata 的全名。短名的那一边按名字认。
pub fn same_kept_argument(kept: &TypeKey, closed: &TypeKey) -> bool {
    let kept = normalize(kept);
    let closed = normalize(closed);
    if kept.arguments().len() != closed.arguments().len()
        || !kept
            .arguments()
            .iter()
            .zip(closed.arguments().iter())
            .all(|(first, second)| same_kept_argument(first, second))
    {
        return false;
    }

    TypeKey::same_definition(&kept, &closed)
        || (kept.assembly.is_empty() && kept.namespace.is_empty() && kept.name == closed.name)
}

fn normalize(key: &TypeKey) -> TypeKey {
    // Foundation `PrintedGenericTypeKeys.normalize(key: TypeKey) -> TypeKey` 已落地，委托之。
    super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(key.clone())
}
