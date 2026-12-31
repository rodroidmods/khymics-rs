//! Port of `Khymics.Decompiler/Metadata/FriendAssemblies.cs`.
//!
//! 程序集级的 `[assembly: InternalsVisibleTo("…")]`：委托给通用
//! [`CustomAttributeCatalog`](crate::metadata::custom_attribute_reader::CustomAttributeCatalog)
//! 精确按构造函数与实参流解码，不再按原始字节序列猜测（避免把 `[AssemblyTitle]`
//! 误当成友元程序集）。
//!
//! NOTE(port): `Grants` 的镜像已存在于 `khymics-emit::export_stub_references`
//! （`friend_assemblies_grants`，入参为 `HashSet<String>`）；此处为规范版本，
//! 入参为本模块 `read` 返回的 `IndexSet<String>`，语义一致。

use indexmap::{IndexMap, IndexSet};

use super::global_metadata::GlobalMetadata;
use super::metadata_members::MetadataMemberModel;
use crate::metadata::custom_attribute_reader::CustomAttributeCatalog;

/// `FriendAssemblies`.
pub struct FriendAssemblies;

impl FriendAssemblies {
    /// `FriendAssemblies.Read`.
    pub fn read(
        metadata: &GlobalMetadata,
        model: &MetadataMemberModel,
    ) -> IndexMap<i32, IndexSet<String>> {
        CustomAttributeCatalog::read(metadata, model, None).get_internals_visible_to()
    }

    /// 授权名单里有没有这个程序集（名单项可能带 `, PublicKey=…`，入参可能带 `.dll` 后缀）。
    pub fn grants(friends: &IndexSet<String>, assembly: &str) -> bool {
        let normalized = strip_dll_suffix(assembly);
        friends.iter().any(|friend| {
            let candidate = strip_dll_suffix(friend.split(',').next().unwrap_or(friend).trim());
            candidate.eq_ignore_ascii_case(normalized)
        })
    }
}

fn strip_dll_suffix(name: &str) -> &str {
    if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".dll") {
        &name[..name.len() - 4]
    } else {
        name
    }
}
