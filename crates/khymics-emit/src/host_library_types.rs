//! Host runtime library types (C# `CSharpShellUsings.ReadHostLibraryTypes` /
//! `TargetSymbolCatalog.TargetLibraryTypesBySimpleName`): public top-level
//! types of the .NET runtime's `mscorlib`/`netstandard`/`System.*` assemblies,
//! which the metadata may have stripped but which are still visible when the
//! exported sources are recompiled. Short name → owning namespaces.

use std::collections::HashMap;
use std::sync::OnceLock;

static TYPES: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();

pub fn types() -> &'static HashMap<String, Vec<String>> {
    TYPES.get_or_init(|| {
        let mut map: HashMap<String, Vec<String>> = HashMap::new();
        for line in include_str!("host_library_types.txt").lines() {
            let Some((simple, owners)) = line.split_once('\t') else {
                continue;
            };
            let entry = map.entry(simple.to_string()).or_default();
            for owner in owners.split(',') {
                if !owner.is_empty() {
                    entry.push(owner.to_string());
                }
            }
        }
        map
    })
}
