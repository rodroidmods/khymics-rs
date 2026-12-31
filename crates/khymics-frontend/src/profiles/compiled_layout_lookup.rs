//! Look up measured layouts by their C++ spelling.
//!
//! Mirrors `Khymics.Decompiler/Profiles/CompiledLayoutLookup.cs`. The `compiled_layouts`
//! keys are C++ identifiers, but the JSON naming policy rewrites them to snake_case
//! (`Il2CppClass` → `il2_cpp_class`), so lookup normalizes by dropping underscores and
//! ignoring case.

use indexmap::IndexMap;

use super::source_profile_models::{ClangTypeLayout, ProfileError};

pub struct CompiledLayoutLookup;

impl CompiledLayoutLookup {
    pub fn find<'a>(
        layouts: Option<&'a IndexMap<String, ClangTypeLayout>>,
        type_name: &str,
    ) -> Option<&'a ClangTypeLayout> {
        let layouts = layouts?;
        if let Some(exact) = layouts.get(type_name) {
            return Some(exact);
        }

        let wanted = normalize(type_name);
        layouts
            .iter()
            .find(|(key, _)| normalize(key) == wanted)
            .map(|(_, layout)| layout)
    }

    pub fn required<'a>(
        layouts: Option<&'a IndexMap<String, ClangTypeLayout>>,
        type_name: &str,
    ) -> Result<&'a ClangTypeLayout, ProfileError> {
        Self::find(layouts, type_name)
            .ok_or_else(|| ProfileError::MissingClangLayout(type_name.to_owned()))
    }

    pub fn size_of(
        layouts: Option<&IndexMap<String, ClangTypeLayout>>,
        type_name: &str,
    ) -> Option<i32> {
        let layout = Self::find(layouts, type_name)?;
        if layout.size > 0 && layout.size <= i32::MAX as u64 {
            Some(layout.size as i32)
        } else {
            None
        }
    }

    pub fn try_offset(layout: Option<&ClangTypeLayout>, field: &str) -> Option<u64> {
        let layout = layout?;
        if let Some(offset) = layout.fields.get(field) {
            return Some(*offset);
        }

        let wanted = normalize(field);
        layout
            .fields
            .iter()
            .find(|(key, _)| normalize(key) == wanted)
            .map(|(_, offset)| *offset)
    }
}

fn normalize(name: &str) -> String {
    name.replace('_', "").to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(size: u64, fields: &[(&str, u64)]) -> ClangTypeLayout {
        ClangTypeLayout {
            size,
            fields: fields
                .iter()
                .map(|(name, offset)| ((*name).to_owned(), *offset))
                .collect(),
        }
    }

    #[test]
    fn finds_snake_case_keys() {
        let mut layouts = IndexMap::new();
        layouts.insert(
            "il2_cpp_class".to_owned(),
            layout(0x100, &[("instance_size", 0x10)]),
        );
        let found = CompiledLayoutLookup::find(Some(&layouts), "Il2CppClass").expect("found");
        assert_eq!(found.size, 0x100);
        assert_eq!(
            CompiledLayoutLookup::try_offset(Some(found), "InstanceSize"),
            Some(0x10)
        );
    }

    #[test]
    fn required_reports_missing() {
        let layouts = IndexMap::new();
        assert!(CompiledLayoutLookup::required(Some(&layouts), "Il2CppObject").is_err());
    }
}
