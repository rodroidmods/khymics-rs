//! Port of `Khymics.Decompiler/Profiles/EffectKeywordDetector.cs`（internal static）。
//!
//! 按 12 条规则在文本里查关键词（OrdinalIgnoreCase 子串），命中的效应名排序返回。

/// 12-rule table；顺序即 C# `Rules` 数组顺序。
const RULES: &[(&str, &[&str])] = &[
    (
        "allocate",
        &[
            "Object::New",
            "Array::New",
            "Allocate",
            "CALLOC",
            "MALLOC",
            "object_new",
        ],
    ),
    (
        "throw",
        &[
            "Exception::Raise",
            "raise_exception",
            "throw",
            "NORETURN",
            "NO_RETURN",
        ],
    ),
    (
        "write-barrier",
        &["WriteBarrier", "SETREF", "write_barrier"],
    ),
    (
        "class-init",
        &["Class::Init", "ClassInit", "RUNTIME_CLASS_INIT"],
    ),
    (
        "invoke",
        &["Runtime::Invoke", "Invoker", "Invoke", "methodPointer"],
    ),
    (
        "metadata",
        &["MetadataCache", "GlobalMetadata", "metadata", "rgctx"],
    ),
    ("thread", &["Thread::", "thread_static", "current_thread"]),
    (
        "synchronize",
        &["Mutex", "Monitor::", "Atomic", "Interlocked", "Lock"],
    ),
    ("marshal", &["Marshal", "marshal", "pinvoke"]),
    ("memory-copy", &["memcpy", "memmove", "memset"]),
    (
        "type-check",
        &["IsInst", "Castclass", "IsAssignable", "TypeCheck"],
    ),
    ("no-return", &["NORETURN", "NO_RETURN", "noreturn"]),
];

/// Mirrors `EffectKeywordDetector`（C# internal static class）。
pub struct EffectKeywordDetector;

impl EffectKeywordDetector {
    /// C# `Detect(string text)`：任一 marker 命中（大小写不敏感）即收录该效应，
    /// 最后按 Ordinal 排序。
    pub fn detect(text: &str) -> Vec<String> {
        let lowered = text.to_lowercase();
        let mut effects: Vec<String> = Vec::new();
        for (effect, markers) in RULES {
            if markers
                .iter()
                .any(|marker| lowered.contains(&marker.to_lowercase()))
            {
                effects.push((*effect).to_owned());
            }
        }

        effects.sort();
        effects
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_and_sorts() {
        assert_eq!(
            EffectKeywordDetector::detect("Object::New and memcpy"),
            ["allocate", "memory-copy"]
        );
        assert!(EffectKeywordDetector::detect("nothing here").is_empty());
    }
}
