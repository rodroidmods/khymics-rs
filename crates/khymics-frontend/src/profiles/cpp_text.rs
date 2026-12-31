//! Port of `Khymics.Decompiler/Profiles/CppText.cs`（internal static）。
//!
//! 纯文本处理：注释抹除（保行号）、括号匹配（含字符串/字符字面量逃逸）、
//! 只留 `__cplusplus` 一侧的条件分支、预处理指令行删除。
//! 扫描按字节进行：所有判定位（`//` `/*` 引号、括号、换行）都是 ASCII，
//! UTF-8 多字节字符的续字节不会与之相等，因此字节级结果与 C# 的 UTF-16 逐字符
//! 扫描在输出文本上等价（注释里的多字节字符逐字节换成空格，字节数不变）。
//!
//! NOTE(port): C# `StringBuilder.AppendLine` 用 `Environment.NewLine`
//!（Windows 为 `\r\n`），这里统一输出 `\n`；下游的 `NormalizeSpace` 与逐行
//! 切分行为不变。

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanState {
    Code,
    LineComment,
    BlockComment,
    String,
    Character,
}

/// C# `readonly record struct ConditionalFrame(bool Tracked, bool Keeping)`。
#[derive(Clone, Copy)]
struct ConditionalFrame {
    tracked: bool,
    keeping: bool,
}

impl ConditionalFrame {
    fn otherwise(self) -> Self {
        if self.tracked {
            Self {
                tracked: true,
                keeping: !self.keeping,
            }
        } else {
            Self {
                tracked: false,
                keeping: true,
            }
        }
    }
}

/// Mirrors `CppText`（C# internal static class）。
pub struct CppText;

impl CppText {
    /// C# `RemoveComments`：注释内容换成空格，换行原样保留（行号不变）。
    pub fn remove_comments(source: &str) -> String {
        let bytes = source.as_bytes();
        let mut result: Vec<u8> = Vec::with_capacity(bytes.len());
        let mut state = ScanState::Code;
        let mut index = 0usize;

        while index < bytes.len() {
            let current = bytes[index];
            let next = bytes.get(index + 1).copied().unwrap_or(0);

            if state == ScanState::Code && current == b'/' && next == b'/' {
                result.extend_from_slice(b"  ");
                index += 1;
                state = ScanState::LineComment;
            } else if state == ScanState::Code && current == b'/' && next == b'*' {
                result.extend_from_slice(b"  ");
                index += 1;
                state = ScanState::BlockComment;
            } else if state == ScanState::LineComment {
                result.push(if current == b'\r' || current == b'\n' {
                    current
                } else {
                    b' '
                });
                if current == b'\n' {
                    state = ScanState::Code;
                }
            } else if state == ScanState::BlockComment {
                if current == b'*' && next == b'/' {
                    result.extend_from_slice(b"  ");
                    index += 1;
                    state = ScanState::Code;
                } else {
                    result.push(if current == b'\r' || current == b'\n' {
                        current
                    } else {
                        b' '
                    });
                }
            } else {
                result.push(current);
                update_literal_state(current, next, &mut state, &mut index, &mut result);
            }
            index += 1;
        }

        String::from_utf8(result)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned())
    }

    /// C# `FindMatching`：返回与 `open_index` 处开符号匹配的闭符号字节下标，
    /// 找不到返回 `None`（C# 的 `-1`）。`open`/`close` 均为 ASCII 符号时成立。
    pub fn find_matching(
        source: &str,
        open_index: usize,
        open: char,
        close: char,
    ) -> Option<usize> {
        let bytes = source.as_bytes();
        let open = open as u8;
        let close = close as u8;
        let mut depth: i32 = 0;
        let mut state = ScanState::Code;
        let mut index = open_index;

        while index < bytes.len() {
            let current = bytes[index];
            let next = bytes.get(index + 1).copied().unwrap_or(0);
            if state != ScanState::Code {
                skip_literal(current, next, &mut state, &mut index);
                index += 1;
                continue;
            }

            if current == b'"' {
                state = ScanState::String;
                index += 1;
                continue;
            }

            if current == b'\'' {
                state = ScanState::Character;
                index += 1;
                continue;
            }

            if current == open {
                depth += 1;
            } else if current == close {
                depth -= 1;
                if depth == 0 {
                    return Some(index);
                }
            }
            index += 1;
        }

        None
    }

    /// 只留下 `__cplusplus` 条件里 C++ 那一侧。
    ///
    /// 这些头文件按 C 和 C++ 两套写同一个结构体：C++ 里继承 `Il2CppObject`，C 里改成一个
    /// 名叫 `obj` 的成员。两侧都收下来，画像里就会记上 C++ 编译时并不存在的成员名，
    /// 探针一取 `offsetof` 就编不过。探针是按 C++ 编的，取值口径必须跟它一致。
    ///
    /// 其余条件（`IL2CPP_*` 之类）照旧两侧都留：那些是编译选项，跟这里的取值口径无关，
    /// 少留一侧反而会漏掉字段。
    pub fn select_cplusplus_branches(source: &str) -> String {
        let mut result = String::with_capacity(source.len());
        let mut frames: Vec<ConditionalFrame> = Vec::new();
        let normalized = source.replace("\r\n", "\n");
        for line in normalized.split('\n') {
            let text = line.trim_start();
            if text.starts_with('#') {
                if let Some(frame) = try_open(text) {
                    frames.push(frame);
                } else if is_directive(text, "else") {
                    if let Some(opened) = frames.pop() {
                        frames.push(opened.otherwise());
                    }
                } else if is_directive(text, "elif") {
                    if let Some(pending) = frames.pop() {
                        // 前面已经取过一侧就不再取，否则按未跟踪处理（两侧都留）。
                        frames.push(if pending.tracked {
                            pending.otherwise()
                        } else {
                            pending
                        });
                    }
                } else if is_directive(text, "endif") {
                    frames.pop();
                }
            }

            if frames.iter().all(|frame| frame.keeping) {
                result.push_str(line);
                result.push('\n');
            }
        }

        result
    }

    /// C# `RemoveDirectives`：删掉预处理指令行（含反斜杠续行）。
    pub fn remove_directives(source: &str) -> String {
        let mut result = String::with_capacity(source.len());
        let mut continuing = false;
        let normalized = source.replace("\r\n", "\n");
        for line in normalized.split('\n') {
            let directive = continuing || line.trim_start().starts_with('#');
            if !directive {
                result.push_str(line);
                result.push('\n');
            }

            continuing = directive && line.trim_end().ends_with('\\');
        }

        result
    }
}

fn try_open(text: &str) -> Option<ConditionalFrame> {
    if is_directive(text, "ifdef") || is_directive(text, "ifndef") || is_directive(text, "if") {
        let is_ifndef = is_directive(text, "ifndef");
        if text.contains("__cplusplus") {
            let negated = is_ifndef || text.contains("!defined");
            return Some(ConditionalFrame {
                tracked: true,
                keeping: !negated,
            });
        }

        // 标准 Unity ARM64/Android 运行时恒为非 Tiny（IL2CPP_TINY=0, RUNTIME_TINY=0）且小端（IL2CPP_BIG_ENDIAN=0）。
        // 不求值这些条件会把 #else 里的 Tiny/大端成员并进标准结构体，导致 Il2CppMulticastDelegate.delegates 错位 +32B、Il2CppDecimal 字节序颠倒。
        if let Some(keeping) = try_evaluate_static_macro(text, is_ifndef) {
            return Some(ConditionalFrame {
                tracked: true,
                keeping,
            });
        }

        return Some(ConditionalFrame {
            tracked: false,
            keeping: true,
        });
    }

    None
}

fn try_evaluate_static_macro(text: &str, is_ifndef: bool) -> Option<bool> {
    let mut expr = text.trim_start();
    if let Some(rest) = expr.strip_prefix('#') {
        expr = rest.trim_start();
    }

    let space = expr
        .bytes()
        .position(|byte| byte == b' ' || byte == b'\t' || byte == b'(')?;
    let cond = expr[space..].trim();

    if cond.contains("IL2CPP_BYTE_ORDER") {
        if cond.contains("IL2CPP_BIG_ENDIAN") {
            return Some(cond.contains("!="));
        }

        if cond.contains("IL2CPP_LITTLE_ENDIAN") {
            return Some(!cond.contains("!="));
        }
    }

    if matches!(
        cond,
        "IL2CPP_TINY" | "RUNTIME_TINY" | "defined(IL2CPP_TINY)" | "defined(RUNTIME_TINY)"
    ) {
        return Some(is_ifndef);
    }

    if matches!(
        cond,
        "!IL2CPP_TINY" | "!RUNTIME_TINY" | "!defined(IL2CPP_TINY)" | "!defined(RUNTIME_TINY)"
    ) || cond.starts_with("!IL2CPP_TINY ||")
        || cond.starts_with("!RUNTIME_TINY ||")
    {
        return Some(true);
    }

    None
}

/// 这一行是不是 `#name` 指令。`#else` 后面可以什么都不跟，也可以跟注释，
/// 但不能是 `#elseif` 那样接着字母。
fn is_directive(text: &str, name: &str) -> bool {
    let Some(rest) = text.strip_prefix('#') else {
        return false;
    };
    let body = rest.trim_start();
    let Some(after) = body.strip_prefix(name) else {
        return false;
    };

    after.is_empty() || !after.chars().next().is_some_and(|ch| ch.is_alphanumeric())
}

fn update_literal_state(
    current: u8,
    next: u8,
    state: &mut ScanState,
    index: &mut usize,
    result: &mut Vec<u8>,
) {
    if *state == ScanState::Code && current == b'"' {
        *state = ScanState::String;
    } else if *state == ScanState::Code && current == b'\'' {
        *state = ScanState::Character;
    } else if *state == ScanState::String || *state == ScanState::Character {
        if current == b'\\' && next != 0 {
            result.push(next);
            *index += 1;
        } else if (*state == ScanState::String && current == b'"')
            || (*state == ScanState::Character && current == b'\'')
        {
            *state = ScanState::Code;
        }
    }
}

fn skip_literal(current: u8, next: u8, state: &mut ScanState, index: &mut usize) {
    if current == b'\\' && next != 0 {
        *index += 1;
    } else if (*state == ScanState::String && current == b'"')
        || (*state == ScanState::Character && current == b'\'')
    {
        *state = ScanState::Code;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_comments_preserves_lines_and_strings() {
        let source = "int a; // x\nchar *s = \"//keep\";\n/* multi\nline */ int b;\n";
        let cleaned = CppText::remove_comments(source);
        assert_eq!(cleaned.lines().count(), source.lines().count());
        assert!(cleaned.contains("\"//keep\""));
        assert!(!cleaned.contains("multi"));
    }

    #[test]
    fn find_matching_skips_literals() {
        assert_eq!(CppText::find_matching("{ \"}\" }", 0, '{', '}'), Some(6));
        assert_eq!(CppText::find_matching("{", 0, '{', '}'), None);
    }

    #[test]
    fn select_cplusplus_keeps_cpp_side() {
        let source =
            "#ifdef __cplusplus\nclass Cpp {};\n#else\nstruct C { void *obj; };\n#endif\nint x;\n";
        let selected = CppText::select_cplusplus_branches(source);
        assert!(selected.contains("class Cpp"));
        assert!(!selected.contains("void *obj"));
        assert!(selected.contains("int x;"));
    }
}
