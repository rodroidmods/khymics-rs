//! Port of `Khymics.Decompiler/Emit/CSharpRawByteArrays.cs`.
//!
//! Roslyn mapping: C#'s `PackMarker` returns a `LiteralExpression` string
//! literal; here it returns the equivalent single-token `TokenStream`
//! (the quoted marker text — the sidecar re-parses it). `Expand` is a pure
//! string pass in C# and stays one.
//!
//! 大型一维静态 <c>byte[]</c> 初始化器（例如 <c>UnitySourceGeneratedAssemblyMonoScriptTypes_v1</c> 的数十万字节表）
//! 的紧致发射辅助：在构建 Roslyn 语法树时仅放一枚 Base64 标记字面量，避免 <c>NormalizeWhitespace()</c>、
//! <c>CSharpShellUsings</c> 与 <c>CSharpInitializerSpacing</c> 反复遍历/重构数十万个语法节点（耗时长达数分钟）；
//! 待整文件格式化完毕后，再以单趟 O(N) 展开为每行 16 字节、严格对齐缩进的标准 C# 字节字面量列表。

use khymics_cst::TokenStream;

const PREFIX: &str = "__IL2CPP_RAW_BYTES__:";
const QUOTED_PREFIX: &str = "\"__IL2CPP_RAW_BYTES__:";
const BYTES_PER_LINE: usize = 16;

pub struct CSharpRawByteArrays;

impl CSharpRawByteArrays {
    /// C# `PackMarker(ImmutableArray<byte>)`: one Base64 marker string
    /// literal standing in for the whole byte table during tree building.
    pub fn pack_marker(bytes: &[u8]) -> TokenStream {
        let mut stream = TokenStream::new();
        // `SyntaxFactory.Literal(Prefix + payload)`: the token text is the
        // quoted string literal. The Base64 alphabet contains no `"` or
        // `\`, so no escaping is needed.
        stream.token(format!("\"{PREFIX}{}\"", encode_base64(bytes)));
        stream
    }

    /// C# `Expand(string)`: single O(N) pass replacing every marker
    /// literal with the decimal byte list, 16 per line, aligned to the
    /// indent of the line the marker started on. Undecodable payloads
    /// (the C# `FormatException` arm) are left verbatim.
    pub fn expand(source: &str) -> String {
        if source.is_empty() || !source.contains(QUOTED_PREFIX) {
            return source.to_string();
        }

        let bytes = source.as_bytes();
        let mut builder = String::with_capacity(source.len() + 1024);
        let mut cursor = 0usize;
        while cursor < source.len() {
            let Some(relative) = source[cursor..].find(QUOTED_PREFIX) else {
                builder.push_str(&source[cursor..]);
                break;
            };
            let marker_start = cursor + relative;

            let payload_start = marker_start + QUOTED_PREFIX.len();
            let Some(end_offset) = source[payload_start..].find('"') else {
                builder.push_str(&source[cursor..]);
                break;
            };
            let marker_end = payload_start + end_offset;

            builder.push_str(&source[cursor..marker_start]);

            let line_start = source[..marker_start].rfind('\n');
            let indent_start = line_start.map_or(0, |index| index + 1);
            let mut indent_length = 0usize;
            while indent_start + indent_length < marker_start
                && matches!(bytes[indent_start + indent_length], b' ' | b'\t')
            {
                indent_length += 1;
            }

            let indent = &source[indent_start..indent_start + indent_length];
            let newline = if line_start.is_some_and(|index| index > 0 && bytes[index - 1] == b'\r')
            {
                "\r\n"
            } else {
                "\n"
            };

            let base64 = &source[payload_start..marker_end];
            let decoded = match decode_base64(base64) {
                Ok(decoded) => decoded,
                Err(()) => {
                    builder.push_str(&source[marker_start..=marker_end]);
                    cursor = marker_end + 1;
                    continue;
                }
            };

            for (index, byte) in decoded.iter().enumerate() {
                if index > 0 {
                    if index % BYTES_PER_LINE == 0 {
                        builder.push(',');
                        builder.push_str(newline);
                        builder.push_str(indent);
                    } else {
                        builder.push_str(", ");
                    }
                }

                builder.push_str(&byte.to_string());
            }

            cursor = marker_end + 1;
        }

        builder
    }
}

/// `Convert.ToBase64String` (standard alphabet, with padding).
fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let triple = ((chunk[0] as u32) << 16)
            | ((*chunk.get(1).unwrap_or(&0) as u32) << 8)
            | (*chunk.get(2).unwrap_or(&0) as u32);
        out.push(ALPHABET[(triple >> 18) as usize & 63] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(triple >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[triple as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// `Convert.FromBase64String`: whitespace (space/tab/CR/LF) is ignored;
/// anything that is not the standard alphabet, a length that is not a
/// multiple of four, or padding anywhere but the trailing one/two
/// characters is a `FormatException` (here: `Err`).
fn decode_base64(text: &str) -> Result<Vec<u8>, ()> {
    let mut symbols: Vec<u8> = Vec::with_capacity(text.len());
    for &byte in text.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' | b'=' => symbols.push(byte),
            b' ' | b'\t' | b'\r' | b'\n' => {}
            _ => return Err(()),
        }
    }
    if symbols.len() % 4 != 0 {
        return Err(());
    }
    let padding = symbols
        .iter()
        .rev()
        .take_while(|&&byte| byte == b'=')
        .count();
    if padding > 2 || symbols[..symbols.len() - padding].contains(&b'=') {
        return Err(());
    }

    let value_of = |byte: u8| -> u32 {
        match byte {
            b'A'..=b'Z' => (byte - b'A') as u32,
            b'a'..=b'z' => (byte - b'a' + 26) as u32,
            b'0'..=b'9' => (byte - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => 0, // '=' padding contributes zero bits
        }
    };
    let mut out = Vec::with_capacity(symbols.len() / 4 * 3);
    for chunk in symbols.chunks(4) {
        let triple = chunk
            .iter()
            .fold(0u32, |acc, &byte| (acc << 6) | value_of(byte));
        let bytes = [(triple >> 16) as u8, (triple >> 8) as u8, triple as u8];
        let keep = match chunk.iter().filter(|&&byte| byte == b'=').count() {
            0 => 3,
            1 => 2,
            _ => 1,
        };
        out.extend_from_slice(&bytes[..keep]);
    }
    Ok(out)
}
