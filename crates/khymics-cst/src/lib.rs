//! Serializable C# syntax-tree specification.
//!
//! Rust never prints C#. Emission builds a token stream; the .NET sidecar re-parses it,
//! applies Roslyn's whitespace normalization plus the existing post-passes, and writes the
//! final bytes. The P0 experiment (`cst-probe`, 4788/4788 byte-identical) established that
//! this stream is lossless for every construct the emitter produces.
//!
//! The rendering rule mirrors `Khymics.Decompiler/Emit/CstDump.cs`:
//! - each token emits its leading trivia, its text, then its trailing trivia;
//! - a newline follows every token;
//! - a single-line comment's text does not include its terminating newline, so one is added
//!   after it — otherwise the next token would be swallowed by the comment when re-parsed.

use serde::{Deserialize, Serialize};

/// Classification of a trivia piece. Only comments and directives affect re-parsing;
/// the rest is discarded by `NormalizeWhitespace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TriviaKind {
    Whitespace,
    EndOfLine,
    SingleLineComment,
    MultiLineComment,
    SingleLineDocumentationComment,
    MultiLineDocumentationComment,
    Directive,
    DisabledText,
    Other,
}

impl TriviaKind {
    /// Whether the trivia's text ends without a newline that must be re-inserted.
    pub fn needs_line_break(self) -> bool {
        matches!(
            self,
            TriviaKind::SingleLineComment | TriviaKind::SingleLineDocumentationComment
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Trivia {
    pub kind: TriviaKind,
    pub text: String,
}

impl Trivia {
    pub fn new(kind: TriviaKind, text: impl Into<String>) -> Self {
        Self {
            kind,
            text: text.into(),
        }
    }

    pub fn comment(text: impl Into<String>) -> Self {
        Self::new(TriviaKind::SingleLineComment, text)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Token {
    pub text: String,
    pub leading: Vec<Trivia>,
    pub trailing: Vec<Trivia>,
}

impl Token {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            leading: Vec::new(),
            trailing: Vec::new(),
        }
    }

    pub fn with_leading(mut self, trivia: Trivia) -> Self {
        self.leading.push(trivia);
        self
    }

    pub fn with_trailing(mut self, trivia: Trivia) -> Self {
        self.trailing.push(trivia);
        self
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TokenStream {
    pub tokens: Vec<Token>,
}

impl TokenStream {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, token: Token) {
        self.tokens.push(token);
    }

    pub fn token(&mut self, text: impl Into<String>) {
        self.tokens.push(Token::new(text));
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Renders the stream exactly as `CstDump.TokenSeparated` does.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for token in &self.tokens {
            for trivia in &token.leading {
                out.push_str(&trivia.text);
                if trivia.kind.needs_line_break() {
                    out.push('\n');
                }
            }

            out.push_str(&token.text);
            for trivia in &token.trailing {
                out.push_str(&trivia.text);
                if trivia.kind.needs_line_break() {
                    out.push('\n');
                }
            }

            out.push('\n');
        }

        out
    }

    pub fn encode(&self) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        rmp_serde::to_vec(self)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        rmp_serde::from_slice(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comment_gets_a_line_break() {
        let mut stream = TokenStream::new();
        stream.push(Token::new("{").with_trailing(Trivia::comment("// note")));
        stream.token("throw");
        stream.token("}");
        // Trailing trivia follows the token, then the token's own newline follows it.
        // The extra blank line is inert: NormalizeWhitespace discards it.
        assert_eq!(stream.to_text(), "{// note\n\nthrow\n}\n");
    }

    #[test]
    fn plain_tokens_are_newline_separated() {
        let mut stream = TokenStream::new();
        stream.token("using");
        stream.token("System");
        stream.token(";");
        assert_eq!(stream.to_text(), "using\nSystem\n;\n");
    }

    #[test]
    fn messagepack_round_trip() {
        let mut stream = TokenStream::new();
        stream.push(
            Token::new("int")
                .with_leading(Trivia::new(TriviaKind::Whitespace, "    "))
                .with_trailing(Trivia::comment("// x")),
        );
        stream.token("x");
        let bytes = stream.encode().expect("encode");
        assert_eq!(TokenStream::decode(&bytes).expect("decode"), stream);
    }
}
