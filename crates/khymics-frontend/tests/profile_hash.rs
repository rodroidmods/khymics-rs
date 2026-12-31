//! Diagnostic: recompute a C#-authored profile's content hash via the Rust
//! serializer and locate the first byte divergence from the file's own
//! compact re-serialization. Run with --nocapture to see the diff context.

use khymics_frontend::profiles::source_profile_json::SourceProfileJson;
use khymics_frontend::profiles::source_profile_models::SourceProfileBundle;

#[test]
fn profile_content_hash_matches_csharp_file() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/profiles/2022.3.62.profile.json");
    let text = std::fs::read_to_string(&path).expect("read profile");
    let bundle: SourceProfileBundle =
        SourceProfileJson::deserialize(&text).expect("deserialize profile");
    let expected = bundle.content_hash.clone();
    let recomputed = SourceProfileJson::with_content_hash(&bundle).content_hash;
    if recomputed != expected {
        // Locate first divergence between compact serializations.
        let mut unhashed = bundle.clone();
        unhashed.content_hash = String::new();
        let ours = SourceProfileJson::serialize_with(&unhashed, false);
        // The file's own compact form: parse to Value and re-emit compact.
        let file_value: serde_json::Value = serde_json::from_str(&text).expect("parse file");
        let mut file_unhashed = file_value;
        file_unhashed["content_hash"] = serde_json::Value::String(String::new());
        let theirs = serde_json::to_string(&file_unhashed).expect("emit file compact");
        let diverge = ours
            .bytes()
            .zip(theirs.bytes())
            .position(|(a, b)| a != b)
            .unwrap_or(ours.len().min(theirs.len()));
        let lo = diverge.saturating_sub(60);
        let hi = (diverge + 120).min(ours.len());
        let hi2 = (diverge + 120).min(theirs.len());
        eprintln!("expected hash: {expected}");
        eprintln!("recomputed:    {recomputed}");
        eprintln!(
            "first divergence at byte {diverge} (ours len {}, theirs len {})",
            ours.len(),
            theirs.len()
        );
        eprintln!("ours:   ...{}", &ours[lo..hi]);
        eprintln!("theirs: ...{}", &theirs[lo..hi2]);
    }
    assert_eq!(recomputed, expected, "content hash mismatch");
}
