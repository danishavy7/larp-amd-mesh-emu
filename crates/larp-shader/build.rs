//! `LARP_SHADER_SOURCES`: the digest of the translator's sources as the
//! shader cache keys on them (`src_hash.rs`, `larp_shader::SOURCES`):
//! every `.rs` file under `src`, without comments, doc comments and
//! `#[cfg(test)]` items, but the data files of the rules by hash
//! (`emit/by_hash/*.rs` and `emit/sites/table.rs`), which each program's
//! key takes what applies to it of (`emit::rules_for`). With no
//! `rerun-if-changed` line this runs again whenever a file of the package
//! changes.

#[path = "src_hash.rs"]
mod src_hash;

use std::path::{Path, PathBuf};

/// The sources under `dir` (relative to `root`), sorted, but the rules'
/// data files.
fn sources(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(root.join(dir))
        .expect("larp-shader sources")
        .map(|e| e.expect("larp-shader source entry").path())
        .collect();
    entries.sort();
    for path in entries {
        let rel = path.strip_prefix(root).expect("under the root").to_path_buf();
        let name = rel.to_string_lossy().replace('\\', "/");
        if path.is_dir() {
            if name != "src/emit/by_hash" {
                sources(root, &rel, out);
            }
        } else if name.ends_with(".rs") && name != "src/emit/sites/table.rs" {
            out.push(rel);
        }
    }
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    sources(&root, Path::new("src"), &mut files);
    let digest = src_hash::digest(&root, &files).expect("larp-shader sources read");
    println!("cargo:rustc-env=LARP_SHADER_SOURCES={digest}");
    println!("cargo:rustc-env=LARP_SHADER_SOURCE_FILES={}", files.len());
    // The manifest verifies other sources (or none): the shader cache keys
    // on the sources then (`emit::key`), and every change to the code
    // translates every shader again until the check tool is run.
    let manifest = std::fs::read_to_string(root.join("translation-manifest.txt")).unwrap_or_default();
    let verified = manifest.lines().find_map(|l| l.strip_prefix("sources ")).map(str::trim);
    if verified != Some(digest.as_str()) {
        println!(
            "cargo:warning=larp-shader: translation-manifest.txt is not for these sources; the shader cache keys on the \
             sources (run the check tool, larp-gpu shader_manifest, before a release)"
        );
    }
}
