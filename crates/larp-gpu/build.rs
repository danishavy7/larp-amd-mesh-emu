//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`. Only a Windows target has D3D12.
//!
//! And `LARP_SHADER_CACHE_SOURCE`: the digest of `src/shader_cache.rs`'s code without
//! comments, doc comments and tests (`../larp-shader/src_hash.rs`), part of the shader cache's
//! key (the entries' encoding).

#[path = "../larp-shader/src_hash.rs"]
mod src_hash;

fn main() {
    println!("cargo:rerun-if-changed=d3d12ma");
    println!("cargo:rerun-if-changed=src/shader_cache.rs");
    println!("cargo:rerun-if-changed=../larp-shader/src_hash.rs");
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let digest = src_hash::digest(&root, &[std::path::PathBuf::from("src/shader_cache.rs")])
        .expect("src/shader_cache.rs read");
    println!("cargo:rustc-env=LARP_SHADER_CACHE_SOURCE={digest}");
    // The translation manifest verifies another shader_cache.rs: the shader
    // cache keys on the sources then (`shader_cache::keyed_by`).
    println!("cargo:rerun-if-changed=../larp-shader/translation-manifest.txt");
    let manifest = std::fs::read_to_string(root.join("../larp-shader/translation-manifest.txt")).unwrap_or_default();
    if manifest.lines().find_map(|l| l.strip_prefix("cache_source ")).map(str::trim) != Some(digest.as_str()) {
        println!(
            "cargo:warning=larp-gpu: the translation manifest is not for this shader_cache.rs; the shader cache keys on \
             the sources (run the check tool, shader_manifest, before a release)"
        );
    }
    // The build the F9 panel names (`overlay/perf.rs`), so a bug report can say
    // which build it saw: the tag the checkout is at, with -dirty for local
    // changes (`git describe`); LARP_RELEASE_VERSION for a build whose sources
    // have no git (a release zip); and nothing, read as "source", otherwise.
    // A rebuild picks up a new tag: cargo watches .git/HEAD, not the tags.
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-env-changed=LARP_RELEASE_VERSION");
    let version = std::env::var("LARP_RELEASE_VERSION")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
        .or_else(|| {
            let out = std::process::Command::new("git")
                .args(["describe", "--tags", "--always", "--dirty"])
                .current_dir(&root)
                .output()
                .ok()?;
            (out.status.success())
                .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
                .filter(|v| !v.is_empty())
        });
    if let Some(version) = version {
        println!("cargo:rustc-env=LARP_VERSION={version}");
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false)
        .compile("larp_d3d12ma");
}
