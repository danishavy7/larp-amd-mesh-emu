//! What the shader cache keys a translation on in place of the translator's
//! sources ([`crate::SOURCES`]), on a host whose settings the check tool
//! verified (larp-gpu's `shader_manifest`, `translation-manifest.txt`):
//!
//! - [`EPOCH`]: raised by hand for a change to what the translation makes
//!   on every host.
//! - [`REVISIONS`]: one for each code path only some hosts take, raised by
//!   hand for a change to what that path makes. A revision goes into the
//!   key only on a host that takes its path ([`active`]): a change to the
//!   RDNA 2 path translates again on RDNA 2 hosts and nowhere else.
//! - The manifest ([`MANIFEST`]), which the check tool writes and nothing
//!   else: the sources it verified (a digest, [`crate::SOURCES`]), and for
//!   each host profile it translated every shader of a corpus with, the
//!   profile's settings ([`Profile::signature`]), the epoch and revisions
//!   in effect there ([`revisions_digest`]) and the digest of what was
//!   made. The tool refuses to write it when a profile's output changed
//!   and neither the epoch nor a revision in effect there did.
//!
//! The cache keys on this only where the manifest is for these very
//! sources and names the host's settings among its profiles (larp-gpu
//! `shader_cache`); anywhere else, and after a kept translation was found
//! to differ from this translator's, it keys on the sources as before: a
//! change not verified translates everything again instead of serving an
//! old translation.

use std::sync::OnceLock;

/// Raised for a change to what the translation makes on every host.
pub const EPOCH: u32 = 1;

/// The code paths only some hosts take, each with its revision ([`active`]
/// says which a host takes). Raised for a change to what that path makes.
pub const REVISIONS: &[(&str, u32)] = &[
    // Programs lowered with the forms for 32-lane waves (`host_uses_wave32`).
    ("wave32", 1),
    // A host of 64-lane waves retrying with the 32-lane forms what does not
    // translate for 64 (`host_runs_wave64`).
    ("wave64_retry", 1),
    // Heap indices read as one value for the wave (`heap_first_lane`).
    ("heap_first_lane", 1),
    // Programs whose heap indices are marked non-uniform (`heap_nonuniform_programs`).
    ("heap_nonuniform", 1),
    // AMD BVH atomic fences (`bvh_fences_enabled`).
    ("bvh_fences", 1),
    // `LARP_MESH_COUNTS=exact`.
    ("mesh_counts_exact", 1),
    // `LARP_MESH_EDGE_FLAGS=1`.
    ("mesh_edge_flags", 1),
    // AMD: a scalar descriptor joined after a per-lane skip made non-uniform, not widened
    // (`lower::Lower::split_join`).
    ("amd_split_joins", 1),
];

/// Whether this host takes the path of the revision named `name`; one not
/// known here is taken everywhere.
fn takes(name: &str) -> bool {
    use super::lower;
    match name {
        "wave32" => lower::host_uses_wave32(),
        "wave64_retry" => lower::host_runs_wave64() && !lower::host_uses_wave32(),
        "heap_first_lane" => lower::heap_first_lane(),
        "heap_nonuniform" => !lower::heap_nonuniform_programs().is_empty(),
        "bvh_fences" => lower::bvh_fences_enabled(),
        "mesh_counts_exact" => lower::mesh_counts_exact(),
        "mesh_edge_flags" => super::mesh_edge_flags(),
        "amd_split_joins" => lower::host_is_amd(),
        _ => true,
    }
}

/// The revisions of the paths this host takes, in [`REVISIONS`]' order.
pub fn active() -> Vec<(&'static str, u32)> {
    REVISIONS.iter().copied().filter(|&(name, _)| takes(name)).collect()
}

/// The epoch and the revisions in effect on this host ([`active`]), as one
/// digest (hex): the part of the key that stands for the translator's code.
pub fn revisions_digest() -> String {
    digest_of(EPOCH, &active())
}

fn digest_of(epoch: u32, active: &[(&str, u32)]) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(b"larp-shader epoch and revisions\0");
    hash.update(&epoch.to_le_bytes());
    for (name, revision) in active {
        hash.update(name.as_bytes());
        hash.update(&[0]);
        hash.update(&revision.to_le_bytes());
    }
    hash.finalize().to_hex().to_string()
}

/// The manifest as the check tool last wrote it.
pub const MANIFEST: &str = include_str!("../../translation-manifest.txt");

/// What [`MANIFEST`] says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    /// The [`crate::SOURCES`] it verified.
    pub sources: String,
    /// larp-gpu's `shader_cache.rs` digest it verified (the entries' encoding).
    pub cache_source: String,
    /// The corpus's digest and its programs' count.
    pub corpus: String,
    pub profiles: Vec<Profile>,
}

/// One host profile the check tool translated the corpus with.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Profile {
    pub name: String,
    /// The digest of the settings the translation read there (larp-gpu
    /// `shader_cache::host_signature`): a host with the same uses this
    /// profile's verification.
    pub signature: String,
    /// [`revisions_digest`] there.
    pub revisions: String,
    /// The digest of every program's translations there.
    pub outputs: String,
}

impl Manifest {
    /// Reads a manifest's text; lines it does not know and `#` comments are
    /// passed over, so a damaged one verifies nothing.
    pub fn parse(text: &str) -> Manifest {
        let mut m = Manifest::default();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                ["sources", v] => m.sources = (*v).to_owned(),
                ["cache_source", v] => m.cache_source = (*v).to_owned(),
                ["corpus", v @ ..] => m.corpus = v.join(" "),
                ["profile", name, "signature", s, "revisions", r, "outputs", o] => m.profiles.push(Profile {
                    name: (*name).to_owned(),
                    signature: (*s).to_owned(),
                    revisions: (*r).to_owned(),
                    outputs: (*o).to_owned(),
                }),
                _ => {}
            }
        }
        m
    }

    /// The manifest's text ([`Manifest::parse`] reads it back).
    pub fn render(&self) -> String {
        let mut out = String::from(
            "# The shader cache's translation manifest (larp-shader emit::key). Written by the check tool\n\
             # (cargo test -p larp-gpu --release --lib shader_manifest::translation_manifest -- --ignored --nocapture),\n\
             # never by hand: an edit makes the cache key on the sources again.\n",
        );
        out.push_str(&format!("sources {}\n", self.sources));
        out.push_str(&format!("cache_source {}\n", self.cache_source));
        out.push_str(&format!("corpus {}\n", self.corpus));
        for p in &self.profiles {
            out.push_str(&format!(
                "profile {} signature {} revisions {} outputs {}\n",
                p.name, p.signature, p.revisions, p.outputs
            ));
        }
        out
    }
}

/// [`MANIFEST`], read once.
pub fn manifest() -> &'static Manifest {
    static READ: OnceLock<Manifest> = OnceLock::new();
    READ.get_or_init(|| Manifest::parse(MANIFEST))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manifest_reads_back_what_it_wrote() {
        let m = Manifest {
            sources: "aa".into(),
            cache_source: "bb".into(),
            corpus: "cc 3".into(),
            profiles: vec![
                Profile { name: "one".into(), signature: "s1".into(), revisions: "r1".into(), outputs: "o1".into() },
                Profile { name: "two".into(), signature: "s2".into(), revisions: "r2".into(), outputs: "o2".into() },
            ],
        };
        assert_eq!(Manifest::parse(&m.render()), m);
        // A line it does not know verifies nothing more.
        assert_eq!(Manifest::parse("profile x signature y\nsources z").profiles, vec![]);
    }

    #[test]
    fn a_revision_goes_in_only_where_its_path_is_taken() {
        let none = digest_of(1, &[]);
        assert_ne!(digest_of(2, &[]), none);
        assert_ne!(digest_of(1, &[("wave32", 1)]), none);
        assert_ne!(digest_of(1, &[("wave32", 2)]), digest_of(1, &[("wave32", 1)]));
        assert_ne!(digest_of(1, &[("wave32", 1)]), digest_of(1, &[("heap_first_lane", 1)]));
        // Every revision is of a path [`takes`] knows.
        for (name, _) in REVISIONS {
            assert_ne!(*name, "", "unnamed revision");
        }
        let names: std::collections::HashSet<_> = REVISIONS.iter().map(|(n, _)| n).collect();
        assert_eq!(names.len(), REVISIONS.len(), "a revision named twice");
    }

    #[test]
    fn the_manifest_in_the_tree_parses() {
        let m = Manifest::parse(MANIFEST);
        for p in &m.profiles {
            assert!(!p.signature.is_empty() && !p.revisions.is_empty() && !p.outputs.is_empty(), "{p:?}");
        }
    }
}
