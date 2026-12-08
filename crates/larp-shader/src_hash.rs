//! The translator's sources as the shader cache keys on them: each file's
//! code as tokens, without its comments, its doc comments and its items
//! under `#[cfg(test)]`, which no translation reads. Used by the build
//! scripts of larp-shader (its sources, `LARP_SHADER_SOURCES`) and of
//! larp-gpu (`shader_cache.rs`, `LARP_SHADER_CACHE_SOURCE`), and by the
//! tests of larp-shader. A change to those parts alone keeps the
//! translations on disk; any other change to a token gives a new key.

use std::fmt::Write as _;
use std::path::Path;

use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};

/// The canonical form of a Rust source file: its tokens, one a line,
/// without comments (no token), doc comments (`#[doc]` attributes) and
/// items, impl items and trait items under `#[cfg(test)]`. Whitespace and
/// layout do not show. `Err` if the file does not parse.
pub fn canonical(text: &str) -> Result<String, String> {
    let mut file = syn::parse_file(text).map_err(|e| e.to_string())?;
    strip_items(&mut file.items);
    let mut out = String::new();
    write_tokens(&mut out, quote::ToTokens::to_token_stream(&file));
    Ok(out)
}

/// The digest of `files` (paths under `root`, in this order): each path
/// with `/` and its canonical form ([`canonical`]); a file that does not
/// parse goes in as its text, as a change to any byte of it would.
pub fn digest(root: &Path, files: &[std::path::PathBuf]) -> std::io::Result<String> {
    let mut hash = blake3::Hasher::new();
    for file in files {
        let text = std::fs::read_to_string(root.join(file))?;
        let name = file.to_string_lossy().replace('\\', "/");
        let body = canonical(&text).unwrap_or_else(|_| format!("unparsed\n{text}"));
        for part in [name.as_bytes(), body.as_bytes()] {
            hash.update(&(part.len() as u64).to_le_bytes());
            hash.update(part);
        }
    }
    Ok(hash.finalize().to_hex().to_string())
}

/// Whether an attribute is exactly `#[cfg(test)]`. Any other condition
/// (`not(test)`, `all(test, ..)`) keeps its item: kept, a test-only item
/// costs a new key at most, while one dropped that is not test-only could
/// keep a translation its change made wrong.
fn is_cfg_test(attr: &syn::Attribute) -> bool {
    attr.path().is_ident("cfg") && attr.parse_args::<syn::Ident>().is_ok_and(|id| id == "test")
}

fn item_attrs(item: &syn::Item) -> &[syn::Attribute] {
    use syn::Item::*;
    match item {
        Const(i) => &i.attrs,
        Enum(i) => &i.attrs,
        ExternCrate(i) => &i.attrs,
        Fn(i) => &i.attrs,
        ForeignMod(i) => &i.attrs,
        Impl(i) => &i.attrs,
        Macro(i) => &i.attrs,
        Mod(i) => &i.attrs,
        Static(i) => &i.attrs,
        Struct(i) => &i.attrs,
        Trait(i) => &i.attrs,
        TraitAlias(i) => &i.attrs,
        Type(i) => &i.attrs,
        Union(i) => &i.attrs,
        Use(i) => &i.attrs,
        _ => &[],
    }
}

fn impl_item_attrs(item: &syn::ImplItem) -> &[syn::Attribute] {
    match item {
        syn::ImplItem::Const(i) => &i.attrs,
        syn::ImplItem::Fn(i) => &i.attrs,
        syn::ImplItem::Type(i) => &i.attrs,
        syn::ImplItem::Macro(i) => &i.attrs,
        _ => &[],
    }
}

fn trait_item_attrs(item: &syn::TraitItem) -> &[syn::Attribute] {
    match item {
        syn::TraitItem::Const(i) => &i.attrs,
        syn::TraitItem::Fn(i) => &i.attrs,
        syn::TraitItem::Type(i) => &i.attrs,
        syn::TraitItem::Macro(i) => &i.attrs,
        _ => &[],
    }
}

/// Drops the items under `#[cfg(test)]`, in modules, impls and traits too.
fn strip_items(items: &mut Vec<syn::Item>) {
    items.retain(|item| !item_attrs(item).iter().any(is_cfg_test));
    for item in items.iter_mut() {
        match item {
            syn::Item::Mod(m) => {
                if let Some((_, inner)) = &mut m.content {
                    strip_items(inner);
                }
            }
            syn::Item::Impl(i) => i.items.retain(|item| !impl_item_attrs(item).iter().any(is_cfg_test)),
            syn::Item::Trait(t) => t.items.retain(|item| !trait_item_attrs(item).iter().any(is_cfg_test)),
            _ => {}
        }
    }
}

/// The tokens one a line, groups as their brackets around their tokens,
/// without doc attributes ([`doc_attribute_len`]). Written token by token,
/// not by `TokenStream`'s own printing, whose spacing may change with
/// proc-macro2's version.
fn write_tokens(out: &mut String, tokens: TokenStream) {
    let trees: Vec<TokenTree> = tokens.into_iter().collect();
    let mut at = 0;
    while at < trees.len() {
        if let Some(len) = doc_attribute_len(&trees[at..]) {
            at += len;
            continue;
        }
        match &trees[at] {
            TokenTree::Group(group) => {
                let (open, close) = match group.delimiter() {
                    Delimiter::Parenthesis => ("(", ")"),
                    Delimiter::Brace => ("{", "}"),
                    Delimiter::Bracket => ("[", "]"),
                    Delimiter::None => ("<none>", "</none>"),
                };
                let _ = writeln!(out, "{open}");
                write_tokens(out, group.stream());
                let _ = writeln!(out, "{close}");
            }
            TokenTree::Ident(ident) => {
                let _ = writeln!(out, "i {ident}");
            }
            TokenTree::Punct(punct) => {
                let joint = if punct.spacing() == Spacing::Joint { " joint" } else { "" };
                let _ = writeln!(out, "p {}{joint}", punct.as_char());
            }
            TokenTree::Literal(literal) => {
                let _ = writeln!(out, "l {literal}");
            }
        }
        at += 1;
    }
}

/// The length of a doc attribute (`#[doc ..]` or `#![doc ..]`, what `///`
/// and `//!` comments are) at the start of `trees`, if one is there.
fn doc_attribute_len(trees: &[TokenTree]) -> Option<usize> {
    match trees.first()? {
        TokenTree::Punct(p) if p.as_char() == '#' => {}
        _ => return None,
    }
    let at = match trees.get(1)? {
        TokenTree::Punct(p) if p.as_char() == '!' => 2,
        _ => 1,
    };
    let TokenTree::Group(group) = trees.get(at)? else { return None };
    if group.delimiter() != Delimiter::Bracket {
        return None;
    }
    match group.stream().into_iter().next() {
        Some(TokenTree::Ident(ident)) if ident == "doc" => Some(at + 1),
        _ => None,
    }
}
