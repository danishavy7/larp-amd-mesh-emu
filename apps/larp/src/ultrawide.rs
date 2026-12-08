//! Native Hor+ ultrawide output (`3440x1440`, etc.), sub-4K UI root scaling,
//! and pause-map cursor alignment patches ported from ReVIctory (`resolution.rs`,
//! GPL-3.0-or-later) for the retail Xbox Series title (`game_scarlett_master.exe`
//! 1.0.2.1).
//!
//! Every patch checks its exact stock bytes via [`larp_loader::patch`] before
//! writing so another build is never corrupted.

struct Site {
    at: usize,
    what: &'static str,
    bytes: &'static [u8],
}

/// True when `(w, h)` differs meaningfully from 16:9 (e.g. 21:9 `3440x1440`).
pub fn is_non_16_9(w: u32, h: u32) -> bool {
    if w == 0 || h == 0 {
        return false;
    }
    let aspect = f64::from(w) / f64::from(h);
    (aspect - (16.0 / 9.0)).abs() > 0.02
}

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// Slot 1 (`1664x936 @ 60 Hz`) of the title's 5-entry display mode table
/// (`+0x615c0c0`). Repurposed for custom/ultrawide modes so `FUN_145c46eb0`
/// finds an exact match while keeping `3840x2160` intact.
const CUSTOM_MODE: Site = Site {
    at: 0x0615_C0D0,
    what: "display mode table slot 1 (ultrawide mode)",
    bytes: &[
        0x80, 0x06, 0x00, 0x00, // width = 1664
        0xa8, 0x03, 0x00, 0x00, // height = 936
        0x3c, 0x00, 0x00, 0x00, // refreshNum = 60
        0x01, 0x00, 0x00, 0x00, // refreshDen = 1
    ],
};

fn custom_mode_code(width: u32, height: u32) -> Vec<u8> {
    let mut c = Vec::with_capacity(16);
    c.extend(width.to_le_bytes());
    c.extend(height.to_le_bytes());
    c.extend(60u32.to_le_bytes());
    c.extend(1u32.to_le_bytes());
    c
}

/// `+0x5e13216` inside `FUN_145e131e0`: `vmovss [DAT_148013340], xmm0` —
/// overwrites true `width / height` aspect with a hardcoded 4:3/16:9 float.
/// NOP-ing preserves true Hor+ aspect ratio for 21:9 / 32:9 monitors.
const ASPECT_SNAP: Site = Site {
    at: 0x05E1_3216,
    what: "ultrawide aspect-ratio snap (keep true Hor+ width/height)",
    bytes: &[0xc5, 0xfa, 0x11, 0x05, 0x22, 0x01, 0x20, 0x02],
};

/// `+0x247af25`: back-buffer pool leftover check (`jbe +1 ; int3` unless <= 2 MiB
/// remains unused). Changed to `jmp +1` so single-plane ultrawide targets fit in
/// the stock 64 MiB Series X pool without tripping `int3`.
const POOL_CHECK: Site = Site {
    at: 0x0247_AF25,
    what: "back-buffer pool leftover check",
    bytes: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc],
};

fn pool_check_code() -> Vec<u8> {
    let mut c = POOL_CHECK.bytes.to_vec();
    c[6] = 0xeb; // jmp +1
    c
}

/// `+0x1de410a..+0x1de4137`: UI root layout size (`+0x92d7924/+0x92d7928`).
/// Set to `(output * 2160 / height)` (e.g. `5160x2160` at `3440x1440`) so HUD,
/// phone screen, nearby missions, minimap, and pause map render at 4K vertical
/// scale with unstretched 21:9 proportions (ReVIctory PR #49).
const UI_ROOT_SITE: Site = Site {
    at: 0x01DE_410A,
    what: "UI root layout size",
    bytes: &[
        0x48, 0x8d, 0x86, 0x34, 0x01, 0x00, 0x00, 0x48, 0x81, 0xc6, 0x38, 0x01, 0x00, 0x00, 0x80,
        0x3d, 0xd5, 0xf7, 0xb5, 0x08, 0x00, 0x49, 0x0f, 0x44, 0xc7, 0x49, 0x0f, 0x44, 0xf6, 0x8b,
        0x00, 0x89, 0x05, 0xf5, 0x37, 0x4f, 0x07, 0x8b, 0x06, 0x89, 0x05, 0xf1, 0x37, 0x4f, 0x07,
    ],
};
const UI_ROOT_SIZE: usize = 0x092D_7924;

fn ui_root_code(width: u32, height: u32) -> Vec<u8> {
    let mut c = Vec::new();
    for (i, v) in [width, height].into_iter().enumerate() {
        c.extend([0xc7, 0x05]);
        c.extend(rel(UI_ROOT_SIZE + 4 * i, UI_ROOT_SITE.at + c.len() + 8));
        c.extend(v.to_le_bytes());
    }
    c.resize(UI_ROOT_SITE.bytes.len(), 0x90);
    c
}

/// Keep the screen map target sized to the output resolution (not the scaled UI
/// root) so map blips stay aligned with the map geometry.
const MAP_SIZE_HEIGHT: Site = Site {
    at: 0x0183_3FE3,
    what: "screen map height from output",
    bytes: &[0xc5, 0xf2, 0x2a, 0x0d, 0x3d, 0x39, 0xaa, 0x07],
};
const MAP_SIZE_WIDTH: Site = Site {
    at: 0x0183_3FED,
    what: "screen map width from output",
    bytes: &[0xc5, 0xfa, 0x2a, 0x05, 0x2f, 0x39, 0xaa, 0x07],
};
const MAP_SIZE_CHECK: Site = Site {
    at: 0x02A6_1641,
    what: "screen map size check against output",
    bytes: &[0xff, 0x50, 0x30],
};
const OUTPUT_WIDTH_KEPT: usize = 0x08FD_C560;
const OUTPUT_HEIGHT_KEPT: usize = 0x091A_C9FC;

fn repoint_load(site: &Site, to: usize) -> Vec<u8> {
    let mut c = site.bytes[..4].to_vec();
    c.extend(rel(to, site.at + 8));
    c
}

/// Pause-map cursor alignment sites (reticle, hover picking, waypoint clicks).
const MAP_CURSOR_SET_PROP: usize = 0x0232_47B0;
const MAP_CURSOR_RSI_HELPER_OFF: usize = 0x0b;
const MAP_CURSOR_RDI_HELPER_OFF: usize = 0x15;
const MAP_CURSOR_RCX_XMM6_HELPER_OFF: usize = 0x26;
const MAP_CURSOR_DATA_WH_OFF: usize = 0x40;
const MAP_CURSOR_PX_TO_UI_OFF: usize = 0x12;

const MAP_CURSOR_NORM: Site = Site {
    at: 0x0232_4330,
    what: "pause-map cursor normalized getter and physical helpers",
    bytes: &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xcf, 0x48, 0x8b, 0x49, 0x30, 0x48,
        0x89, 0xd6, 0xe8, 0x7a, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x5c, 0x24, 0x28, 0x48, 0x89, 0xc1,
        0x48, 0x89, 0xda, 0xe8, 0xea, 0x64, 0xfb, 0xff, 0xc5, 0xfb, 0x10, 0x87, 0x40, 0x01, 0x00,
        0x00, 0xc5, 0xfb, 0x10, 0x0b, 0xc5, 0xf8, 0x5e, 0xc1, 0xc5, 0xf8, 0x13, 0x06, 0x48, 0x83,
        0xc4, 0x30, 0x5b, 0x5f, 0x5e, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
        0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
    ],
};
const MAP_CURSOR_NORM_TO_PX: Site = Site {
    at: 0x0232_4770,
    what: "pause-map cursor norm-to-px and safezone UI transform",
    bytes: &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xd7, 0xe8, 0x3e,
        0xfc, 0xff, 0xff, 0x48, 0x8d, 0x5c, 0x24, 0x28, 0x48, 0x89, 0xc1, 0x48, 0x89, 0xda, 0xe8,
        0xae, 0x60, 0xfb, 0xff, 0xc5, 0xfb, 0x10, 0x06, 0xc5, 0xfb, 0x10, 0x0b, 0xc5, 0xf0, 0x59,
        0xc0, 0xc5, 0xf8, 0x13, 0x07, 0x48, 0x83, 0xc4, 0x30, 0x5b, 0x5f, 0x5e, 0xc3, 0xcc, 0xcc,
        0xcc, 0xcc, 0xcc, 0xcc,
    ],
};
const MAP_CURSOR_SET_UI: Site = Site {
    at: 0x0232_4701,
    what: "pause-map cursor UI binding transform",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x0b, 0x48, 0x8d, 0xb7, 0x40, 0x01, 0x00, 0x00, 0x48, 0x89, 0xf1, 0xe8,
        0x9c, 0x00, 0x00, 0x00, 0xc5, 0xfa, 0x10, 0x4b, 0x04, 0x48, 0x8d, 0x8f, 0x44, 0x01, 0x00,
        0x00, 0xe8, 0x8b, 0x00, 0x00, 0x00,
    ],
};
const MAP_CURSOR_PASS_PHYS: Site = Site {
    at: 0x0232_474A,
    what: "pause-map cursor physical handoff",
    bytes: &[0xc5, 0xfb, 0x10, 0x06],
};
const MAP_CURSOR_GET_PHYS: Site = Site {
    at: 0x0232_40FA,
    what: "pause-map cursor physical getter",
    bytes: &[0xc5, 0xfb, 0x10, 0x87, 0x40, 0x01, 0x00, 0x00],
};
const MAP_CURSOR_UNPROJECT_PHYS: Site = Site {
    at: 0x0232_4F1D,
    what: "pause-map cursor physical unproject",
    bytes: &[0xc5, 0xfb, 0x10, 0x87, 0x40, 0x01, 0x00, 0x00],
};
const MAP_CURSOR_HOVER_PHYS: Site = Site {
    at: 0x0232_2FEC,
    what: "pause-map cursor physical hover",
    bytes: &[0xc5, 0xfb, 0x10, 0x86, 0x40, 0x01, 0x00, 0x00],
};
const MAP_CURSOR_MARKER_PHYS: Site = Site {
    at: 0x0232_415D,
    what: "pause-map cursor physical marker click",
    bytes: &[0xc5, 0xfb, 0x10, 0xb1, 0x40, 0x01, 0x00, 0x00],
};

fn map_cursor_ui_transform(width: u32, height: u32) -> Option<(f32, f32, f32)> {
    let scale = (width as f32 / 3840.0).min(height as f32 / 2160.0);
    let inv_scale = 1.0f32 / scale;
    let off_x = 1920.0 - (width as f32) * 0.5 * inv_scale;
    let off_y = 1080.0 - (height as f32) * 0.5 * inv_scale;
    if (inv_scale - 1.0).abs() <= 1e-4 && off_x.abs() <= 1e-2 && off_y.abs() <= 1e-2 {
        return None;
    }
    Some((inv_scale, off_x, off_y))
}

fn map_cursor_norm_code(width: u32, height: u32) -> Vec<u8> {
    let at = MAP_CURSOR_NORM.at;
    let data_wh = at + MAP_CURSOR_DATA_WH_OFF;
    let mut c = Vec::with_capacity(MAP_CURSOR_NORM.bytes.len());
    c.extend([0x48, 0x8b, 0x81, 0xa8, 0x00, 0x00, 0x00]); // mov rax, [rcx+0xa8]
    c.extend([0x48, 0x89, 0x02]); // mov [rdx], rax
    c.push(0xc3); // ret
    assert_eq!(c.len(), MAP_CURSOR_RSI_HELPER_OFF);
    c.extend([0xc5, 0xfb, 0x10, 0x86, 0xa8, 0x00, 0x00, 0x00]); // vmovsd xmm0, [rsi+0xa8]
    c.extend([0xeb, 0x08]); // jmp +8
    assert_eq!(c.len(), MAP_CURSOR_RDI_HELPER_OFF);
    c.extend([0xc5, 0xfb, 0x10, 0x87, 0xa8, 0x00, 0x00, 0x00]); // vmovsd xmm0, [rdi+0xa8]
    c.extend([0xc5, 0xf8, 0x59, 0x05]); // vmulps xmm0, xmm0, [rip+data_wh]
    c.extend(rel(data_wh, at + c.len() + 4));
    c.push(0xc3); // ret
    assert_eq!(c.len(), MAP_CURSOR_RCX_XMM6_HELPER_OFF);
    c.extend([0xc5, 0xfb, 0x10, 0xb1, 0xa8, 0x00, 0x00, 0x00]); // vmovsd xmm6, [rcx+0xa8]
    c.extend([0xc5, 0xc8, 0x59, 0x35]); // vmulps xmm6, xmm6, [rip+data_wh]
    c.extend(rel(data_wh, at + c.len() + 4));
    c.push(0xc3); // ret
    assert!(c.len() <= MAP_CURSOR_DATA_WH_OFF);
    c.resize(MAP_CURSOR_DATA_WH_OFF, 0xcc);
    c.extend((width as f32).to_le_bytes());
    c.extend((height as f32).to_le_bytes());
    c.extend(0.0f32.to_le_bytes());
    c.extend(0.0f32.to_le_bytes());
    assert_eq!(c.len(), MAP_CURSOR_NORM.bytes.len());
    c
}

fn map_cursor_norm_to_px_code(inv_scale: f32, off_x: f32, off_y: f32) -> Vec<u8> {
    let at = MAP_CURSOR_NORM_TO_PX.at;
    let data_wh_target = MAP_CURSOR_NORM.at + MAP_CURSOR_DATA_WH_OFF;
    let data_scale = at + 0x30;
    let data_off = at + 0x38;
    let mut c = Vec::with_capacity(MAP_CURSOR_NORM_TO_PX.bytes.len());
    c.extend([0xc4, 0xc1, 0x7b, 0x10, 0x00]); // vmovsd xmm0, [r8]
    c.extend([0xc5, 0xf8, 0x59, 0x05]); // vmulps xmm0, xmm0, [rip+data_wh_target]
    c.extend(rel(data_wh_target, at + c.len() + 4));
    c.extend([0xc5, 0xfb, 0x11, 0x02]); // vmovsd [rdx], xmm0
    c.push(0xc3); // ret
    assert_eq!(c.len(), MAP_CURSOR_PX_TO_UI_OFF);
    c.extend([0xc5, 0xfb, 0x10, 0x0b]); // vmovsd xmm1, [rbx]
    c.extend([0xc5, 0xf0, 0x59, 0x0d]); // vmulps xmm1, xmm1, [rip+data_scale]
    c.extend(rel(data_scale, at + c.len() + 4));
    c.extend([0xc5, 0xfb, 0x10, 0x15]); // vmovsd xmm2, [rip+data_off]
    c.extend(rel(data_off, at + c.len() + 4));
    c.extend([0xc5, 0xf0, 0x58, 0xca]); // vaddps xmm1, xmm1, xmm2
    c.extend([0xc5, 0xfb, 0x11, 0x4b, 0xf8]); // vmovsd [rbx-8], xmm1
    c.push(0xc3); // ret
    assert_eq!(c.len(), 0x30);
    c.extend(inv_scale.to_le_bytes());
    c.extend(inv_scale.to_le_bytes());
    c.extend(off_x.to_le_bytes());
    c.extend(off_y.to_le_bytes());
    assert_eq!(c.len(), MAP_CURSOR_NORM_TO_PX.bytes.len());
    c
}

fn map_cursor_set_ui_code() -> Vec<u8> {
    let at = MAP_CURSOR_SET_UI.at;
    let px_to_ui = MAP_CURSOR_NORM_TO_PX.at + MAP_CURSOR_PX_TO_UI_OFF;
    let mut c = Vec::with_capacity(MAP_CURSOR_SET_UI.bytes.len());
    c.push(0xe8);
    c.extend(rel(px_to_ui, at + c.len() + 4));
    c.extend([0x48, 0x8d, 0xb7, 0x40, 0x01, 0x00, 0x00]); // lea rsi, [rdi+0x140]
    c.extend([0x48, 0x89, 0xf1]); // mov rcx, rsi
    c.push(0xe8);
    c.extend(rel(MAP_CURSOR_SET_PROP, at + c.len() + 4));
    c.extend([0xc5, 0xfa, 0x10, 0x4b, 0xfc]); // vmovss xmm1, [rbx-4]
    c.extend([0x48, 0x8d, 0x4e, 0x04]); // lea rcx, [rsi+4]
    c.push(0xe8);
    c.extend(rel(MAP_CURSOR_SET_PROP, at + c.len() + 4));
    c.resize(MAP_CURSOR_SET_UI.bytes.len(), 0x90);
    c
}

fn map_cursor_call_phys_code(site_at: usize, helper_target: usize) -> Vec<u8> {
    let mut c = Vec::with_capacity(8);
    c.push(0xe8);
    c.extend(rel(helper_target, site_at + 5));
    c.extend([0x90, 0x90, 0x90]);
    c
}

fn apply_site(base: usize, site: &Site, replacement: &[u8]) -> bool {
    // SAFETY: called on the mapped retail image before any title thread runs;
    // `larp_loader::patch` verifies exact expected bytes before writing.
    match unsafe { larp_loader::patch(base + site.at, site.bytes, replacement) } {
        Ok(()) => {
            tracing::info!("ultrawide: patched {} at title+{:#x}", site.what, site.at);
            true
        }
        Err(e) => {
            tracing::warn!("ultrawide: {} at title+{:#x} not patched: {e}", site.what, site.at);
            false
        }
    }
}

/// Applies native Hor+ ultrawide mode, aspect-ratio, pool-check, UI-root, and
/// pause-map cursor patches for a non-16:9 output `(w, h)` on the retail build.
pub fn apply(base: usize, series_s: bool, (w, h): (u32, u32)) {
    let mut ok = 0usize;
    let mut total = 0usize;
    let mut run = |site: &Site, code: Vec<u8>| {
        total += 1;
        if apply_site(base, site, &code) {
            ok += 1;
        }
    };

    run(&CUSTOM_MODE, custom_mode_code(w, h));
    run(&ASPECT_SNAP, vec![0x90; ASPECT_SNAP.bytes.len()]);
    run(&POOL_CHECK, pool_check_code());

    if !series_s && h < 2160 {
        let rs = 2160.0 / h as f32;
        let rw = ((w as f32 * rs).round() as u32) & !1;
        let rh = ((h as f32 * rs).round() as u32) & !1;
        run(&UI_ROOT_SITE, ui_root_code(rw, rh));
        run(&MAP_SIZE_HEIGHT, repoint_load(&MAP_SIZE_HEIGHT, OUTPUT_HEIGHT_KEPT));
        run(&MAP_SIZE_WIDTH, repoint_load(&MAP_SIZE_WIDTH, OUTPUT_WIDTH_KEPT));
        run(&MAP_SIZE_CHECK, vec![0xff, 0x50, 0x18]);
    }

    if !series_s
        && let Some((inv_scale, off_x, off_y)) = map_cursor_ui_transform(w, h)
    {
        let rdi_helper = MAP_CURSOR_NORM.at + MAP_CURSOR_RDI_HELPER_OFF;
        let rsi_helper = MAP_CURSOR_NORM.at + MAP_CURSOR_RSI_HELPER_OFF;
        let rcx_xmm6_helper = MAP_CURSOR_NORM.at + MAP_CURSOR_RCX_XMM6_HELPER_OFF;
        run(&MAP_CURSOR_NORM, map_cursor_norm_code(w, h));
        run(&MAP_CURSOR_NORM_TO_PX, map_cursor_norm_to_px_code(inv_scale, off_x, off_y));
        run(&MAP_CURSOR_SET_UI, map_cursor_set_ui_code());
        run(&MAP_CURSOR_PASS_PHYS, vec![0xc5, 0xfb, 0x10, 0x03]);
        run(&MAP_CURSOR_GET_PHYS, map_cursor_call_phys_code(MAP_CURSOR_GET_PHYS.at, rdi_helper));
        run(
            &MAP_CURSOR_UNPROJECT_PHYS,
            map_cursor_call_phys_code(MAP_CURSOR_UNPROJECT_PHYS.at, rdi_helper),
        );
        run(&MAP_CURSOR_HOVER_PHYS, map_cursor_call_phys_code(MAP_CURSOR_HOVER_PHYS.at, rsi_helper));
        run(
            &MAP_CURSOR_MARKER_PHYS,
            map_cursor_call_phys_code(MAP_CURSOR_MARKER_PHYS.at, rcx_xmm6_helper),
        );
    }

    println!("ultrawide      Hor+ {w}x{h} patches applied ({ok}/{total} sites)");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_16_9_detection() {
        assert!(is_non_16_9(3440, 1440));
        assert!(!is_non_16_9(2560, 1440));
        assert!(!is_non_16_9(3840, 2160));
    }

    #[test]
    fn map_size_repoint_matches_output_globals() {
        let h = repoint_load(&MAP_SIZE_HEIGHT, OUTPUT_HEIGHT_KEPT);
        let w = repoint_load(&MAP_SIZE_WIDTH, OUTPUT_WIDTH_KEPT);
        assert_eq!(h, [0xc5, 0xf2, 0x2a, 0x0d, 0x11, 0x8a, 0x97, 0x07]);
        assert_eq!(w, [0xc5, 0xfa, 0x2a, 0x05, 0x6b, 0x85, 0x7a, 0x07]);
    }

    #[test]
    fn ui_root_code_writes_5160x2160_for_3440x1440() {
        let c = ui_root_code(5160, 2160);
        assert_eq!(c.len(), UI_ROOT_SITE.bytes.len());
        for (i, start) in [0usize, 10].into_iter().enumerate() {
            assert_eq!(c[start..start + 2], [0xc7, 0x05]);
            let disp = i64::from(i32::from_le_bytes(c[start + 2..start + 6].try_into().unwrap()));
            assert_eq!((UI_ROOT_SITE.at + start + 10) as i64 + disp, (UI_ROOT_SIZE + 4 * i) as i64);
        }
        assert!(c[20..].iter().all(|&b| b == 0x90));
    }

    #[test]
    fn map_cursor_transform_3440x1440() {
        let (inv, ox, oy) = map_cursor_ui_transform(3440, 1440).unwrap();
        assert!((inv - 1.5).abs() < 1e-4);
        assert!((ox - (-660.0)).abs() < 1e-2);
        assert!(oy.abs() < 1e-2);
        assert_eq!(map_cursor_norm_code(3440, 1440).len(), MAP_CURSOR_NORM.bytes.len());
        assert_eq!(map_cursor_norm_to_px_code(inv, ox, oy).len(), MAP_CURSOR_NORM_TO_PX.bytes.len());
        assert_eq!(map_cursor_set_ui_code().len(), MAP_CURSOR_SET_UI.bytes.len());
    }
}
