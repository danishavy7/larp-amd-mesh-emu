//! Native 1:1 mouse camera for the title (build 1.0.2.1; RVAs from the
//! preferred base `0x140000000`), on with mouse and keyboard (`LARP_MNK=1`;
//! `LARP_NATIVE_MOUSE=0` leaves the camera to the pad).
//!
//! Ported from Darner (`crates/darner-hle/src/mousehook.rs`, GPL-3.0,
//! TrustNo1, git.gtahub.st/trustno1/Darner, release v2026.12.04.01): the look
//! hook, the pause/menu checks, the radial wheel check and the vehicle seat.
//! Left out: the world map cursor and drag, the menu hover, and the vehicle
//! camera auto-center bypass (the title's own behaviour stays).
//!
//! Hooks `look_pull` (`0x140e4e3d0`), the one consumer that fills the
//! `LookInputBlock` `(dHeading, dPitch)` radian deltas for both of the
//! title's look cameras. When it returns, the raw mouse motion since the last
//! call, times the sensitivity and the title's own zoom scale (`[block +
//! 0x30]`, `[block + 0x34]`), is added to the deltas `[block + 0x00]`
//! (heading) and `[block + 0x04]` (pitch). Every read of the title's data
//! waits for the hook's prologue to match that build's bytes.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use larp_loader::callhook::{self, Regs};

use crate::modules::gameinput::mnk;

const PREFERRED: usize = 0x1_4000_0000;
const LOOK_PULL: usize = 0x00e4_e3d0;
const LOOK_PULL_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

const ENGINE_TIME_MS: usize = 0x0abb_ef40;
const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const EXTRA_PAUSE: usize = 0x0745_3ed0;
const UI_MODAL_MGR: usize = 0x09e2_4df8;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;

const ENTITY_TYPE_VEHICLE: u8 = 2;
const ENTITY_TYPE_PED: u8 = 3;
const INVALID_HANDLE_IDX: u32 = 0x0001_ffff;
const MODEL_TYPE_MASK: u8 = 0x07;
const MODEL_TYPE_VEHICLE: u8 = 5;
const VEH_MODEL_TYPE_OFF: u64 = 0x1dc;
const VEH_TYPE_AIRCRAFT_MASK: u32 = 0x62;
const PED_COMP_STRIDE: usize = 0x0abb_eecc;
const PED_COMP_MAP: usize = 0x0abb_eed8;
const PED_COMP_POOLS: usize = 0x0abb_eee8;
const PED_COMP_VEH_ALT: usize = 0x46;
const PED_COMP_VEHICLE: usize = 0x47;
const PED_IN_VEHICLE_BIT: u32 = 0x20;
const PED_POOL: usize = 0x0abb_6918;
const ENTITY_POOL_PED: usize = 0x0abb_e7d8;
const GLOBAL_COMP_REGISTRY: usize = 0x0abb_f3b0;
const GLOBAL_COMP_REG_STRIDE: usize = 0x238;
const VEH_SEAT_COMP_SLOT_OFF: usize = 0x77;

const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c; // joaat("hud_quick_select"): weapon / equipment / radio wheel
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2; // joaat("pause_menu")
const HUD_SHOP_MENU: u32 = 0x4ce0_2008; // joaat("shop_menu")

/// The image, once the look hook is in (0: not hooked).
static BASE: AtomicUsize = AtomicUsize::new(0);
/// The image, once its bytes are known to be build 1.0.2.1 (for the read-only checks).
static READ_BASE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);
static LAST_LOGGED_SEAT: AtomicU8 = AtomicU8::new(0);

thread_local! {
    /// Calls of `look_pull` under way on this thread: `(real_ret, block)`.
    static LOOK_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

/// The player's vehicle seat, from the title's entity state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VehicleSeat {
    #[default]
    None,
    Driver,
    AircraftPilot,
    Passenger,
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

fn ptr_ok_u16(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 1) == 0
}

/// The mapped image's size, from its headers.
fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers: `e_lfanew` at 0x3c, and the
    // 64-bit optional header's `SizeOfImage` at NT headers + 0x50.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

fn bytes(base: usize, rva: usize, n: usize) -> Vec<u8> {
    if rva.saturating_add(n) > image_size(base) {
        return Vec::new();
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, n) }.to_vec()
}

unsafe extern "C" fn look_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers and stack return slot.
    let regs = unsafe { &mut *regs };
    let block = regs.rcx;
    if !ptr_ok(block) {
        return;
    }
    LOOK_CALLS.with(|c| c.borrow_mut().push((regs.ret, block)));
    regs.ret = AFTER.load(Ordering::Relaxed) as u64;
}

unsafe extern "C" fn look_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, block)) = LOOK_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: `after_code`'s return-address slot on the stack.
    unsafe { *slot = ret };

    if !mnk::native_mouse_enabled() || is_radial_wheel_active() {
        return;
    }
    let (dx, dy) = mnk::take_mouse_delta_for_block(block as usize);
    if dx == 0 && dy == 0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        let base = BASE.load(Ordering::Relaxed);
        let sens = mnk::mouse_sensitivity();
        let invert_y = mnk::mouse_invert_y();
        // SAFETY: `block` is the live `LookInputBlock` whose callee just
        // filled `+0x00..+0x38`; `base + ENGINE_TIME_MS` lies inside mapped `.data`.
        unsafe {
            let zoom_x = (block as *const u8)
                .add(0x30)
                .cast::<f32>()
                .read_unaligned();
            let zoom_y = (block as *const u8)
                .add(0x34)
                .cast::<f32>()
                .read_unaligned();
            let sx = if zoom_x.is_finite() && (0.02..=2.0).contains(&zoom_x) {
                zoom_x
            } else {
                1.0
            };
            let sy = if zoom_y.is_finite() && (0.02..=2.0).contains(&zoom_y) {
                zoom_y
            } else {
                1.0
            };
            // Z up, right handed: the mouse right (+dx) turns clockwise
            // (-heading), the mouse up (-dy) raises the pitch.
            let dh = -(dx as f32) * sens * sx;
            let dp = if invert_y { dy as f32 } else { -(dy as f32) } * sens * sy;
            let heading_ptr = (block as *mut u8).cast::<f32>();
            let pitch_ptr = (block as *mut u8).add(0x04).cast::<f32>();
            let cur_h = heading_ptr.read_unaligned();
            let cur_p = pitch_ptr.read_unaligned();
            heading_ptr.write_unaligned(if cur_h.is_finite() { cur_h + dh } else { dh });
            pitch_ptr.write_unaligned(if cur_p.is_finite() { cur_p + dp } else { dp });
            // The block's "looked lately" fields, as a stick that moved.
            let now_ms = ((base + ENGINE_TIME_MS) as *const u32).read_unaligned();
            (block as *mut u8)
                .add(0x8c)
                .cast::<f32>()
                .write_unaligned(1.0);
            (block as *mut u8)
                .add(0x90)
                .cast::<u32>()
                .write_unaligned(now_ms);
            (block as *mut u8).add(0x94).write(1);
        }
    });
}

/// Whether the HUD component `hash` is shown, from the HUD manager's sorted
/// table (`count` entries at `entries`).
unsafe fn hud_comp_visible(base: usize, entries: u64, count: usize, hash: u32) -> bool {
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries + (mid * 16) as u64;
        // SAFETY: the caller checked `entries` points at a table of `count` entries.
        let entry_hash = unsafe { (entry as *const u32).read_unaligned() };
        match entry_hash.cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                // SAFETY: each pointer is checked before it is read through.
                unsafe {
                    let comp = ((entry + 8) as *const u64).read_unaligned();
                    if !ptr_ok(comp) {
                        return false;
                    }
                    let vtbl = (comp as *const u64).read_unaligned();
                    if !ptr_ok(vtbl)
                        || ((vtbl + 0x28) as *const u64).read_unaligned()
                            != (base + HUD_STD_STATE_VFN) as u64
                    {
                        return false;
                    }
                    if ((comp + 0x3a) as *const u8).read() != 2
                        || ((comp + 0x38) as *const u16).read_unaligned() != 0
                    {
                        return false;
                    }
                    let vis = ((comp + 0x34) as *const u32).read_unaligned();
                    return (vis & 2) != 0 || (vis & 1) == 0;
                }
            }
        }
    }
    false
}

/// The HUD table, when it is there: `(entries, count)`.
unsafe fn hud_table(base: usize) -> Option<(u64, usize)> {
    // SAFETY: `base + UI_HUD_MGR` lies in the known build's `.data`; the
    // manager is checked before it is read through.
    unsafe {
        let mgr = ((base + UI_HUD_MGR) as *const u64).read_unaligned();
        if !ptr_ok(mgr) {
            return None;
        }
        let entries = ((mgr + 0x20) as *const u64).read_unaligned();
        let count = ((mgr + 0x28) as *const u16).read_unaligned() as usize;
        ((1..=4096).contains(&count) && ptr_ok(entries)).then_some((entries, count))
    }
}

/// Whether the title shows its weapon / equipment / radio wheel
/// (`hud_quick_select`), and no pause or shop menu.
pub fn is_radial_wheel_active() -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return false;
    }
    // SAFETY: `BASE` is set only for the known build; the RVAs lie in its `.data`.
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((base + USER_PAUSE) as *const u8) != 0
            || *((base + MENU_PAUSE) as *const u8) != 0
            || *((base + SYS_PAUSE) as *const u8) != 0
            || ((base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0
        {
            return false;
        }
        if let Some((entries, count)) = hud_table(base) {
            if hud_comp_visible(base, entries, count, HUD_PAUSE_MENU)
                || hud_comp_visible(base, entries, count, HUD_SHOP_MENU)
            {
                return false;
            }
            return hud_comp_visible(base, entries, count, HUD_QUICK_SELECT);
        }
    }
    false
}

/// Whether the title is on a pause menu, the map, a front-end or modal
/// screen, or before the world (no local player yet): the mouse is then
/// let go. Never true for another build.
pub fn is_menu_or_paused() -> bool {
    menu_or_paused_cause().is_some()
}

/// Whether the title is on a pause menu, the map or a front-end screen, with a player in the world (for
/// `larp_gpu::pager`'s loan past a lowered stream budget).
fn paused_for_streaming() -> bool {
    matches!(menu_or_paused_cause(), Some(cause) if cause != "no_local_player")
}

/// The first check that makes [`is_menu_or_paused`] true, or `None`.
pub fn menu_or_paused_cause() -> Option<&'static str> {
    let base = READ_BASE.load(Ordering::Acquire);
    if base == 0 {
        return None;
    }
    // SAFETY: `READ_BASE` is set only for the known build; the RVAs lie in its `.data`.
    unsafe {
        if *((base + UI_FRONTEND_ACTIVE) as *const u8) != 0 {
            return Some("frontend");
        }
        if *((base + USER_PAUSE) as *const u8) != 0 {
            return Some("user_pause");
        }
        if *((base + MENU_PAUSE) as *const u8) != 0 {
            return Some("menu_pause");
        }
        if *((base + SYS_PAUSE) as *const u8) != 0 {
            return Some("sys_pause");
        }
        if ((base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0 {
            return Some("no_local_player");
        }
        if let Some((entries, count)) = hud_table(base) {
            if hud_comp_visible(base, entries, count, HUD_PAUSE_MENU) {
                return Some("hud_pause_menu");
            }
            if hud_comp_visible(base, entries, count, HUD_SHOP_MENU) {
                return Some("hud_shop_menu");
            }
            if hud_comp_visible(base, entries, count, HUD_QUICK_SELECT) {
                return None;
            }
        }
        if ((base + EXTRA_PAUSE) as *const u32).read_unaligned() != 0 {
            return Some("extra_pause");
        }
        let modal_mgr = ((base + UI_MODAL_MGR) as *const u64).read_unaligned();
        if ptr_ok(modal_mgr) && ((modal_mgr + 0x14) as *const u32).read_unaligned() != 0 {
            return Some("modal");
        }
    }
    None
}

/// An entity's component from a `(stride, map, pools)` table.
unsafe fn ecs_slot_ptr(
    ent_idx: usize,
    stride: usize,
    map: u64,
    pools: u64,
    comp_id: usize,
) -> Option<u64> {
    if ent_idx == INVALID_HANDLE_IDX as usize
        || !(1..=512).contains(&stride)
        || comp_id >= stride
        || !ptr_ok_u16(map)
        || !ptr_ok(pools)
    {
        return None;
    }
    // SAFETY: `map` and `pools` were checked, and `comp_id < stride`.
    unsafe {
        let slot = (map as *const u16)
            .add(ent_idx * stride + comp_id)
            .read_unaligned();
        if slot == 0xffff {
            return None;
        }
        let pool_base = ((pools + (comp_id * 16) as u64) as *const u64).read_unaligned();
        let elem_size = ((pools + (comp_id * 16 + 8) as u64) as *const u64).read_unaligned();
        if !ptr_ok(pool_base) || !(1..=0x4_0000).contains(&elem_size) {
            return None;
        }
        let comp = pool_base.checked_add(u64::from(slot).checked_mul(elem_size)?)?;
        ptr_ok(comp).then_some(comp)
    }
}

unsafe fn ped_ecs_comp(base: usize, ped_handle: u32, comp_id: usize) -> Option<u64> {
    if (ped_handle & 0x003e_0000) != 0x0006_0000 {
        return None;
    }
    let ent_idx = (ped_handle & INVALID_HANDLE_IDX) as usize;
    // SAFETY: the table's three words lie in the known build's `.data`.
    unsafe {
        let stride = ((base + PED_COMP_STRIDE) as *const u32).read_unaligned() as usize;
        let map = ((base + PED_COMP_MAP) as *const u64).read_unaligned();
        let pools = ((base + PED_COMP_POOLS) as *const u64).read_unaligned();
        ecs_slot_ptr(ent_idx, stride, map, pools, comp_id)
    }
}

unsafe fn ped_from_pool_ref(base: usize, ped_ref: u32) -> Option<u64> {
    let idx = ped_ref & INVALID_HANDLE_IDX;
    if idx == INVALID_HANDLE_IDX {
        return None;
    }
    // SAFETY: the ped pool, checked word by word before it is read through.
    unsafe {
        let mut pool = ((base + PED_POOL) as *const u64).read_unaligned();
        if !ptr_ok(pool) {
            pool = ((base + ENTITY_POOL_PED) as *const u64).read_unaligned();
        }
        if !ptr_ok(pool) {
            return None;
        }
        let storage = (pool as *const u64).read_unaligned();
        let elem_size = u64::from(((pool + 0x08) as *const u32).read_unaligned());
        let flags_ptr = ((pool + 0x28) as *const u64).read_unaligned();
        let occ_mask = ((pool + 0x30) as *const u32).read_unaligned();
        if !ptr_ok(storage)
            || !ptr_ok(flags_ptr)
            || occ_mask == 0
            || !(1..=0x4_0000).contains(&elem_size)
        {
            return None;
        }
        let flag = ((flags_ptr + u64::from(idx) * 4) as *const u32).read_unaligned();
        if (flag & occ_mask) != occ_mask || (flag & 0x07fe_0000) != (ped_ref & 0xfffe_0000) {
            return None;
        }
        let ped = storage.checked_add(u64::from(idx).checked_mul(elem_size)?)?;
        (ptr_ok(ped) && ((ped + 0x30) as *const u8).read() == ENTITY_TYPE_PED).then_some(ped)
    }
}

unsafe fn vehicle_ped_is_in(base: usize, local_player: u64, ped_handle: u32) -> Option<u64> {
    if !ptr_ok(local_player) {
        return None;
    }
    // SAFETY: every pointer is checked before it is read through.
    unsafe {
        if ((local_player + 0x30) as *const u8).read() != ENTITY_TYPE_PED {
            return None;
        }
        if let Some(comp47) = ped_ecs_comp(base, ped_handle, PED_COMP_VEHICLE) {
            let flags = ((comp47 + 0x10) as *const u32).read_unaligned();
            let veh = ((comp47 + 0x898) as *const u64).read_unaligned();
            if (flags & PED_IN_VEHICLE_BIT) != 0
                && ptr_ok(veh)
                && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE
            {
                return Some(veh);
            }
        }
        if let Some(comp46) = ped_ecs_comp(base, ped_handle, PED_COMP_VEH_ALT)
            && (((comp46 + 0xdb2) as *const u8).read() & 1) != 0
        {
            let veh = ((comp46 + 0xda0) as *const u64).read_unaligned();
            if ptr_ok(veh) && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE {
                return Some(veh);
            }
        }
        None
    }
}

unsafe fn veh_seat_comp(base: usize, veh_handle: u32) -> Option<u64> {
    if (veh_handle & 0x003e_0000) != 0x0004_0000 {
        return None;
    }
    let ent_idx = (veh_handle & INVALID_HANDLE_IDX) as usize;
    if ent_idx == INVALID_HANDLE_IDX as usize {
        return None;
    }
    let type_idx = ((veh_handle >> 17) & 0x1f) as usize;
    // SAFETY: the component registry lies in the known build's `.data`.
    unsafe {
        let reg = base + GLOBAL_COMP_REGISTRY + type_idx * GLOBAL_COMP_REG_STRIDE;
        let stride = ((reg + 0x14) as *const u32).read_unaligned() as usize;
        let comp_slot = *((reg + VEH_SEAT_COMP_SLOT_OFF) as *const u8) as usize;
        if comp_slot == 0xff {
            return None;
        }
        let map = ((reg + 0x20) as *const u64).read_unaligned();
        let pools = ((reg + 0x30) as *const u64).read_unaligned();
        ecs_slot_ptr(ent_idx, stride, map, pools, comp_slot)
    }
}

unsafe fn is_ped_driver_of_vehicle(base: usize, veh: u64, local_player: u64) -> bool {
    // SAFETY: `veh` was checked by the caller; the seat manager is resolved and checked.
    unsafe {
        let veh_handle = ((veh + 0x9c) as *const u32).read_unaligned();
        let Some(seat_comp) = veh_seat_comp(base, veh_handle) else {
            return false;
        };
        let seat_mgr = seat_comp + 0x40;
        let driver_seat = *(seat_mgr as *const u8) as usize;
        if driver_seat > 0x0f {
            return false;
        }
        let ped_ref = ((seat_mgr + 0x44 + (driver_seat * 4) as u64) as *const u32).read_unaligned();
        ped_from_pool_ref(base, ped_ref) == Some(local_player)
    }
}

unsafe fn is_aircraft_vehicle(veh: u64) -> bool {
    let veh = veh & !0x0f;
    if !ptr_ok(veh) {
        return false;
    }
    // SAFETY: the vehicle's model info is checked before it is read.
    unsafe {
        let model_info = ((veh + 0x20) as *const u64).read_unaligned();
        if !ptr_ok(model_info)
            || (((model_info + 0x99) as *const u8).read() & MODEL_TYPE_MASK) != MODEL_TYPE_VEHICLE
        {
            return false;
        }
        let veh_type = ((model_info + VEH_MODEL_TYPE_OFF) as *const u32).read_unaligned();
        veh_type <= 6 && ((VEH_TYPE_AIRCRAFT_MASK >> veh_type) & 1) != 0
    }
}

unsafe fn vehicle_seat_for_player(base: usize, local_player: u64) -> VehicleSeat {
    if !ptr_ok(local_player) {
        return VehicleSeat::None;
    }
    // SAFETY: `local_player` is checked before its handle is read.
    unsafe {
        let ped_handle = ((local_player + 0x9c) as *const u32).read_unaligned();
        let Some(veh) = vehicle_ped_is_in(base, local_player, ped_handle) else {
            return VehicleSeat::None;
        };
        if is_ped_driver_of_vehicle(base, veh, local_player) {
            if is_aircraft_vehicle(veh) {
                VehicleSeat::AircraftPilot
            } else {
                VehicleSeat::Driver
            }
        } else {
            VehicleSeat::Passenger
        }
    }
}

/// The local player's vehicle seat (read-only, for the 8 ms input poll).
pub fn vehicle_seat() -> VehicleSeat {
    let base = READ_BASE.load(Ordering::Acquire);
    let seat = if base == 0 || is_menu_or_paused() {
        VehicleSeat::None
    } else {
        // SAFETY: `READ_BASE` is set only for the known build; `LOCAL_PLAYER` lies in its `.data`.
        unsafe {
            vehicle_seat_for_player(base, ((base + LOCAL_PLAYER) as *const u64).read_unaligned())
        }
    };
    let code = match seat {
        VehicleSeat::None => 0,
        VehicleSeat::Driver => 1,
        VehicleSeat::Passenger => 2,
        VehicleSeat::AircraftPilot => 3,
    };
    if LAST_LOGGED_SEAT.swap(code, Ordering::Relaxed) != code {
        tracing::info!(?seat, "mouse and keyboard: vehicle seat changed");
    }
    seat
}

/// Puts in the native mouse camera when mouse and keyboard is on and the
/// image is build 1.0.2.1 (its hook's prologue matches).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(base: usize) {
    // (also with mouse and keyboard off at the start: the F10 menu may turn it on; the hook
    // acts only while it is on, `look_returned`)
    let found = bytes(base, LOOK_PULL, LOOK_PULL_PROLOGUE.len());
    if found != LOOK_PULL_PROLOGUE {
        tracing::warn!(
            ?found,
            "mouse and keyboard: the title's look function differs (another build?): no mouse camera, no menu or seat checks"
        );
        return;
    }
    READ_BASE.store(base, Ordering::Release);
    // The pager lends past a lowered stream budget while the title is on a menu or the map (not while it
    // loads, before there is a player).
    larp_gpu::pager::set_paused_probe(paused_for_streaming);
    if !mnk::native_mouse_allowed() {
        tracing::info!("mouse and keyboard: native mouse camera off (LARP_NATIVE_MOUSE=0)");
        return;
    }
    let stub = match callhook::after_stub(look_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "mouse and keyboard: no mouse camera (after_stub failed)");
            return;
        }
    };
    AFTER.store(stub, Ordering::Relaxed);
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `hook_entry` checks the 8-byte prologue again.
    match unsafe { callhook::hook_entry(base + LOOK_PULL, &LOOK_PULL_PROLOGUE, look_entered) } {
        Ok(()) => tracing::info!(
            at = format_args!("{:#x}", PREFERRED + LOOK_PULL),
            sens = mnk::mouse_sensitivity(),
            invert_y = mnk::mouse_invert_y(),
            "mouse and keyboard: native mouse camera hook installed (let go on menus; F6 toggles; [ and ] sensitivity)"
        ),
        Err(e) => {
            BASE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "mouse and keyboard: mouse camera hook not placed");
        }
    }
}
