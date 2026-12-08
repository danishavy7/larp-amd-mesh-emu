//! Batches of emulated mesh dispatches (version `3_4_5`, stage 5 of
//! `PLANO.md`; VIctory's `PendingEmuDraw`, `place_emu` and
//! `flush_emu_batch`, from victory-rx580).
//!
//! Version `3_4` runs each part of an emulated dispatch at once: its
//! compute pass, a barrier, its draw, a barrier. Here the dispatches the
//! title makes one after the other, with nothing but state set between
//! them, wait in the list's batch ([`PendingEmuDraw`]), each with its own
//! place in a bank of the output buffer and the pipelines and root
//! arguments its binds left; the flush ([`State::flush_emu_batch`]) records
//! every compute pass, one barrier, every draw: two barriers a batch, not
//! two a part. Batches write the two banks in turn, so a batch's passes
//! wait for the draws of the one before only where they would write what
//! those read.
//!
//! An indirect dispatch's records are placed in the batch ([`place_emu`]):
//! the slots of their arguments are written at the flush, by one pass of
//! `crate::mesh_emu` a job, all before one barrier. A batched record holds
//! `crate::mesh_emu::record_groups` groups (the tiers of VIctory's port):
//! groups past them are not drawn.
//!
//! What may run before a deferred draw: nothing that records into the host
//! list. `crate::list` flushes the batch at every title call that records
//! (draws, dispatches, copies, barriers, clears, targets, viewports,
//! queries, waits, the close; and the views' heaps, which the deferred
//! binds' tables are in) and keeps it across the calls that only set state
//! ([`crate::list::with_state_deferred`]): the draws then run where they
//! would have, in the order the title made them.
//!
//! A dispatch that cannot be batched (more groups than a bank holds, or
//! batches turned off, `LARP_MESH_EMU_BATCH=0`) runs as in version `3_4`.
//!
//! [`place_emu`]: State::place_emu

use std::sync::Arc;
use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;


use super::{Arg, DRAWN, Sent, State, This, host_signature};
use crate::host::{HostList, MESH_EMU_OUTPUT_BYTES, MeshEmuBuffers};
use crate::mesh_emu::{Ask, SLOT_BYTES};
use crate::pipeline::host::EmulatedMesh;

/// The bytes a place in a bank starts on.
const ALIGN: u64 = 256;

/// One root argument as the list had it after a bind (`Sent`'s `Had`).
#[derive(Clone, PartialEq, Eq)]
struct EmuArg {
    param: u32,
    kind: u8,
    value: u64,
    words: Vec<u32>,
}

/// A pipeline, its root signature, and the root arguments the bind left.
struct EmuBind {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    args: Vec<EmuArg>,
}

/// The binds of an emulated dispatch: the mesh program's compute pass and
/// the draw's graphics pipeline, with the root parameters of ours
/// (`EmulatedMesh`).
struct EmuBinds {
    compute: EmuBind,
    graphics: EmuBind,
    control: u32,
    output: u32,
    meta: u32,
    vertices: u32,
    /// The title's pipeline, for the markers of device-removed data
    /// (`LARP_D3D12_DRED`): each command of the flush has its own.
    name: Option<Arc<str>>,
}

/// How a deferred dispatch runs.
enum EmuRun {
    /// `groups` groups, `verts` vertices an instance.
    Direct { groups: u32, verts: u32 },
    /// The slot of a record ([`State::place_emu`]): its dispatch's
    /// arguments at `at`, its draw's after them.
    Indirect { slots: ID3D12Resource, at: u64 },
}

/// One emulated dispatch waiting in the batch: its binds, its place in
/// the bank (a GPU address), the groups the place holds, how it runs.
pub(super) struct PendingEmuDraw {
    binds: Arc<EmuBinds>,
    region: u64,
    capacity: u32,
    run: EmuRun,
}

/// A pass of `crate::mesh_emu` the flush records: the title's records
/// and count (buffer, offset), what is asked, where the slots go.
struct EmuJob {
    src: (ID3D12Resource, u64),
    count: Option<(ID3D12Resource, u64)>,
    ask: Ask,
    place: (ID3D12Resource, u64),
}

/// A list's batch.
#[derive(Default)]
pub(super) struct EmuBatch {
    pending: Vec<PendingEmuDraw>,
    jobs: Vec<EmuJob>,
    /// The bank the batch writes, and the bytes of it taken.
    bank: usize,
    cursor: u64,
    /// Banks no draw recorded before may still read: a batch that writes
    /// one that is not waits for the draws first (none is, at a list's
    /// start).
    quiet: [bool; 2],
}

impl EmuBatch {
    /// What a new recording starts with. (Nothing waits at a reset: the
    /// close flushed it.)
    pub(super) fn clear(&mut self) {
        self.pending.clear();
        self.jobs.clear();
        self.bank = 0;
        self.cursor = 0;
        self.quiet = [false; 2];
    }
}

impl Sent {
    /// The root arguments the list has at the bind point.
    fn snapshot(&self, compute: bool) -> Vec<EmuArg> {
        self.had[usize::from(compute)]
            .iter()
            .enumerate()
            .filter(|(_, h)| h.kind != 0)
            .map(|(param, h)| EmuArg {
                param: param as u32,
                kind: h.kind,
                value: h.value,
                words: if h.kind == Arg::Constants as u8 { h.words.clone() } else { Vec::new() },
            })
            .collect()
    }
}

/// Sets `args` again at the bind point.
///
/// # Safety
/// An open list with the root signature they were taken under set; what
/// they name lives until the list has run (as when they were first set).
unsafe fn replay(l: &ID3D12GraphicsCommandList, compute: bool, args: &[EmuArg]) {
    const SRV: u8 = Arg::Srv as u8;
    const CBV: u8 = Arg::Cbv as u8;
    const UAV: u8 = Arg::Uav as u8;
    const TABLE: u8 = Arg::Table as u8;
    const CONSTANTS: u8 = Arg::Constants as u8;
    for a in args {
        let (p, v) = (a.param, a.value);
        let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: v };
        // SAFETY: the caller's.
        unsafe {
            match (a.kind, compute) {
                (SRV, false) => l.SetGraphicsRootShaderResourceView(p, v),
                (SRV, true) => l.SetComputeRootShaderResourceView(p, v),
                (CBV, false) => l.SetGraphicsRootConstantBufferView(p, v),
                (CBV, true) => l.SetComputeRootConstantBufferView(p, v),
                (UAV, false) => l.SetGraphicsRootUnorderedAccessView(p, v),
                (UAV, true) => l.SetComputeRootUnorderedAccessView(p, v),
                (TABLE, false) => l.SetGraphicsRootDescriptorTable(p, table),
                (TABLE, true) => l.SetComputeRootDescriptorTable(p, table),
                (CONSTANTS, false) => {
                    l.SetGraphicsRoot32BitConstants(p, a.words.len() as u32, a.words.as_ptr().cast(), 0)
                }
                (CONSTANTS, true) => {
                    l.SetComputeRoot32BitConstants(p, a.words.len() as u32, a.words.as_ptr().cast(), 0)
                }
                _ => {}
            }
        }
    }
}

/// The GPU address of bank `bank`.
fn bank_gpu(buffers: &MeshEmuBuffers, bank: usize) -> u64 {
    if bank == 0 { buffers.output_gpu } else { buffers.second_gpu }
}

impl State {
    /// Whether emulated dispatches wait in the batch.
    pub(crate) fn emu_pending(&self) -> bool {
        !self.emu_batch.pending.is_empty()
    }

    /// The binds of an emulated dispatch, made now as for one that runs at
    /// once, and what the list was left with. None if it must not run.
    fn emu_binds(&mut self, list: &HostList, e: &EmulatedMesh) -> Option<Arc<EmuBinds>> {
        if !self.bind_as(list, &e.compute, false, true) {
            return None;
        }
        let compute = EmuBind { root: e.compute.root.clone(), pso: e.compute.pso.clone(), args: self.sent.snapshot(true) };
        if !self.prepare_for(list, false, true) {
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        let g = self.quad_pipeline(p);
        let graphics = EmuBind { root: g.root.clone(), pso: g.pso.clone(), args: self.sent.snapshot(false) };
        // (No marker now: the flush records one before each of its commands.)
        let name = crate::host::dred_on().then(|| Arc::from(self.program_text("mesh")));
        Some(Arc::new(EmuBinds {
            compute,
            graphics,
            control: e.control,
            output: e.output,
            meta: e.meta,
            vertices: e.vertices,
            name,
        }))
    }

    /// Room in the batch for `entries` dispatches taking `bytes` of a
    /// bank, the batch flushed first where there is none. False if they
    /// cannot be batched at all (more than a bank): the batch is flushed and
    /// they run as in version `3_4`.
    fn emu_room(&mut self, list: &HostList, entries: usize, bytes: u64) -> bool {
        if bytes > MESH_EMU_OUTPUT_BYTES {
            self.flush_emu_batch(list);
            return false;
        }
        let b = &self.emu_batch;
        if !b.pending.is_empty()
            && (b.pending.len() + entries > crate::mesh_emu::batch_limit() || b.cursor + bytes > MESH_EMU_OUTPUT_BYTES)
        {
            self.flush_emu_batch(list);
        }
        true
    }

    /// Runs `run`, a dispatch as version `3_4` records it, in the first
    /// bank, after the draws that may read it.
    fn emu_unbatched(&mut self, list: &HostList, run: impl FnOnce(&mut State) -> bool) -> bool {
        self.flush_emu_batch(list);
        if !self.emu_batch.quiet[0] {
            crate::barriers::record_globals(&list.list, &[crate::barriers::MESH_EMU_READ]);
        }
        let ran = run(self);
        // (It ends with the draws' reads waited for.)
        self.emu_batch.quiet = [true; 2];
        ran
    }

    /// A mesh dispatch of `x` groups, emulated, into the batch. False if
    /// it must not run.
    pub(crate) fn queue_emulated_mesh(&mut self, list: &HostList, x: u32) -> bool {
        if x == 0 {
            return true;
        }
        let Some((e, buffers, _)) = self.emulated_mesh() else {
            return false;
        };
        let bytes = (u64::from(x) * u64::from(e.group_stride.max(1))).next_multiple_of(ALIGN);
        if !self.emu_room(list, 1, bytes) {
            return self.emu_unbatched(list, |s| s.dispatch_emulated_mesh(list, x));
        }
        let Some(binds) = self.emu_binds(list, e) else {
            return false;
        };
        let b = &mut self.emu_batch;
        b.pending.push(PendingEmuDraw {
            binds,
            region: bank_gpu(buffers, b.bank) + b.cursor,
            capacity: x,
            run: EmuRun::Direct { groups: x, verts: 3 * e.max_primitives },
        });
        b.cursor += bytes;
        DRAWN.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// An indirect mesh dispatch, emulated, into the batch: as
    /// `State::execute_emulated_mesh` takes it. False if it cannot run.
    pub(super) fn queue_emulated_mesh_indirect(
        &mut self,
        list: &HostList,
        (stride, max): (u32, u32),
        (args, arguments, len): (&Arc<crate::shadow::Shadow>, u64, u64),
        counter: Option<&(Arc<crate::shadow::Shadow>, u64)>,
    ) -> bool {
        if max == 0 {
            return true;
        }
        let Some((e, buffers, _)) = self.emulated_mesh() else {
            return false;
        };
        let groups = crate::mesh_emu::record_groups(e.group_stride);
        let region = (u64::from(groups) * u64::from(e.group_stride.max(1))).next_multiple_of(ALIGN);
        let bytes = if groups == 0 { u64::MAX } else { region.saturating_mul(u64::from(max)) };
        // More than one record, or a count: one counted pass and one draw for them
        // all (`State::execute_emulated_mesh`), not a batch entry a record the
        // title's maximum allows.
        if max > 1 || counter.is_some() || !self.emu_room(list, max as usize, bytes) {
            return self.emu_unbatched(list, |s| {
                s.execute_emulated_mesh(list, (stride, max), (args, arguments, len), counter)
            });
        }
        if host_signature(2, SLOT_BYTES).is_none() || host_signature(0, SLOT_BYTES).is_none() {
            return false;
        }
        args.refresh(list, arguments, len, crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, len));
        if let Some((s, at)) = counter {
            s.refresh(list, *at, 4, crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, 4));
        }
        let ask = Ask { stride, records: max, verts: 3 * e.max_primitives, capacity: groups, parts: 1 };
        let src = (args.buffer.clone(), args.offset(arguments));
        let count = counter.map(|(s, at)| (s.buffer.clone(), s.offset(*at)));
        let Some((slots, at)) = self.place_emu(list, src, count, ask) else {
            return false;
        };
        let Some(binds) = self.emu_binds(list, e) else {
            return false;
        };
        let b = &mut self.emu_batch;
        let base = bank_gpu(buffers, b.bank) + b.cursor;
        for r in 0..u64::from(max) {
            b.pending.push(PendingEmuDraw {
                binds: binds.clone(),
                region: base + r * region,
                capacity: groups,
                run: EmuRun::Indirect { slots: slots.clone(), at: at + r * u64::from(SLOT_BYTES) },
            });
        }
        b.cursor += bytes;
        DRAWN.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Places the records `ask` names at `src` (bounded by the count at
    /// `count`) in the batch: a job of the flush's writes of slots, and
    /// where its slots go, taken now. None if the layout does not fit.
    fn place_emu(
        &mut self,
        list: &HostList,
        src: (ID3D12Resource, u64),
        count: Option<(ID3D12Resource, u64)>,
        ask: Ask,
    ) -> Option<(ID3D12Resource, u64)> {
        let place = crate::mesh_emu::place(list, src.1, count.as_ref().map(|c| c.1), &ask)?;
        list.keep(&place.0);
        self.emu_batch.jobs.push(EmuJob { src, count, ask, place: place.clone() });
        Some(place)
    }

    /// Records what waits in the batch: the jobs' slots, every compute pass
    /// into its place, one barrier, every draw, in the order the title made
    /// them. The list's binds are then all to be sent again.
    pub(crate) fn flush_emu_batch(&mut self, list: &HostList) {
        if self.emu_batch.pending.is_empty() {
            self.emu_batch.jobs.clear();
            return;
        }
        let pending = std::mem::take(&mut self.emu_batch.pending);
        let jobs = std::mem::take(&mut self.emu_batch.jobs);
        let bank = self.emu_batch.bank;
        self.emu_batch.bank ^= 1;
        self.emu_batch.cursor = 0;
        let (Some(dispatch), Some(draw)) = (host_signature(2, SLOT_BYTES), host_signature(0, SLOT_BYTES)) else {
            return;
        };
        let Some(buffers) = crate::host::mesh_emu_buffers() else {
            return;
        };
        let l = &list.list;
        // The records' slots.
        if !jobs.is_empty() {
            for j in &jobs {
                #[cfg(not(feature = "diagnostics"))]
                list.note_program(|| format!("mesh emulation: records {} (stride {})", j.ask.records, j.ask.stride));
                crate::mesh_emu::record(
                    l,
                    (&j.src.0, j.src.1),
                    j.count.as_ref().map(|c| (&c.0, c.1)),
                    &j.ask,
                    (&j.place.0, j.place.1),
                );
            }
            crate::barriers::wait(list, crate::barriers::Wait::ClampAfter);
        }
        // The draws of an earlier batch read this bank: done before it is written.
        if !self.emu_batch.quiet[bank] {
            crate::barriers::record_globals(l, &[crate::barriers::MESH_EMU_READ]);
            self.emu_batch.quiet = [true; 2];
        }
        // SAFETY: an open list; the pipelines, root signatures and what the
        // arguments name are held by the list or the title's pipelines; the
        // banks live as long as the process.
        unsafe {
            let mut last: Option<&EmuBind> = None;
            for d in &pending {
                let b = &d.binds;
                let c = &b.compute;
                if last.is_none_or(|p| p.root != c.root) {
                    l.SetComputeRootSignature(&c.root);
                    replay(l, true, &c.args);
                } else if last.is_some_and(|p| p.args != c.args) {
                    replay(l, true, &c.args);
                }
                if last.is_none_or(|p| p.pso != c.pso) {
                    l.SetPipelineState(&c.pso);
                }
                last = Some(c);
                let control = [0, d.capacity, 0, 0];
                l.SetComputeRoot32BitConstants(b.control, 4, control.as_ptr().cast(), 0);
                l.SetComputeRootUnorderedAccessView(b.output, d.region);
                l.SetComputeRootUnorderedAccessView(b.meta, buffers.meta_gpu);
                #[cfg(not(feature = "diagnostics"))]
                mark(list, b, "compute", d);
                match &d.run {
                    EmuRun::Direct { groups, .. } => l.Dispatch(*groups, 1, 1),
                    EmuRun::Indirect { slots, at } => l.ExecuteIndirect(&dispatch, 1, slots, *at, None, 0),
                }
            }
        }
        crate::barriers::record_globals(l, &[crate::barriers::MESH_EMU_WRITTEN]);
        // SAFETY: as above.
        unsafe {
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            let mut last: Option<&EmuBind> = None;
            for d in &pending {
                let b = &d.binds;
                let g = &b.graphics;
                if last.is_none_or(|p| p.root != g.root) {
                    l.SetGraphicsRootSignature(&g.root);
                    replay(l, false, &g.args);
                } else if last.is_some_and(|p| p.args != g.args) {
                    replay(l, false, &g.args);
                }
                if last.is_none_or(|p| p.pso != g.pso) {
                    l.SetPipelineState(&g.pso);
                }
                last = Some(g);
                l.SetGraphicsRootShaderResourceView(b.vertices, d.region);
                #[cfg(not(feature = "diagnostics"))]
                mark(list, b, "draw", d);
                match &d.run {
                    EmuRun::Direct { groups, verts } => l.DrawInstanced(*verts, *groups, 0, 0),
                    EmuRun::Indirect { slots, at } => {
                        l.ExecuteIndirect(&draw, 1, slots, at + crate::mesh_emu::DRAW_AT, None, 0)
                    }
                }
            }
        }
        // This batch's draws read its bank until a barrier says otherwise.
        self.emu_batch.quiet[bank] = false;
        let mut kept: Option<*const EmuBinds> = None;
        for d in &pending {
            if kept != Some(Arc::as_ptr(&d.binds)) {
                kept = Some(Arc::as_ptr(&d.binds));
                for bind in [&d.binds.compute, &d.binds.graphics] {
                    list.keep(&bind.pso);
                    list.keep(&bind.root);
                }
            }
        }
        // What the list has is none of what the binds took as sent.
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.sent.begin(true);
        self.sent.begin(false);
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        BATCHES.fetch_add(1, Ordering::Relaxed);
        BATCHED.fetch_add(pending.len() as u64, Ordering::Relaxed);
        log_batches();
    }
}

/// The marker of a flush's command of `d` (`what`: its compute pass or its draw), with
/// device-removed data on.
#[cfg(not(feature = "diagnostics"))]
fn mark(list: &HostList, b: &EmuBinds, what: &str, d: &PendingEmuDraw) {
    if let Some(name) = &b.name {
        list.note_program(|| {
            let run = match &d.run {
                EmuRun::Direct { groups, .. } => format!("{groups} groups"),
                EmuRun::Indirect { at, .. } => format!("indirect slot at {at:#x}"),
            };
            format!("{name} (mesh emulation {what}, batched, {run}, capacity {})", d.capacity)
        });
    }
}

/// Batches flushed, and the dispatches (records) in them.
static BATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Logs the batches at their 1st, 1,000th, 100,000th and 10,000,000th
/// flush: how many dispatches a batch takes, on the card it runs on.
fn log_batches() {
    let n = BATCHES.load(Ordering::Relaxed);
    if matches!(n, 1 | 1_000 | 100_000 | 10_000_000) {
        let batched = BATCHED.load(Ordering::Relaxed);
        tracing::info!(
            batches = n,
            dispatches = batched,
            per_batch = format_args!("{:.1}", batched as f64 / n as f64),
            limit = crate::mesh_emu::batch_limit(),
            mesh_emu_version = crate::mesh_emu::VERSION,
            "mesh emulation: batches"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_has_every_argument_the_list_has() {
        let mut sent = Sent::default();
        sent.at(false, 2).kind = Arg::Srv as u8;
        sent.at(false, 2).value = 0x1000;
        let had = sent.at(false, 4);
        had.kind = Arg::Constants as u8;
        had.words = vec![7, 8];
        sent.at(true, 1).kind = Arg::Uav as u8;
        let graphics = sent.snapshot(false);
        assert_eq!(graphics.len(), 2);
        assert_eq!((graphics[0].param, graphics[0].kind, graphics[0].value), (2, Arg::Srv as u8, 0x1000));
        assert_eq!((graphics[1].param, &graphics[1].words), (4, &vec![7, 8]));
        assert_eq!(sent.snapshot(true).len(), 1);
        sent.begin(false);
        assert!(sent.snapshot(false).is_empty());
    }

    #[test]
    fn a_new_recording_waits_for_reads_of_both_banks() {
        let mut b = EmuBatch { bank: 1, cursor: 99, quiet: [true; 2], ..Default::default() };
        b.clear();
        assert_eq!((b.bank, b.cursor, b.quiet), (0, 0, [false; 2]));
    }
}
