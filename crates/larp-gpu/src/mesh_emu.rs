//! Indirect mesh dispatches on a host GPU without mesh shaders
//! (`crate::pipeline::host::EmulatedMesh`, `crate::draw`). An emulated
//! dispatch is a compute dispatch of the mesh program and a draw of what it
//! wrote, an instance a group. Each title record becomes a
//! [`SLOT_BYTES`]-byte slot with the arguments of the dispatch and of the
//! draw, which a compute shader of ours writes on the GPU, where the title's
//! own passes wrote its records, into the list's indirect scratch
//! (`HostList::indirect_slot`). Unbatched, every record runs in one compute
//! pass whose groups take their place in the output by an atomic count in
//! the metadata ([`meta`]), then one draw of them (`State::execute_emulated_mesh`).
//!
//! A record over 65,535 groups is a slot the title has not filled, as the
//! argument clamp takes it (`crate::indirect`): it runs empty.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Which port of the mesh emulation this build runs, said in the logs
/// (`mesh_emu_version`): `3_4`, stages 3 and 4 of `PLANO.md` (a dispatch
/// and a draw per part, no batches); `3_4_5`, with stage 5's batches.
pub(crate) const VERSION: &str = "3_4";

/// The bytes of a part's slot: `DispatchArguments` (x, 1, 1) and a pad
/// word, then `DrawArguments` (vertices, instances = x, 0, 0).
pub(crate) const SLOT_BYTES: u32 = 32;
/// Where in a slot its draw's arguments are.
/// (Version `3_4` draws from the metadata: kept for the layout.)
#[allow(dead_code)]
pub(crate) const DRAW_AT: u64 = 16;

// Written for `D3DCompile` (Microsoft's, and vkd3d-shader's under Wine):
// structured word buffers, no embedded root signature.
const SOURCE: &str = r#"
cbuffer Emu : register(b0) {
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records.
    uint has_count;
    uint count_offset;
    // The vertices a group's instance draws (3 * max_primitives).
    uint verts;
    // The groups a part holds, and the parts a record.
    uint capacity;
    uint parts;
};
StructuredBuffer<uint> src_args : register(t0);
StructuredBuffer<uint> count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint slot = id.x;
    if (slot >= records * parts) {
        return;
    }
    uint r = slot / parts;
    uint part = slot - r * parts;
    uint n = records;
    if ((has_count & 1u) != 0) {
        n = min(n, count_buf[count_offset / 4u]);
    }
    uint x = 0;
    if (r < n) {
        x = src_args[args_offset / 4u + r * (stride / 4u)];
        if (x > 65535u) {
            x = 0;
        }
        uint before = part * capacity;
        x = x > before ? min(x - before, capacity) : 0u;
    }
    uint at = slot * 8u;
    dst_args[at] = x;
    dst_args[at + 1u] = 1u;
    dst_args[at + 2u] = 1u;
    dst_args[at + 3u] = 0u;
    dst_args[at + 4u] = verts;
    dst_args[at + 5u] = x;
    dst_args[at + 6u] = 0u;
    dst_args[at + 7u] = 0u;
}
"#;

// The metadata of a counted dispatch (`State::execute_emulated_mesh`): its
// draw's arguments, word 1 the groups the compute pass placed by its atomic
// count. Mode 0 starts them (`arg`: the vertices of an instance); mode 1
// bounds the groups by the output's (`arg`). From VIctory (victory-rx580).
const META_SOURCE: &str = r#"
cbuffer Meta : register(b0) {
    uint mode;
    uint arg;
};
RWStructuredBuffer<uint> meta : register(u0);
[numthreads(1, 1, 1)]
void main() {
    if (mode == 0u) {
        meta[0] = arg;
        meta[1] = 0u;
        meta[2] = 0u;
        meta[3] = 0u;
    } else {
        meta[1] = min(meta[1], arg);
    }
}
"#;

struct Prep {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Prep {}
// SAFETY: as above.
unsafe impl Sync for Prep {}

fn prep() -> Option<&'static Prep> {
    static PREP: std::sync::OnceLock<Option<Prep>> = std::sync::OnceLock::new();
    PREP.get_or_init(|| match make() {
        Ok(p) => Some(p),
        Err(e) => {
            tracing::warn!(error = %e, "mesh emulation: no record preparation, indirect mesh dispatches dropped");
            None
        }
    })
    .as_ref()
}

fn meta_prep() -> Option<&'static Prep> {
    static PREP: std::sync::OnceLock<Option<Prep>> = std::sync::OnceLock::new();
    PREP.get_or_init(|| match make_meta() {
        Ok(p) => Some(p),
        Err(e) => {
            tracing::warn!(error = %e, "mesh emulation: no metadata shader, counted indirect mesh dispatches dropped");
            None
        }
    })
    .as_ref()
}

/// `source`'s `main` compiled for `cs_5_1`, with its root signature made
/// of `params`.
fn compile(source: &str, name: windows::core::PCSTR, params: &[D3D12_ROOT_PARAMETER]) -> windows::core::Result<Prep> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            name,
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize())
            };
            tracing::warn!("mesh emulation: a shader of ours did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    let root = crate::host::root_signature_from_params(device, params)?;
    // SAFETY: the blob's own bytes; a borrowed root signature.
    unsafe {
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })?;
        Ok(Prep { root, pso })
    }
}

fn make() -> windows::core::Result<Prep> {
    compile(
        SOURCE,
        s!("mesh_emu_records"),
        &[
            crate::host::root_param_constants(0, 8),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )
}

fn make_meta() -> windows::core::Result<Prep> {
    compile(
        META_SOURCE,
        s!("mesh_emu_meta"),
        &[
            crate::host::root_param_constants(0, 2),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )
}

/// Records, in `list`, the metadata pass at `meta_gpu` ([`META_SOURCE`]:
/// mode 0 starts it with `arg` vertices an instance, mode 1 bounds its
/// groups by `arg`), with no barrier. Binds a compute root signature and
/// pipeline of its own. False, with nothing recorded, without the shader.
pub(crate) fn meta(list: &HostList, meta_gpu: u64, mode: u32, arg: u32) -> bool {
    let Some(p) = meta_prep() else {
        return false;
    };
    let constants = [mode, arg];
    list.note_emu(|| format!("emu-meta (mode {mode}, {arg})"));
    // SAFETY: an open list; our root signature and pipeline; the metadata
    // buffer lives as long as the process.
    unsafe {
        let l = &list.list;
        l.SetComputeRootSignature(&p.root);
        l.SetPipelineState(&p.pso);
        l.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
        l.SetComputeRootUnorderedAccessView(1, meta_gpu);
        l.Dispatch(1, 1, 1);
    }
    true
}

/// What [`slots`] is asked for: the title's `records` records `stride`
/// bytes apart, a group's `verts` vertices, the groups a part holds and
/// the parts of a record.
pub(crate) struct Ask {
    pub(crate) stride: u32,
    pub(crate) records: u32,
    pub(crate) verts: u32,
    pub(crate) capacity: u32,
    pub(crate) parts: u32,
}

/// Records, in `list`, the writing of the slots of the records at `src`
/// (the buffer and the record's byte offset in it), bounded by the count
/// at `count`, into a place of the list's indirect scratch, followed by
/// the barrier to their fetch. That place: slot `r * parts + part` at
/// `SLOT_BYTES` times it. None, with nothing recorded, if the layout does
/// not fit.
pub(crate) fn slots(
    list: &HostList,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    ask: &Ask,
) -> Option<(ID3D12Resource, u64)> {
    let p = prep()?;
    if ask.stride < 4 || !ask.stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    let total = ask.records.checked_mul(ask.parts)?;
    let (dst, at) = list.indirect_slot(u64::from(total) * u64::from(SLOT_BYTES))?;
    // Root views take any address on 4 bytes: each from its own word.
    // SAFETY: live buffers.
    let (src_gpu, dst_gpu) = unsafe { (src.GetGPUVirtualAddress() + src_offset, dst.GetGPUVirtualAddress() + at) };
    let (count_gpu, has_count) = match count {
        Some((buffer, offset)) if offset.is_multiple_of(4) => {
            // SAFETY: a live buffer.
            (unsafe { buffer.GetGPUVirtualAddress() } + offset, 1u32)
        }
        Some(_) => return None,
        None => (src_gpu, 0),
    };
    list.note_emu(|| format!("emu-records {} (stride {}, counted {})", ask.records, ask.stride, count.is_some()));
    let constants = [ask.stride, ask.records, 0, has_count, 0, ask.verts, ask.capacity, ask.parts];
    let l = &list.list;
    // SAFETY: an open list; our root signature and pipeline; the title's
    // buffers stay in the common state, as the argument clamp reads them;
    // the scratch is the list's.
    unsafe {
        l.SetComputeRootSignature(&p.root);
        l.SetPipelineState(&p.pso);
        l.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, count_gpu);
        l.SetComputeRootUnorderedAccessView(3, dst_gpu);
        l.Dispatch(total.div_ceil(64), 1, 1);
    }
    crate::barriers::wait(list, crate::barriers::Wait::ClampAfter);
    Some((dst, at))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires D3D12"]
    fn records_become_their_parts_slots_on_the_card() {
        use crate::hostmem::Pool;
        let host = host().expect("host device");
        // Three records 16 bytes apart: 5 groups, a slot nothing filled,
        // 3 groups past the count (2).
        let words: [u32; 13] = [5, 1, 1, 0, 0xFFFF_FFFF, 1, 1, 0, 3, 1, 1, 0, 2];
        let (src, data) = host.upload_buffer(Pool::Upload, 64).expect("upload buffer");
        // SAFETY: a mapped buffer of 64 bytes.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), data, 52) };
        let ask = Ask { stride: 16, records: 3, verts: 192, capacity: 2, parts: 3 };
        let list = host.new_list().expect("host list");
        let (slots, at) = slots(&list, (&src, 0), Some((&src, 48)), &ask).expect("slots");
        let bytes = u64::from(3 * 3 * SLOT_BYTES);
        let back = host.read_back_buffer(Pool::ReadBack, bytes).expect("read back buffer");
        crate::barriers::wait(&list, crate::barriers::Wait::CopyBefore);
        // SAFETY: an open list; live buffers holding the range.
        unsafe { list.list.CopyBufferRegion(&back, 0, &slots, at, bytes) };
        list.close();
        host.execute(&[&list]);
        let mut read = std::ptr::null_mut();
        // SAFETY: the list has run; the mapping spans `bytes`.
        let got = unsafe {
            back.Map(0, None, Some(&mut read)).expect("map");
            std::slice::from_raw_parts(read.cast::<u32>(), (bytes / 4) as usize).to_vec()
        };
        let slot = |x: u32| [x, 1, 1, 0, 192, x, 0, 0];
        let want: Vec<u32> = [2, 2, 1, 0, 0, 0, 0, 0, 0].into_iter().flat_map(slot).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn the_record_shader_compiles() {
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: as in `make`.
        let compiled = unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                s!("mesh_emu_records"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        let text = errors.map(|e| {
            // SAFETY: the blob's own bytes.
            String::from_utf8_lossy(unsafe {
                std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize())
            })
            .into_owned()
        });
        assert!(compiled.is_ok(), "{text:?}");
    }

    /// A counted dispatch's plumbing (`State::execute_emulated_mesh`): the
    /// slots of three records bounded by a count of two, the metadata
    /// started, one `ExecuteIndirect` of every record (a stand-in for the mesh
    /// program counting its groups as the translation does, word 1), the
    /// groups bounded by the output's, then the draw's arguments.
    #[test]
    #[ignore = "requires D3D12"]
    fn a_counted_dispatch_places_its_groups_and_draws_them_bounded() {
        use crate::hostmem::Pool;
        const COUNTING: &str = r#"
RWStructuredBuffer<uint> meta : register(u0);
[numthreads(1, 1, 1)]
void main() {
    uint was;
    InterlockedAdd(meta[1], 1u, was);
}
"#;
        let host = host().expect("host device");
        let counting = compile(COUNTING, s!("counting"), &[crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)])
            .expect("counting shader");
        let words: [u32; 13] = [5, 1, 1, 0, 0xFFFF_FFFF, 1, 1, 0, 3, 1, 1, 0, 2];
        let (src, data) = host.upload_buffer(Pool::Upload, 64).expect("upload buffer");
        // SAFETY: a mapped buffer of 64 bytes.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), data, 52) };
        let meta_buffer = host.uav_buffer(Pool::Geometry, 256).expect("metadata");
        // SAFETY: a live buffer.
        let meta_gpu = unsafe { meta_buffer.GetGPUVirtualAddress() };
        let dispatch = crate::draw::host_signature(2, SLOT_BYTES).expect("dispatch signature");
        for (capacity, groups) in [(65_535, 5), (4, 4)] {
            let list = host.new_list().expect("host list");
            let ask = Ask { stride: 16, records: 3, verts: 192, capacity: 65_535, parts: 1 };
            let (slots, at) = slots(&list, (&src, 0), Some((&src, 48)), &ask).expect("slots");
            assert!(meta(&list, meta_gpu, 0, 192));
            crate::barriers::record_globals(&list.list, &[crate::barriers::MESH_EMU_META]);
            // SAFETY: an open list; our root signature and pipeline; live buffers.
            unsafe {
                let l = &list.list;
                l.SetComputeRootSignature(&counting.root);
                l.SetPipelineState(&counting.pso);
                l.SetComputeRootUnorderedAccessView(0, meta_gpu);
                l.ExecuteIndirect(&dispatch, 3, &slots, at, None, 0);
            }
            crate::barriers::record_globals(&list.list, &[crate::barriers::MESH_EMU_META]);
            assert!(meta(&list, meta_gpu, 1, capacity));
            crate::barriers::record_globals(&list.list, &[crate::barriers::MESH_EMU_ARGS]);
            let back = host.read_back_buffer(Pool::ReadBack, 16).expect("read back buffer");
            crate::barriers::wait(&list, crate::barriers::Wait::CopyBefore);
            // SAFETY: an open list; live buffers holding the range.
            unsafe { list.list.CopyBufferRegion(&back, 0, &meta_buffer, 0, 16) };
            list.close();
            host.execute(&[&list]);
            let mut read = std::ptr::null_mut();
            // SAFETY: the list has run; the mapping spans 16 bytes.
            let got = unsafe {
                back.Map(0, None, Some(&mut read)).expect("map");
                std::slice::from_raw_parts(read.cast::<u32>(), 4).to_vec()
            };
            // Record 0's five groups; record 1 not filled; record 2 past the count.
            assert_eq!(got, [192, groups, 0, 0], "capacity {capacity}");
        }
    }
}
