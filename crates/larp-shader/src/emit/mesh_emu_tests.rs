//! Emulated mesh shaders ([`super::emulate_mesh`], from VIctory, victory-rx580): a
//! synthetic console mesh program translates to a compute shader writing its geometry
//! to the output buffer and a pass-through vertex shader, and `dxil.dll`, where there is
//! one, takes both. With emulation off the same program stays a mesh shader.

use super::container::{self, SigElement};
use super::lower::TEST_EMULATE_MESH;
use super::{HostShader, validator};
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo, Usage, VsOutput};
use crate::{ShaderError, io, ir, resource, structure};

/// Corners 0, 1 and 2 (ten bits each).
const TRIANGLE: u32 = 1 << 10 | 2 << 20;
/// Bit 31 culls the primitive.
const CULL: u32 = 1 << 31;

fn element(name: &str, kind: u8, row: u32) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    }
}

/// A one-wave (32-lane) triangle mesh program whose lanes all export primitive `prim`
/// and, as vertex `lane`, the position (lane & 1 ? 3 : -1, lane & 2 ? 1 : -1, 0.5, 1);
/// with `param`, also that position as `TEXCOORD0` (row 1).
fn triangle_mesh(prim: u32, param: bool) -> Result<HostShader, ShaderError> {
    let [x, y] = [4.0f32.to_bits(), 2.0f32.to_bits()];
    let mut words = vec![
        0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0x3604_0281, // v_and_b32 v2, 1, v1
        0x3606_0282, // v_and_b32 v3, 2, v1
        0x7E04_0D02, // v_cvt_f32_u32 v2, v2
        0x7E06_0D03, // v_cvt_f32_u32 v3, v3
        0x1008_04FF, // v_mul_f32 v4, 4.0, v2
        x,
        0x0608_08F3, // v_add_f32 v4, -1.0, v4
        0x100A_06FF, // v_mul_f32 v5, 2.0, v3
        y,
        0x060A_0AF3, // v_add_f32 v5, -1.0, v5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0x7E12_02FF, // v_mov_b32 v9, prim
        prim,
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
    ];
    if param {
        words.extend([0xF800_020F, 0x0706_0504]); // exp param0 v4, v5, v6, v7
    }
    words.extend([
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        0xBF81_0000, // s_endpgm
    ]);
    let outputs = if param {
        vec![VsOutput { usage: Usage::Generic, row: 1, param: 0, fp16: false, pack2: false }]
    } else {
        vec![]
    };
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 10,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs,
            clip_cntl: 0,
            threads: 32,
            max_vertices: 32,
            max_primitives: 32,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut elements = vec![element("SV_Position", 3, 0)];
    if param {
        elements.push(element("TEXCOORD", 0, 1));
    }
    let osg1 = container::signature(&elements, false);
    let bytes = container::build(&[(b"OSG1", &osg1)]);
    let c = crate::dxbc::Container::parse(&bytes)?;
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    super::emit(&c, &native, &p, &st, &io, &res)
}

fn emulated(prim: u32, param: bool) -> HostShader {
    let was = TEST_EMULATE_MESH.replace(Some(true));
    let shader = triangle_mesh(prim, param);
    TEST_EMULATE_MESH.set(was);
    shader.unwrap_or_else(|e| panic!("{prim:#x}: {e}"))
}

#[cfg(windows)]
fn validate(what: &str, dxil: &[u8]) {
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v.validate(&mut dxil.to_vec()).unwrap_or_else(|e| panic!("{what}: {e}")),
        Err(e) => eprintln!("{what}: no validator ({e}); not validated"),
    }
}

/// The compute shader and the pass-through vertex shader of an emulated mesh program
/// validate, with drawn and culled primitives, with and without a parameter.
#[test]
fn emulated_mesh_translates_to_compute_and_a_passthrough_vertex_shader() {
    for param in [false, true] {
        for prim in [TRIANGLE, TRIANGLE | CULL] {
            let ms = emulated(prim, param);
            assert_eq!(ms.stage, HwStage::Ms);
            let emu = ms.mesh_emulation.as_ref().expect("an emulated mesh program");
            assert_eq!((emu.max_vertices, emu.max_primitives), (32, 32));
            // The index words, then 32 vertices of 4 dwords a row.
            let rows = if param { 2 } else { 1 };
            assert_eq!(emu.group_stride_bytes, 4 * 32 + 4 * 32 * 4 * rows);
            #[cfg(windows)]
            {
                validate(&format!("compute {prim:#x} {param}"), &ms.dxil);
                validate(&format!("vertex {prim:#x} {param}"), &emu.vs_dxil);
            }
        }
    }
}

/// Without emulation the program stays a mesh shader, as before.
#[test]
fn native_mesh_keeps_no_emulation() {
    let was = TEST_EMULATE_MESH.replace(Some(false));
    let ms = triangle_mesh(TRIANGLE, true);
    TEST_EMULATE_MESH.set(was);
    let ms = ms.expect("a native mesh program");
    assert!(ms.mesh_emulation.is_none());
    #[cfg(windows)]
    validate("native mesh", &ms.dxil);
}
