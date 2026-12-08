//! Pixel shaders for a host without barycentrics ([`super::barycentrics_supported`],
//! RX 5000 and RX 500, from VIctory, victory-rx580): no translation declares
//! `SV_Barycentrics` or asks for the barycentrics feature, which the host refuses in
//! every pipeline; with them the same programs keep the exact path.

use super::container::{self, SigElement};
use super::lower::TEST_BARYCENTRICS;
use super::{HostShader, validator};
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, PsInput, StageIo, Usage};
use crate::{ShaderError, io, ir, resource, structure};

/// `SPI_PS_INPUT_ADDR` bit: PERSP_CENTER (v0, v1: i and j).
const PERSP_CENTER: u32 = 1 << 1;
/// `SFI0`'s barycentrics feature.
const BARYCENTRICS: u64 = 0x2_0000;
const S_ENDPGM: u32 = 0xBF81_0000;

/// `exp mrt0, v<r>, v<r>, v<r>, v<r> done vm`.
fn exp_mrt0(r: u32) -> [u32; 2] {
    [0xF800_180F, r * 0x0101_0101]
}

/// VOP2 `v_add_f32 v<dst>, v<a>, v<b>`.
fn v_add_f32(dst: u32, a: u32, b: u32) -> u32 {
    3 << 25 | dst << 17 | b << 9 | (256 + a)
}

fn element(name: &str, kind: u8, row: Option<u32>, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row,
        col: 0,
        cols,
        usage: 0,
        half: false,
    }
}

/// A pixel program over `words` with PERSP_CENTER's i and j, one float4 TEXCOORD0
/// (attr 0, row 0), and the console's input signature `inputs`; translated with
/// host barycentrics `bary`.
fn pixel(words: &[u32], inputs: &[SigElement], bary: bool) -> Result<HostShader, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0b1111,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: PERSP_CENTER,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut target = element("SV_Target", 16, Some(0), 4);
    target.usage = 15;
    let isg1 = container::signature(inputs, true);
    let osg1 = container::signature(&[target], false);
    let bytes = container::build(&[(b"ISG1", &isg1), (b"OSG1", &osg1)]);
    let c = Container::parse(&bytes)?;
    let was = TEST_BARYCENTRICS.replace(Some(bary));
    let translated = (|| {
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let res = resource::track(&p, &native.layout, native.stage, None)?;
        let io = io::raise(&p, &native)?;
        let st = structure::structure(&p)?;
        super::emit(&c, &native, &p, &st, &io, &res)
    })();
    TEST_BARYCENTRICS.set(was);
    translated
}

fn texcoord() -> SigElement {
    element("TEXCOORD", 0, Some(0), 4)
}

/// The translation's `SFI0` features and `ISG1` elements.
fn parts(shader: &HostShader) -> (u64, Vec<SigElement>) {
    let c = Container::parse(&shader.dxil).unwrap();
    let sfi0 = c.part(FourCC::SFI0).unwrap().data.try_into().unwrap();
    (u64::from_le_bytes(sfi0), super::signature(c.part(FourCC::ISG1).unwrap().data).unwrap())
}

fn declares_barycentrics(shader: &HostShader) -> bool {
    let (features, inputs) = parts(shader);
    features & BARYCENTRICS != 0 || inputs.iter().any(|e| e.kind == 28)
}

#[cfg(windows)]
fn validate(what: &str, shader: &HostShader) {
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v.validate(&mut shader.dxil.clone()).unwrap_or_else(|e| panic!("{what}: {e}")),
        Err(e) => eprintln!("{what}: no validator ({e}); not validated"),
    }
}

/// Each program, with host barycentrics and without.
fn both(what: &str, words: &[u32], inputs: &[SigElement]) -> [HostShader; 2] {
    [true, false].map(|bary| {
        let s = pixel(words, inputs, bary).unwrap_or_else(|e| panic!("{what} {bary}: {e}"));
        #[cfg(windows)]
        validate(&format!("{what} {bary}"), &s);
        s
    })
}

/// i and j read as plain floats are `SV_Barycentrics` values; without host
/// barycentrics, zero.
#[test]
fn barycentrics_read_as_values_are_zero_without_host_barycentrics() {
    let [e0, e1] = exp_mrt0(2);
    let [with, without] = both("values", &[v_add_f32(2, 0, 1), e0, e1, S_ENDPGM], &[texcoord()]);
    assert!(declares_barycentrics(&with));
    assert!(!declares_barycentrics(&without), "{:?}", parts(&without).1);
}

/// An interpolation with a computed i reads the attribute's vertices
/// (`attributeAtVertex`); without host barycentrics it is the host's interpolation.
#[test]
fn computed_weights_interpolate_without_host_barycentrics() {
    let [e0, e1] = exp_mrt0(2);
    let words = [
        0x1006_00F0, // v_mul_f32 v3, 0.5, v0
        0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        e0,
        e1,
        S_ENDPGM,
    ];
    let [with, without] = both("computed", &words, &[texcoord()]);
    assert!(declares_barycentrics(&with));
    assert!(!declares_barycentrics(&without), "{:?}", parts(&without).1);
}

/// A first half read beside its pair (P0 + i P10 kept as data).
#[test]
fn a_first_half_read_as_data_needs_no_host_barycentrics() {
    let [e0, e1] = exp_mrt0(2);
    let words = [
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0x7E06_0302, // v_mov_b32 v3, v2
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        v_add_f32(2, 2, 3),
        e0,
        e1,
        S_ENDPGM,
    ];
    let [_, without] = both("first half", &words, &[texcoord()]);
    assert!(!declares_barycentrics(&without), "{:?}", parts(&without).1);
}

/// The console's own `SV_Barycentrics` element is left out without host
/// barycentrics, kept with them.
#[test]
fn a_declared_barycentrics_element_is_left_out_without_host_barycentrics() {
    let [e0, e1] = exp_mrt0(2);
    let inputs = [texcoord(), element("SV_Barycentrics", 28, None, 3)];
    let [with, without] = both("declared", &[v_add_f32(2, 0, 1), e0, e1, S_ENDPGM], &inputs);
    assert!(parts(&with).1.iter().any(|e| e.kind == 28));
    assert!(!declares_barycentrics(&without), "{:?}", parts(&without).1);
}

/// Plain interpolation is the same either way.
#[test]
fn plain_interpolation_is_unchanged() {
    let [e0, e1] = exp_mrt0(2);
    let words = [
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        e0,
        e1,
        S_ENDPGM,
    ];
    let [with, without] = both("plain", &words, &[texcoord()]);
    assert!(!declares_barycentrics(&with));
    assert_eq!(with.dxil, without.dxil);
}
