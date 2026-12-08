use larp_shader::gfx10::{Fields, Operand, decode};

#[test]
fn operandless_vop1_keeps_the_next_instruction() {
    for opcode in [0, 0x1b, 0x41] {
        for src in 0..512 {
            let words = [0x7e00_0000u32 | (opcode << 9) | src, 0xbf81_0000];
            let code = words.map(u32::to_le_bytes).concat();
            let decoded = decode(&code).expect("two instructions");
            assert_eq!(decoded.len(), 2);
            assert_eq!((decoded[1].offset, decoded[1].name()), (4, Some("s_endpgm")));
        }
    }
    let code = [0x7e00_02ffu32, 123, 0xbf81_0000].map(u32::to_le_bytes).concat();
    assert_eq!(decode(&code).unwrap()[1].offset, 8);
}

#[test]
fn vop3_cmpx_writes_exec_in_either_wave_size() {
    let code = [0xd411_0005u32, 0x0001_e501, 0xbf81_0000].map(u32::to_le_bytes).concat();
    let decoded = decode(&code).unwrap();
    assert_eq!(decoded[0].name(), Some("v_cmpx_lt_f32"));
    for (wave64, dwords) in [(false, 1), (true, 2)] {
        let Fields::Valu(v) = decoded[0].fields(wave64) else {
            panic!("expected a VALU instruction");
        };
        assert_eq!(v.dst, Some(Operand::Scalar { code: 126, dwords }));
    }
}
