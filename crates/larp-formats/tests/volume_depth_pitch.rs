use larp_formats::texture::{Desc, Dimension, Error, Layout, Swizzle};

#[test]
fn volume_depth_pitch_must_cover_the_last_active_row() {
    let pixels = [1, 2, 0xcc, 0xcc, 3, 4, 5, 6, 0xcc, 0xcc, 7, 8];
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 2,
            width: 2,
            height: 2,
            mips: 2,
            element_bytes: 1,
            block: 1,
            samples: 1,
            swizzle,
        })
        .unwrap();
        let mut tiled = vec![0xaa; layout.size as usize];
        let mut back = [0xcc; 12];
        for pitch in [0, 5] {
            assert_eq!(
                layout.tile(&mut tiled, 0, 0, &pixels, 4, pitch),
                Err(Error::TooSmall)
            );
            assert!(tiled.iter().all(|&b| b == 0xaa));
            assert_eq!(
                layout.detile(&tiled, 0, 0, &mut back, 4, pitch),
                Err(Error::TooSmall)
            );
            assert_eq!(back, [0xcc; 12]);
        }
        // The next slice may start immediately after the last active pixel.
        layout.tile(&mut tiled, 0, 0, &pixels, 4, 6).unwrap();
        layout.detile(&tiled, 0, 0, &mut back, 4, 6).unwrap();
        assert_eq!(back, pixels);
        // Mip 1 has only one slice and needs no depth pitch.
        layout.tile(&mut tiled, 1, 0, &[42], 1, 0).unwrap();
        let mut mip = [0];
        layout.detile(&tiled, 1, 0, &mut mip, 1, 0).unwrap();
        assert_eq!(mip, [42]);
    }
}
