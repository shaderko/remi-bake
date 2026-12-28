use remi_bake::{bake, Geometry, Image, Input, Maps, Material, Settings, Source, Texture, V};

fn plane(z: f32) -> Vec<Geometry> {
    let uv = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    [[0, 1, 2], [0, 2, 3]]
        .map(|indices| {
            let uvs = indices.map(|i| uv[i]);
            Geometry {
                positions: uvs.map(|[u, v]| V(u, v, z)),
                uvs,
                normals: [V(0., 0., 1.); 3],
                tangents: [V(1., 0., 0.); 3],
                signs: [1.; 3],
            }
        })
        .to_vec()
}
fn sheet(z: f32, material: usize) -> Vec<Source> {
    plane(z)
        .into_iter()
        .map(|geometry| Source {
            geometry,
            material,
            ..Default::default()
        })
        .collect()
}
fn options() -> Settings {
    Settings {
        size: 32,
        metallic: true,
        auto_cage: true,
        ..Default::default()
    }
}
fn run(
    src: &[Source],
    dst: &[Geometry],
    materials: &[Material],
    imgs: &[Image],
    cfg: Settings,
) -> Maps {
    bake(src, dst, materials, imgs, cfg, |_, _| Ok(())).unwrap()
}
fn color(rgb: V) -> Material {
    Material {
        diffuse: Input::Constant(rgb),
        ..Default::default()
    }
}

#[test]
fn direct_triangles_retain_materials_and_handedness() {
    let mut src = sheet(0., 0);
    src[1].material = 1;
    let mut dst = plane(0.);
    dst[0].signs = [-1.; 3];
    let texture = Texture {
        image: 0,
        repeat: true,
        nearest: false,
        channel: None,
    };
    let mat = Material {
        normal: Some(texture),
        roughness: Input::Texture(Texture {
            channel: Some(1),
            ..texture
        }),
        metallic: Input::Constant(V::splat(0.25)),
        ..color(V(0.5, 0., 0.))
    };
    let img = Image {
        width: 1,
        height: 1,
        pixels: vec![V(0.5, 1., 0.5)],
    };
    let maps = run(&src, &dst, &[mat, color(V(0., 1., 0.))], &[img], options());
    assert!(maps.direct);
    assert_eq!((maps.covered, maps.hits), (1024, 1024));
    let p = maps.pixels[18];
    assert_eq!(p.diffuse, [188, 0, 0]);
    assert_eq!(p.normal, [128, 0, 128]);
    assert_eq!((p.roughness, p.metallic, p.ao), (255, 64, 255));
    assert_eq!(maps.pixels[18 * 32].diffuse, [0, 255, 0]);
}

#[test]
fn open_surface_recovery_and_strict_manual_bounds() {
    let mut src = sheet(0.05, 0);
    for tri in &mut src {
        for p in &mut tri.geometry.positions {
            p.0 += 0.05;
        }
    }
    let dst = plane(0.);
    let mats = [Material::default()];
    let maps = run(&src, &dst, &mats, &[], options());
    assert!(maps.nearest_hits > 0 && maps.hits == 1024);
    let cfg = Settings {
        auto_cage: false,
        extrusion: 0.01,
        distance: 0.02,
        ..options()
    };
    assert_eq!(run(&src, &dst, &mats, &[], cfg).hits, 0);
    assert_eq!(run(&sheet(10., 0), &dst, &mats, &[], options()).hits, 0);
}

#[test]
fn nearest_layer_and_visibility_are_independent() {
    let mut src = sheet(0.01, 0);
    for i in 1..8 {
        src.extend(sheet(0.01 + i as f32 * 0.005, 1));
    }
    let mats = [color(V(1., 0., 0.)), color(V(0., 1., 0.))];
    let dst = plane(0.);
    let a = run(&src, &dst, &mats, &[], options());
    let b = run(&src, &dst, &mats, &[], options());
    assert!(a.pixels.iter().all(|p| p.diffuse == [255, 0, 0]));
    assert!(a.pixels[16 * 32 + 16].ao < 8);
    assert!(a.pixels.iter().zip(b.pixels).all(|(p, q)| p.ao == q.ao));
}

#[test]
fn vertex_colors_and_finite_padding() {
    let mut src = sheet(0., 0);
    for tri in &mut src {
        tri.colors = tri.geometry.positions;
    }
    let mut dst = plane(0.);
    for tri in &mut dst {
        tri.uvs = tri.uvs.map(|uv| uv.map(|v| 0.25 + 0.5 * v));
    }
    let mat = Material {
        diffuse: Input::VertexColor,
        ..Default::default()
    };
    let m = run(
        &src,
        &dst,
        &[mat],
        &[],
        Settings {
            padding: 2,
            ao_samples: 0,
            ..options()
        },
    );
    assert_eq!(m.hits, 256);
    assert_eq!(m.pixels[16 * 32 + 5].diffuse, [0; 3]);
    assert_eq!(m.pixels[16 * 32 + 6].diffuse, m.pixels[16 * 32 + 8].diffuse);
    assert!(m.pixels[16 * 32 + 20].diffuse[0] > m.pixels[16 * 32 + 8].diffuse[0]);
}

#[test]
fn invalid_inputs_and_cancellation() {
    let src = sheet(0., 0);
    let dst = plane(0.);
    let mats = [Material::default()];
    let result = bake(&src, &dst, &mats, &[], options(), |_, _| {
        Err("cancelled".into())
    });
    assert_eq!(result.err().unwrap(), "cancelled");
    assert!(bake(&src, &dst, &[], &[], options(), |_, _| Ok(())).is_err());
    let mut invalid = dst.clone();
    invalid[1].uvs[2][1] = f32::NAN;
    assert!(bake(&src, &invalid, &mats, &[], options(), |_, _| Ok(())).is_err());
    let mut invalid = dst.clone();
    for g in &mut invalid {
        g.uvs = [[0.; 2]; 3];
    }
    assert!(bake(&src, &invalid, &mats, &[], options(), |_, _| Ok(())).is_err());
}
