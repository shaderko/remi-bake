//! CPU mesh-to-mesh baker. Source and target share a coordinate system.
mod bvh;
mod material;
mod math;
mod project;
#[cfg(feature = "python")]
mod python;
mod raster;

use bvh::Bvh;
use material::{linear_to_srgb, Surface};
pub use material::{Image, Input, Material, Texture};
pub use math::V;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default)]
pub struct Geometry {
    pub positions: [V; 3],
    pub normals: [V; 3],
    pub tangents: [V; 3],
    pub signs: [f32; 3],
    pub uvs: [[f32; 2]; 3],
}
impl Geometry {
    fn valid(&self) -> bool {
        self.positions
            .iter()
            .chain(&self.normals)
            .chain(&self.tangents)
            .all(|p| p.finite())
            && self
                .signs
                .iter()
                .chain(self.uvs.iter().flatten())
                .all(|f| f.is_finite())
    }
    fn normal(&self, w: V) -> V {
        let [a, b, c] = self.positions;
        w.mix(self.normals)
            .unit((b - a).cross(c - a).unit(V(0., 0., 1.)))
    }
    fn basis(&self, w: V, n: V) -> (V, V) {
        let t = w.mix(self.tangents);
        let t = (t - n * n.dot(t)).unit(n.perpendicular());
        let [a, b, c] = self.signs;
        let sign = if w.dot(V(a, b, c)) < 0. { -1. } else { 1. };
        (t, n.cross(t) * sign)
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Source {
    pub geometry: Geometry,
    pub material: usize,
    pub colors: [V; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub size: usize,
    pub auto_cage: bool,
    /// World-space offset along the target normal.
    pub extrusion: f32,
    /// Travel inward from the cage. Zero means unbounded.
    pub distance: f32,
    pub padding: usize,
    /// Set to zero to skip occlusion entirely.
    pub ao_samples: usize,
    pub diffuse: bool,
    pub roughness: bool,
    pub metallic: bool,
    pub normal: bool,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            size: 2048,
            auto_cage: false,
            extrusion: 0.1,
            distance: 0.,
            padding: 16,
            ao_samples: 16,
            diffuse: true,
            roughness: true,
            metallic: false,
            normal: true,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    Empty,
    Miss,
    Surface,
    Nearest,
    Padding,
}

impl Coverage {
    fn matched(self) -> bool {
        matches!(self, Self::Surface | Self::Nearest)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Pixel {
    pub diffuse: [u8; 3],
    pub normal: [u8; 3],
    pub roughness: u8,
    pub metallic: u8,
    pub ao: u8,
    pub state: Coverage,
}
impl Default for Pixel {
    fn default() -> Self {
        Self {
            diffuse: [0; 3],
            normal: [128, 128, 255],
            roughness: 0,
            metallic: 0,
            ao: 255,
            state: Coverage::Empty,
        }
    }
}
pub struct Maps {
    pub pixels: Vec<Pixel>,
    pub covered: usize,
    pub hits: usize,
    pub nearest_hits: usize,
    pub direct: bool,
    pub extrusion: f32,
    pub distance: f32,
}

struct Scene<'a> {
    source: &'a [Source],
    materials: &'a [Material],
    images: &'a [Image],
    bvh: Bvh,
    direct: bool,
    samples: Vec<V>,
    epsilon: f32,
    settings: Settings,
}

impl Scene<'_> {
    fn visibility(&self, p: V, n: V, skip: usize, index: usize) -> u8 {
        // Rotate a cosine-weighted Fibonacci disk independently per texel.
        let mut h = (index as u32).wrapping_mul(0x9e3779b9);
        h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
        let (s, c) = (h as f32 * (std::f32::consts::TAU / 4294967296.)).sin_cos();
        let a = n.perpendicular();
        let t = a * c + n.cross(a) * s;
        let b = n.cross(t);
        let origin = p + n * self.epsilon;
        let mut open = 0;
        let count = self.settings.ao_samples;
        let start = (h as usize & 15) * count;
        for &V(x, y, z) in &self.samples[start..start + count] {
            let dir = t * x + b * y + n * z;
            if self
                .bvh
                .trace::<true>(origin, dir, f32::INFINITY, skip)
                .is_none()
            {
                open += 1;
            }
        }
        ((255 * open + count / 2) / count) as u8
    }

    fn shade(&self, id: usize, target: &Geometry, w: V, index: usize) -> Pixel {
        let cfg = self.settings;
        let p = w.mix(target.positions);
        let n = target.normal(w);
        let mut pixel = Pixel {
            state: Coverage::Miss,
            ..Pixel::default()
        };
        let Some((hit, nearest)) = self.project(id, p, n, w) else {
            return pixel;
        };
        let source = &self.source[hit.id];
        let g = &source.geometry;
        let m = &self.materials[source.material];
        let h = hit.weights;
        let uv = std::array::from_fn(|k| h.dot(V(g.uvs[0][k], g.uvs[1][k], g.uvs[2][k])));
        let surf = Surface {
            uv,
            color: h.mix(source.colors),
            images: self.images,
        };
        if cfg.diffuse {
            pixel.diffuse = linear_to_srgb(surf.rgb(m.diffuse));
        }
        if cfg.roughness {
            pixel.roughness = surf.scalar(m.roughness);
        }
        if cfg.metallic {
            pixel.metallic = surf.scalar(m.metallic);
        }
        if cfg.normal || cfg.ao_samples > 0 {
            let sn = g.normal(h);
            if cfg.normal {
                let detail = surf.normal(m, g, h, sn);
                let (t, b) = target.basis(w, n);
                let local = V(t.dot(detail), b.dot(detail), n.dot(detail));
                pixel.normal = (local * 0.5 + V::splat(0.5)).bytes();
            }
            if cfg.ao_samples > 0 {
                pixel.ao = self.visibility(h.mix(g.positions), sn, hit.id, index);
            }
        }
        pixel.state = if nearest {
            Coverage::Nearest
        } else {
            Coverage::Surface
        };
        pixel
    }
}

/// A small range filter suppresses Monte Carlo noise without averaging
/// across empty UVs, hard creases or sharp occlusion changes.
fn filter_ao(pixels: &mut [Pixel], size: usize) {
    let mut output = vec![255u8; pixels.len()];
    output
        .par_chunks_mut(size)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let p = &pixels[y * size + x];
                if !p.state.matched() {
                    continue;
                }
                let mut weight = 0;
                let mut total = 0;
                for v in y.saturating_sub(1)..=(y + 1).min(size - 1) {
                    for u in x.saturating_sub(1)..=(x + 1).min(size - 1) {
                        let q = &pixels[v * size + u];
                        if !q.state.matched()
                            || p.ao.abs_diff(q.ao) > 64
                            || p.normal
                                .iter()
                                .zip(q.normal)
                                .any(|(a, b)| a.abs_diff(b) > 32)
                        {
                            continue;
                        }
                        let w = (1 + u32::from(v == y)) * (1 + u32::from(u == x));
                        weight += w;
                        total += w * q.ao as u32;
                    }
                }
                *out = ((total + weight / 2) / weight) as u8;
            }
        });
    for (p, value) in pixels.iter_mut().zip(output) {
        p.ao = value;
    }
}

/// Expand each frontier into unoccupied UV space only. Never cover a ray miss.
fn pad(pixels: &mut [Pixel], size: usize, radius: usize) {
    if radius == 0 {
        return;
    }
    let neighbors = |i: usize| {
        let x = i % size;
        let y = i / size;
        (y.saturating_sub(1)..=(y + 1).min(size - 1)).flat_map(move |row| {
            (x.saturating_sub(1)..=(x + 1).min(size - 1)).map(move |col| row * size + col)
        })
    };
    let mut frontier: Vec<_> = (0..pixels.len())
        .filter(|&i| {
            pixels[i].state.matched() && neighbors(i).any(|j| pixels[j].state == Coverage::Empty)
        })
        .collect();
    let mut next = Vec::new();
    for _ in 0..radius {
        if frontier.is_empty() {
            break;
        }
        // Prefer edge-adjacent texels so a straight border does not drift
        // diagonally by one texel per padding step.
        for diagonal in [false, true] {
            for &i in &frontier {
                for j in neighbors(i) {
                    if pixels[j].state == Coverage::Empty
                        && (i % size != j % size && i / size != j / size) == diagonal
                    {
                        pixels[j] = Pixel {
                            state: Coverage::Padding,
                            ..pixels[i]
                        };
                        next.push(j);
                    }
                }
            }
        }
        frontier.clear();
        std::mem::swap(&mut frontier, &mut next);
    }
}

pub fn bake(
    source: &[Source],
    target: &[Geometry],
    materials: &[Material],
    images: &[Image],
    settings: Settings,
    mut progress: impl FnMut(&str, f32) -> Result<(), String>,
) -> Result<Maps, String> {
    let size = settings.size;
    if !(1..=8192).contains(&size)
        || settings.padding > 128
        || settings.ao_samples > 1024
        || [settings.extrusion, settings.distance]
            .iter()
            .any(|d| !d.is_finite() || *d < 0.)
    {
        return Err("Invalid bake size, padding, samples or projection distance".into());
    }
    if source.is_empty()
        || target.is_empty()
        || !source.iter().all(|s| {
            s.geometry.valid()
                && s.material < materials.len()
                && s.colors.iter().all(|c| c.finite())
        })
        || !target.iter().all(|g| g.valid())
    {
        return Err("Expected non-empty finite meshes with valid material indices".into());
    }
    if !images.iter().all(Image::validate) || !materials.iter().all(|m| m.validate(images.len())) {
        return Err("Invalid material or texture".into());
    }
    progress("Building source BVH", 0.)?;
    let bvh = Bvh::new(source)?;
    let epsilon = bvh.diagonal() * 2e-6;
    let direct = settings.auto_cage
        && source.len() == target.len()
        && source
            .iter()
            .zip(target)
            .all(|(s, t)| s.geometry.positions == t.positions);
    let mut settings = settings;
    if settings.auto_cage {
        let reach = if direct {
            0.
        } else {
            project::reach(&bvh, target)
        };
        settings.extrusion = reach;
        settings.distance = 2. * reach;
    }
    // Stratify the radial offset too, so very shallow occlusion remains
    // represented even at low sample counts.
    let samples = (0..16 * settings.ao_samples)
        .map(|i| {
            let k = i % settings.ao_samples;
            let jitter = ((i / settings.ao_samples) as f32 + 0.5) / 16.;
            let r2 = (k as f32 + jitter) / settings.ao_samples as f32;
            let (s, c) = (k as f32 * 2.3999631).sin_cos();
            V(r2.sqrt() * c, r2.sqrt() * s, (1. - r2).sqrt())
        })
        .collect();
    let scene = Scene {
        source,
        materials,
        images,
        bvh,
        direct,
        samples,
        epsilon,
        settings,
    };
    let (spans, bins) = raster::bins(target, size);
    let mut pixels = vec![Pixel::default(); size * size];
    let batch = size.div_ceil(16).max(64);
    for (i, rows) in pixels.chunks_mut(size * batch).enumerate() {
        progress(
            "Projecting mesh",
            0.05 + 0.9 * (i * batch) as f32 / size as f32,
        )?;
        rows.par_chunks_mut(size).enumerate().for_each(|(j, row)| {
            let y = i * batch + j;
            for &index in &bins[y] {
                let span = &spans[index];
                span.visit(y, |x, w| {
                    row[x] = scene.shade(span.id, &target[span.id], w, y * size + x)
                });
            }
        });
    }
    let covered = pixels.iter().filter(|p| p.state != Coverage::Empty).count();
    let nearest_hits = pixels
        .iter()
        .filter(|p| p.state == Coverage::Nearest)
        .count();
    let hits = pixels
        .iter()
        .filter(|p| p.state == Coverage::Surface)
        .count()
        + nearest_hits;
    if covered == 0 {
        return Err("Target UVs cover no texel centers".into());
    }
    progress("Padding islands", 0.95)?;
    if (1..=32).contains(&settings.ao_samples) {
        filter_ao(&mut pixels, size);
    }
    pad(&mut pixels, size, settings.padding);
    progress("Done", 1.)?;
    Ok(Maps {
        pixels,
        covered,
        hits,
        nearest_hits,
        direct,
        extrusion: settings.extrusion,
        distance: settings.distance,
    })
}
