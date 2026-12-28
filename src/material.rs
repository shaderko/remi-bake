use crate::{Geometry, V};

/// Linear RGB texels in bottom-up row order.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<V>,
}

impl Image {
    pub(crate) fn validate(&self) -> bool {
        self.width.checked_mul(self.height) == Some(self.pixels.len())
            && !self.pixels.is_empty()
            && self.pixels.iter().all(|c| c.finite())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Texture {
    pub image: usize,
    pub repeat: bool,
    pub nearest: bool,
    /// None selects RGB, or luminance for a scalar material input.
    pub channel: Option<usize>,
}
impl Texture {
    fn sample(self, images: &[Image], uv: [f32; 2]) -> V {
        let img = &images[self.image];
        let coord = |u: f32, n: usize| {
            let v = if self.repeat {
                u.rem_euclid(1.)
            } else {
                u.clamp(0., 1.)
            };
            v * n as f32 - 0.5
        };
        let x = coord(uv[0], img.width);
        let y = coord(uv[1], img.height);
        let index = |i: isize, n: usize| {
            if self.repeat {
                i.rem_euclid(n as isize) as usize
            } else {
                i.clamp(0, n as isize - 1) as usize
            }
        };
        let read = |a, b| img.pixels[index(b, img.height) * img.width + index(a, img.width)];
        let value = if self.nearest {
            read((x + 0.5) as isize, (y + 0.5) as isize)
        } else {
            let (i, j) = (x.floor() as isize, y.floor() as isize);
            let (u, v) = (x - i as f32, y - j as f32);
            let a = read(i, j) * (1. - u) + read(i + 1, j) * u;
            let b = read(i, j + 1) * (1. - u) + read(i + 1, j + 1) * u;
            a * (1. - v) + b * v
        };
        self.channel.map_or(value, |c| V::splat(value.axis(c)))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Input {
    Constant(V),
    Texture(Texture),
    VertexColor,
}
impl Input {
    pub(crate) fn valid(self, n: usize) -> bool {
        match self {
            Self::Constant(v) => v.finite(),
            Self::Texture(t) => t.image < n && t.channel.is_none_or(|c| c < 3),
            Self::VertexColor => true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub diffuse: Input,
    pub roughness: Input,
    pub metallic: Input,
    pub normal: Option<Texture>,
    pub normal_strength: f32,
}
impl Default for Material {
    fn default() -> Self {
        Self {
            diffuse: Input::Constant(V::splat(0.8)),
            roughness: Input::Constant(V::splat(0.5)),
            metallic: Input::Constant(V::splat(0.)),
            normal: None,
            normal_strength: 1.,
        }
    }
}
impl Material {
    pub(crate) fn validate(&self, n: usize) -> bool {
        [self.diffuse, self.roughness, self.metallic]
            .iter()
            .all(|v| v.valid(n))
            && self.normal.is_none_or(|t| Input::Texture(t).valid(n))
            && self.normal_strength.is_finite()
    }
}
pub struct Surface<'a> {
    pub uv: [f32; 2],
    pub color: V,
    pub images: &'a [Image],
}
impl Surface<'_> {
    pub fn rgb(&self, input: Input) -> V {
        match input {
            Input::Constant(c) => c,
            Input::Texture(t) => t.sample(self.images, self.uv),
            Input::VertexColor => self.color,
        }
    }
    pub fn scalar(&self, input: Input) -> u8 {
        (self.rgb(input).dot(V(0.2126, 0.7152, 0.0722)) * 255. + 0.5) as u8
    }
    pub fn normal(&self, mat: &Material, g: &Geometry, w: V, n: V) -> V {
        let Some(texture) = mat.normal else { return n };
        let V(x, y, z) = texture.sample(self.images, self.uv) * 2. - V::splat(1.);
        let (t, b) = g.basis(w, n);
        let detail = (t * x + b * y + n * z).unit(n);
        (n + (detail - n) * mat.normal_strength).unit(n)
    }
}

pub fn linear_to_srgb(v: V) -> [u8; 3] {
    let encode = |c: f32| {
        if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * c.powf(1. / 2.4) - 0.055
        }
    };
    V(encode(v.0), encode(v.1), encode(v.2)).bytes()
}
