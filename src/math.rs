use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V(pub f32, pub f32, pub f32);

impl V {
    pub fn dot(self, b: Self) -> f32 {
        self.0 * b.0 + self.1 * b.1 + self.2 * b.2
    }
    pub fn cross(self, b: Self) -> Self {
        Self(
            self.1 * b.2 - self.2 * b.1,
            self.2 * b.0 - self.0 * b.2,
            self.0 * b.1 - self.1 * b.0,
        )
    }
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn unit(self, fallback: Self) -> Self {
        let n = self.length();
        if n > 1e-30 && n.is_finite() {
            self * (1. / n)
        } else {
            fallback
        }
    }
    pub fn finite(self) -> bool {
        self.0.is_finite() && self.1.is_finite() && self.2.is_finite()
    }
    pub fn axis(self, i: usize) -> f32 {
        [self.0, self.1, self.2][i]
    }
    pub fn bytes(self) -> [u8; 3] {
        [self.0, self.1, self.2].map(|x| (255. * x + 0.5) as u8)
    }
}

impl Add for V {
    type Output = V;
    fn add(self, b: V) -> V {
        V(self.0 + b.0, self.1 + b.1, self.2 + b.2)
    }
}
impl Sub for V {
    type Output = V;
    fn sub(self, b: V) -> V {
        V(self.0 - b.0, self.1 - b.1, self.2 - b.2)
    }
}
impl Mul<f32> for V {
    type Output = V;
    fn mul(self, b: f32) -> V {
        V(self.0 * b, self.1 * b, self.2 * b)
    }
}

impl V {
    pub fn splat(x: f32) -> Self {
        Self(x, x, x)
    }
    pub fn min(self, b: Self) -> Self {
        Self(self.0.min(b.0), self.1.min(b.1), self.2.min(b.2))
    }
    pub fn max(self, b: Self) -> Self {
        Self(self.0.max(b.0), self.1.max(b.1), self.2.max(b.2))
    }
    pub fn times(self, b: Self) -> Self {
        Self(self.0 * b.0, self.1 * b.1, self.2 * b.2)
    }
    pub fn mix(self, a: [Self; 3]) -> Self {
        a[0] * self.0 + a[1] * self.1 + a[2] * self.2
    }
    pub fn perpendicular(self) -> Self {
        let axis = if self.2.abs() < 0.9 {
            V(0., 0., 1.)
        } else {
            V(0., 1., 0.)
        };
        axis.cross(self).unit(V(1., 0., 0.))
    }
}
