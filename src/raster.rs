//! Bin by row so workers write disjoint output slices. UV V=0 is row zero.
use crate::{Geometry, V};
#[derive(Clone, Copy)]
pub struct Span {
    pub id: usize,
    start: usize,
    end: usize,
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    inv: f64,
}

pub fn bins(target: &[Geometry], size: usize) -> (Vec<Span>, Vec<Vec<usize>>) {
    let mut spans = Vec::with_capacity(target.len());
    let mut rows = vec![Vec::new(); size];
    for (id, g) in target.iter().enumerate() {
        let [a, b, c] = g.uvs.map(|v| v.map(|u| f64::from(u) * size as f64 - 0.5));
        let det = (a[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (a[1] - c[1]);
        if det.abs() < 1e-14 {
            continue;
        }
        let range = |axis: usize| {
            let lo = (a[axis].min(b[axis]).min(c[axis]).ceil() as usize).min(size);
            let hi = ((a[axis].max(b[axis]).max(c[axis]).floor() + 1.) as usize).min(size);
            lo..hi
        };
        let x = range(0);
        let span = Span {
            id,
            start: x.start,
            end: x.end,
            a,
            b,
            c,
            inv: 1. / det,
        };
        for r in &mut rows[range(1)] {
            r.push(spans.len());
        }
        spans.push(span);
    }
    (spans, rows)
}
impl Span {
    pub fn visit(&self, y: usize, mut emit: impl FnMut(usize, V)) {
        let Self {
            start,
            end,
            a,
            b,
            c,
            inv,
            ..
        } = *self;
        let dy = y as f64 - c[1];
        for x in start..end {
            let dx = x as f64 - c[0];
            let u = ((b[1] - c[1]) * dx - (b[0] - c[0]) * dy) * inv;
            let v = ((a[0] - c[0]) * dy - (a[1] - c[1]) * dx) * inv;
            let w = 1. - u - v;
            if u.min(v).min(w) >= -1e-9 {
                emit(x, V(u as f32, v as f32, w as f32));
            }
        }
    }
}
