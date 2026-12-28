use crate::{
    bvh::{Bvh, Hit},
    Geometry, Scene, V,
};
use rayon::prelude::*;

/// Estimate a local search radius on the union of all input objects. Sampling
/// triangle interiors as well as vertices catches decimation between landmarks.
pub fn reach(bvh: &Bvh, target: &[Geometry]) -> f32 {
    let mut lo = V::splat(f32::INFINITY);
    let mut hi = V::splat(f32::NEG_INFINITY);
    for tri in target {
        for &p in &tri.positions {
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    let diagonal = (hi - lo).length();
    let mut gaps: Vec<_> = target
        .par_iter()
        .step_by(target.len().div_ceil(1024))
        .flat_map_iter(|g| {
            let [a, b, c] = g.positions;
            [a, b, c, (a + b + c) * (1. / 3.)].into_iter()
        })
        .filter_map(|p| {
            bvh.nearest(p, f32::INFINITY, |_, _| true)
                .map(|h| h.distance)
        })
        .collect();
    gaps.sort_unstable_by(f32::total_cmp);
    let gap = gaps
        .get(gaps.len().saturating_sub(1) * 98 / 100)
        .copied()
        .unwrap_or_default();
    (2. * gap).max(diagonal * 0.002).min(diagonal * 0.25)
}

impl Scene<'_> {
    pub fn project(&self, id: usize, p: V, n: V, w: V) -> Option<(Hit, bool)> {
        if self.direct {
            return Some((
                Hit {
                    id,
                    distance: 0.,
                    weights: w,
                },
                false,
            ));
        }
        let cfg = self.settings;
        if !cfg.auto_cage {
            let limit = if cfg.distance == 0. {
                f32::INFINITY
            } else {
                cfg.distance
            };
            return self
                .bvh
                .trace::<false>(p + n * cfg.extrusion, n * (-1.), limit, usize::MAX)
                .map(|h| (h, false));
        }
        // Start near the target and search both ways to avoid projecting a
        // farther surface over a close one in folds and narrow gaps.
        let compatible = |h: &Hit| self.source[h.id].geometry.normal(h.weights).dot(n) > 0.;
        let inner = self
            .bvh
            .trace::<false>(p + n * self.epsilon, n * (-1.), cfg.extrusion, usize::MAX)
            .filter(compatible);
        let limit = inner.as_ref().map_or(cfg.extrusion, |hit| hit.distance);
        let outer = self
            .bvh
            .trace::<false>(p - n * self.epsilon, n, limit, usize::MAX)
            .filter(compatible);
        if let Some(hit) = outer.or(inner) {
            return Some((hit, false));
        }
        // Open boundaries may have a nearby matching point but no intersection.
        self.bvh
            .nearest(p, cfg.distance, |id, w| {
                self.source[id].geometry.normal(w).dot(n) > 0.
            })
            .map(|h| (h, true))
    }
}
