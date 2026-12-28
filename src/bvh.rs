//! Flat binned-SAH hierarchy. Leaf triangles carry their original attribute index.
use crate::{Source, V};

#[derive(Clone, Copy)]
struct Bounds {
    lo: V,
    hi: V,
}

impl Bounds {
    const EMPTY: Self = Self {
        lo: V(f32::INFINITY, f32::INFINITY, f32::INFINITY),
        hi: V(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
    };
    fn extend(&mut self, p: V) {
        self.lo = self.lo.min(p);
        self.hi = self.hi.max(p);
    }
    fn join(&mut self, other: Self) {
        self.lo = self.lo.min(other.lo);
        self.hi = self.hi.max(other.hi);
    }
    fn area(self) -> f32 {
        let V(x, y, z) = self.hi - self.lo;
        x * y + y * z + z * x
    }
    #[inline(always)]
    fn intersects(self, ray: &Ray, max: f32) -> bool {
        let a = (self.lo - ray.origin).times(ray.inv);
        let b = (self.hi - ray.origin).times(ray.inv);
        let near = a.min(b);
        let far = a.max(b);
        near.0.max(near.1).max(near.2).max(0.) <= far.0.min(far.1).min(far.2).min(max)
    }
}

struct Ray {
    origin: V,
    dir: V,
    inv: V,
}
impl Ray {
    fn new(origin: V, dir: V) -> Self {
        // Saturation keeps a ray exactly in a slab from producing 0 * infinity.
        let inv = |d: f32| d.recip().clamp(-1e30, 1e30);
        Self {
            origin,
            dir,
            inv: V(inv(dir.0), inv(dir.1), inv(dir.2)),
        }
    }
}

struct Primitive {
    p: V,
    u: V,
    v: V,
    id: usize,
}
impl Primitive {
    fn center(&self) -> V {
        self.p + (self.u + self.v) * (1. / 3.)
    }
    fn bounds(&self) -> Bounds {
        let mut b = Bounds {
            lo: self.p,
            hi: self.p,
        };
        b.extend(self.p + self.u);
        b.extend(self.p + self.v);
        b
    }
    #[inline(always)]
    fn intersect(&self, ray: &Ray, hit: &mut Hit) -> bool {
        let p = ray.dir.cross(self.v);
        let det = self.u.dot(p);
        if det.abs() < 1e-30 {
            return false;
        }
        let s = ray.origin - self.p;
        let u = s.dot(p) / det;
        if !(-1e-6..=1.000001).contains(&u) {
            return false;
        }
        let q = s.cross(self.u);
        let v = ray.dir.dot(q) / det;
        if v < -1e-6 || u + v > 1.000001 {
            return false;
        }
        let t = self.v.dot(q) / det;
        if t >= 0. && t <= hit.distance {
            *hit = Hit {
                distance: t,
                id: self.id,
                weights: V(1. - u - v, u, v),
            };
            return true;
        }
        false
    }
}
pub(crate) struct Hit {
    pub id: usize,
    pub weights: V,
    pub distance: f32,
}
struct Node {
    bounds: Bounds,
    first: usize,
    count: usize,
    axis: usize,
}
impl Node {
    fn leaf(first: usize, count: usize) -> Self {
        Self {
            bounds: Bounds::EMPTY,
            first,
            count,
            axis: 0,
        }
    }
}
pub(crate) struct Bvh {
    nodes: Vec<Node>,
    prims: Vec<Primitive>,
}

impl Bvh {
    pub fn new(source: &[Source]) -> Result<Self, String> {
        let prims: Vec<_> = source
            .iter()
            .enumerate()
            .filter_map(|(id, s)| {
                let [p, b, c] = s.geometry.positions;
                let (u, v) = (b - p, c - p);
                (u.cross(v).length() > 1e-25).then_some(Primitive { p, u, v, id })
            })
            .collect();
        if prims.is_empty() {
            return Err("Source has no non-degenerate triangles".into());
        }
        let mut bvh = Self {
            nodes: vec![Node::leaf(0, prims.len())],
            prims,
        };
        bvh.build(0, 0);
        Ok(bvh)
    }
    pub fn diagonal(&self) -> f32 {
        (self.nodes[0].bounds.hi - self.nodes[0].bounds.lo).length()
    }

    fn build(&mut self, i: usize, depth: usize) {
        const BINS: usize = 12;
        let node = &mut self.nodes[i];
        let (start, n) = (node.first, node.count);
        let prims = &mut self.prims[start..start + n];
        let mut centers = Bounds::EMPTY;
        for p in prims.iter() {
            node.bounds.join(p.bounds());
            centers.extend(p.center());
        }
        if n <= 5 || depth >= 60 {
            return;
        }
        let size = centers.hi - centers.lo;
        let axis = if size.0 >= size.1.max(size.2) {
            0
        } else if size.1 >= size.2 {
            1
        } else {
            2
        };
        let extent = size.axis(axis);
        if extent <= 1e-30 {
            return;
        }
        let bin = |p: &Primitive| {
            let offset = p.center().axis(axis) - centers.lo.axis(axis);
            ((offset * (BINS as f32 / extent)) as usize).min(BINS - 1)
        };
        let mut bins = [(Bounds::EMPTY, 0usize); BINS];
        for p in prims.iter() {
            let (b, count) = &mut bins[bin(p)];
            b.join(p.bounds());
            *count += 1;
        }
        let mut costs = [0.; BINS - 1];
        let mut bounds = Bounds::EMPTY;
        let mut count = 0;
        for k in 0..BINS - 1 {
            bounds.join(bins[k].0);
            count += bins[k].1;
            costs[k] = bounds.area() * count as f32;
        }
        bounds = Bounds::EMPTY;
        count = 0;
        let mut best = f32::INFINITY;
        let mut split = 0;
        for k in (1..BINS).rev() {
            bounds.join(bins[k].0);
            count += bins[k].1;
            let cost = costs[k - 1] + bounds.area() * count as f32;
            if cost < best {
                best = cost;
                split = k;
            }
        }
        let mut mid = 0;
        for j in 0..n {
            if bin(&prims[j]) < split {
                prims.swap(mid, j);
                mid += 1;
            }
        }
        if mid == 0 || mid == n {
            return;
        }
        let left = self.nodes.len();
        self.nodes[i].first = left;
        self.nodes[i].axis = axis;
        self.nodes[i].count = 0;
        self.nodes.push(Node::leaf(start, mid));
        self.nodes.push(Node::leaf(start + mid, n - mid));
        self.build(left, depth + 1);
        self.build(left + 1, depth + 1);
    }

    /// Nearest surface for projection, first obstruction for visibility.
    pub fn trace<const ANY: bool>(
        &self,
        origin: V,
        dir: V,
        limit: f32,
        skip: usize,
    ) -> Option<Hit> {
        let ray = Ray::new(origin, dir);
        let mut hit = Hit {
            id: usize::MAX,
            weights: V::default(),
            distance: limit,
        };
        let mut pending = [0usize; 64];
        let mut depth = 0;
        let mut i = 0;
        loop {
            let node = &self.nodes[i];
            if node.bounds.intersects(&ray, hit.distance) {
                if node.count == 0 {
                    let reverse = usize::from(dir.axis(node.axis) < 0.);
                    i = node.first + reverse;
                    pending[depth] = node.first + 1 - reverse;
                    depth += 1;
                    continue;
                }
                for p in &self.prims[node.first..node.first + node.count] {
                    if p.id != skip && p.intersect(&ray, &mut hit) && ANY {
                        return Some(hit);
                    }
                }
            }
            if depth == 0 {
                break;
            }
            depth -= 1;
            i = pending[depth];
        }
        (hit.id != usize::MAX).then_some(hit)
    }
}

impl Primitive {
    /// Closest point on the triangle, expressed as barycentric weights.
    fn closest(&self, p: V) -> V {
        let d = p - self.p;
        let n = self.u.cross(self.v);
        let inv = 1. / n.dot(n);
        let u = d.cross(self.v).dot(n) * inv;
        let v = self.u.cross(d).dot(n) * inv;
        if u >= 0. && v >= 0. && u + v <= 1. {
            return V(1. - u - v, u, v);
        }
        let edge = |offset: V, e: V| (offset.dot(e) / e.dot(e)).clamp(0., 1.);
        let a = edge(d, self.u);
        let b = edge(d, self.v);
        let c = edge(d - self.u, self.v - self.u);
        let len = |r: V| r.dot(r);
        let da = len(d - self.u * a);
        let db = len(d - self.v * b);
        let dc = len(d - self.u - (self.v - self.u) * c);
        if da <= db.min(dc) {
            V(1. - a, a, 0.)
        } else if db <= dc {
            V(1. - b, 0., b)
        } else {
            V(0., 1. - c, c)
        }
    }
}

impl Bvh {
    pub fn nearest(&self, p: V, radius: f32, accept: impl Fn(usize, V) -> bool) -> Option<Hit> {
        let mut hit = Hit {
            id: usize::MAX,
            weights: V::default(),
            distance: radius * radius,
        };
        self.closest_node(0, p, &mut hit, &accept);
        hit.distance = hit.distance.sqrt();
        (hit.id != usize::MAX).then_some(hit)
    }
    fn closest_node(&self, id: usize, p: V, hit: &mut Hit, accept: &impl Fn(usize, V) -> bool) {
        let node = &self.nodes[id];
        let offset = p - p.max(node.bounds.lo).min(node.bounds.hi);
        if offset.dot(offset) > hit.distance {
            return;
        }
        if node.count == 0 {
            let axis = node.axis;
            let right = usize::from(
                2. * p.axis(axis) > node.bounds.lo.axis(axis) + node.bounds.hi.axis(axis),
            );
            self.closest_node(node.first + right, p, hit, accept);
            self.closest_node(node.first + 1 - right, p, hit, accept);
        } else {
            for tri in &self.prims[node.first..node.first + node.count] {
                let w = tri.closest(p);
                let d = p - tri.p - tri.u * w.1 - tri.v * w.2;
                let distance = d.dot(d);
                if distance <= hit.distance && accept(tri.id, w) {
                    *hit = Hit {
                        distance,
                        id: tri.id,
                        weights: w,
                    };
                }
            }
        }
    }
}
