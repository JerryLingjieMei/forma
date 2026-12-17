//! The Voronoi texture as a Geometry Nodes field, ported from Blender's `noise.cc` and
//! `node_shader_tex_voronoi.cc` (one dimension hashes cells with the Jenkins float hash of `noise`,
//! two to four with the PCG integer hashes; the F1, F2, smooth F1, distance to edge and n-sphere radius
//! features and their fractal sum) in float32 and compared with Blender 5.2 dumps (`forma_cities` `tests/gn_nodes.rs`).

use super::noise::{hash_float_to_float, hash_float_to_float3};

type V = [f32; 4];

pub struct Voronoi {
    pub dim: usize,
    pub feature: String,
    pub metric: String,
    pub normalize: bool,
    pub scale: f32,
    pub detail: f32,
    pub roughness: f32,
    pub lacunarity: f32,
    pub randomness: f32,
    pub exponent: f32,
    pub smoothness: f32,
}

/// The distance, cell colour and feature position (the first `dim` components, so the W of one
/// dimension is `position[0]`) of one evaluation; a radius feature has its radius in `distance`.
#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub distance: f32,
    pub color: [f32; 3],
    pub position: V,
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

fn smoothstep(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn zip(dim: usize, a: V, b: V, f: impl Fn(f32, f32) -> f32) -> V {
    let mut out = [0.0; 4];
    for k in 0..dim {
        out[k] = f(a[k], b[k]);
    }
    out
}

fn dot(dim: usize, a: V, b: V) -> f32 {
    (0..dim).fold(0.0, |s, k| s + a[k] * b[k])
}

fn int_to_float_01(k: i32) -> f32 {
    (k & 0x7fff_ffff) as f32 * (1.0 / 0x7fff_ffffu32 as f32)
}

/// `hash_pcg2d_i`, `hash_pcg3d_i` and `hash_pcg4d_i` of the first `dim` of `k` as floats in [0, 1].
fn pcg(dim: usize, k: [i32; 4]) -> [f32; 4] {
    let (mul, add) = (i32::wrapping_mul, i32::wrapping_add);
    let mut v = k.map(|x| add(mul(x, 1664525), 1013904223));
    let round = |v: &mut [i32; 4]| match dim {
        2 => {
            v[0] = add(v[0], mul(v[1], 1664525));
            v[1] = add(v[1], mul(v[0], 1664525));
        }
        3 => {
            v[0] = add(v[0], mul(v[1], v[2]));
            v[1] = add(v[1], mul(v[2], v[0]));
            v[2] = add(v[2], mul(v[0], v[1]));
        }
        _ => {
            v[0] = add(v[0], mul(v[1], v[3]));
            v[1] = add(v[1], mul(v[2], v[0]));
            v[2] = add(v[2], mul(v[0], v[1]));
            v[3] = add(v[3], mul(v[1], v[2]));
        }
    };
    round(&mut v);
    for x in v.iter_mut().take(dim) {
        *x ^= *x >> 16;
    }
    round(&mut v);
    let mut out = [0.0; 4];
    for k in 0..dim {
        out[k] = int_to_float_01(v[k]);
    }
    out
}

/// The cell offsets `lo..=hi` along each of `dim` axes, the first axis varying fastest as Blender's nested loops do.
fn offsets(dim: usize, lo: i32, hi: i32) -> impl Iterator<Item = V> {
    let count = (hi - lo + 1) as usize;
    (0..count.pow(dim as u32)).map(move |n| {
        let (mut o, mut rest) = ([0.0; 4], n);
        for axis in o.iter_mut().take(dim) {
            *axis = (lo + (rest % count) as i32) as f32;
            rest /= count;
        }
        o
    })
}

impl Voronoi {
    /// The hashed point of the cell `cell + offset` (floats in [0, 1] per component) and its colour.
    fn hash(&self, cell: V, offset: V) -> (V, [f32; 3]) {
        if self.dim == 1 {
            let k = cell[0] + offset[0];
            return ([hash_float_to_float(&[k]), 0.0, 0.0, 0.0], hash_float_to_float3(&[k]));
        }
        let mut k = [0i32; 4];
        for a in 0..self.dim {
            k[a] = (cell[a] as i32).wrapping_add(offset[a] as i32);
        }
        if self.dim == 2 {
            let h = pcg(2, k);
            let c = pcg(3, [k[0], k[1], 0, 0]);
            return (h, [c[0], c[1], c[2]]);
        }
        let h = pcg(self.dim, k);
        (h, [h[0], h[1], h[2]])
    }

    /// The feature point of the cell at `cell + offset`, relative to `cell`.
    fn point(&self, cell: V, offset: V) -> V {
        zip(self.dim, offset, self.hash(cell, offset).0, |o, h| o + h * self.randomness)
    }

    fn distance(&self, a: V, b: V) -> f32 {
        let d = zip(self.dim, a, b, |a, b| (a - b).abs());
        if self.dim == 1 {
            return d[0];
        }
        let e = self.exponent;
        match self.metric.as_str() {
            "MANHATTAN" => (0..self.dim).fold(0.0, |s, k| s + d[k]),
            "CHEBYCHEV" => (1..self.dim).fold(d[0], |s, k| s.max(d[k])),
            "MINKOWSKI" => (0..self.dim).fold(0.0, |s, k| s + d[k].powf(e)).powf(1.0 / e),
            _ => dot(self.dim, d, d).sqrt(),
        }
    }

    /// `voronoi_distance_bound`: the squared Euclidean distance, which orders points as the distance does.
    fn distance_bound(&self, a: V, b: V) -> f32 {
        if self.dim > 1 && self.metric == "EUCLIDEAN" {
            let d = zip(self.dim, a, b, |a, b| a - b);
            return dot(self.dim, d, d);
        }
        self.distance(a, b)
    }

    fn cell(&self, coord: V) -> (V, V) {
        let cell = zip(self.dim, coord, coord, |a, _| a.floor());
        (cell, zip(self.dim, coord, cell, |a, b| a - b))
    }

    fn add(&self, a: V, b: V) -> V {
        zip(self.dim, a, b, |a, b| a + b)
    }

    fn f1(&self, coord: V) -> Sample {
        let (cell, local) = self.cell(coord);
        let (mut min, mut offset, mut position) = (f32::MAX, [0.0; 4], [0.0; 4]);
        for o in offsets(self.dim, -1, 1) {
            let point = self.point(cell, o);
            let d = self.distance_bound(point, local);
            if d < min {
                (min, offset, position) = (d, o, point);
            }
        }
        Sample { distance: self.distance(position, local), color: self.hash(cell, offset).1, position: self.add(position, cell) }
    }

    fn f2(&self, coord: V) -> Sample {
        let (cell, local) = self.cell(coord);
        let (mut first, mut second) = ((f32::MAX, [0.0; 4], [0.0; 4]), (f32::MAX, [0.0; 4], [0.0; 4]));
        for o in offsets(self.dim, -1, 1) {
            let point = self.point(cell, o);
            let d = self.distance(point, local);
            if d < first.0 {
                second = first;
                first = (d, o, point);
            } else if d < second.0 {
                second = (d, o, point);
            }
        }
        Sample { distance: second.0, color: self.hash(cell, second.1).1, position: self.add(second.2, cell) }
    }

    fn smooth_f1(&self, coord: V, smoothness: f32) -> Sample {
        let (cell, local) = self.cell(coord);
        let (mut distance, mut color, mut position, mut h) = (0.0f32, [0.0f32; 3], [0.0f32; 4], -1.0f32);
        for o in offsets(self.dim, -2, 2) {
            let point = self.point(cell, o);
            let d = self.distance(point, local);
            h = if h == -1.0 { 1.0 } else { smoothstep(0.5 + 0.5 * (distance - d) / smoothness) };
            let mut correction = smoothness * h * (1.0 - h);
            distance = lerp(distance, d, h) - correction;
            correction /= 1.0 + 3.0 * smoothness;
            let cell_color = self.hash(cell, o).1;
            for k in 0..3 {
                color[k] = lerp(color[k], cell_color[k], h) - correction;
            }
            position = zip(self.dim, position, point, |a, b| lerp(a, b, h) - correction);
        }
        Sample { distance, color, position: self.add(cell, position) }
    }

    fn distance_to_edge(&self, coord: V) -> f32 {
        let (cell, local) = self.cell(coord);
        if self.dim == 1 {
            let at = |o: f32| self.hash(cell, [o, 0.0, 0.0, 0.0]).0[0] * self.randomness;
            let (mid, left, right) = (at(0.0), -1.0 + at(-1.0), 1.0 + at(1.0));
            return ((mid + left) / 2.0 - local[0]).abs().min(((mid + right) / 2.0 - local[0]).abs());
        }
        let to = |o: V| zip(self.dim, self.point(cell, o), local, |p, l| p - l);
        let (mut closest, mut min) = ([0.0; 4], f32::MAX);
        for o in offsets(self.dim, -1, 1) {
            let v = to(o);
            let d = dot(self.dim, v, v);
            if d < min {
                (min, closest) = (d, v);
            }
        }
        min = f32::MAX;
        for o in offsets(self.dim, -1, 1) {
            let v = to(o);
            let perpendicular = zip(self.dim, v, closest, |a, b| a - b);
            let length2 = dot(self.dim, perpendicular, perpendicular);
            if length2 > 0.0001 {
                let length = length2.sqrt();
                let middle = zip(self.dim, closest, v, |a, b| (a + b) / 2.0);
                min = min.min(dot(self.dim, middle, zip(self.dim, perpendicular, perpendicular, |a, _| a / length)));
            }
        }
        min
    }

    fn n_sphere_radius(&self, coord: V) -> f32 {
        let (cell, local) = self.cell(coord);
        let sq = |a: V, b: V| {
            let d = zip(self.dim, a, b, |a, b| a - b);
            dot(self.dim, d, d)
        };
        let dist = |a: V, b: V| if self.dim == 1 { (a[0] - b[0]).abs() } else { sq(a, b).sqrt() };
        let key = |a: V, b: V| if self.dim == 1 { dist(a, b) } else { sq(a, b) };
        let (mut closest, mut closest_offset, mut min) = ([0.0; 4], [0.0; 4], f32::MAX);
        for o in offsets(self.dim, -1, 1) {
            let point = self.point(cell, o);
            let d = key(point, local);
            if d < min {
                (min, closest, closest_offset) = (d, point, o);
            }
        }
        min = f32::MAX;
        let mut other = [0.0; 4];
        for o in offsets(self.dim, -1, 1).filter(|o| o.iter().any(|x| *x != 0.0)) {
            let point = self.point(cell, self.add(o, closest_offset));
            let d = key(closest, point);
            if d < min {
                (min, other) = (d, point);
            }
        }
        dist(other, closest) / 2.0
    }

    fn scaled(&self, coord: V, scale: f32) -> V {
        zip(self.dim, coord, coord, |a, _| a * scale)
    }

    /// `fractal_voronoi_x_fx`: the octave sum of F1, F2 or smooth F1.
    fn fractal(&self, coord: V, max_distance: f32, smoothness: f32) -> Sample {
        let (mut amplitude, mut max_amplitude, mut scale) = (1.0f32, 0.0f32, 1.0f32);
        let mut out = Sample::default();
        let zero_input = self.detail == 0.0 || self.roughness == 0.0;
        for i in 0..=self.detail.ceil() as i32 {
            let c = self.scaled(coord, scale);
            let octave = match self.feature.as_str() {
                "F2" => self.f2(c),
                "SMOOTH_F1" if smoothness != 0.0 => self.smooth_f1(c, smoothness),
                _ => self.f1(c),
            };
            if zero_input {
                max_amplitude = 1.0;
                out = octave;
                break;
            }
            let at_scale = zip(self.dim, octave.position, octave.position, |a, _| a / scale);
            if i as f32 <= self.detail {
                max_amplitude += amplitude;
                out.distance += octave.distance * amplitude;
                for k in 0..3 {
                    out.color[k] += octave.color[k] * amplitude;
                }
                out.position = zip(self.dim, out.position, at_scale, |a, b| lerp(a, b, amplitude));
                scale *= self.lacunarity;
                amplitude *= self.roughness;
            } else {
                let remainder = self.detail - self.detail.floor();
                if remainder != 0.0 {
                    max_amplitude = lerp(max_amplitude, max_amplitude + amplitude, remainder);
                    out.distance = lerp(out.distance, out.distance + octave.distance * amplitude, remainder);
                    for k in 0..3 {
                        out.color[k] = lerp(out.color[k], out.color[k] + octave.color[k] * amplitude, remainder);
                    }
                    let full = zip(self.dim, out.position, at_scale, |a, b| lerp(a, b, amplitude));
                    out.position = zip(self.dim, out.position, full, |a, b| lerp(a, b, remainder));
                }
            }
        }
        if self.normalize {
            out.distance /= max_amplitude * max_distance;
            for c in &mut out.color {
                *c /= max_amplitude;
            }
        }
        out.position = if self.scale != 0.0 { zip(self.dim, out.position, out.position, |a, _| a / self.scale) } else { [0.0; 4] };
        out
    }

    /// `fractal_voronoi_distance_to_edge`.
    fn fractal_edge(&self, coord: V, max_distance: f32) -> f32 {
        let (mut amplitude, mut max_amplitude, mut scale, mut distance) = (1.0f32, max_distance, 1.0f32, 8.0f32);
        let zero_input = self.detail == 0.0 || self.roughness == 0.0;
        for i in 0..=self.detail.ceil() as i32 {
            let octave = self.distance_to_edge(self.scaled(coord, scale));
            if zero_input {
                distance = octave;
                break;
            }
            if i as f32 <= self.detail {
                max_amplitude = lerp(max_amplitude, max_distance / scale, amplitude);
                distance = lerp(distance, distance.min(octave / scale), amplitude);
                scale *= self.lacunarity;
                amplitude *= self.roughness;
            } else {
                let remainder = self.detail - self.detail.floor();
                if remainder != 0.0 {
                    let lerp_amplitude = lerp(max_amplitude, max_distance / scale, amplitude);
                    max_amplitude = lerp(max_amplitude, lerp_amplitude, remainder);
                    let lerp_distance = lerp(distance, distance.min(octave / scale), amplitude);
                    distance = lerp(distance, distance.min(lerp_distance), remainder);
                }
            }
        }
        if self.normalize { distance / max_amplitude } else { distance }
    }

    /// The texture at `vector` (and `w` in one and four dimensions).
    pub fn eval(&self, vector: [f32; 3], w: f32) -> Result<Sample, String> {
        let dim = self.dim;
        let coord = match dim {
            1 => [w, 0.0, 0.0, 0.0],
            4 => [vector[0], vector[1], vector[2], w],
            _ => [vector[0], vector[1], vector[2], 0.0],
        };
        let coord = self.scaled(coord, self.scale);
        let sample = |distance| Sample { distance, ..Sample::default() };
        let spread = 0.5 + 0.5 * self.randomness;
        if self.feature == "DISTANCE_TO_EDGE" {
            return Ok(sample(self.fractal_edge(coord, spread)));
        }
        if self.feature == "N_SPHERE_RADIUS" {
            return Ok(sample(self.n_sphere_radius(coord)));
        }
        if !["F1", "F2", "SMOOTH_F1"].contains(&self.feature.as_str()) {
            return Err(format!("voronoi feature {}", self.feature));
        }
        let corner = zip(dim, [spread; 4], [0.0; 4], |a, b| a + b);
        let max_distance = self.distance([0.0; 4], corner) * if self.feature == "F2" { 2.0 } else { 1.0 };
        let smoothness = if self.feature == "SMOOTH_F1" { (self.smoothness / 2.0).clamp(0.0, 0.5) } else { 0.0 };
        Ok(self.fractal(coord, max_distance, smoothness))
    }
}
