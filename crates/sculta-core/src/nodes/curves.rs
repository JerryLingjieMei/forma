//! Curves of Geometry Nodes (Blender's `CurvesGeometry`) in float32: the evaluated points of POLY and
//! Bezier-knot NURBS splines, their tangents and minimum-twist normals (`curve_poly.cc`), `Curve to
//! Mesh` (`curve_to_mesh_convert.cc`) and `Resample Curve`. Ported from `web/kernel/geonodes.js`, which
//! is bit-exact against Blender; the tests compare with Blender 5.2 dumps.

use crate::indexed::{Attribute, IndexedMesh, Values};

type V = [f32; 3];

const FLT_EPSILON: f32 = f32::EPSILON;
const WELD_TOL: f64 = 1e-6;

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul_s(a: V, s: f32) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn div_s(a: V, s: f32) -> V {
    [a[0] / s, a[1] / s, a[2] / s]
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn length(a: V) -> f32 {
    dot(a, a).sqrt()
}
fn is_zero(a: V) -> bool {
    a == [0.0; 3]
}
pub fn normalize(a: V) -> V {
    let sq = dot(a, a);
    if sq > 1.0e-35 {
        div_s(a, sq.sqrt())
    } else {
        [0.0; 3]
    }
}

/// The type of a spline: `Poly`, `Bezier` with vector handles (a polyline through its control points), `Spans` (the order-4 NURBS
/// in Bezier knot mode that `curve_from_spans` makes, rational, its span ends every third point), `CatmullRom`, and `Nurbs`
/// (order 4, endpoint knots, or periodic knots when cyclic).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Kind {
    #[default]
    Poly,
    Bezier,
    Spans,
    /// A Bezier-knot NURBS made of Bezier points, `[left, point, right]` each, evaluated from the first point (a NURBS converted from a Bezier or Catmull-Rom spline).
    Handles,
    CatmullRom,
    Nurbs,
}

impl Kind {
    pub const ALL: [Kind; 6] = [Kind::Poly, Kind::Bezier, Kind::Spans, Kind::Handles, Kind::CatmullRom, Kind::Nurbs];

    pub fn index(self) -> usize {
        Kind::ALL.iter().position(|k| *k == self).unwrap_or(0)
    }
}

/// Splines in Blender's layout: `offsets` into the control points `pos`/`weight`; a spline is POLY or
/// an order-4 NURBS in Bezier knot mode with endpoint knots.
#[derive(Clone, Default)]
pub struct Curves {
    pub pos: Vec<V>,
    pub weight: Vec<f32>,
    pub offsets: Vec<usize>,
    pub cyclic: Vec<bool>,
    pub kind: Vec<Kind>,
    pub resolution: Vec<usize>,
    /// `Set Curve Normal` in Z Up mode (else minimum twist).
    pub z_up: bool,
    /// `Set Curve Radius`: one radius per control point of POLY splines (empty: no radius attribute, read as 1).
    pub radius: Vec<f32>,
}

/// The evaluated points of curves: what `Curve to Mesh` and `Resample Curve` read.
#[derive(Clone, Default)]
pub struct Evaluated {
    pub pos: Vec<V>,
    pub offsets: Vec<usize>,
    pub cyclic: Vec<bool>,
    pub z_up: bool,
    /// The radius of each evaluated point (empty: none).
    pub radius: Vec<f32>,
}

impl Evaluated {
    pub fn count(&self) -> usize {
        self.cyclic.len()
    }

    pub fn range(&self, c: usize) -> std::ops::Range<usize> {
        self.offsets[c]..self.offsets[c + 1]
    }
}

impl Curves {
    pub fn poly(points: Vec<V>, cyclic: bool) -> Curves {
        let n = points.len();
        Curves {
            weight: vec![1.0; n],
            pos: points,
            offsets: vec![0, n],
            cyclic: vec![cyclic],
            kind: vec![Kind::Poly],
            resolution: vec![12],
            z_up: false,
            radius: vec![],
        }
    }

    pub fn push_poly(&mut self, points: Vec<V>, cyclic: bool) {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        self.weight.extend(std::iter::repeat(1.0).take(points.len()));
        self.pos.extend(points);
        self.offsets.push(self.pos.len());
        self.cyclic.push(cyclic);
        self.kind.push(Kind::Poly);
        self.resolution.push(12);
    }

    /// Whether any spline is evaluated between its control points (not a polyline).
    pub fn curved(&self) -> bool {
        self.kind.iter().any(|k| !matches!(k, Kind::Poly | Kind::Bezier))
    }

    pub fn count(&self) -> usize {
        self.cyclic.len()
    }

    /// A run of exact spans `(S, 4, D + 1)` (`curves.py`): a straight run is a POLY spline through its
    /// anchors, any other the order-4 NURBS through its controls; a loop drops its closing anchor.
    pub fn push_spans(&mut self, shape: &[usize], data: &[f64]) {
        let (spans, width) = (shape[0], shape[2]);
        let dim = width - 1;
        let at = |s: usize, k: usize, c: usize| data[(s * 4 + k) * width + c];
        let lift =
            |s: usize, k: usize| -> [f64; 3] { [at(s, k, 0), at(s, k, 1), if dim == 3 { at(s, k, 2) } else { 0.0 }] };
        let weight = |s: usize, k: usize| at(s, k, dim);
        let ends_meet = (0..dim).all(|c| at(spans - 1, 3, c) == at(0, 0, c));
        let bulges = || {
            (0..2)
                .map(|c| {
                    (0..4).map(|k| at(0, k, c)).fold(f64::NEG_INFINITY, f64::max)
                        - (0..4).map(|k| at(0, k, c)).fold(f64::INFINITY, f64::min)
                })
                .fold(f64::INFINITY, f64::min)
                > WELD_TOL
        };
        let closed = ends_meet && (spans > 1 || bulges());
        let polyline = (0..spans).all(|s| {
            (0..4).all(|k| (weight(s, k) - 1.0).abs() <= 1e-12)
                && (0..dim).all(|c| {
                    let (a, b) = (at(s, 0, c), at(s, 3, c));
                    (at(s, 1, c) - (2.0 * a + b) / 3.0).abs() <= WELD_TOL
                        && (at(s, 2, c) - (a + 2.0 * b) / 3.0).abs() <= WELD_TOL
                })
        });
        let (points, weights): (Vec<V>, Vec<f32>) = if polyline {
            let mut anchors: Vec<[f64; 3]> = (0..spans).map(|s| lift(s, 0)).collect();
            anchors.push(lift(spans - 1, 3));
            if closed {
                anchors.pop();
            }
            let n = anchors.len();
            (anchors.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect(), vec![1.0; n])
        } else {
            let mut rows: Vec<([f64; 3], f64)> =
                (0..spans).flat_map(|s| (0..3).map(move |k| (s, k))).map(|(s, k)| (lift(s, k), weight(s, k))).collect();
            rows.push((lift(spans - 1, 3), weight(spans - 1, 3)));
            if closed {
                rows.pop();
            }
            (
                rows.iter().map(|(p, _)| [p[0] as f32, p[1] as f32, p[2] as f32]).collect(),
                rows.iter().map(|(_, w)| *w as f32).collect(),
            )
        };
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        self.pos.extend(points);
        self.weight.extend(weights);
        self.offsets.push(self.pos.len());
        self.cyclic.push(closed);
        self.kind.push(if polyline { Kind::Poly } else { Kind::Spans });
        self.resolution.push(12);
    }

    pub fn evaluated(&self) -> Evaluated {
        let mut out =
            Evaluated { pos: vec![], offsets: vec![0], cyclic: self.cyclic.clone(), z_up: self.z_up, radius: vec![] };
        for c in 0..self.count() {
            let (a, b) = (self.offsets[c], self.offsets[c + 1]);
            let (p, w) = (&self.pos[a..b], &self.weight[a..b]);
            let (n, res, cyclic) = (p.len(), self.resolution[c], self.cyclic[c]);
            match self.kind[c] {
                Kind::Poly | Kind::Bezier => {
                    out.pos.extend_from_slice(p);
                    if !self.radius.is_empty() {
                        out.radius.extend_from_slice(&self.radius[a..b]);
                    }
                }
                Kind::Spans | Kind::Handles => {
                    let first = (self.kind[c] == Kind::Handles) as usize;
                    let spans = if self.kind[c] == Kind::Handles {
                        if cyclic {
                            n / 3
                        } else {
                            n / 3 - 1
                        }
                    } else if cyclic {
                        n / 3
                    } else {
                        (n - 1) / 3
                    };
                    for s in 0..spans {
                        let idx = |k: usize| (3 * s + first + k) % n;
                        for i in 0..res {
                            out.pos.push(rational_bezier(
                                &[0, 1, 2, 3].map(|k| (p[idx(k)], w[idx(k)])),
                                i as f64 / res as f64,
                            ));
                        }
                    }
                    if !cyclic {
                        out.pos.push(p[(3 * spans + first) % n]);
                    }
                }
                Kind::CatmullRom => catmull_rom(p, cyclic, res, &mut out.pos),
                Kind::Nurbs if n < NURBS_ORDER => out.pos.extend_from_slice(p),
                Kind::Nurbs => nurbs(p, w, cyclic, res, &mut out.pos),
            }
            out.offsets.push(out.pos.len());
        }
        out
    }
}

const NURBS_ORDER: usize = 4;

/// `catmull_rom::interpolate_to_evaluated`: `resolution` points per segment, the open ends repeating their end points.
fn catmull_rom(p: &[V], cyclic: bool, resolution: usize, out: &mut Vec<V>) {
    let n = p.len();
    if n == 1 {
        out.push(p[0]);
        return;
    }
    let at = |i: isize| -> V {
        if cyclic {
            p[i.rem_euclid(n as isize) as usize]
        } else {
            p[i.clamp(0, n as isize - 1) as usize]
        }
    };
    for s in 0..if cyclic { n } else { n - 1 } {
        for j in 0..resolution {
            let t = j as f32 / resolution as f32;
            let u = 1.0 - t;
            let w = [
                -0.5 * t * u * u,
                1.0 - 2.5 * t * t + 1.5 * t * t * t,
                0.5 * t * (1.0 + 4.0 * t - 3.0 * t * t),
                -0.5 * t * t * u,
            ];
            let q: [V; 4] = std::array::from_fn(|k| at(s as isize - 1 + k as isize));
            out.push([0, 1, 2].map(|d| w[0] * q[0][d] + w[1] * q[1][d] + w[2] * q[2][d] + w[3] * q[3][d]));
        }
    }
    if !cyclic {
        out.push(p[n - 1]);
    }
}

/// Cox-de Boor basis `N_{i,order}(t)` over `knots`; the end of the last interval belongs to it.
fn basis(i: usize, order: usize, t: f64, knots: &[f64], last: usize) -> f64 {
    if order == 1 {
        let inside = knots[i] <= t && t < knots[i + 1];
        return (inside || (i == last && t == knots[i + 1])) as u8 as f64;
    }
    let left = knots[i + order - 1] - knots[i];
    let right = knots[i + order] - knots[i + 1];
    let a = if left == 0.0 { 0.0 } else { (t - knots[i]) / left * basis(i, order - 1, t, knots, last) };
    let b = if right == 0.0 { 0.0 } else { (knots[i + order] - t) / right * basis(i + 1, order - 1, t, knots, last) };
    a + b
}

/// An order-4 NURBS: endpoint knots, sampled at `resolution` per segment and the end point, or periodic knots over the
/// control points continued round when cyclic (`curves::nurbs::interpolate_to_evaluated`).
fn nurbs(p: &[V], w: &[f32], cyclic: bool, resolution: usize, out: &mut Vec<V>) {
    let n = p.len();
    let wrapped = if cyclic { n + NURBS_ORDER - 1 } else { n };
    let knots: Vec<f64> = if cyclic {
        (0..wrapped + NURBS_ORDER).map(|i| i as f64).collect()
    } else {
        (0..wrapped + NURBS_ORDER)
            .map(|i| (i.saturating_sub(NURBS_ORDER - 1)).min(n - NURBS_ORDER + 1) as f64)
            .collect()
    };
    let (first, count) = if cyclic {
        (NURBS_ORDER - 1, resolution * n)
    } else {
        (NURBS_ORDER - 1, resolution * (n - NURBS_ORDER + 1) + 1)
    };
    let (low, high) = (knots[first], knots[if cyclic { first + n } else { n }]);
    let steps = if cyclic { count } else { count - 1 };
    for j in 0..count {
        let t = low + (high - low) * j as f64 / steps as f64;
        let (mut acc, mut total) = ([0.0f64; 3], 0.0f64);
        for i in 0..wrapped {
            let k = i % n;
            let weight = basis(i, NURBS_ORDER, t, &knots, wrapped - 1) * w[k] as f64;
            total += weight;
            (0..3).for_each(|d| acc[d] += weight * p[k][d] as f64);
        }
        out.push([0, 1, 2].map(|d| (acc[d] / total) as f32));
    }
}

fn rational_bezier(c: &[(V, f32); 4], t: f64) -> V {
    let u = 1.0 - t;
    let b = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
    let mut acc = [0.0f64; 4];
    for k in 0..4 {
        let wb = b[k] * c[k].1 as f64;
        for d in 0..3 {
            acc[d] += wb * c[k].0[d] as f64;
        }
        acc[3] += wb;
    }
    [(acc[0] / acc[3]) as f32, (acc[1] / acc[3]) as f32, (acc[2] / acc[3]) as f32]
}

// ---- curve_poly.cc ------------------------------------------------------------------------------

fn delta_dir(pos: V, next: V) -> Option<V> {
    let delta = sub(next, pos);
    let norm = length(delta);
    (norm >= 1.0e-9).then(|| div_s(delta, norm))
}

struct Bisect {
    other: V,
    equal: bool,
}

fn direction_bisect(pos: V, next: V, state: &mut Bisect) -> V {
    let prev_equal = state.equal;
    let delta = sub(next, pos);
    let norm = length(delta);
    state.equal = norm < 1.0e-9;
    if state.equal {
        return state.other;
    }
    let prev = state.other;
    state.other = div_s(delta, norm);
    if prev_equal {
        return state.other;
    }
    let tangent = add(prev, state.other);
    let norm = length(tangent);
    if norm < 0.6627619 {
        if norm < 2e-7 {
            return state.other;
        }
        let binormal = cross(state.other, prev);
        let normal = sub(state.other, prev);
        return normalize(cross(binormal, normal));
    }
    div_s(tangent, norm)
}

pub fn poly_tangents(p: &[V], cyclic: bool) -> Vec<V> {
    let n = p.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![[0.0, 0.0, 1.0]];
    }
    let mut t = vec![[0.0; 3]; n];
    let Some(first) = (0..n - 1).find(|&i| delta_dir(p[i], p[i + 1]).is_some()) else {
        return vec![[0.0, 0.0, 1.0]; n];
    };
    let dir = delta_dir(p[first], p[first + 1]).unwrap();
    for item in t.iter_mut().take(first + 1) {
        *item = dir;
    }
    let mut state = Bisect { other: dir, equal: false };
    for i in first + 1..n - 1 {
        t[i] = direction_bisect(p[i], p[i + 1], &mut state);
    }
    if cyclic {
        t[n - 1] = direction_bisect(p[n - 1], p[0], &mut state);
        t[0] = direction_bisect(p[0], p[1], &mut state);
    } else {
        t[n - 1] = delta_dir(p[n - 2], p[n - 1]).unwrap_or(state.other);
    }
    t
}

fn safe_asin(a: f32) -> f32 {
    if a.abs() <= 1.0 {
        a.asin()
    } else if a < 0.0 {
        -std::f32::consts::FRAC_PI_2
    } else {
        std::f32::consts::FRAC_PI_2
    }
}

fn angle_normalized(a: V, b: V) -> f32 {
    if dot(a, b) >= 0.0 {
        2.0 * safe_asin(length(sub(a, b)) / 2.0)
    } else {
        std::f32::consts::PI - 2.0 * safe_asin(length(add(a, b)) / 2.0)
    }
}

fn rotate_direction(d: V, axis: V, angle: f32) -> V {
    if angle == 0.0 || d.iter().all(|c| c.abs() <= FLT_EPSILON) {
        return d;
    }
    let scaled = mul_s(axis, dot(d, axis));
    let diff = sub(d, scaled);
    add(add(scaled, mul_s(diff, angle.cos())), mul_s(cross(axis, diff), angle.sin()))
}

fn next_normal(last_normal: V, last_tangent: V, tangent: V) -> V {
    if is_zero(last_tangent) || is_zero(tangent) {
        return last_normal;
    }
    let angle = angle_normalized(last_tangent, tangent);
    if angle != 0.0 {
        let axis = normalize(cross(last_tangent, tangent));
        if !is_zero(axis) {
            return normalize(rotate_direction(last_normal, axis, angle));
        }
    }
    last_normal
}

fn normalize_scaled(a: V) -> V {
    let d = dot(a, a);
    if d > 1.0e-35 {
        mul_s(a, 1.0 / d.sqrt())
    } else {
        [0.0; 3]
    }
}

fn angle_signed_on_axis(v1: V, v2: V, axis: V) -> f32 {
    let project = |p: V| {
        let m = -dot(p, axis);
        [p[0] + axis[0] * m, p[1] + axis[1] * m, p[2] + axis[2] * m]
    };
    let (p1, p2) = (project(v1), project(v2));
    let angle = angle_normalized(normalize_scaled(p1), normalize_scaled(p2));
    if dot(cross(p2, p1), axis) < 0.0 {
        std::f32::consts::PI * 2.0 - angle
    } else {
        angle
    }
}

/// `calculate_normals_z_up`: the tangent crossed with +Z, +X where the tangent is vertical.
pub fn poly_normals_z_up(t: &[V]) -> Vec<V> {
    t.iter()
        .map(|&t| {
            let c = cross(t, [0.0, 0.0, 1.0]);
            if is_zero(c) {
                [1.0, 0.0, 0.0]
            } else {
                normalize(c)
            }
        })
        .collect()
}

pub fn poly_normals_minimum(t: &[V], cyclic: bool) -> Vec<V> {
    let n = t.len();
    if n == 0 {
        return vec![];
    }
    let mut normals = vec![[0.0; 3]; n];
    let t0 = t[0];
    normals[0] = if t0[0].abs() + t0[1].abs() < 1e-4 { [1.0, 0.0, 0.0] } else { normalize([t0[1], -t0[0], 0.0]) };
    for i in 1..n {
        normals[i] = next_normal(normals[i - 1], t[i - 1], t[i]);
    }
    if !cyclic {
        return normals;
    }
    let uncorrected = next_normal(normals[n - 1], t[n - 1], t[0]);
    let mut correction = angle_signed_on_axis(normals[0], uncorrected, t[0]);
    if correction > std::f32::consts::PI {
        correction -= 2.0 * std::f32::consts::PI;
    }
    let step = correction / n as f32;
    for i in 0..n {
        if !is_zero(t[i]) {
            normals[i] = rotate_direction(normals[i], t[i], step * i as f32);
        }
    }
    normals
}

// ---- curve_to_mesh_convert.cc --------------------------------------------------------------------

fn segments(points: usize, cyclic: bool) -> usize {
    if cyclic && points > 1 {
        points
    } else {
        points.saturating_sub(1)
    }
}

fn segments_no_duplicate(points: usize, cyclic: bool) -> usize {
    match points {
        0 => 0,
        1 | 2 => segments(points, false),
        _ => segments(points, cyclic),
    }
}

fn has_caps(main_cyclic: bool, profile_cyclic: bool, profile_segments: usize) -> bool {
    !main_cyclic && profile_cyclic && profile_segments > 2
}

struct Combo {
    im: usize,
    ip: usize,
    vert: usize,
    edge: usize,
    loop_: usize,
    face: usize,
    main_cyclic: bool,
    profile_cyclic: bool,
    main_points: usize,
    profile_points: usize,
}

/// `Curve to Mesh`: `profile` swept along `main`, one profile copy per evaluated point of `main`
/// scaled by `scales` (one value per evaluated point, or empty for 1); `None` profile (or a single
/// point at the origin) is the wire mesh of `main`.
pub fn curve_to_mesh(
    main: &Evaluated,
    profile: Option<&Evaluated>,
    scales: &[f32],
    fill_caps: bool,
) -> Result<IndexedMesh, String> {
    let origin =
        Evaluated { pos: vec![[0.0; 3]], offsets: vec![0, 1], cyclic: vec![false], z_up: false, radius: vec![] };
    let profile = profile.unwrap_or(&origin);
    let mut combos = Vec::new();
    let (mut vert, mut edge, mut loop_, mut face) = (0, 0, 0, 0);
    for im in 0..main.count() {
        let (main_cyclic, main_points) = (main.cyclic[im], main.range(im).len());
        let main_segments = segments_no_duplicate(main_points, main_cyclic);
        for ip in 0..profile.count() {
            let (profile_cyclic, profile_points) = (profile.cyclic[ip], profile.range(ip).len());
            if profile_points == 0 {
                return Err("an empty profile curve".into());
            }
            combos.push(Combo {
                im,
                ip,
                vert,
                edge,
                loop_,
                face,
                main_cyclic,
                profile_cyclic,
                main_points,
                profile_points,
            });
            let profile_segments = segments(profile_points, profile_cyclic);
            let caps = fill_caps && has_caps(main_cyclic, profile_cyclic, profile_segments);
            let tube = main_segments * profile_segments;
            vert += main_points * profile_points;
            edge += main_points * profile_segments + main_segments * profile_points;
            face += tube + if caps { 2 } else { 0 };
            loop_ += tube * 4 + if caps { profile_segments * 2 } else { 0 };
        }
    }
    let mut mesh = IndexedMesh {
        positions: vec![[0.0; 3]; vert],
        edges: vec![[0, 0]; edge],
        face_sizes: vec![0; face],
        corner_verts: vec![0; loop_],
        corner_edges: vec![0; loop_],
        ..Default::default()
    };
    for c in &combos {
        if c.main_points > 0 && c.profile_points > 0 {
            fill_topology(c, fill_caps, &mut mesh);
        }
    }
    if fill_caps {
        let mut sharp_faces = vec![false; face];
        let mut sharp_edges = vec![false; edge];
        for c in &combos {
            let ps = segments(c.profile_points, c.profile_cyclic);
            if c.main_points == 0 || !has_caps(c.main_cyclic, c.profile_cyclic, ps) {
                continue;
            }
            let tube = segments(c.main_points, c.main_cyclic) * ps;
            sharp_faces[c.face + tube] = true;
            sharp_faces[c.face + tube + 1] = true;
            let main_segments = segments(c.main_points, c.main_cyclic);
            let start = c.edge + c.profile_points * main_segments;
            let last = start + ps * (c.main_points - 1);
            for i in 0..ps {
                sharp_edges[start + i] = true;
                sharp_edges[last + i] = true;
            }
        }
        mesh.attributes.push(Attribute {
            name: "sharp_face".into(),
            domain: "FACE".into(),
            data_type: "BOOLEAN".into(),
            width: 1,
            values: Values::Bool(sharp_faces),
        });
        mesh.attributes.push(Attribute {
            name: "sharp_edge".into(),
            domain: "EDGE".into(),
            data_type: "BOOLEAN".into(),
            width: 1,
            values: Values::Bool(sharp_edges),
        });
    }
    let ignore_profile = profile.pos.len() == 1 && profile.pos[0] == [0.0; 3];
    if ignore_profile {
        for (i, p) in main.pos.iter().enumerate() {
            mesh.positions[i] = [p[0] as f64, p[1] as f64, p[2] as f64];
        }
        return Ok(mesh);
    }
    let mut tangents = Vec::new();
    let mut normals = Vec::new();
    for im in 0..main.count() {
        let t = poly_tangents(&main.pos[main.range(im)], main.cyclic[im]);
        normals.extend(if main.z_up { poly_normals_z_up(&t) } else { poly_normals_minimum(&t, main.cyclic[im]) });
        tangents.extend(t);
    }
    for c in &combos {
        let (m0, p0) = (main.offsets[c.im], profile.offsets[c.ip]);
        for ring in 0..c.main_points {
            let scale = scales.get(m0 + ring).copied();
            let x = normals[m0 + ring];
            let z = tangents[m0 + ring];
            let y = normalize(cross(z, x));
            let (x, y, z) = match scale {
                Some(s) => (mul_s(x, s), mul_s(y, s), mul_s(z, s)),
                None => (x, y, z),
            };
            let loc = main.pos[m0 + ring];
            for k in 0..c.profile_points {
                let p = profile.pos[p0 + k];
                let mut out = [0.0f32; 3];
                for (r, o) in out.iter_mut().enumerate() {
                    *o = 0.0;
                    *o += x[r] * p[0];
                    *o += y[r] * p[1];
                    *o += z[r] * p[2];
                    *o += loc[r];
                }
                mesh.positions[c.vert + ring * c.profile_points + k] = [out[0] as f64, out[1] as f64, out[2] as f64];
            }
        }
    }
    Ok(mesh)
}

fn fill_topology(c: &Combo, fill_caps: bool, mesh: &mut IndexedMesh) {
    let (vo, eo, fo, lo) = (c.vert, c.edge, c.face, c.loop_);
    let (mp, pp) = (c.main_points, c.profile_points);
    let main_segments = segments_no_duplicate(mp, c.main_cyclic);
    let profile_segments = segments(pp, c.profile_cyclic);
    if pp == 1 {
        for i in 0..mp.saturating_sub(1) {
            mesh.edges[eo + i] = [vo + i, vo + i + 1];
        }
        if c.main_cyclic && main_segments > 2 {
            mesh.edges[eo + main_segments - 1] = [vo + mp - 1, vo];
        }
        return;
    }
    let main_edges_start = eo;
    for ip in 0..pp {
        let base = main_edges_start + ip * main_segments;
        for ring in 0..main_segments {
            let next = if ring == mp - 1 { 0 } else { ring + 1 };
            mesh.edges[base + ring] = [vo + pp * ring + ip, vo + pp * next + ip];
        }
    }
    let profile_edges_start = main_edges_start + pp * main_segments;
    for ring in 0..mp {
        let ring_vert = vo + pp * ring;
        let ring_edge = profile_edges_start + ring * profile_segments;
        for ip in 0..profile_segments {
            let next = if ip == pp - 1 { 0 } else { ip + 1 };
            mesh.edges[ring_edge + ip] = [ring_vert + ip, ring_vert + next];
        }
    }
    for ring in 0..main_segments {
        let next_ring = if ring == mp - 1 { 0 } else { ring + 1 };
        let ring_vert = vo + pp * ring;
        let next_ring_vert = vo + pp * next_ring;
        let ring_edge = profile_edges_start + profile_segments * ring;
        let next_ring_edge = profile_edges_start + profile_segments * next_ring;
        let ring_face = fo + ring * profile_segments;
        let ring_loop = lo + ring * profile_segments * 4;
        for ip in 0..profile_segments {
            let l = ring_loop + ip * 4;
            let next_profile = if ip == pp - 1 { 0 } else { ip + 1 };
            let main_edge = main_edges_start + main_segments * ip;
            let next_main_edge = main_edges_start + main_segments * next_profile;
            mesh.face_sizes[ring_face + ip] = 4;
            mesh.corner_verts[l..l + 4].copy_from_slice(&[
                ring_vert + ip,
                ring_vert + next_profile,
                next_ring_vert + next_profile,
                next_ring_vert + ip,
            ]);
            mesh.corner_edges[l..l + 4].copy_from_slice(&[
                ring_edge + ip,
                next_main_edge + ring,
                next_ring_edge + ip,
                main_edge + ring,
            ]);
        }
    }
    if fill_caps && has_caps(c.main_cyclic, c.profile_cyclic, profile_segments) {
        let tube = main_segments * profile_segments;
        let (cap_loop, cap_face) = (lo + tube * 4, fo + tube);
        mesh.face_sizes[cap_face] = profile_segments;
        mesh.face_sizes[cap_face + 1] = profile_segments;
        let last_ring_vert = vo + pp * (mp - 1);
        let last_ring_edge = profile_edges_start + profile_segments * (mp - 1);
        for i in 0..profile_segments {
            let inv = profile_segments - i - 1;
            mesh.corner_verts[cap_loop + i] = vo + inv;
            mesh.corner_edges[cap_loop + i] =
                profile_edges_start + if i == profile_segments - 1 { profile_segments - 1 } else { inv - 1 };
            mesh.corner_verts[cap_loop + profile_segments + i] = last_ring_vert + i;
            mesh.corner_edges[cap_loop + profile_segments + i] = last_ring_edge + i;
        }
    }
}

// ---- resample -----------------------------------------------------------------------------------

/// `length_parameterize::accumulate_lengths`: the length at the end of each segment of an evaluated spline.
pub(super) fn accumulated_lengths(points: &[V], cyclic: bool) -> Vec<f32> {
    let n = points.len();
    let mut lengths = vec![];
    let mut total = 0.0f32;
    for i in 0..n.saturating_sub(1) {
        total += length(sub(points[i], points[i + 1]));
        lengths.push(total);
    }
    if cyclic && n > 1 {
        lengths.push(total + length(sub(points[n - 1], points[0])));
    }
    lengths
}

/// `length_parameterize::SampleSegmentHint`: the segment the previous sample fell in, its start and inverse length.
#[derive(Default)]
pub(super) struct Hint(Option<(usize, f32, f32)>);

/// `length_parameterize::sample_at_length`: the segment `at` falls in and how far along it. The previous sample's segment is
/// tried first, before the end of the curve, so a sample at the very end may land just short of it, as in Blender.
pub(super) fn sample_at_length(lengths: &[f32], at: f32, hint: &mut Hint) -> (usize, f32) {
    if let Hint(Some((segment, start, inverse))) = *hint {
        let factor = (at - start) * inverse;
        if (0.0..1.0).contains(&factor) {
            return (segment, factor);
        }
    }
    let total = lengths[lengths.len() - 1];
    if at >= total {
        return (lengths.len() - 1, 1.0);
    }
    let segment = lengths.partition_point(|l| *l <= at);
    let start = if segment == 0 { 0.0 } else { lengths[segment - 1] };
    let span = lengths[segment] - start;
    let inverse = if span == 0.0 { 0.0 } else { 1.0 / span };
    *hint = Hint(Some((segment, start, inverse)));
    (segment, (at - start) * inverse)
}

/// `Set Spline Type`: every spline as `to`, keeping its control points where Blender does (a polyline from any type; a
/// Catmull-Rom or NURBS through them) and building the Bezier-knot NURBS a Bezier or Catmull-Rom spline is converted to.
pub fn convert(c: &Curves, to: Kind) -> Result<Curves, String> {
    if !c.radius.is_empty() && to != Kind::Poly {
        return Err("a curve with radius".into());
    }
    let mut out = c.clone();
    out.pos.clear();
    out.weight.clear();
    out.offsets = vec![0];
    out.kind.clear();
    for s in 0..c.count() {
        let range = c.offsets[s]..c.offsets[s + 1];
        let (p, cyclic, kind) = (&c.pos[range.clone()], c.cyclic[s], c.kind[s]);
        let n = p.len();
        let (points, weights, made) = match (kind, to) {
            (k, t) if k == t => (p.to_vec(), c.weight[range].to_vec(), k),
            (_, Kind::Poly) => (p.to_vec(), vec![1.0; n], Kind::Poly),
            (Kind::Poly, Kind::Bezier) => (p.to_vec(), vec![1.0; n], Kind::Bezier),
            (Kind::Poly, Kind::Nurbs) if n < NURBS_ORDER => (p.to_vec(), vec![1.0; n], Kind::Poly),
            (_, Kind::CatmullRom) => (p.to_vec(), vec![1.0; n], Kind::CatmullRom),
            (Kind::Poly, Kind::Nurbs) => (p.to_vec(), vec![1.0; n], Kind::Nurbs),
            (Kind::Bezier | Kind::CatmullRom, Kind::Nurbs) => {
                let at = |i: isize| -> V {
                    if cyclic {
                        p[i.rem_euclid(n as isize) as usize]
                    } else {
                        p[i.clamp(0, n as isize - 1) as usize]
                    }
                };
                let mut points = vec![];
                for i in 0..n as isize {
                    let (left, right) = if kind == Kind::Bezier {
                        let (before, after) = (
                            if i == 0 && !cyclic { sub(mul_s(p[0], 2.0), p[1]) } else { at(i - 1) },
                            if i as usize == n - 1 && !cyclic {
                                sub(mul_s(p[n - 1], 2.0), p[n - 2])
                            } else {
                                at(i + 1)
                            },
                        );
                        (add(at(i), div_s(sub(before, at(i)), 3.0)), add(at(i), div_s(sub(after, at(i)), 3.0)))
                    } else {
                        let h = div_s(sub(at(i + 1), at(i - 1)), 6.0);
                        (sub(at(i), h), add(at(i), h))
                    };
                    points.extend([left, at(i), right]);
                }
                let weights = vec![1.0; points.len()];
                (points, weights, Kind::Handles)
            }
            (k, t) => return Err(format!("{k:?} to {t:?}")),
        };
        out.pos.extend(points);
        out.weight.extend(weights);
        out.offsets.push(out.pos.len());
        out.kind.push(made);
    }
    Ok(out)
}

/// `Subdivide Curve` of POLY splines: `cuts[i]` points evenly between control point `i` and the next.
pub fn subdivide(c: &Curves, cuts: &[usize]) -> Curves {
    let mut out = Curves { z_up: c.z_up, ..Default::default() };
    let mut radius = vec![];
    for s in 0..c.count() {
        let range = c.offsets[s]..c.offsets[s + 1];
        let n = range.len();
        let mut points = vec![];
        for i in 0..n {
            let (a, b) = (c.pos[range.start + i], c.pos[range.start + (i + 1) % n]);
            points.push(a);
            let last = i + 1 == n && !c.cyclic[s];
            let k = if last { 0 } else { cuts[range.start + i] };
            let radii =
                (!c.radius.is_empty()).then(|| (c.radius[range.start + i], c.radius[range.start + (i + 1) % n]));
            if let Some((r, _)) = radii {
                radius.push(r);
            }
            for j in 1..=k {
                let t = j as f32 / (k + 1) as f32;
                points.push([0, 1, 2].map(|d| a[d] * (1.0 - t) + b[d] * t));
                if let Some((ra, rb)) = radii {
                    radius.push(ra * (1.0 - t) + rb * t);
                }
            }
        }
        out.push_poly(points, c.cyclic[s]);
    }
    out.radius = radius;
    out
}

/// `Trim Curve` of POLY splines between the `start` and `end` of each (factors, or lengths when `by_length`).
pub fn trim(c: &Curves, start: &[f32], end: &[f32], by_length: bool) -> Curves {
    let mut out = Curves { z_up: c.z_up, ..Default::default() };
    for s in 0..c.count() {
        let p = &c.pos[c.offsets[s]..c.offsets[s + 1]];
        let n = p.len();
        let lengths = accumulated_lengths(p, c.cyclic[s]);
        let total = lengths.last().copied().unwrap_or(0.0);
        let (a, b) = (start[s], end[s]);
        let (a, b) = if by_length {
            (a.clamp(0.0, total), b.clamp(0.0, total))
        } else {
            (a.clamp(0.0, 1.0) * total, b.clamp(0.0, 1.0) * total)
        };
        if n < 2 || total == 0.0 {
            out.push_poly(p.to_vec(), c.cyclic[s]);
            continue;
        }
        let wraps = c.cyclic[s] && b < a;
        let (lo, hi) = if a < b || wraps { (a, b) } else { (a, a) };
        let mut hint = Hint::default();
        let (seg_a, fac_a) = sample_at_length(&lengths, lo, &mut hint);
        let (seg_b, fac_b) = sample_at_length(&lengths, hi, &mut hint);
        let seg_b = if wraps { seg_b + n } else { seg_b };
        let at = |seg: usize, f: f32| {
            let (u, v) = (p[seg % n], p[(seg + 1) % n]);
            [0, 1, 2].map(|k| u[k] * (1.0 - f) + v[k] * f)
        };
        if lo == hi && !wraps {
            out.push_poly(vec![at(seg_a, fac_a)], false);
            continue;
        }
        let mut points = vec![at(seg_a, fac_a)];
        if seg_b > seg_a {
            let through = if fac_b == 0.0 { seg_b } else { seg_b + 1 };
            points.extend((seg_a + 1..through).map(|i| p[i % n]));
        }
        points.push(at(seg_b, fac_b));
        out.push_poly(points, false);
    }
    out
}

/// The number of samples `Resample Curve` takes at a spacing of `length` along each curve.
pub fn count_for_length(ev: &Evaluated, length_: f32) -> Vec<usize> {
    (0..ev.count())
        .map(|c| {
            let p = &ev.pos[ev.range(c)];
            let total = if p.len() < 2 { 0.0 } else { *accumulated_lengths(p, ev.cyclic[c]).last().unwrap() };
            (total / length_) as usize + 1
        })
        .collect()
}

/// `Resample Curve` by count: every curve resampled to POLY points evenly along its evaluated length.
pub fn resample_count(ev: &Evaluated, counts: &[usize]) -> Curves {
    let mut out = Curves { z_up: ev.z_up, ..Default::default() };
    for c in 0..ev.count() {
        let p = &ev.pos[ev.range(c)];
        let (cyclic, n) = (ev.cyclic[c], counts[c].max(1));
        let mut points = Vec::with_capacity(n);
        if n == 1 || p.len() < 2 {
            points.extend(std::iter::repeat(p[0]).take(n));
        } else {
            // `length_parameterize::sample_uniform`
            let lengths = accumulated_lengths(p, cyclic);
            let total = *lengths.last().unwrap();
            let step = total / if cyclic { n } else { n - 1 } as f32;
            let mut hint = Hint::default();
            for i in 0..n {
                let (seg, factor) = sample_at_length(&lengths, total.min(i as f32 * step), &mut hint);
                let (a, b) = (p[seg], p[(seg + 1) % p.len()]);
                points.push([0, 1, 2].map(|k| a[k] * (1.0 - factor) + b[k] * factor));
            }
        }
        out.push_poly(points, cyclic);
    }
    out
}

// ---- fillet_curves.cc (poly mode) ---------------------------------------------------------------

/// Blender's `angle_v3v3`: the angle between two vectors, both normalized first.
fn angle_v3v3(a: V, b: V) -> f32 {
    angle_normalized(normalize(a), normalize(b))
}

/// `rotate_around_axis`: `vector` turned about the line through `center` along the unit `axis`.
fn rotate_around_axis(vector: V, center: V, axis: V, angle: f32) -> V {
    let r = sub(vector, center);
    let (s, c) = (angle.sin(), angle.cos());
    let ico = 1.0 - c;
    let nsi = mul_s(axis, s);
    let n = |a: usize, b: usize| axis[a] * axis[b] * ico;
    let m = [
        [n(0, 0) + c, n(0, 1) + nsi[2], n(0, 2) - nsi[1]],
        [n(0, 1) - nsi[2], n(1, 1) + c, n(1, 2) + nsi[0]],
        [n(0, 2) + nsi[1], n(1, 2) - nsi[0], n(2, 2) + c],
    ];
    let out = [0, 1, 2].map(|k| r[0] * m[0][k] + r[1] * m[1][k] + m[2][k] * r[2]);
    add(out, center)
}

fn limit_radius(prev: V, p: V, next: V, angles: [f32; 3], radii: [f32; 3]) -> f32 {
    let displacement = radii[1] * (angles[1] / 2.0).tan();
    let factor = |other: V, angle: f32, radius: f32| {
        let total = radius * (angle / 2.0).tan() + displacement;
        let seg = length(sub(p, other));
        (if total != 0.0 { seg / total } else { 0.0 }).clamp(0.0, 1.0)
    };
    radii[1] * factor(prev, angles[0], radii[0]).min(factor(next, angles[2], radii[2]))
}

/// `Fillet Curve` in Poly mode on POLY splines: each point with a radius becomes `count` extra points
/// along its circular arc; `radius` and `count` are per control point.
pub fn fillet_poly(c: &Curves, radius: &[f32], counts: &[i32], limit: bool) -> Result<Curves, String> {
    if c.curved() {
        return Err("Fillet Curve of NURBS splines".into());
    }
    let mut out = Curves::default();
    for s in 0..c.count() {
        let (a, b) = (c.offsets[s], c.offsets[s + 1]);
        let p = &c.pos[a..b];
        let n = p.len();
        let cyclic = c.cyclic[s];
        let dirs: Vec<V> = (0..n).map(|i| normalize(sub(p[(i + 1) % n], p[i]))).collect();
        let angles: Vec<f32> =
            (0..n).map(|i| std::f32::consts::PI - angle_v3v3(mul_s(dirs[(i + n - 1) % n], -1.0), dirs[i])).collect();
        let mut radii: Vec<f32> = radius[a..b].to_vec();
        for i in 0..n {
            if angles[i] >= std::f32::consts::PI || is_zero(dirs[(i + n - 1) % n]) || is_zero(dirs[i]) {
                radii[i] = 0.0;
            }
        }
        if limit {
            let input = radii.clone();
            for i in 0..n {
                radii[i] = if !cyclic && (i == 0 || i == n - 1) {
                    0.0
                } else {
                    let (ip, inx) = ((i + n - 1) % n, (i + 1) % n);
                    let end = |j: usize| if !cyclic && (j == 0 || j == n - 1) { 0.0 } else { input[j] };
                    limit_radius(
                        p[ip],
                        p[i],
                        p[inx],
                        [angles[ip], angles[i], angles[inx]],
                        [end(ip), input[i], end(inx)],
                    )
                };
            }
        }
        let mut points = Vec::new();
        for i in 0..n {
            let mut count = counts[a + i].max(0) as usize + 1;
            if !cyclic && (i == 0 || i == n - 1) || radius[a + i] == 0.0 {
                count = 1;
            }
            if count == 1 {
                points.push(p[i]);
                continue;
            }
            let (angle, r) = (angles[i], radii[i]);
            let displacement = r * (angle / 2.0).tan();
            let prev_dir = mul_s(dirs[(i + n - 1) % n], -1.0);
            let next_dir = dirs[i];
            let start = add(p[i], mul_s(prev_dir, displacement));
            points.push(start);
            let middle = count - 2;
            if middle > 0 {
                let axis = mul_s(normalize(cross(prev_dir, next_dir)), -1.0);
                let center_dir = normalize(mul_s(add(next_dir, prev_dir), 0.5));
                let center = add(p[i], mul_s(center_dir, (r * r + displacement * displacement).sqrt()));
                let step = angle / (middle + 1) as f32;
                for k in 0..middle {
                    points.push(rotate_around_axis(start, center, axis, step * (k + 1) as f32));
                }
            }
            points.push(add(p[i], mul_s(next_dir, displacement)));
        }
        out.push_poly(points, cyclic);
    }
    Ok(out)
}
