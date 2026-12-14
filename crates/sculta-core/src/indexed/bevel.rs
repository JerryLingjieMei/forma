//! The Mesh Bevel node of Blender 5.2 (`geometry::mesh_bevel`, `mesh_bevel.cc`) on edges with a width
//! per edge: any segment count and superellipse profile, no miter, offset (not width) specification,
//! replayed in float32 so every new vertex matches Blender's bits, and in its element order (surviving
//! elements, then new ones in creation order), but for a vertex with two edges, which the node cuts
//! out of the surface. New elements take their attributes from the example
//! element Blender names for them. What it cannot match it refuses: a square profile
//! with several segments, face corner attributes other than UV maps (and UV maps beyond five segments), a bevelled vertex with a single edge.

mod grid;

use super::{Attribute, IndexedMesh, Sourced, Values};
use grid::{Profile, VMesh};
use std::collections::HashMap;

type F3 = [f32; 3];

const NONE: usize = usize::MAX;
const EPSILON_D: f32 = 1e-6;
const EPSILON_BIG: f32 = 1e-4;
const EPSILON_ANG: f32 = 2.0 * (std::f64::consts::PI / 180.0) as f32;

fn deg_to_rad(degrees: f32) -> f32 {
    degrees * (std::f64::consts::PI / 180.0) as f32
}

fn sub(a: F3, b: F3) -> F3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: F3, b: F3) -> F3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: F3, s: f32) -> F3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn divide(a: F3, s: f32) -> F3 {
    [a[0] / s, a[1] / s, a[2] / s]
}
fn neg(a: F3) -> F3 {
    [-a[0], -a[1], -a[2]]
}
fn dot(a: F3, b: F3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: F3, b: F3) -> F3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn length(a: F3) -> f32 {
    dot(a, a).sqrt()
}
fn is_zero(a: F3) -> bool {
    a == [0.0; 3]
}
fn midpoint(a: F3, b: F3) -> F3 {
    scale(add(a, b), 0.5)
}

/// `geom::nearly_parallel`: parallel or anti-parallel within two degrees.
fn nearly_parallel(d1: F3, d2: F3) -> bool {
    let ang = angle_between(normalize(d1), normalize(d2));
    ang.abs() < EPSILON_ANG || (ang - std::f32::consts::PI).abs() < EPSILON_ANG
}

/// `math::normalize_and_get_length`: the direction by division, zero below a squared length of 1e-35.
fn normalize_length(a: F3) -> (F3, f32) {
    let squared = dot(a, a);
    if squared > 1.0e-35 {
        let len = squared.sqrt();
        (divide(a, len), len)
    } else {
        ([0.0; 3], 0.0)
    }
}

fn normalize(a: F3) -> F3 {
    normalize_length(a).0
}

/// `normalize_v3`: the direction by a product with the reciprocal length.
fn normalize_c(a: F3) -> F3 {
    let squared = dot(a, a);
    if squared > 1.0e-35 {
        scale(a, 1.0 / squared.sqrt())
    } else {
        [0.0; 3]
    }
}

/// `math::angle_between` of two unit vectors: `safe_acos` of their dot.
fn angle_between(a: F3, b: F3) -> f32 {
    let d = dot(a, b);
    if d <= -1.0 {
        std::f32::consts::PI
    } else if d >= 1.0 {
        0.0
    } else {
        d.acos()
    }
}

/// `isect_line_line_v3`: 0 for parallel lines, 1 for coplanar lines meeting at `i1`, 2 for skew lines
/// whose nearest points are `i1` and `i2`.
fn isect_line_line(v1: F3, v2: F3, v3: F3, v4: F3) -> (u8, F3, F3) {
    let c = sub(v3, v1);
    let a = sub(v2, v1);
    let b = sub(v4, v3);
    let ab = cross(a, b);
    let d = dot(c, ab);
    let div = dot(ab, ab);
    if div == 0.0 {
        return (0, [0.0; 3], [0.0; 3]);
    }
    if d.abs() <= 1e-6 {
        let cb = cross(c, b);
        let a = scale(a, dot(cb, ab) / div);
        let i1 = add(v1, a);
        return (1, i1, i1);
    }
    let mut t = sub(v1, v3);
    let n = cross(a, b);
    t = if is_zero(n) { [0.0; 3] } else { scale(n, dot(t, n) / dot(n, n)) };
    let v3t = add(v3, t);
    let v4t = add(v4, t);
    let c = sub(v3t, v1);
    let a = sub(v2, v1);
    let b = sub(v4t, v3t);
    let ab = cross(a, b);
    let cb = cross(c, b);
    let a = scale(a, dot(cb, ab) / dot(ab, ab));
    let i1 = add(v1, a);
    (2, i1, sub(i1, t))
}


fn closest_to_segment(p: F3, l1: F3, l2: F3) -> F3 {
    let d = sub(l2, l1);
    let len_sq = dot(d, d);
    if len_sq == 0.0 {
        return l1;
    }
    let lambda = dot(sub(p, l1), d) / len_sq;
    if lambda <= 0.0 {
        l1
    } else if lambda >= 1.0 {
        l2
    } else {
        add(l1, scale(d, lambda))
    }
}

fn dist_sq_to_segment(p: F3, l1: F3, l2: F3) -> f32 {
    let d = sub(p, closest_to_segment(p, l1, l2));
    dot(d, d)
}

/// `axis_dominant_to_m3`: the two rows of the matrix that drops a point onto the plane of `normal`.
fn plane_basis(n: F3) -> (F3, F3) {
    let f = n[0] * n[0] + n[1] * n[1];
    if f > f32::EPSILON {
        let d = 1.0 / f.sqrt();
        let r1 = [n[1] * d, -n[0] * d, 0.0];
        let r2 = [-n[2] * r1[1], n[2] * r1[0], n[0] * r1[1] - n[1] * r1[0]];
        (r1, r2)
    } else {
        ([if n[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0], [0.0, 1.0, 0.0])
    }
}

fn project(basis: &(F3, F3), p: F3) -> [f32; 2] {
    [p[0] * basis.0[0] + p[1] * basis.0[1] + p[2] * basis.0[2], p[0] * basis.1[0] + p[1] * basis.1[1] + p[2] * basis.1[2]]
}

fn isect_point_poly(pt: [f32; 2], verts: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let mut j = verts.len() - 1;
    for i in 0..verts.len() {
        if ((verts[i][1] > pt[1]) != (verts[j][1] > pt[1])) && (pt[0] < (verts[j][0] - verts[i][0]) * (pt[1] - verts[i][1]) / (verts[j][1] - verts[i][1]) + verts[i][0]) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn area_poly_v2(verts: &[[f32; 2]]) -> f32 {
    let mut prev = verts[verts.len() - 1];
    let mut cross = 0.0f32;
    for &curr in verts {
        cross += (prev[0] - curr[0]) * (curr[1] + prev[1]);
        prev = curr;
    }
    (0.5 * cross).abs()
}

fn dist_sq_to_segment_v2(p: [f32; 2], l1: [f32; 2], l2: [f32; 2]) -> f32 {
    let u = [l2[0] - l1[0], l2[1] - l1[1]];
    let h = [p[0] - l1[0], p[1] - l1[1]];
    let denom = u[0] * u[0] + u[1] * u[1];
    let (lambda, cp) = if denom == 0.0 { (0.0, l1) } else {
        let lambda = (u[0] * h[0] + u[1] * h[1]) / denom;
        (lambda, [l1[0] + u[0] * lambda, l1[1] + u[1] * lambda])
    };
    let close = if lambda <= 0.0 { l1 } else if lambda >= 1.0 { l2 } else { cp };
    let (x, y) = (close[0] - p[0], close[1] - p[1]);
    x * x + y * y
}

fn half_tan_v2(a: ([f64; 2], f64), b: ([f64; 2], f64)) -> f64 {
    let area = a.0[0] * b.0[1] - a.0[1] * b.0[0];
    if area != 0.0 {
        let dot = a.0[0] * b.0[0] + a.0[1] * b.0[1];
        let len = a.1 * b.1;
        let result = (len - dot) / area;
        if result.is_finite() {
            return result;
        }
    }
    0.0
}

/// `interp_weights_poly_v2`: mean value weights of `co` over the polygon `v`.
fn interp_weights_poly(v: &[[f32; 2]], co: [f32; 2]) -> Vec<f32> {
    let n = v.len();
    let mut max_value = 0.0f32;
    for p in v {
        max_value = max_value.max((p[0] - co[0]).abs());
        max_value = max_value.max((p[1] - co[1]).abs());
    }
    let eps = 16.0 * f32::EPSILON * max_value;
    let eps_sq = eps * eps;
    let direction = |a: [f32; 2], b: [f32; 2]| {
        let dir = [a[0] as f64 - b[0] as f64, a[1] as f64 - b[1] as f64];
        (dir, (dir[0] * dir[0] + dir[1] * dir[1]).sqrt())
    };
    let mut w = vec![0.0f32; n];
    let (mut i_curr, mut i_next) = (n - 1, 0usize);
    let mut d_curr = direction(v[n - 2], co);
    let mut d_next = direction(v[n - 1], co);
    let mut ht_prev = half_tan_v2(d_curr, d_next);
    let mut total = 0.0f32;
    let mut flag = 0;
    while i_next < n {
        let (v_curr, v_next) = (v[i_curr], v[i_next]);
        if d_next.1 < eps as f64 {
            flag = 1;
            break;
        }
        if dist_sq_to_segment_v2(co, v_curr, v_next) < eps_sq {
            flag = 2;
            break;
        }
        d_curr = d_next;
        d_next = direction(v_next, co);
        let ht = half_tan_v2(d_curr, d_next);
        w[i_curr] = if d_curr.1 == 0.0 { 0.0 } else { ((ht_prev + ht) / d_curr.1) as f32 };
        total += w[i_curr];
        i_curr = i_next;
        i_next += 1;
        ht_prev = ht;
    }
    if flag != 0 {
        w.fill(0.0);
        if flag == 1 {
            w[i_curr] = 1.0;
        } else {
            let (l1, l2) = (v[i_curr], v[i_next % n]);
            let u = [l2[0] - l1[0], l2[1] - l1[1]];
            let h = [co[0] - l1[0], co[1] - l1[1]];
            let dot = u[0] * u[0] + u[1] * u[1];
            let fac = if dot > 0.0 { (u[0] * h[0] + u[1] * h[1]) / dot } else { 0.0 };
            let fac = fac.clamp(0.0, 1.0);
            w[i_curr] = 1.0 - fac;
            w[i_next % n] = fac;
        }
    } else if total != 0.0 {
        for x in w.iter_mut() {
            *x /= total;
        }
    }
    w
}

/// One edge of a bevelled vertex, in the order around it (`EdgeHalf`).
#[derive(Clone)]
struct Half {
    e: usize,
    fprev: i64,
    fnext: i64,
    leftv: usize,
    rightv: usize,
    offset_l: f32,
    offset_r: f32,
    offset_l_spec: f32,
    is_bev: bool,
    is_rev: bool,
    is_seam: bool,
}

impl Half {
    fn new() -> Self {
        Half { e: NONE, fprev: -1, fnext: -1, leftv: NONE, rightv: NONE, offset_l: 0.0, offset_r: 0.0, offset_l_spec: 0.0, is_bev: false, is_rev: false, is_seam: false }
    }
}

/// A vertex on the ring around a bevelled vertex (`BoundVert`); `v` is its result vertex.
struct Bound {
    co: F3,
    efirst: usize,
    elast: usize,
    ebev: usize,
    v: usize,
    profile: Profile,
}

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    None,
    Poly,
    TriFan,
    Adj,
}

struct BevVert {
    v: usize,
    edges: Vec<Half>,
    selcount: usize,
    bounds: Vec<Bound>,
    kind: Kind,
    any_seam: bool,
    vm: VMesh,
}

/// A compressed-row adjacency: group `i` is `items[offsets[i]..offsets[i + 1]]`, ascending.
struct Groups {
    offsets: Vec<usize>,
    items: Vec<usize>,
}

impl Groups {
    fn new(count: usize, pairs: impl Iterator<Item = (usize, usize)> + Clone) -> Self {
        let mut offsets = vec![0usize; count + 1];
        for (group, _) in pairs.clone() {
            offsets[group + 1] += 1;
        }
        for i in 0..count {
            offsets[i + 1] += offsets[i];
        }
        let mut fill = offsets.clone();
        let mut items = vec![0usize; offsets[count]];
        for (group, item) in pairs {
            items[fill[group]] = item;
            fill[group] += 1;
        }
        for i in 0..count {
            items[offsets[i]..offsets[i + 1]].sort_unstable();
        }
        Groups { offsets, items }
    }

    fn of(&self, i: usize) -> &[usize] {
        &self.items[self.offsets[i]..self.offsets[i + 1]]
    }
}

struct Bevel<'a> {
    mesh: &'a IndexedMesh,
    positions: Vec<F3>,
    ranges: Vec<std::ops::Range<usize>>,
    vert_edges: Groups,
    edge_faces: Groups,
    vert_corners: Groups,
    corner_face: Vec<usize>,
    materials: Option<&'a [i32]>,
    seam: Option<&'a [bool]>,
    sharp: Option<&'a [bool]>,
    widths: &'a [f32],
    new_positions: Vec<F3>,
    new_vert_examples: Vec<usize>,
    new_edges: Vec<[usize; 2]>,
    new_edge_examples: Vec<usize>,
    new_edge_ids: HashMap<(usize, usize), usize>,
    new_face_sizes: Vec<usize>,
    new_face_examples: Vec<usize>,
    new_corner_verts: Vec<usize>,
    new_corner_edges: Vec<usize>,
    new_corner_reps: Vec<i64>,
    new_corner_snaps: Vec<i64>,
    uv_layers: Vec<usize>,
    uv_maps: Vec<usize>,
    face_component: Vec<i64>,
    segments: usize,
    shape: f32,
    pro_super_r: f32,
    spacing: grid::Spacing,
    cleared: Vec<(&'static str, usize)>,
    killed_verts: Vec<bool>,
    killed_edges: Vec<bool>,
    killed_faces: Vec<bool>,
    vertex_normals: std::cell::OnceCell<Vec<F3>>,
}

impl<'a> Bevel<'a> {
    fn nv(&self) -> usize {
        self.positions.len()
    }

    fn ne(&self) -> usize {
        self.mesh.edges.len()
    }

    fn nf(&self) -> usize {
        self.mesh.face_sizes.len()
    }

    fn position(&self, v: usize) -> F3 {
        if v < self.nv() {
            self.positions[v]
        } else {
            self.new_positions[v - self.nv()]
        }
    }

    fn other(&self, e: usize, v: usize) -> usize {
        let [a, b] = self.mesh.edges[e];
        if a == v {
            b
        } else {
            a
        }
    }

    /// `bke::mesh::normals_calc_faces`: Newell's normal for every face size.
    fn face_normal(&self, f: usize) -> F3 {
        let ring: Vec<F3> = self.ranges[f].clone().map(|c| self.positions[self.mesh.corner_verts[c]]).collect();
        let mut n = [0.0f32; 3];
        let mut prev = ring[ring.len() - 1];
        for &curr in &ring {
            n[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
            n[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
            n[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
            prev = curr;
        }
        let n = normalize_c(n);
        if n == [0.0; 3] {
            [0.0, 0.0, 1.0]
        } else {
            n
        }
    }

    /// `v->no`: the input mesh's vertex normal (`Mesh::vert_normals`), what a vertex without a face to look along falls back on.
    fn vertex_normal(&self, v: usize) -> F3 {
        self.vertex_normals.get_or_init(|| super::offset::mesh_vertex_normals32(self.mesh))[v]
    }

    /// `bke::mesh::face_center_calc`.
    fn face_center(&self, f: usize) -> F3 {
        let ring: Vec<F3> = self.ranges[f].clone().map(|c| self.positions[self.mesh.corner_verts[c]]).collect();
        match ring.len() {
            3 => std::array::from_fn(|k| (ring[0][k] + ring[1][k] + ring[2][k]) / 3.0),
            4 => std::array::from_fn(|k| (ring[0][k] + ring[1][k] + ring[2][k] + ring[3][k]) / 4.0),
            n => {
                let w = 1.0 / n as f32;
                let mut center = [0.0f32; 3];
                for p in &ring {
                    for k in 0..3 {
                        center[k] += p[k] * w;
                    }
                }
                center
            }
        }
    }

    /// A point a distance `d` from `v` along edge `e`.
    fn slide_dist(&self, e: usize, v: usize, d: f32) -> F3 {
        let v_co = self.position(v);
        let (dir, len) = normalize_length(sub(self.position(self.other(e, v)), v_co));
        let d = if d > len { len - 50.0 * EPSILON_D } else { d };
        add(v_co, scale(dir, d))
    }

    fn is_outside_edge(&self, e: usize, co: F3) -> Option<usize> {
        let [v1, v2] = self.mesh.edges[e];
        let l1 = self.position(v1);
        let u_dir = sub(self.position(v2), l1);
        let h = sub(co, l1);
        let lenu = length(u_dir);
        let u_dir = divide(u_dir, lenu);
        let lambda = dot(u_dir, h);
        if lambda <= -EPSILON_BIG * lenu {
            Some(v1)
        } else if lambda >= (1.0 + EPSILON_BIG) * lenu {
            Some(v2)
        } else {
            None
        }
    }

    fn point_between_edges(&self, co: F3, v: usize, f: usize, e1: usize, e2: usize) -> bool {
        let v_co = self.position(v);
        let dir1 = normalize(sub(v_co, self.position(self.other(e1, v))));
        let dir2 = normalize(sub(v_co, self.position(self.other(e2, v))));
        let dirco = normalize(sub(v_co, co));
        let mut ang11 = angle_between(dir1, dir2);
        let mut ang1co = angle_between(dir1, dirco);
        let normal = self.face_normal(f);
        if dot(cross(dir1, dir2), normal) < 0.0 {
            ang11 = (std::f64::consts::PI * 2.0) as f32 - ang11;
        }
        if dot(cross(dir1, dirco), normal) < 0.0 {
            ang1co = (std::f64::consts::PI * 2.0) as f32 - ang1co;
        }
        ang11 - ang1co > -deg_to_rad(2.0)
    }

    /// `offset_meet`: where the offset lines of edges `e1` and `e2` (halves of `bv`) meet at `bv.v`;
    /// `f` is their common face, -1 with `edges_between` when edges lie between them.
    fn offset_meet(&self, bv: &BevVert, e1: usize, e2: usize, f: i64, edges_between: bool) -> Result<F3, String> {
        let n = bv.edges.len();
        let (h1, h2) = (&bv.edges[e1], &bv.edges[e2]);
        let v = bv.v;
        let v_co = self.position(v);
        let dir1 = sub(v_co, self.position(self.other(h1.e, v)));
        let dir2 = sub(self.position(self.other(h2.e, v)), v_co);
        let (mut dir1n, mut dir2p) = ([0.0; 3], [0.0; 3]);
        if edges_between {
            let e1next = &bv.edges[(e1 + 1) % n];
            let e2prev = &bv.edges[(e2 + n - 1) % n];
            dir1n = sub(self.position(self.other(e1next.e, v)), v_co);
            dir2p = sub(v_co, self.position(self.other(e2prev.e, v)));
        }
        let small = deg_to_rad(10.0);
        let epsilon_ang = deg_to_rad(2.0);
        let ang = angle_between(normalize(dir1), normalize(dir2));
        if ang < epsilon_ang {
            let mut norm_v = [0.0f32; 3];
            if f != -1 {
                norm_v = self.face_normal(f as usize);
            } else {
                let mut count = 0;
                let mut e = e1;
                while e != e2 {
                    let fnext = bv.edges[e].fnext;
                    if fnext != -1 {
                        norm_v = add(norm_v, self.face_normal(fnext as usize));
                        count += 1;
                    }
                    e = (e + 1) % n;
                }
                norm_v = if count == 0 { self.vertex_normal(v) } else { divide(norm_v, count as f32) };
            }
            let norm_perp1 = normalize(cross(add(dir1, dir2), norm_v));
            let d = h1.offset_r.max(h2.offset_l);
            let d = d / (ang / 2.0).cos();
            return Ok(add(v_co, scale(norm_perp1, d)));
        }
        if (ang - std::f32::consts::PI).abs() < epsilon_ang {
            let d = h1.offset_r.max(h2.offset_l);
            return Ok(self.slide_dist(h2.e, v, d));
        }
        let (norm_v1, norm_v2);
        if f != -1 && ang < small {
            norm_v1 = self.face_normal(f as usize);
            norm_v2 = norm_v1;
        } else if !edges_between {
            let mut n1 = normalize(cross(dir2, dir1));
            let reference = if f != -1 { self.face_normal(f as usize) } else { self.vertex_normal(v) };
            if dot(n1, reference) < 0.0 {
                n1 = neg(n1);
            }
            norm_v1 = n1;
            norm_v2 = n1;
        } else {
            let mut n1 = normalize(cross(dir1n, dir1));
            let reference = if h1.fnext != -1 { self.face_normal(h1.fnext as usize) } else { self.vertex_normal(v) };
            if dot(n1, reference) < 0.0 {
                n1 = neg(n1);
            }
            let mut n2 = normalize(cross(dir2, dir2p));
            let reference = if h2.fprev != -1 { self.face_normal(h2.fprev as usize) } else { self.vertex_normal(v) };
            if dot(n2, reference) < 0.0 {
                n2 = neg(n2);
            }
            norm_v1 = n1;
            norm_v2 = n2;
        }
        let norm_perp1 = normalize(cross(dir1, norm_v1));
        let norm_perp2 = normalize(cross(dir2, norm_v2));
        let off1a = add(v_co, scale(norm_perp1, h1.offset_r));
        let off1b = add(off1a, dir1);
        let off2a = add(v_co, scale(norm_perp2, h2.offset_l));
        let off2b = add(off2a, dir2);
        let (kind, mut meetco, isect2) = isect_line_line(off1a, off1b, off2a, off2b);
        if kind == 0 {
            return Ok(off1a);
        }
        if h1.offset_r == 0.0 {
            if let Some(closer) = self.is_outside_edge(h1.e, meetco) {
                meetco = self.position(closer);
            }
        }
        if h2.offset_l == 0.0 {
            if let Some(closer) = self.is_outside_edge(h2.e, meetco) {
                meetco = self.position(closer);
            }
        }
        if edges_between && h1.offset_r > 0.0 && h2.offset_l > 0.0 {
            if kind == 2 {
                meetco = scale(add(meetco, isect2), 0.5);
            }
            let mut e = e1;
            while e != e2 {
                let fnext = bv.edges[e].fnext;
                if fnext != -1 {
                    let no = self.face_normal(fnext as usize);
                    let plane_w = -dot(no, v_co);
                    let dropco = sub(meetco, scale(no, dot(no, meetco) + plane_w));
                    if self.point_between_edges(dropco, v, fnext as usize, bv.edges[e].e, bv.edges[(e + 1) % n].e) {
                        meetco = dropco;
                        break;
                    }
                }
                e = (e + 1) % n;
            }
        }
        Ok(meetco)
    }

    /// `offset_in_plane`: the point `offset` from the edge half's end, beside it in the plane of `no`.
    fn offset_in_plane(&self, h: &Half, no: Option<F3>, left: bool) -> F3 {
        let [a, b] = self.mesh.edges[h.e];
        let v = if h.is_rev { b } else { a };
        let v_co = self.position(v);
        let dir = normalize(sub(self.position(self.other(h.e, v)), v_co));
        let no = no.unwrap_or_else(|| if dir[0].abs() < dir[1].abs() { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] });
        let fdir = if left { normalize(cross(dir, no)) } else { normalize(cross(no, dir)) };
        add(v_co, scale(fdir, if left { h.offset_l } else { h.offset_r }))
    }


    fn uv(&self, layer: usize, corner: usize) -> [f32; 2] {
        match &self.mesh.attributes[layer].values {
            Values::Float(v) => [v[2 * corner], v[2 * corner + 1]],
            _ => [0.0; 2],
        }
    }

    fn corner_of(&self, f: usize, v: usize) -> Option<usize> {
        self.ranges[f].clone().find(|&c| self.mesh.corner_verts[c] == v)
    }

    /// `contig_uv_maps_across_edge`: both ends of `e` have the same UV in `f1` and `f2`, in every layer.
    fn contiguous_uv(&self, e: usize, f1: usize, f2: usize) -> bool {
        if self.uv_maps.is_empty() {
            return true;
        }
        let [v1, v2] = self.mesh.edges[e];
        let corners = [(f1, v1), (f1, v2), (f2, v1), (f2, v2)].map(|(f, v)| self.corner_of(f, v));
        let [Some(a1), Some(a2), Some(b1), Some(b2)] = corners else { return false };
        self.uv_maps.iter().all(|&layer| self.uv(layer, a1) == self.uv(layer, b1) && self.uv(layer, a2) == self.uv(layer, b2))
    }

    /// `UVMapInfo::find_components`: faces joined by edges with contiguous UVs, numbered by a depth
    /// first walk, the topmost face's component first and the bottom-most second.
    fn uv_components(&self) -> Vec<i64> {
        let nf = self.nf();
        let mut component = vec![-1i64; nf];
        if nf == 0 {
            return component;
        }
        let mut in_stack = vec![false; nf];
        let mut current = -1i64;
        for f in 0..nf {
            if component[f] != -1 || in_stack[f] {
                continue;
            }
            current += 1;
            let mut stack = vec![f];
            in_stack[f] = true;
            while let Some(f_curr) = stack.pop() {
                in_stack[f_curr] = false;
                if component[f_curr] != -1 {
                    continue;
                }
                component[f_curr] = current;
                for c in self.ranges[f_curr].clone() {
                    let e = self.mesh.corner_edges[c];
                    for &other in self.edge_faces.of(e) {
                        if other != f_curr && component[other] == -1 && !in_stack[other] && self.contiguous_uv(e, f_curr, other) {
                            stack.push(other);
                            in_stack[other] = true;
                        }
                    }
                }
            }
        }
        if current <= 0 {
            return component;
        }
        let (mut top_z, mut top) = (-1e30f32, -1i64);
        let (mut bottom_z, mut bottom) = (1e30f32, -1i64);
        for f in 0..nf {
            let (mut low, mut high) = (1e30f32, -1e30f32);
            for c in self.ranges[f].clone() {
                let z = self.positions[self.mesh.corner_verts[c]][2];
                low = low.min(z);
                high = high.max(z);
            }
            let z = (low + high) * 0.5;
            if z > top_z {
                top_z = z;
                top = component[f];
            }
            if z < bottom_z {
                bottom_z = z;
                bottom = component[f];
            }
        }
        let swap = |component: &mut Vec<i64>, a: i64, b: i64| {
            if a != b {
                for c in component.iter_mut() {
                    if *c == a {
                        *c = b;
                    } else if *c == b {
                        *c = a;
                    }
                }
            }
        };
        let first = component[0];
        swap(&mut component, first, top);
        if bottom != top {
            if bottom == 0 {
                bottom = top;
            }
            let second = component[1];
            swap(&mut component, second, bottom);
        }
        component
    }

    fn incident_edges(&self, f: usize, v: usize) -> (usize, usize) {
        let (mut e1, mut e2) = (NONE, NONE);
        for c in self.ranges[f].clone() {
            let e = self.mesh.corner_edges[c];
            let [a, b] = self.mesh.edges[e];
            if a == v || b == v {
                if e1 == NONE {
                    e1 = e;
                } else if e2 == NONE {
                    e2 = e;
                }
            }
        }
        (e1, e2)
    }

    fn face_basis(&self, f: usize) -> (F3, F3) {
        plane_basis(self.face_normal(f))
    }

    fn face_point_inside(&self, f: usize, co: F3) -> bool {
        let basis = self.face_basis(f);
        let ring: Vec<[f32; 2]> = self.ranges[f].clone().map(|c| project(&basis, self.positions[self.mesh.corner_verts[c]])).collect();
        isect_point_poly(project(&basis, co), &ring)
    }

    fn internal_boundverts(&self, bv: &BevVert, f: usize) -> Vec<usize> {
        let mut inside = Vec::new();
        for (b, bound) in bv.bounds.iter().enumerate() {
            if self.face_point_inside(f, bound.co) {
                inside.push(b);
                if inside.len() == 3 {
                    break;
                }
            }
        }
        inside
    }

    fn projected_boundary_area(&self, bv: &BevVert, f: usize) -> f32 {
        let basis = self.face_basis(f);
        let (e1, e2) = self.incident_edges(f, bv.v);
        let unsnapped = self.internal_boundverts(bv, f);
        let segment = |e: usize| self.mesh.edges[e].map(|v| self.positions[v]);
        let (s1, s2) = (segment(e1), segment(e2));
        let ring: Vec<[f32; 2]> = bv
            .bounds
            .iter()
            .enumerate()
            .map(|(b, bound)| {
                if unsnapped.contains(&b) {
                    project(&basis, bound.co)
                } else {
                    let snap1 = closest_to_segment(bound.co, s1[0], s1[1]);
                    let snap2 = closest_to_segment(bound.co, s2[0], s2[1]);
                    let d1 = dist_sq_to_segment(bound.co, s1[0], s1[1]);
                    let d2 = dist_sq_to_segment(bound.co, s2[0], s2[1]);
                    project(&basis, if d1 <= d2 { snap1 } else { snap2 })
                }
            })
            .collect();
        area_poly_v2(&ring)
    }

    fn closer_edge(&self, co: F3, e1: usize, e2: usize) -> usize {
        let d = |e: usize| {
            let [a, b] = self.mesh.edges[e];
            dist_sq_to_segment(co, self.position(a), self.position(b))
        };
        if d(e1) <= d(e2) {
            e1
        } else {
            e2
        }
    }

    /// The face and mean value weights each new corner interpolates its attributes from, `None` for a
    /// corner without a source face.
    fn corner_weights(&self) -> Vec<Option<(usize, Vec<f32>)>> {
        let mut face_of = Vec::with_capacity(self.new_corner_verts.len());
        for (nf, &size) in self.new_face_sizes.iter().enumerate() {
            face_of.extend(std::iter::repeat_n(nf, size));
        }
        (0..self.new_corner_verts.len())
            .map(|nc| {
                let example = self.new_face_examples[face_of[nc]];
                let src = if self.new_corner_reps[nc] >= 0 { self.new_corner_reps[nc] as usize } else { example };
                if src == NONE || src >= self.nf() {
                    return None;
                }
                let mut co = self.position(self.new_corner_verts[nc]);
                if self.new_corner_snaps[nc] >= 0 {
                    let [a, b] = self.mesh.edges[self.new_corner_snaps[nc] as usize];
                    co = closest_to_segment(co, self.position(a), self.position(b));
                }
                let basis = self.face_basis(src);
                let ring: Vec<[f32; 2]> = self.ranges[src].clone().map(|c| project(&basis, self.positions[self.mesh.corner_verts[c]])).collect();
                Some((src, interp_weights_poly(&ring, project(&basis, co))))
            })
            .collect()
    }

    /// A boolean corner attribute over the result: surviving corners copied, new corners mixed by the
    /// default mixer (weighted share of true at least one half).
    fn bool_values(&self, layer: usize, weights: &[Option<(usize, Vec<f32>)>]) -> Vec<bool> {
        let Values::Bool(source) = &self.mesh.attributes[layer].values else { return Vec::new() };
        let mut values: Vec<bool> = (0..self.nf()).filter(|&f| !self.killed_faces[f]).flat_map(|f| self.ranges[f].clone().map(|c| source[c])).collect();
        for w in weights {
            values.push(match w {
                None => false,
                Some((src, w)) => {
                    let (mut sum, mut total) = (0.0f32, 0.0f32);
                    for (i, c) in self.ranges[*src].clone().enumerate() {
                        sum += if source[c] { 1.0 } else { 0.0 } * w[i];
                        total += w[i];
                    }
                    total > 0.0 && sum * (1.0 / total) >= 0.5
                }
            });
        }
        values
    }

    /// The UV layer `layer` of the result: surviving corners copied, new corners interpolated from
    /// their source face and averaged where the corners at one new vertex share a source UV bucket
    /// (`fill_new_corner_uvs`, `merge_uvs`).
    fn uv_values(&self, layer: usize, survivors: usize, weights: &[Option<(usize, Vec<f32>)>]) -> Vec<f32> {
        let new_corners = self.new_corner_verts.len();
        let mut face_of = Vec::with_capacity(new_corners);
        for (nf, &size) in self.new_face_sizes.iter().enumerate() {
            face_of.extend(std::iter::repeat_n(nf, size));
        }
        let mut new_uv: Vec<[f32; 2]> = weights
            .iter()
            .map(|w| match w {
                None => [0.0; 2],
                Some((src, w)) => {
                    let mut result = [0.0f32; 2];
                    for (i, c) in self.ranges[*src].clone().enumerate() {
                        let uv = self.uv(layer, c);
                        result[0] += w[i] * uv[0];
                        result[1] += w[i] * uv[1];
                    }
                    result
                }
            })
            .collect();
        let mut at_vertex: HashMap<usize, Vec<usize>> = HashMap::new();
        for (nc, &v) in self.new_corner_verts.iter().enumerate() {
            if v >= self.nv() {
                at_vertex.entry(v).or_default().push(nc);
            }
        }
        let mut buckets: HashMap<usize, Vec<Vec<usize>>> = HashMap::new();
        for (&v, corners) in &at_vertex {
            if corners.len() <= 1 {
                continue;
            }
            let origin = self.new_vert_examples[v - self.nv()];
            let groups = buckets.entry(origin).or_insert_with(|| {
                let mut groups: Vec<Vec<usize>> = Vec::new();
                for &c in self.vert_corners.of(origin) {
                    let luv = self.uv(layer, c);
                    let near = |c2: usize| {
                        let other = self.uv(layer, c2);
                        (luv[0] - other[0]).abs() < 0.0001 && (luv[1] - other[1]).abs() < 0.0001
                    };
                    match groups.iter_mut().find(|g| g.iter().any(|&c2| near(c2))) {
                        Some(group) => group.push(c),
                        None => groups.push(vec![c]),
                    }
                }
                groups
            });
            for group in groups.iter() {
                let matching: Vec<usize> = corners
                    .iter()
                    .copied()
                    .filter(|&nc| {
                        let example = self.new_face_examples[face_of[nc]];
                        example != NONE && example < self.nf() && self.corner_of(example, origin).is_some_and(|c| group.contains(&c))
                    })
                    .collect();
                if matching.len() <= 1 {
                    continue;
                }
                let mut average = [0.0f32; 2];
                for &nc in &matching {
                    average[0] += new_uv[nc][0];
                    average[1] += new_uv[nc][1];
                }
                average = [average[0] / matching.len() as f32, average[1] / matching.len() as f32];
                for &nc in &matching {
                    new_uv[nc] = average;
                }
            }
        }
        let mut values = Vec::with_capacity(2 * (survivors + new_corners));
        for f in (0..self.nf()).filter(|&f| !self.killed_faces[f]) {
            for c in self.ranges[f].clone() {
                values.extend(self.uv(layer, c));
            }
        }
        for uv in new_uv {
            values.extend(uv);
        }
        values
    }

    fn edges_face_connected(&self, e1: usize, e2: usize) -> bool {
        let faces = self.edge_faces.of(e2);
        self.edge_faces.of(e1).iter().any(|f| faces.contains(f))
    }

    fn fast_edge_order(&self, v: usize, order: &mut [usize], wires: &[usize]) -> bool {
        let n = order.len();
        let mut e = order[0];
        if self.edge_faces.of(e).is_empty() {
            return false;
        }
        for i in 1..n {
            let mut shared = 0;
            let mut first = NONE;
            for &e2 in self.vert_edges.of(v) {
                if order[..i].contains(&e2) || wires.contains(&e2) {
                    continue;
                }
                for f in self.edge_faces.of(e2) {
                    if self.edge_faces.of(e).contains(f) {
                        shared += 1;
                        if first == NONE {
                            first = e2;
                        }
                    }
                }
                if shared >= 3 {
                    break;
                }
            }
            if shared == 1 || (i == 1 && shared == 2) {
                e = first;
                order[i] = e;
            } else {
                for slot in order.iter_mut().take(i).skip(1) {
                    *slot = NONE;
                }
                return false;
            }
        }
        true
    }

    fn extend_edge_order(&self, v: usize, order: &mut [usize], i: usize, wires: &[usize]) -> usize {
        let e = order[i];
        let mut sucs = Vec::new();
        for &e2 in self.vert_edges.of(v) {
            if !order[..=i].contains(&e2) && !wires.contains(&e2) && self.edges_face_connected(e, e2) {
                sucs.push(e2);
            }
        }
        let mut best = i;
        let mut saved: Vec<usize> = Vec::new();
        let j = i;
        for &next in &sucs {
            order[j + 1] = next;
            let tried = self.extend_edge_order(v, order, j + 1, wires);
            if tried > best || (tried == best && self.edges_face_connected(order[tried], order[0])) {
                best = tried;
                saved = order[j + 1..=best].to_vec();
            }
            for slot in order.iter_mut().take(tried + 1).skip(j + 1) {
                *slot = NONE;
            }
        }
        if best > j {
            order[j + 1..=best].copy_from_slice(&saved);
        }
        best
    }

    /// `find_bevel_edge_order`: the non-wire edges of `v` in an order whose neighbours share a face,
    /// and the face each pair of neighbours shares.
    fn edge_order(&self, v: usize, first: usize, count: usize, wires: &[usize]) -> Vec<Half> {
        let mut order = vec![NONE; count];
        let mut first = first;
        let mut i = 0;
        loop {
            order[i] = first;
            if i == 0 && self.fast_edge_order(v, &mut order, wires) {
                break;
            }
            i = self.extend_edge_order(v, &mut order, i, wires);
            i += 1;
            if i >= count {
                break;
            }
            first = NONE;
            for &e in self.vert_edges.of(v) {
                if order[..i].contains(&e) || wires.contains(&e) {
                    continue;
                }
                if first == NONE {
                    first = e;
                }
                if self.edge_faces.of(e).len() == 1 {
                    first = e;
                    break;
                }
            }
        }
        let mut halves: Vec<Half> = order
            .iter()
            .map(|&e| Half { e, ..Half::new() })
            .collect();
        for i in 0..count {
            let j = (i + 1) % count;
            if halves[i].fnext != -1 || halves[j].fprev != -1 {
                continue;
            }
            let mut best = -1i64;
            for &f in self.edge_faces.of(halves[i].e) {
                // Two edges share both their faces: each side takes its own, as `bmesh.ops.bevel` does. The
                // node takes one face for both, and its cut leaves the surface.
                let is_taken = halves.iter().any(|h| h.fnext == f as i64);
                if !is_taken && self.edge_faces.of(halves[j].e).contains(&f) && self.ranges[f].clone().any(|c| self.mesh.corner_verts[c] == v) {
                    best = f as i64;
                }
            }
            if best != -1 {
                halves[i].fnext = best;
                halves[j].fprev = best;
            }
        }
        halves
    }

    fn ccw_test(&self, a: usize, b: usize, f: i64) -> i32 {
        if f == -1 {
            return 0;
        }
        let range = self.ranges[f as usize].clone();
        let (mut ca, mut cb) = (-1i64, -1i64);
        for c in range.clone() {
            if self.mesh.corner_edges[c] == a {
                ca = (c - range.start) as i64;
            }
            if self.mesh.corner_edges[c] == b {
                cb = (c - range.start) as i64;
            }
        }
        if ca == -1 || cb == -1 {
            return 0;
        }
        if (cb + 1) % range.len() as i64 == ca {
            1
        } else {
            -1
        }
    }

    /// `bevel_vert_construct` followed by `build_boundary` (construct): `None` for a vertex with no bevelled edge.
    fn construct(&self, v: usize) -> Result<Option<BevVert>, String> {
        let (mut selected, mut total) = (0usize, 0usize);
        let mut first = NONE;
        let mut wires = Vec::new();
        for &e in self.vert_edges.of(v) {
            let faces = self.edge_faces.of(e).len();
            if self.selected(e) {
                selected += 1;
                if first == NONE {
                    first = e;
                }
            }
            if faces == 1 {
                first = e;
            }
            if faces > 0 {
                total += 1;
            }
            if faces == 0 {
                wires.push(e);
            }
        }
        if first == NONE && !self.vert_edges.of(v).is_empty() {
            first = self.vert_edges.of(v)[0];
        }
        if selected == 0 {
            return Ok(None);
        }
        if total <= 1 {
            return Err("unsupported: bevelled vertex with one edge".to_owned());
        }
        let mut halves = self.edge_order(v, first, total, &wires);
        for h in &mut halves {
            h.is_bev = self.selected(h.e);
            h.is_rev = self.mesh.edges[h.e][1] == v;
        }
        let mut ccw = 0;
        for i in 0..total {
            ccw += self.ccw_test(halves[i].e, halves[(i + 1) % total].e, halves[i].fnext);
        }
        if ccw < 0 {
            for i in 0..total / 2 {
                halves.swap(i, total - i - 1);
                for k in [i, total - i - 1] {
                    let h = &mut halves[k];
                    std::mem::swap(&mut h.fprev, &mut h.fnext);
                }
            }
            if total % 2 == 1 {
                let h = &mut halves[total / 2];
                std::mem::swap(&mut h.fprev, &mut h.fnext);
            }
        }
        for h in &mut halves {
            if h.is_bev {
                h.offset_l = self.widths[h.e];
                h.offset_r = self.widths[h.e];
                h.offset_l_spec = h.offset_l;
            }
            h.is_seam = h.fprev == -1 || h.fnext == -1 || !self.contiguous_uv(h.e, h.fprev as usize, h.fnext as usize);
        }
        let mut bv = BevVert { v, edges: halves, selcount: selected, bounds: Vec::new(), kind: Kind::None, any_seam: false, vm: VMesh::new(0, 1) };
        self.build_boundary(&mut bv)?;
        Ok(Some(bv))
    }

    fn selected(&self, e: usize) -> bool {
        self.widths[e] > 0.0 && self.edge_faces.of(e).len() == 2
    }

    fn add_bound(bv: &mut BevVert, co: F3) -> usize {
        bv.bounds.push(Bound { co, efirst: NONE, elast: NONE, ebev: NONE, v: NONE, profile: Profile::default() });
        bv.bounds.len() - 1
    }

    fn set_seams(bv: &mut BevVert) {
        let n = bv.edges.len();
        bv.any_seam = false;
        for b in 0..bv.bounds.len() {
            let mut any = false;
            let mut e = bv.bounds[b].efirst;
            while e != NONE {
                any |= bv.edges[e].is_seam;
                if e == bv.bounds[b].elast {
                    break;
                }
                e = (e + 1) % n;
            }
            bv.any_seam |= any;
        }
    }

    fn build_boundary(&self, bv: &mut BevVert) -> Result<(), String> {
        let n = bv.edges.len();
        let last = n - 1;
        let efirst = (0..n).map(|k| (last + k) % n).find(|&k| bv.edges[k].is_bev).unwrap();
        if bv.selcount == 1 {
            return self.build_terminal(bv, efirst);
        }
        let mut e = efirst;
        loop {
            let mut between = 0;
            let mut e2 = (e + 1) % n;
            while !bv.edges[e2].is_bev {
                between += 1;
                e2 = (e2 + 1) % n;
            }
            let co = if between == 0 { self.offset_meet(bv, e, e2, bv.edges[e].fnext, false)? } else { self.offset_meet(bv, e, e2, -1, true)? };
            let b = Self::add_bound(bv, co);
            bv.bounds[b].efirst = e;
            bv.bounds[b].elast = e2;
            bv.bounds[b].ebev = e2;
            bv.edges[e].rightv = b;
            bv.edges[e2].leftv = b;
            let mut e3 = (e + 1) % n;
            while e3 != e2 {
                bv.edges[e3].leftv = b;
                bv.edges[e3].rightv = b;
                e3 = (e3 + 1) % n;
            }
            e = e2;
            if e == efirst {
                break;
            }
        }
        Self::set_seams(bv);
        bv.kind = if bv.bounds.len() == 2 {
            Kind::None
        } else if self.segments == 1 {
            Kind::Poly
        } else {
            Kind::Adj
        };
        Ok(())
    }

    fn build_terminal(&self, bv: &mut BevVert, efirst: usize) -> Result<(), String> {
        let n = bv.edges.len();
        let v = bv.v;
        let e = efirst;
        if bv.edges.len() == 2 {
            let h = &bv.edges[e];
            let no = if h.fprev != -1 {
                Some(self.face_normal(h.fprev as usize))
            } else if h.fnext != -1 {
                Some(self.face_normal(h.fnext as usize))
            } else {
                None
            };
            let co1 = self.offset_in_plane(h, no, true);
            let b = Self::add_bound(bv, co1);
            bv.bounds[b].efirst = e;
            bv.bounds[b].elast = e;
            bv.bounds[b].ebev = e;
            bv.edges[e].leftv = b;
            let h = &bv.edges[e];
            let no = if h.fnext != -1 {
                Some(self.face_normal(h.fnext as usize))
            } else if h.fprev != -1 {
                Some(self.face_normal(h.fprev as usize))
            } else {
                None
            };
            let co2 = self.offset_in_plane(h, no, false);
            let b = Self::add_bound(bv, co2);
            bv.bounds[b].efirst = e;
            bv.bounds[b].elast = e;
            bv.edges[e].rightv = b;
            let next = (e + 1) % n;
            let co_slide = self.slide_dist(bv.edges[next].e, v, bv.edges[e].offset_l);
            let b = Self::add_bound(bv, co_slide);
            bv.bounds[b].efirst = next;
            bv.bounds[b].elast = next;
            bv.edges[next].leftv = b;
            bv.edges[next].rightv = b;
            Self::set_seams(bv);
            return Ok(());
        }
        let prev = (e + n - 1) % n;
        let co1 = self.offset_meet(bv, prev, e, bv.edges[e].fprev, false)?;
        let b = Self::add_bound(bv, co1);
        bv.bounds[b].efirst = prev;
        bv.bounds[b].elast = e;
        bv.bounds[b].ebev = e;
        bv.edges[e].leftv = b;
        bv.edges[prev].leftv = b;
        bv.edges[prev].rightv = b;
        let e = (e + 1) % n;
        let co2 = self.offset_meet(bv, (e + n - 1) % n, e, bv.edges[e].fprev, false)?;
        let b = Self::add_bound(bv, co2);
        bv.bounds[b].efirst = (e + n - 1) % n;
        bv.bounds[b].elast = e;
        bv.edges[e].leftv = b;
        bv.edges[e].rightv = b;
        bv.edges[(e + n - 1) % n].rightv = b;
        let mut d = bv.edges[efirst].offset_l_spec;
        if self.shape < 0.25 {
            d *= 2.0f32.sqrt();
        }
        let mut e = (e + 1) % n;
        while (e + 1) % n != efirst {
            let co = self.slide_dist(bv.edges[e].e, v, d);
            let b = Self::add_bound(bv, co);
            bv.bounds[b].efirst = e;
            bv.bounds[b].elast = e;
            bv.edges[e].leftv = b;
            bv.edges[e].rightv = b;
            e = (e + 1) % n;
        }
        if self.segments > 1 {
            self.set_profile_params(bv, 0);
            Self::move_profile_plane(bv, 0, self.position(v));
        }
        Self::set_seams(bv);
        bv.kind = if bv.bounds.len() == 2 && n == 3 {
            Kind::None
        } else if bv.bounds.len() == 3 {
            Kind::TriFan
        } else {
            Kind::Poly
        };
        Ok(())
    }

    /// `choose_rep_face`: the face of `faces` (-1 skipped) lowest in material, then highest in z, x, y of its centre.
    fn choose_rep_face(&self, faces: &[i64]) -> i64 {
        let scores = |f: i64| -> Option<[f32; 5]> {
            if f < 0 || f as usize >= self.nf() {
                return None;
            }
            let f = f as usize;
            let c = self.face_center(f);
            let component = self.face_component.get(f).map_or(0.0, |&k| k as f32);
            Some([component, self.materials.map_or(0.0, |m| m[f] as f32), c[2], c[0], c[1]])
        };
        let values: Vec<Option<[f32; 5]>> = faces.iter().map(|&f| scores(f)).collect();
        let mut viable: Vec<bool> = values.iter().map(|v| v.is_some()).collect();
        let mut remaining = viable.iter().filter(|&&b| b).count();
        if remaining == 0 {
            return -1;
        }
        let mut best: i64 = -1;
        for k in 0..6 {
            if remaining <= 1 {
                break;
            }
            for fi in 0..faces.len() {
                if !viable[fi] || fi as i64 == best {
                    continue;
                }
                if best == -1 {
                    best = fi as i64;
                    continue;
                }
                let key = |i: usize| -> f32 {
                    match k {
                        1 => 0.0,
                        0 => values[i].unwrap()[0],
                        _ => values[i].unwrap()[k - 1],
                    }
                };
                if key(fi) < key(best as usize) {
                    best = fi as i64;
                    for j in (0..fi).rev() {
                        if viable[j] {
                            viable[j] = false;
                            remaining -= 1;
                        }
                    }
                } else if key(fi) > key(best as usize) {
                    viable[fi] = false;
                    remaining -= 1;
                }
            }
        }
        if best == -1 {
            best = 0;
        }
        faces[best as usize]
    }

    fn boundvert_rep_face(bv: &BevVert, b: usize) -> i64 {
        let v = &bv.bounds[b];
        let count = bv.bounds.len();
        if v.ebev != NONE {
            return bv.edges[v.ebev].fprev;
        }
        if v.efirst != NONE {
            let (first, last) = (&bv.edges[v.efirst], &bv.edges[v.elast]);
            let mut frep = first.fprev;
            if frep < 0 {
                if first.fnext >= 0 {
                    frep = first.fnext;
                } else if last.fprev >= 0 {
                    frep = last.fprev;
                }
            }
            return frep;
        }
        let prev = &bv.bounds[(b + count - 1) % count];
        if prev.elast != NONE {
            let mut frep = bv.edges[prev.elast].fnext;
            let next = &bv.bounds[(b + 1) % count];
            if next.efirst != NONE && frep < 0 {
                frep = bv.edges[next.efirst].fprev;
            }
            return frep;
        }
        -1
    }

    fn frep_for_center_poly(&self, bv: &BevVert) -> i64 {
        let consider_all = bv.selcount == 1;
        let mut choices: Vec<i64> = Vec::new();
        let mut any = -1;
        for h in &bv.edges {
            if !h.is_bev && !consider_all {
                continue;
            }
            let chosen = self.choose_rep_face(&[h.fprev, h.fnext]);
            if chosen < 0 {
                continue;
            }
            if any < 0 {
                any = chosen;
            }
            if !choices.contains(&chosen) {
                if !self.uv_maps.is_empty() && self.projected_boundary_area(bv, chosen as usize) < EPSILON_BIG {
                    continue;
                }
                choices.push(chosen);
            }
        }
        if choices.is_empty() {
            any
        } else {
            self.choose_rep_face(&choices)
        }
    }

    fn new_vert(&mut self, co: F3, example: usize) -> usize {
        self.new_positions.push(co);
        self.new_vert_examples.push(example);
        self.nv() + self.new_positions.len() - 1
    }

    fn find_edge(&self, a: usize, b: usize) -> Option<usize> {
        let (low, high) = (a.min(b), a.max(b));
        if high < self.nv() {
            if let Some(&e) = self.vert_edges.of(low).iter().find(|&&e| self.other(e, low) == high) {
                return Some(e);
            }
        }
        self.new_edge_ids.get(&(low, high)).copied()
    }

    fn edge_create(&mut self, a: usize, b: usize, example: Option<usize>) -> usize {
        if let Some(e) = self.find_edge(a, b) {
            return e;
        }
        let (low, high) = (a.min(b), a.max(b));
        let id = self.ne() + self.new_edges.len();
        self.new_edges.push([low, high]);
        self.new_edge_examples.push(example.unwrap_or(NONE));
        self.new_edge_ids.insert((low, high), id);
        id
    }

    fn set_example(&mut self, e: usize, example: usize) {
        let base = self.ne();
        if e >= base {
            self.new_edge_examples[e - base] = example;
        }
    }

    fn face_create(&mut self, verts: &[usize], example: i64) {
        for i in 0..verts.len() {
            let e = self.edge_create(verts[i], verts[(i + 1) % verts.len()], None);
            self.new_corner_verts.push(verts[i]);
            self.new_corner_edges.push(e);
            self.new_corner_reps.push(-1);
            self.new_corner_snaps.push(-1);
        }
        self.new_face_sizes.push(verts.len());
        self.new_face_examples.push(if example < 0 { NONE } else { example as usize });
    }

    /// `face_set_corner_reps` for the face just created: per corner, the source face its UV comes from
    /// and the edge its position snaps to (-1: none; an empty slice leaves the default).
    fn set_corner_reps(&mut self, reps: &[i64], snaps: &[i64]) {
        let size = *self.new_face_sizes.last().unwrap();
        let start = self.new_corner_verts.len() - size;
        for i in 0..size {
            if !reps.is_empty() {
                self.new_corner_reps[start + i] = reps[i];
            }
            if !snaps.is_empty() {
                self.new_corner_snaps[start + i] = snaps[i];
            }
        }
    }

    fn project_to_edge(&self, e: usize, co_a: F3, co_b: F3) -> F3 {
        let [v0, v1] = self.mesh.edges[e];
        let (p0, p1) = (self.position(v0), self.position(v1));
        let (kind, projco, _) = isect_line_line(p0, p1, co_a, co_b);
        if kind == 0 {
            p0
        } else {
            projco
        }
    }

    fn edge_direction(&self, e: usize) -> F3 {
        let [v0, v1] = self.mesh.edges[e];
        sub(self.position(v0), self.position(v1))
    }

    /// `set_profile_params`: the profile of boundary vertex `b` (start, middle, end, plane and projection).
    fn set_profile_params(&self, bv: &mut BevVert, b: usize) {
        let n = bv.bounds.len();
        let count = bv.edges.len();
        let start = bv.bounds[b].co;
        let end = bv.bounds[(b + 1) % n].co;
        let mut pro = bv.bounds[b].profile.clone();
        let mut linear = true;
        let ebev = bv.bounds[b].ebev;
        if ebev != NONE {
            let h = &bv.edges[ebev];
            linear = false;
            pro.super_r = self.pro_super_r;
            let dir = self.edge_direction(h.e);
            pro.proj_dir = normalize(if h.is_rev { neg(dir) } else { dir });
            pro.middle = self.project_to_edge(h.e, start, end);
            pro.start = start;
            pro.end = end;
            let mut d1 = normalize(sub(pro.middle, start));
            let mut d2 = normalize(sub(pro.middle, end));
            pro.plane_no = normalize(cross(d1, d2));
            if nearly_parallel(d1, d2) {
                let v_co = self.position(bv.v);
                pro.middle = v_co;
                let (prev, next) = (&bv.edges[(ebev + count - 1) % count], &bv.edges[(ebev + 1) % count]);
                if prev.is_bev && next.is_bev && bv.selcount >= 3 {
                    let d3 = normalize(self.edge_direction(prev.e));
                    let d4 = normalize(self.edge_direction(next.e));
                    if nearly_parallel(d3, d4) {
                        pro.middle = midpoint(start, end);
                        linear = true;
                    } else {
                        let (kind, meet, _) = isect_line_line(start, add(start, d3), end, add(end, d4));
                        if kind != 0 {
                            pro.middle = meet;
                        } else {
                            pro.middle = midpoint(start, end);
                            linear = true;
                        }
                    }
                }
                pro.end = end;
                d1 = normalize(sub(pro.middle, start));
                d2 = normalize(sub(pro.middle, end));
                pro.plane_no = normalize(cross(d1, d2));
                if nearly_parallel(d1, d2) {
                    linear = true;
                } else {
                    pro.plane_co = v_co;
                    pro.proj_dir = pro.plane_no;
                }
            }
            pro.plane_co = start;
        }
        if linear {
            pro.super_r = grid::LINE_R;
            pro.start = start;
            pro.end = end;
            pro.middle = midpoint(start, end);
            pro.plane_co = [0.0; 3];
            pro.plane_no = [0.0; 3];
            pro.proj_dir = [0.0; 3];
        }
        bv.bounds[b].profile = pro;
    }

    /// `move_profile_plane`: the profile plane of boundary vertex `b` made to hold `co` (a terminal edge).
    fn move_profile_plane(bv: &mut BevVert, b: usize, co: F3) {
        let pro = &mut bv.bounds[b].profile;
        if is_zero(pro.proj_dir) {
            return;
        }
        let d1 = normalize(sub(co, pro.start));
        let d2 = normalize(sub(co, pro.end));
        let (no, l1) = normalize_length(cross(d1, d2));
        let (no2, l2) = normalize_length(cross(d1, pro.proj_dir));
        let (no3, l3) = normalize_length(cross(d2, pro.proj_dir));
        if l1 > EPSILON_BIG && l2 > EPSILON_BIG && l3 > EPSILON_BIG {
            let dot2 = dot(no, no2);
            let dot3 = dot(no, no3);
            if dot2.abs() < 1.0 - EPSILON_BIG && dot3.abs() < 1.0 - EPSILON_BIG {
                pro.plane_no = no;
            }
        }
        pro.special_params = true;
    }

    /// `move_weld_profile_planes`: the planes of the two welded profiles `b1` and `b2` made to share one.
    fn move_weld_profile_planes(bv: &mut BevVert, b1: usize, b2: usize, v_co: F3) {
        let (p1, p2) = (&bv.bounds[b1], &bv.bounds[b2]);
        if is_zero(p1.profile.proj_dir) || is_zero(p2.profile.proj_dir) {
            return;
        }
        let d1 = sub(v_co, p1.co);
        let d2 = sub(v_co, p2.co);
        let (no, l1) = normalize_length(cross(d1, d2));
        let (no2, l2) = normalize_length(cross(d1, p1.profile.proj_dir));
        let (no3, l3) = normalize_length(cross(d2, p2.profile.proj_dir));
        if l1 != 0.0 && (l2 != 0.0 || l3 != 0.0) {
            let dot1 = dot(no, no2).abs();
            let dot2 = dot(no, no3).abs();
            if (dot1 - 1.0).abs() > EPSILON_D {
                bv.bounds[b1].profile.plane_no = no;
            }
            if (dot2 - 1.0).abs() > EPSILON_D {
                bv.bounds[b2].profile.plane_no = no;
            }
        }
        bv.bounds[b1].profile.special_params = true;
        bv.bounds[b2].profile.special_params = true;
    }

    /// `tri_corner_test`: -1 not a cube-like corner, 0 nearly one, 1 a plain three-edge corner.
    fn tri_corner_test(&self, bv: &BevVert) -> i32 {
        if bv.bounds.len() != 3 {
            return 0;
        }
        let offset = bv.edges[0].offset_l;
        let mut in_plane = 0;
        let mut totang = 0.0f32;
        for h in &bv.edges {
            let mut ang = 0.0f32;
            if h.fprev >= 0 && h.fnext >= 0 {
                let no_prev = self.face_normal(h.fprev as usize);
                let no_next = self.face_normal(h.fnext as usize);
                ang = angle_between(no_prev, no_next);
                if dot(cross(no_prev, no_next), sub(self.position(bv.v), self.face_center(h.fprev as usize))) < 0.0 {
                    ang = -ang;
                }
            }
            let absang = ang.abs();
            if absang <= std::f32::consts::FRAC_PI_4 {
                in_plane += 1;
            } else if absang >= 3.0 * std::f32::consts::FRAC_PI_4 {
                return -1;
            }
            if h.is_bev && (h.offset_l - offset).abs() > EPSILON_D {
                return -1;
            }
            totang += ang;
        }
        if in_plane != bv.edges.len() as i32 - 3 {
            return -1;
        }
        let angdiff = (totang.abs() - 3.0 * std::f32::consts::FRAC_PI_2).abs();
        if (self.pro_super_r == grid::SQUARE_R && angdiff > std::f32::consts::PI / 16.0) || angdiff > std::f32::consts::FRAC_PI_4 {
            return -1;
        }
        if bv.edges.len() != 3 || bv.selcount != 3 {
            return 0;
        }
        1
    }

    /// `pipe_test`: the boundary vertex whose bevelled edge is one of the two collinear bevelled edges of a pipe, with others across them; `None` for no pipe.
    fn pipe_test(&self, bv: &BevVert) -> Option<usize> {
        let n = bv.bounds.len();
        if !(3..=4).contains(&n) || !(3..=4).contains(&bv.selcount) {
            return None;
        }
        let bv_co = self.position(bv.v);
        let mut found = None;
        for b in 0..n {
            let (b2, b3) = ((b + 1) % n, (b + 2) % n);
            let (e1, e2, e3) = (bv.bounds[b].ebev, bv.bounds[b2].ebev, bv.bounds[b3].ebev);
            if e1 != NONE && e2 != NONE && e3 != NONE {
                let co1 = self.position(self.other(bv.edges[e1].e, bv.v));
                let co3 = self.position(self.other(bv.edges[e3].e, bv.v));
                let d1 = normalize(sub(bv_co, co1));
                let d3 = normalize(sub(co3, bv_co));
                if angle_between(d1, d3) < EPSILON_ANG {
                    found = Some((b, d1));
                    break;
                }
            }
        }
        let (b, dir1) = found?;
        bv.edges.iter().all(|h| h.fnext < 0 || dot(dir1, self.face_normal(h.fnext as usize)).abs() <= EPSILON_BIG).then_some(b)
    }

    fn build_vmesh(&mut self, bv: &mut BevVert) -> Result<(), String> {
        let n = bv.bounds.len();
        let ns = self.segments;
        let ns2 = ns / 2;
        let mut vm = VMesh::new(n, ns);
        let weld = bv.selcount == 2 && n == 2;
        let (mut weld1, mut weld2) = (NONE, NONE);
        for b in 0..n {
            let co = bv.bounds[b].co;
            let v = self.new_vert(co, bv.v);
            bv.bounds[b].v = v;
            let at = vm.at(b, 0, 0);
            vm.co[at] = co;
            vm.v[at] = v;
            if weld && bv.bounds[b].ebev != NONE {
                if weld1 == NONE {
                    weld1 = b;
                } else {
                    weld2 = b;
                }
            }
        }
        if ns > 1 {
            if weld && weld1 != NONE && weld2 != NONE {
                self.set_profile_params(bv, weld1);
                self.set_profile_params(bv, weld2);
                Self::move_weld_profile_planes(bv, weld1, weld2, self.position(bv.v));
            }
            for b in 0..n {
                if !bv.bounds[b].profile.special_params {
                    self.set_profile_params(bv, b);
                }
                grid::calculate_profile(&mut bv.bounds[b].profile, &self.spacing, ns);
            }
        }
        for b in 0..n {
            let next = (b + 1) % n;
            let at = vm.at(b, 0, ns);
            vm.co[at] = bv.bounds[next].co;
            vm.v[at] = bv.bounds[next].v;
            if bv.kind == Kind::Adj {
                continue;
            }
            for k in 1..ns {
                let at = vm.at(b, 0, k);
                if bv.bounds[b].ebev != NONE {
                    let co = grid::profile_point(&self.spacing, ns, &bv.bounds[b].profile, k, ns);
                    vm.co[at] = co;
                    if !weld {
                        vm.v[at] = self.new_vert(co, bv.v);
                    }
                } else if n == 2 {
                    let from = vm.at(1 - b, 0, ns - k);
                    vm.co[at] = vm.co[from];
                    vm.v[at] = vm.v[from];
                }
            }
        }
        if weld {
            bv.kind = Kind::None;
            for k in 1..ns {
                let (p1, p2) = (&bv.bounds[weld1].profile, &bv.bounds[weld2].profile);
                let w1 = vm.co[vm.at(weld1, 0, k)];
                let w2 = vm.co[vm.at(weld2, 0, ns - k)];
                let co = if p1.super_r == grid::LINE_R && p2.super_r != grid::LINE_R {
                    w2
                } else if p2.super_r == grid::LINE_R && p1.super_r != grid::LINE_R {
                    w1
                } else {
                    scale(add(w1, w2), 0.5)
                };
                let v = self.new_vert(co, bv.v);
                let at = vm.at(weld1, 0, k);
                vm.co[at] = co;
                vm.v[at] = v;
            }
            for k in 1..ns {
                let (from, to) = (vm.at(weld1, 0, k), vm.at(weld2, 0, ns - k));
                vm.co[to] = vm.co[from];
                vm.v[to] = vm.v[from];
            }
        }
        match bv.kind {
            Kind::None => {}
            Kind::Poly => {
                let frep = self.frep_for_center_poly(bv);
                let (verts, reps, snaps) = self.ring_corners(bv, &vm, frep, false);
                if verts.len() >= 3 {
                    self.face_create(&verts, frep);
                    self.set_corner_reps(&reps, &snaps);
                }
            }
            Kind::TriFan => {
                let frep = if bv.any_seam { self.frep_for_center_poly(bv) } else { -1 };
                let (ring, reps, snaps) = self.ring_corners(bv, &vm, frep, true);
                let apex = ring.len() - 1;
                for i in 0..apex.saturating_sub(1) {
                    let tri_reps = [reps[apex], reps[i], reps[i + 1]];
                    let example = if frep >= 0 { frep } else { tri_reps[1] };
                    self.face_create(&[ring[apex], ring[i], ring[i + 1]], example);
                    self.set_corner_reps(&tri_reps, &[snaps[apex], snaps[i], snaps[i + 1]]);
                }
            }
            Kind::Adj => {
                let profiles: Vec<Profile> = bv.bounds.iter().map(|b| b.profile.clone()).collect();
                let ring = grid::Ring { profiles: &profiles, spacing: &self.spacing, segments: ns };
                let v_co = self.position(bv.v);
                let pipe = if ns > 1 { self.pipe_test(bv) } else { None };
                let adj = if let Some(b) = pipe {
                    let edir = sub(v_co, self.position(self.other(bv.edges[bv.bounds[b].ebev].e, bv.v)));
                    grid::pipe_adj_vmesh(&ring, v_co, ns, &profiles[b], edir)
                } else if n == 3 && self.tri_corner_test(bv) != -1 {
                    let mat = grid::unit_cube_map(bv.bounds[0].co, bv.bounds[1].co, bv.bounds[2].co, v_co);
                    let mut corner = grid::cube_corner(&self.spacing, self.pro_super_r, ns);
                    for co in corner.co.iter_mut() {
                        *co = grid::transform_point(&mat, *co);
                    }
                    corner
                } else {
                    grid::adj_vmesh(&ring, v_co, ns)
                };
                for i in 0..n {
                    for j in 0..=ns2 {
                        for k in 0..=ns {
                            if (j == 0 && (k == 0 || k == ns)) || !vm.is_canon(i, j, k) {
                                continue;
                            }
                            let at = vm.at(i, j, k);
                            let co = adj.co[at];
                            vm.co[at] = co;
                            vm.v[at] = self.new_vert(co, bv.v);
                        }
                    }
                }
                vm.copy_equiv();
                self.build_rings(bv, &vm);
            }
        }
        bv.vm = vm;
        Ok(())
    }

    /// `snap_edge_for_center_vmesh_vert`: the edge the centre-polygon vertex at boundary `i` snaps to.
    fn center_snap(i: usize, n: usize, eprev: i64, enext: i64, rep: &[i64], center_frep: i64, beats: &[bool]) -> i64 {
        let (prev, next) = ((i + n - 1) % n, (i + 1) % n);
        if beats[prev] && rep[prev] == center_frep {
            return eprev;
        }
        if !beats[i] && rep[next] == center_frep {
            return enext;
        }
        -1
    }

    /// `bevel_build_rings`: the quads of the vertex mesh grid and, for odd segments, its centre polygon,
    /// with the source face and snap edge of each corner for the UV interpolation.
    fn build_rings(&mut self, bv: &BevVert, vm: &VMesh) {
        let (n, ns) = (vm.n, vm.ns);
        let ns2 = ns / 2;
        let odd = ns % 2;
        let rep: Vec<i64> = (0..n).map(|b| Self::boundvert_rep_face(bv, b)).collect();
        let mut beats = Vec::new();
        let mut center_frep = -1;
        if odd == 1 {
            center_frep = self.frep_for_center_poly(bv);
            beats = (0..n).map(|i| self.choose_rep_face(&[rep[i], rep[(i + 1) % n]]) == rep[i]).collect();
        }
        let edge_of = |b: usize| if bv.bounds[b].ebev == NONE { -1 } else { bv.edges[bv.bounds[b].ebev].e as i64 };
        let seam_edge = |b: usize| if bv.bounds[b].ebev != NONE && bv.edges[bv.bounds[b].ebev].is_seam { edge_of(b) } else { -1 };
        let mut center_snaps = vec![-1i64; n];
        for i in 0..n {
            let (prev, next) = ((i + n - 1) % n, (i + 1) % n);
            let (f, f2) = (rep[i], rep[next]);
            let fc = if odd == 1 { if beats[i] { f } else { f2 } } else { -1 };
            let ebev = bv.bounds[i].ebev;
            let (bme, bmeprev) = (edge_of(i), edge_of(prev));
            for j in 0..ns2 {
                for k in 0..ns2 + odd {
                    let quad = [vm.v[vm.at(i, j, k)], vm.v[vm.at(i, j, k + 1)], vm.v[vm.at(i, j + 1, k + 1)], vm.v[vm.at(i, j + 1, k)]];
                    if quad.contains(&NONE) {
                        continue;
                    }
                    let mut face_rep = f;
                    let mut snaps = [-1i64; 4];
                    let mut reps = [-1i64; 4];
                    if odd == 1 {
                        for (corner, snap) in snaps.iter_mut().enumerate() {
                            let jj = if corner < 2 { j } else { j + 1 };
                            let kk = if corner == 0 || corner == 3 { k } else { k + 1 };
                            *snap = if jj < ns2 && kk < ns2 {
                                -1
                            } else if jj < ns2 && kk == ns2 {
                                if !beats[i] { seam_edge(i) } else { -1 }
                            } else if jj < ns2 && kk == ns2 + 1 {
                                if beats[i] { seam_edge(i) } else { -1 }
                            } else if jj == ns2 && kk < ns2 {
                                if beats[prev] { seam_edge(prev) } else { -1 }
                            } else if jj == ns2 && kk == ns2 {
                                Self::center_snap(i, n, seam_edge(prev), seam_edge(i), &rep, center_frep, &beats)
                            } else if jj == ns2 && kk == ns2 + 1 {
                                Self::center_snap(next, n, seam_edge(i), seam_edge(next), &rep, center_frep, &beats)
                            } else {
                                -1
                            };
                        }
                        if k == ns2 {
                            if ebev == NONE || bv.edges[ebev].is_seam {
                                face_rep = fc;
                            } else {
                                reps[1] = f2;
                                reps[2] = f2;
                            }
                            if j == ns2 - 1 {
                                center_snaps[i] = snaps[3];
                            }
                        }
                    } else {
                        if k == ns2 - 1 {
                            snaps[1] = bme;
                        }
                        if j == ns2 - 1 && bv.bounds[prev].ebev != NONE {
                            snaps[3] = bmeprev;
                        }
                        snaps[2] = if snaps[1] >= 0 { snaps[1] } else { snaps[3] };
                    }
                    self.face_create(&quad, face_rep);
                    if snaps.iter().any(|&x| x >= 0) || reps.iter().any(|&x| x >= 0) {
                        self.set_corner_reps(if reps.iter().any(|&x| x >= 0) { &reps } else { &[] }, if snaps.iter().any(|&x| x >= 0) { &snaps } else { &[] });
                    }
                }
            }
        }
        if odd == 1 {
            let center: Vec<usize> = (0..n).map(|i| vm.v[vm.at(i, ns2, ns2)]).collect();
            if center.len() >= 3 {
                self.face_create(&center, center_frep);
                let reps: Vec<i64> = (0..n).map(|i| if bv.any_seam { center_frep } else { rep[i] }).collect();
                self.set_corner_reps(&reps, &center_snaps);
            }
        }
    }

    /// The ring of `bv`'s boundary vertices, with the profile points of a bevelled side between them,
    /// and per corner the source face its UV comes from and the edge it snaps to (`bevel_build_poly`).
    fn ring_corners(&self, bv: &BevVert, vm: &VMesh, frep: i64, fan: bool) -> (Vec<usize>, Vec<i64>, Vec<i64>) {
        let seamed = frep >= 0 && bv.any_seam;
        let (mut e1, mut e2) = (NONE, NONE);
        let mut unsnapped = Vec::new();
        if seamed {
            (e1, e2) = self.incident_edges(frep as usize, bv.v);
            unsnapped = self.internal_boundverts(bv, frep as usize);
        }
        let mut verts = Vec::new();
        let mut reps = Vec::new();
        let mut snaps = Vec::new();
        for (b, bound) in bv.bounds.iter().enumerate() {
            verts.push(bound.v);
            let rep = if seamed { frep } else { Self::boundvert_rep_face(bv, b) };
            reps.push(rep);
            if seamed && !unsnapped.contains(&b) && e1 != NONE && e2 != NONE {
                snaps.push(self.closer_edge(self.position(bound.v), e1, e2) as i64);
            } else {
                snaps.push(-1);
            }
            if bound.ebev != NONE {
                for k in 1..vm.ns {
                    let v = vm.v[vm.at(b, 0, k)];
                    verts.push(v);
                    reps.push(rep);
                    snaps.push(if seamed && !fan && e1 != NONE && e2 != NONE && k >= vm.ns / 2 { self.closer_edge(self.position(v), e1, e2) as i64 } else { -1 });
                }
            }
        }
        (verts, reps, snaps)
    }

    fn half_of(bv: &BevVert, e: usize) -> Option<usize> {
        bv.edges.iter().position(|h| h.e == e)
    }

    fn weld_cross(bv: &BevVert) -> bool {
        bv.edges.len() == 4 && bv.selcount == 2 && ((bv.edges[0].is_bev && bv.edges[2].is_bev) || (bv.edges[1].is_bev && bv.edges[3].is_bev))
    }

    fn build_edge_polygon(&mut self, bvs: &[BevVert], index: &HashMap<usize, usize>, e: usize) {
        if self.edge_faces.of(e).len() != 2 {
            return;
        }
        let [a, b] = self.mesh.edges[e];
        let (Some(&ia), Some(&ib)) = (index.get(&a), index.get(&b)) else { return };
        let (bv1, bv2) = (&bvs[ia], &bvs[ib]);
        let (Some(h1), Some(h2)) = (Self::half_of(bv1, e), Self::half_of(bv2, e)) else { return };
        let (e1, e2) = (&bv1.edges[h1], &bv2.edges[h2]);
        let (i1, i2) = (e1.leftv, e2.leftv);
        let (f1, f2) = (e1.fprev, e1.fnext);
        let nseg = self.segments;
        let (odd, mid) = (nseg % 2 == 1, nseg / 2);
        let edge = e as i64;
        let chosen = if odd && e1.is_seam { self.choose_rep_face(&[f1, f2]) } else { -1 };
        let center_adj = if odd && e1.is_seam && nseg > 1 { if chosen == f1 { mid + 2 } else { mid } } else { usize::MAX };
        let v_bme1 = bv1.vm.v[bv1.vm.at(i1, 0, 0)];
        let v_bme2 = bv2.vm.v[bv2.vm.at(i2, 0, nseg)];
        let (mut prev_1, mut prev_2) = (v_bme1, v_bme2);
        for k in 1..=nseg {
            let next_1 = bv1.vm.v[bv1.vm.at(i1, 0, k)];
            let next_2 = bv2.vm.v[bv2.vm.at(i2, 0, nseg - k)];
            let (face_rep, reps, snaps) = if odd && k == mid + 1 {
                if e1.is_seam {
                    let snaps = if chosen == f1 { [-1, -1, edge, edge] } else { [edge, edge, -1, -1] };
                    (chosen, [chosen; 4], snaps)
                } else {
                    (f1, [f1, f1, f2, f2], [-1; 4])
                }
            } else if odd && e1.is_seam && nseg > 1 && k == if chosen == f1 { mid + 2 } else { mid } {
                if k == mid {
                    (f1, [-1; 4], [-1, -1, edge, edge])
                } else {
                    (f2, [-1; 4], [edge, edge, -1, -1])
                }
            } else if odd && k == center_adj && e1.is_seam {
                if k == mid {
                    (f1, [-1; 4], [-1, -1, edge, edge])
                } else {
                    (f2, [-1; 4], [edge, edge, -1, -1])
                }
            } else if !odd && k == mid {
                (f1, [-1; 4], [-1, -1, edge, edge])
            } else if !odd && k == mid + 1 {
                (f2, [-1; 4], [edge, edge, -1, -1])
            } else {
                (if k <= mid { f1 } else { f2 }, [-1; 4], [-1; 4])
            };
            self.face_create(&[prev_1, prev_2, next_2, next_1], face_rep);
            self.set_corner_reps(&reps, &snaps);
            prev_1 = next_1;
            prev_2 = next_2;
        }
        let outer1 = self.find_edge(v_bme1, v_bme2);
        let outer2 = self.find_edge(prev_2, prev_1);
        for outer in [outer1, outer2].into_iter().flatten() {
            self.set_example(outer, e);
        }
        for (bv, half, at) in [(bv1, h1, i1), (bv2, h2, i2)] {
            if !Self::weld_cross(bv) {
                continue;
            }
            let previous = bv.edges[(half + 3) % 4].e;
            for k in 0..nseg {
                if let Some(arc) = self.find_edge(bv.vm.v[bv.vm.at(at, 0, k)], bv.vm.v[bv.vm.at(at, 0, k + 1)]) {
                    self.set_example(arc, previous);
                }
            }
        }
    }

    fn rebuild_polygon(&mut self, bvs: &[BevVert], index: &HashMap<usize, usize>, f: usize) -> Result<bool, String> {
        let range = self.ranges[f].clone();
        let size = range.len();
        if size < 3 {
            return Ok(false);
        }
        let (mut vv, mut orig_v, mut orig_e) = (Vec::new(), Vec::new(), Vec::new());
        let mut rebuild = false;
        for ci in 0..size {
            let c = range.start + ci;
            let v = self.mesh.corner_verts[c];
            let e_idx = self.mesh.corner_edges[c];
            let e_prev = self.mesh.corner_edges[range.start + (ci + size - 1) % size];
            if let Some(&bi) = index.get(&v) {
                let bv = &bvs[bi];
                let (Some(h), Some(hp)) = (Self::half_of(bv, e_idx), Self::half_of(bv, e_prev)) else { return Err("unsupported: face edge missing at a bevelled vertex".to_owned()) };
                let n = bv.edges.len();
                let bme = bv.edges[h].e;
                let go_ccw = if (h + n - 1) % n == hp {
                    if (hp + n - 1) % n == h {
                        bv.edges[h].fnext != f as i64
                    } else {
                        true
                    }
                } else if (hp + n - 1) % n == h {
                    false
                } else {
                    let between = |a: usize, b: usize| {
                        let (mut count, mut e) = (0, a);
                        loop {
                            if e == b {
                                break;
                            }
                            e = (e + 1) % n;
                            count += 1;
                            if e == a {
                                break;
                            }
                        }
                        count
                    };
                    between(hp, h) < between(h, hp)
                };
                let count = bv.bounds.len();
                let ns = self.segments;
                let (start, end) = if go_ccw { (bv.edges[hp].rightv, bv.edges[h].leftv) } else { (bv.edges[hp].leftv, bv.edges[h].rightv) };
                vv.push(bv.vm.v[bv.vm.at(start, 0, 0)]);
                orig_v.push(bv.v);
                orig_e.push(bme);
                let mut at = start;
                while at != end {
                    let arc = if go_ccw {
                        let i = at;
                        at = (at + 1) % count;
                        (1..=ns).map(|k| bv.vm.v[bv.vm.at(i, 0, k)]).collect::<Vec<_>>()
                    } else {
                        let i = (at + count - 1) % count;
                        at = i;
                        (0..ns).rev().map(|k| bv.vm.v[bv.vm.at(i, 0, k)]).collect::<Vec<_>>()
                    };
                    for v in arc.into_iter().filter(|&v| v != NONE) {
                        vv.push(v);
                        orig_v.push(bv.v);
                        orig_e.push(bme);
                    }
                }
                rebuild = true;
            } else {
                vv.push(v);
                orig_v.push(v);
                orig_e.push(e_idx);
            }
        }
        if !rebuild || vv.len() < 3 {
            return Ok(false);
        }
        let n = vv.len();
        for i in 0..n {
            let (a, b) = (orig_v[i], orig_v[(i + 1) % n]);
            if a != b {
                if let Some(example) = self.find_edge(a, b).filter(|&e| e < self.ne()) {
                    self.edge_create(vv[i], vv[(i + 1) % n], Some(example));
                }
            }
        }
        self.face_create(&vv, f as i64);
        for i in 0..n {
            let (a, b) = (orig_v[i], orig_v[(i + 1) % n]);
            let example = if a != b { self.find_edge(a, b).filter(|&e| e < self.ne()) } else { Some(orig_e[i]) };
            if let Some(example) = example {
                if let Some(new_edge) = self.find_edge(vv[i], vv[(i + 1) % n]) {
                    self.set_example(new_edge, example);
                }
            }
        }
        let base = self.ne();
        let (seam, sharp) = (self.seam, self.sharp);
        let flag = |table: Option<&[bool]>, e: usize| e < base && table.is_some_and(|t| t[e]);
        let mut previous = orig_e[(n - 1) % n];
        for k in 0..n {
            let current = orig_e[k];
            let Some(new_edge) = self.find_edge(vv[k], vv[(k + 1) % n]) else {
                previous = current;
                continue;
            };
            if k < n - 1 && current == orig_e[k + 1] {
                if new_edge >= self.ne() {
                    if flag(seam, current) && !flag(seam, previous) {
                        self.cleared.push(("uv_seam", new_edge));
                    }
                    if flag(sharp, current) && !flag(sharp, previous) {
                        self.cleared.push(("sharp_edge", new_edge));
                    }
                }
            } else {
                previous = current;
            }
        }
        Ok(true)
    }
}

/// The Mesh Bevel node on the float edge attribute `width_attribute` (an edge with a width above zero
/// and two faces is cut by it), one segment.
pub fn bevel_edges(mesh: &IndexedMesh, width_attribute: &str, segments: usize, shape: f32) -> Result<Sourced, String> {
    mesh.validate()?;
    let widths = match mesh.attributes.iter().find(|a| a.name == width_attribute && a.domain == "EDGE" && a.width == 1) {
        Some(super::Attribute { values: Values::Float(v), .. }) => v.as_slice(),
        _ => return Err(format!("bevel has no float edge attribute {width_attribute}")),
    };
    let pro_super_r = grid::super_r(shape);
    if segments == 0 {
        return Err("unsupported: bevel with no segments".to_owned());
    }
    if segments > 5 && mesh.attributes.iter().any(|a| a.domain == "CORNER") {
        return Err("unsupported: bevel of face corner attributes beyond five segments (a UV last bit differs in one corner of a stress sweep)".to_owned());
    }
    if segments > 5 && mesh.attributes.iter().any(|a| a.domain == "CORNER" && a.data_type == "FLOAT2") {
        return Err("unsupported: bevel of a UV map with more than five segments (the mean value weights drift in the last bit)".to_owned());
    }
    if segments > 1 {
        if pro_super_r == grid::SQUARE_R || pro_super_r == grid::SQUARE_IN_R {
            return Err("unsupported: bevel with several segments and a square profile".to_owned());
        }
    }
    if mesh.attributes.iter().any(|a| a.domain == "CORNER" && a.data_type != "FLOAT2" && a.data_type != "BOOLEAN") {
        return Err("unsupported: bevel of a mesh with corner attributes other than UV maps".to_owned());
    }
    if mesh.attributes.iter().any(|a| a.name == "sharp_edge" && !matches!(a.values, Values::Bool(_))) {
        return Err("unsupported: bevel of a non-boolean sharp_edge".to_owned());
    }
    let (nv, ne, nf) = (mesh.positions.len(), mesh.edges.len(), mesh.face_sizes.len());
    let ranges = mesh.faces();
    let named = |name: &str| mesh.attributes.iter().find(|a| a.name == name && a.domain == if name == "material_index" { "FACE" } else { "EDGE" });
    let bools = |name: &str| match named(name).map(|a| &a.values) {
        Some(Values::Bool(v)) => Some(v.as_slice()),
        _ => None,
    };
    let materials = match named("material_index").map(|a| &a.values) {
        Some(Values::Int(v)) => Some(v.as_slice()),
        _ => None,
    };
    let mut corner_face = vec![0usize; mesh.corner_verts.len()];
    for (f, range) in ranges.iter().enumerate() {
        corner_face[range.clone()].fill(f);
    }
    let mut bevel = Bevel {
        mesh,
        positions: mesh.positions.iter().map(|p| p.map(|x| x as f32)).collect(),
        vert_edges: Groups::new(nv, mesh.edges.iter().enumerate().flat_map(|(e, &[a, b])| [(a, e), (b, e)])),
        edge_faces: Groups::new(ne, mesh.corner_edges.iter().enumerate().map(|(c, &e)| (e, corner_face[c]))),
        vert_corners: Groups::new(nv, mesh.corner_verts.iter().enumerate().map(|(c, &v)| (v, c))),
        corner_face,
        ranges,
        materials,
        seam: bools("uv_seam"),
        sharp: bools("sharp_edge"),
        widths,
        new_positions: Vec::new(),
        new_vert_examples: Vec::new(),
        new_edges: Vec::new(),
        new_edge_examples: Vec::new(),
        new_edge_ids: HashMap::new(),
        new_face_sizes: Vec::new(),
        new_face_examples: Vec::new(),
        new_corner_verts: Vec::new(),
        new_corner_edges: Vec::new(),
        new_corner_reps: Vec::new(),
        new_corner_snaps: Vec::new(),
        uv_layers: mesh.attributes.iter().enumerate().filter(|(_, a)| a.domain == "CORNER").map(|(i, _)| i).collect(),
        uv_maps: mesh.attributes.iter().enumerate().filter(|(_, a)| a.domain == "CORNER" && a.data_type == "FLOAT2").map(|(i, _)| i).collect(),
        face_component: Vec::new(),
        segments,
        shape,
        pro_super_r,
        spacing: if segments > 1 { grid::spacing(segments, pro_super_r, shape) } else { grid::Spacing::default() },
        cleared: Vec::new(),
        killed_verts: vec![false; nv],
        killed_edges: vec![false; ne],
        killed_faces: vec![false; nf],
        vertex_normals: std::cell::OnceCell::new(),
    };
    if !bevel.uv_maps.is_empty() {
        if segments % 2 == 1 {
            bevel.face_component = bevel.uv_components();
        }
    }
    let mut affected = vec![false; nv];
    for e in (0..ne).filter(|&e| bevel.selected(e)) {
        for v in mesh.edges[e] {
            affected[v] = true;
        }
    }
    let mut bvs: Vec<BevVert> = Vec::new();
    let mut index: HashMap<usize, usize> = HashMap::new();
    for v in (0..nv).filter(|&v| affected[v]) {
        if let Some(bv) = bevel.construct(v)? {
            index.insert(v, bvs.len());
            bvs.push(bv);
        }
    }
    if bvs.is_empty() {
        return Ok(Sourced::identity(mesh));
    }
    for bv in &mut bvs {
        bevel.build_vmesh(bv)?;
    }
    let cut: Vec<usize> = (0..ne).filter(|&e| bevel.selected(e)).collect();
    for e in cut {
        bevel.build_edge_polygon(&bvs, &index, e);
    }
    let mut rebuilt = vec![false; nf];
    let mut rebuilt_faces = Vec::new();
    for bv in &bvs {
        for &c in bevel.vert_corners.of(bv.v).to_vec().iter() {
            let f = bevel.corner_face[c];
            if !rebuilt[f] && bevel.rebuild_polygon(&bvs, &index, f)? {
                rebuilt[f] = true;
                rebuilt_faces.push(f);
            }
        }
    }
    for f in rebuilt_faces {
        bevel.killed_faces[f] = true;
    }
    for bv in &bvs {
        bevel.killed_verts[bv.v] = true;
        for &e in bevel.vert_edges.of(bv.v).to_vec().iter() {
            bevel.killed_edges[e] = true;
        }
    }
    bevel.output()
}

impl Bevel<'_> {
    /// The result: surviving elements in order, then the new ones, each with its example as source.
    fn output(&self) -> Result<Sourced, String> {
        let (nv, ne) = (self.nv(), self.ne());
        let mesh = self.mesh;
        let mut out = Sourced::default();
        let mut vert_map = vec![NONE; nv];
        for v in (0..nv).filter(|&v| !self.killed_verts[v]) {
            vert_map[v] = out.mesh.positions.len();
            out.mesh.positions.push(mesh.positions[v]);
            out.vertex.push(&[(v, 1.0)]);
        }
        let survivors = out.mesh.positions.len();
        let mixed_vert = |v: usize| if v < nv { vert_map[v] } else { survivors + v - nv };
        for (k, p) in self.new_positions.iter().enumerate() {
            out.mesh.positions.push(p.map(|x| x as f64));
            out.vertex.push(&[(self.new_vert_examples[k], 1.0)]);
        }
        let mut edge_map = vec![NONE; ne];
        for e in (0..ne).filter(|&e| !self.killed_edges[e]) {
            edge_map[e] = out.mesh.edges.len();
            let [a, b] = mesh.edges[e];
            out.mesh.edges.push([vert_map[a], vert_map[b]]);
            out.edge.push(&[(e, 1.0)]);
        }
        let surviving_edges = out.mesh.edges.len();
        let mixed_edge = |e: usize| if e < ne { edge_map[e] } else { surviving_edges + e - ne };
        for (k, &[a, b]) in self.new_edges.iter().enumerate() {
            out.mesh.edges.push([mixed_vert(a), mixed_vert(b)]);
            let example = self.new_edge_examples[k];
            if example == NONE {
                out.edge.push(&[]);
            } else {
                out.edge.push(&[(example, 1.0)]);
            }
        }
        for f in (0..self.nf()).filter(|&f| !self.killed_faces[f]) {
            out.mesh.face_sizes.push(self.ranges[f].len());
            out.face.push(&[(f, 1.0)]);
            for c in self.ranges[f].clone() {
                let (v, e) = (vert_map[mesh.corner_verts[c]], edge_map[mesh.corner_edges[c]]);
                if v == NONE || e == NONE {
                    return Err("unsupported: a surviving face lost a vertex or edge".to_owned());
                }
                out.mesh.corner_verts.push(v);
                out.mesh.corner_edges.push(e);
                out.corner.push(&[(c, 1.0)]);
            }
        }
        let mut at = 0;
        for (k, &size) in self.new_face_sizes.iter().enumerate() {
            out.mesh.face_sizes.push(size);
            let example = self.new_face_examples[k];
            if example == NONE {
                out.face.push(&[]);
            } else {
                out.face.push(&[(example, 1.0)]);
            }
            for c in at..at + size {
                out.mesh.corner_verts.push(mixed_vert(self.new_corner_verts[c]));
                out.mesh.corner_edges.push(mixed_edge(self.new_corner_edges[c]));
                out.corner.push(&[]);
            }
            at += size;
        }
        if !self.uv_layers.is_empty() {
            let weights = self.corner_weights();
            for &layer in &self.uv_layers {
                let a = &mesh.attributes[layer];
                let values = if a.data_type == "FLOAT2" {
                    Values::Float(self.uv_values(layer, out.mesh.corner_verts.len() - self.new_corner_verts.len(), &weights))
                } else {
                    Values::Bool(self.bool_values(layer, &weights))
                };
                out.replaced.push(Attribute { name: a.name.clone(), domain: a.domain.clone(), data_type: a.data_type.clone(), width: a.width, values });
            }
        }
        out.cleared = self.cleared.iter().map(|&(name, e)| (name, surviving_edges + e - ne)).collect();
        Ok(out)
    }
}
