//! The Skin modifier (`MOD_skin.cc`) in float32, step for step: the input edges subdivided by
//! radius (`subdivide_base`), edge matrices walked from the roots (`build_edge_mats`), a frame
//! per end or joint vertex, each branch vertex a convex hull of its neighbours' frames, hull
//! triangles joined to quads through the same heap (`hull_merge_triangles`), and the tubes
//! between frames (`connect_frames`). The mesh is a small BMesh (`Bm`): elements in mempool slot
//! order (a freed slot is reused first-in-last-out) and radial cycles, so the iteration orders
//! the heap's ties depend on are Blender's.
//!
//! The hull is Bullet's, face order and fans included (`bullet`). A frame the hull leaves detached is
//! joined back by `skin_fix_hull_topology`, except beside a hull face that is not a quad, which is
//! refused: `unsupported: skin ...`.

use super::sample::{cross, dot, sub, F3};
use super::{Attribute, IndexedMesh, Row, Sourced};
use crate::math::Vec3;
use std::collections::{HashMap, HashSet};

/// The modifier's default symmetry axes: X (`MOD_SKIN_SYMM_X`).
const SYMMETRY_AXES: u8 = 1;
const SUBDIVISIONS_MAX: f32 = 128.0;

fn add(a: F3, b: F3) -> F3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scaled(a: F3, f: f32) -> F3 {
    [a[0] * f, a[1] * f, a[2] * f]
}

fn negated(a: F3) -> F3 {
    [-a[0], -a[1], -a[2]]
}

fn length(a: F3) -> f32 {
    dot(a, a).sqrt()
}

fn distance(a: F3, b: F3) -> f32 {
    length(sub(b, a))
}

fn squared_distance(a: F3, b: F3) -> f32 {
    let d = sub(a, b);
    dot(d, d)
}

/// `normalize_v3`.
fn unit(a: F3) -> F3 {
    let d = dot(a, a);
    if d > 1.0e-35 { scaled(a, 1.0 / d.sqrt()) } else { [0.0; 3] }
}

fn mid(a: F3, b: F3) -> F3 {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
}

/// `interp_v3_v3v3`.
fn interp(a: F3, b: F3, t: f32) -> F3 {
    let s = 1.0 - t;
    [s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2]]
}

fn safe_asin(x: f32) -> f32 {
    if x <= -1.0 {
        -std::f32::consts::FRAC_PI_2
    } else if x >= 1.0 {
        std::f32::consts::FRAC_PI_2
    } else {
        x.asin()
    }
}

/// `angle_normalized_v3v3`.
fn angle_between(a: F3, b: F3) -> f32 {
    if dot(a, b) >= 0.0 {
        2.0 * safe_asin(distance(a, b) / 2.0)
    } else {
        std::f32::consts::PI - 2.0 * safe_asin(distance(a, negated(b)) / 2.0)
    }
}

/// `rotate_normalized_v3_v3v3fl`.
fn rotated(p: F3, axis: F3, angle: f32) -> F3 {
    let (c, s) = (angle.cos(), angle.sin());
    [
        ((c + (1.0 - c) * axis[0] * axis[0]) * p[0]) + (((1.0 - c) * axis[0] * axis[1] - axis[2] * s) * p[1]) + (((1.0 - c) * axis[0] * axis[2] + axis[1] * s) * p[2]),
        (((1.0 - c) * axis[0] * axis[1] + axis[2] * s) * p[0]) + ((c + (1.0 - c) * axis[1] * axis[1]) * p[1]) + (((1.0 - c) * axis[1] * axis[2] - axis[0] * s) * p[2]),
        (((1.0 - c) * axis[0] * axis[2] - axis[1] * s) * p[0]) + (((1.0 - c) * axis[1] * axis[2] + axis[0] * s) * p[1]) + ((c + (1.0 - c) * axis[2] * axis[2]) * p[2]),
    ]
}

/// `normal_quad_v3`.
fn normal_quad(a: F3, b: F3, c: F3, d: F3) -> F3 {
    unit(cross(sub(a, c), sub(b, d)))
}

/// `normal_tri_v3`.
fn normal_tri(a: F3, b: F3, c: F3) -> F3 {
    unit(cross(sub(a, b), sub(b, c)))
}

fn newell_area(ring: &[F3]) -> f32 {
    let mut n = [0.0f32; 3];
    for (k, &prev) in ring.iter().enumerate() {
        let curr = ring[(k + 1) % ring.len()];
        n[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
        n[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
        n[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
    }
    length(n) * 0.5
}

/// `is_quad_convex_v3`.
fn quad_convex(q: [F3; 4]) -> bool {
    let plane = cross(sub(q[0], q[2]), sub(q[1], q[3]));
    if dot(plane, plane) < (1e-8f32) * (1e-8f32) {
        return false;
    }
    let project = |p: F3| {
        let mul = dot(p, plane) / dot(plane, plane);
        [p[0] + plane[0] * -mul, p[1] + plane[1] * -mul, p[2] + plane[2] * -mul]
    };
    let proj = q.map(project);
    let dirs: [F3; 4] = std::array::from_fn(|i| sub(proj[i], proj[(i + 3) % 4]));
    (0..4).all(|i| dot(plane, cross(dirs[i], dirs[(i + 1) % 4])) > 0.0)
}

type Mat = [F3; 3];

/// `calc_edge_mat`.
fn edge_mat(a: F3, b: F3) -> Mat {
    let x = unit(sub(b, a));
    let z_dot = dot(x, [0.0, 0.0, 1.0]);
    if z_dot > -1.0 + f32::EPSILON && z_dot < 1.0 - f32::EPSILON {
        let y = unit(cross([0.0, 0.0, 1.0], x));
        [x, y, unit(cross(x, y))]
    } else {
        [x, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    }
}

fn other_vert(edge: [usize; 2], v: usize) -> usize {
    if edge[0] == v { edge[1] } else { edge[0] }
}

fn half(r: [f32; 2]) -> f32 {
    (r[0] + r[1]) * 0.5
}

/// A skin vertex: position, radii, root flag.
#[derive(Clone)]
struct Node {
    co: F3,
    radius: [f32; 2],
    root: bool,
}

/// `subdivide_base`: every edge cut into `calc_edge_subdivisions + 1` pieces, the new vertices at
/// `powf(r, radrat)` along it.
fn subdivided(nodes: &[Node], edges: &[[usize; 2]]) -> (Vec<Node>, Vec<[usize; 2]>) {
    let mut degree = vec![0usize; nodes.len()];
    for e in edges {
        degree[e[0]] += 1;
        degree[e[1]] += 1;
    }
    let subdivisions: Vec<usize> = edges
        .iter()
        .map(|e| {
            let (v1_branch, v2_branch) = (degree[e[0]] > 2, degree[e[1]] > 2);
            let avg = half(nodes[e[0]].radius) + half(nodes[e[1]].radius);
            let mut n = if avg != 0.0 {
                let ratio = distance(nodes[e[0]].co, nodes[e[1]].co) / avg;
                if ratio < SUBDIVISIONS_MAX { ratio as usize } else { SUBDIVISIONS_MAX as usize }
            } else {
                0
            };
            if n < 2 && v1_branch && v2_branch {
                n = 2;
            }
            n
        })
        .collect();
    let mut out = nodes.to_vec();
    let mut result = Vec::new();
    for (i, e) in edges.iter().enumerate() {
        let mut radrat = half(nodes[e[1]].radius) / half(nodes[e[0]].radius);
        radrat = if radrat.is_finite() { (radrat + 1.0) / 2.0 } else { 1.0 };
        let mut u = e[0];
        for j in 0..subdivisions[i] {
            let r = (j + 1) as f32 / (subdivisions[i] + 1) as f32;
            let t = r.powf(radrat);
            let (a, b) = (&nodes[e[0]], &nodes[e[1]]);
            let radius = interp([a.radius[0], a.radius[1], 0.0], [b.radius[0], b.radius[1], 0.0], t);
            out.push(Node { co: interp(a.co, b.co, t), radius: [radius[0], radius[1]], root: false });
            let v = out.len() - 1;
            result.push([u, v]);
            u = v;
        }
        result.push([u, e[1]]);
    }
    (out, result)
}

/// An edge's frame and the vertex it points away from.
#[derive(Clone, Copy)]
struct EMat {
    mat: Mat,
    origin: usize,
}

/// `build_edge_mats`: matrices walked from every root along a stack, a branch or root starting a
/// chain and every other edge turning its parent's by the shortest rotation.
fn edge_mats(nodes: &[Node], edges: &[[usize; 2]], vert_edges: &[Vec<usize>]) -> Result<Vec<EMat>, String> {
    struct Elem {
        mat: Mat,
        parent: usize,
        e: usize,
    }
    let mut emat: Vec<Option<EMat>> = vec![None; edges.len()];
    let mut stack: Vec<Elem> = Vec::new();
    for v in (0..nodes.len()).filter(|&v| nodes[v].root && !vert_edges[v].is_empty()) {
        let mat = edge_mat(nodes[v].co, nodes[other_vert(edges[vert_edges[v][0]], v)].co);
        for &e in &vert_edges[v] {
            stack.push(Elem { mat, parent: v, e });
        }
    }
    while let Some(Elem { mat: parent_mat, parent, e }) = stack.pop() {
        if emat[e].is_some() {
            continue;
        }
        let v = other_vert(edges[e], parent);
        let branch = vert_edges[parent].len() > 2 || nodes[parent].root;
        let mat = if branch {
            edge_mat(nodes[parent].co, nodes[v].co)
        } else {
            let x = unit(sub(nodes[v].co, nodes[parent].co));
            let angle = angle_between(parent_mat[0], x);
            let axis = unit(cross(parent_mat[0], x));
            [x, rotated(parent_mat[1], axis, angle), rotated(parent_mat[2], axis, angle)]
        };
        emat[e] = Some(EMat { mat, origin: parent });
        for &next in &vert_edges[v] {
            stack.push(Elem { mat, parent: v, e: next });
        }
    }
    emat.into_iter().map(|m| m.ok_or_else(|| "unsupported: skin: a connected piece has no root vertex".to_string())).collect()
}

#[derive(Clone, Copy, Default)]
struct Merge {
    target: Option<(usize, usize)>,
    corner: usize,
    is_target: bool,
}

#[derive(Clone, Default)]
struct Frame {
    verts: [usize; 4],
    co: [F3; 4],
    merge: [Merge; 4],
    inside_hull: [bool; 4],
    detached: bool,
}

const CAP_START: u8 = 1;
const CAP_END: u8 = 2;
const SEAM_FRAME: u8 = 4;
const FLIP_NORMAL: u8 = 8;

#[derive(Clone, Default)]
struct SkinNode {
    frames: Vec<Frame>,
    flag: u8,
    seam_edges: [Option<usize>; 2],
}

/// `create_frame`.
fn create_frame(co: F3, radius: [f32; 2], mat: Mat, offset: f32) -> Frame {
    let (ry, rz) = (scaled(mat[1], radius[0]), scaled(mat[2], radius[1]));
    let rx = scaled(mat[0], offset);
    let corners = [sub(add(co, ry), rz), sub(sub(co, ry), rz), add(sub(co, ry), rz), add(add(co, ry), rz)];
    Frame { co: corners.map(|c| add(c, rx)), ..Frame::default() }
}

fn oriented(e: &EMat, v: usize) -> Mat {
    let mut mat = e.mat;
    if e.origin != v {
        mat[0] = negated(mat[0]);
    }
    mat
}

/// `build_frames`: end vertices one capped frame (a solitary one a box), joints one frame turned
/// half way between their edges or a seam pair, branches none.
fn build_frames(nodes: &[Node], vert_edges: &[Vec<usize>], emat: &[EMat]) -> Vec<SkinNode> {
    (0..nodes.len())
        .map(|v| {
            let (rad, edges) = (nodes[v].radius, &vert_edges[v]);
            match edges.len() {
                0 => {
                    let avg = half(rad);
                    let mat: Mat = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
                    SkinNode { frames: vec![create_frame(nodes[v].co, rad, mat, avg), create_frame(nodes[v].co, rad, mat, -avg)], flag: CAP_START | CAP_END, seam_edges: [None; 2] }
                }
                1 => {
                    let mat = oriented(&emat[edges[0]], v);
                    let frame = create_frame(nodes[v].co, rad, mat, 0.0);
                    let normal = normal_quad(frame.co[0], frame.co[1], frame.co[2], frame.co[3]);
                    let flag = CAP_START | if dot(mat[0], normal) < 0.0 { FLIP_NORMAL } else { 0 };
                    SkinNode { frames: vec![frame], flag, seam_edges: [None; 2] }
                }
                2 => {
                    let (e1, e2) = (&emat[edges[0]], &emat[edges[1]]);
                    let (ine, oute) = if e1.origin != v && e2.origin == v {
                        (e1.mat, e2.mat)
                    } else if e1.origin == v && e2.origin != v {
                        (e2.mat, e1.mat)
                    } else {
                        let avg = half(rad);
                        let frames = vec![create_frame(nodes[v].co, rad, oriented(e1, v), avg), create_frame(nodes[v].co, rad, oriented(e2, v), avg)];
                        return SkinNode { frames, flag: SEAM_FRAME, seam_edges: [Some(edges[0]), Some(edges[1])] };
                    };
                    let angle = angle_between(ine[0], oute[0]) / 2.0;
                    let axis = unit(cross(ine[0], oute[0]));
                    let mat = [ine[0], rotated(ine[1], axis, angle), rotated(ine[2], axis, angle)];
                    SkinNode { frames: vec![create_frame(nodes[v].co, rad, mat, 0.0)], flag: 0, seam_edges: [None; 2] }
                }
                _ => SkinNode::default(),
            }
        })
        .collect()
}

/// `Pool`: BLI_mempool slots, a freed slot reused first-in-last-out.
#[derive(Default)]
struct Pool {
    live: Vec<bool>,
    free: Vec<usize>,
}

impl Pool {
    fn alloc(&mut self) -> usize {
        if let Some(slot) = self.free.pop() {
            self.live[slot] = true;
            slot
        } else {
            self.live.push(true);
            self.live.len() - 1
        }
    }

    fn release(&mut self, slot: usize) {
        self.live[slot] = false;
        self.free.push(slot);
    }

    fn slots(&self) -> Vec<usize> {
        (0..self.live.len()).filter(|&s| self.live[s]).collect()
    }
}

/// The BMesh of `build_skin`: vertices, edges (with their radial cycles) and faces in mempool
/// slots, every tag the steps set.
#[derive(Default)]
struct Bm {
    co: Vec<F3>,
    verts: Pool,
    ends: Vec<[usize; 2]>,
    edges: Pool,
    /// Per edge slot: its faces from `e->l` on.
    radial: Vec<Vec<usize>>,
    lookup: HashMap<(usize, usize), usize>,
    face_verts: Vec<Vec<usize>>,
    faces: Pool,
    tag_face: Vec<bool>,
    tag_edge: Vec<bool>,
    /// Per vertex, edge and face slot: selected.
    select: [Vec<bool>; 3],
    /// Per face slot: made without the smooth flag whatever the modifier's shading.
    flat: Vec<bool>,
}

impl Bm {
    fn vert(&mut self, co: F3) -> usize {
        let slot = self.verts.alloc();
        if slot == self.co.len() {
            self.co.push(co);
            self.select[0].push(false);
        } else {
            self.co[slot] = co;
            self.select[0][slot] = false;
        }
        slot
    }

    fn edge_exists(&self, a: usize, b: usize) -> Option<usize> {
        self.lookup.get(&(a.min(b), a.max(b))).copied()
    }

    /// `BM_edge_create` with `BM_CREATE_NO_DOUBLE`.
    fn edge(&mut self, a: usize, b: usize) -> usize {
        if let Some(e) = self.edge_exists(a, b) {
            return e;
        }
        let slot = self.edges.alloc();
        if slot == self.ends.len() {
            self.ends.push([a, b]);
            self.radial.push(Vec::new());
            self.tag_edge.push(false);
            self.select[1].push(false);
        } else {
            self.ends[slot] = [a, b];
            self.radial[slot].clear();
            self.tag_edge[slot] = false;
            self.select[1][slot] = false;
        }
        self.lookup.insert((a.min(b), a.max(b)), slot);
        slot
    }

    fn face_ring(&self, f: usize) -> Vec<F3> {
        self.face_verts[f].iter().map(|&v| self.co[v]).collect()
    }

    /// `BM_face_exists`: a face over exactly these vertices.
    fn face_exists(&self, verts: &[usize]) -> Option<usize> {
        let e = self.edge_exists(verts[0], verts[1])?;
        let mut sorted = verts.to_vec();
        sorted.sort_unstable();
        self.radial[e].iter().copied().find(|&f| {
            let mut other = self.face_verts[f].clone();
            other.sort_unstable();
            other == sorted
        })
    }

    /// `BM_face_create_verts` with `BM_CREATE_NO_DOUBLE`, creating missing edges.
    fn face(&mut self, verts: &[usize]) -> usize {
        let edges: Vec<usize> = (0..verts.len()).map(|k| self.edge(verts[k], verts[(k + 1) % verts.len()])).collect();
        if let Some(f) = self.face_exists(verts) {
            return f;
        }
        let slot = self.faces.alloc();
        if slot == self.face_verts.len() {
            self.face_verts.push(verts.to_vec());
            self.tag_face.push(false);
            self.select[2].push(false);
            self.flat.push(false);
        } else {
            self.face_verts[slot] = verts.to_vec();
            self.tag_face[slot] = false;
            self.select[2][slot] = false;
            self.flat[slot] = false;
        }
        for e in edges {
            let radial = &mut self.radial[e];
            if !radial.is_empty() {
                radial.rotate_left(1);
            }
            radial.insert(0, slot);
        }
        slot
    }

    fn face_edges(&self, f: usize) -> Vec<usize> {
        let v = &self.face_verts[f];
        (0..v.len()).map(|k| self.edge_exists(v[k], v[(k + 1) % v.len()]).expect("a face's edge exists")).collect()
    }

    fn face_kill(&mut self, f: usize) {
        for e in self.face_edges(f) {
            self.radial[e].retain(|&x| x != f);
        }
        self.faces.release(f);
    }

    fn edge_kill(&mut self, e: usize) {
        for f in self.radial[e].clone() {
            self.face_kill(f);
        }
        let [a, b] = self.ends[e];
        self.lookup.remove(&(a.min(b), a.max(b)));
        self.edges.release(e);
    }

    /// `BM_face_select_set`: the face with its edges and vertices.
    fn select_face(&mut self, f: usize) {
        self.select[2][f] = true;
        for e in self.face_edges(f) {
            self.select[1][e] = true;
        }
        for &v in &self.face_verts[f] {
            self.select[0][v] = true;
        }
    }

    /// `BM_edge_face_pair`.
    fn face_pair(&self, e: usize) -> Option<(usize, usize)> {
        match self.radial[e][..] {
            [a, b] => Some((a, b)),
            _ => None,
        }
    }

    /// `BM_mesh_delete_hflag_tagged` over faces then edges.
    fn delete_tagged(&mut self) {
        for f in self.faces.slots() {
            if self.tag_face[f] {
                self.face_kill(f);
            }
        }
        for e in self.edges.slots() {
            if self.tag_edge[e] {
                self.edge_kill(e);
            }
        }
    }

    fn untag(&mut self) {
        self.tag_face.fill(false);
        self.tag_edge.fill(false);
    }

    /// `BM_face_normal_update` (`BM_face_calc_normal`).
    fn normal(&self, f: usize) -> F3 {
        let r = self.face_ring(f);
        match r[..] {
            [a, b, c] => normal_tri(a, b, c),
            [a, b, c, d] => normal_quad(a, b, c, d),
            _ => super::sample::newell(&r),
        }
    }

    fn area(&self, f: usize) -> f32 {
        newell_area(&self.face_ring(f))
    }

    /// `BM_face_share_face_check`: a third face beside both, sharing an edge with `b` and one of `a`.
    fn share_face(&self, a: usize, b: usize) -> bool {
        let b_edges = self.face_edges(b);
        self.face_edges(a).iter().any(|&e| self.radial[e].iter().any(|&f| f != a && f != b && self.face_edges(f).iter().any(|x| b_edges.contains(x))))
    }
}

/// The faces of the convex hull of `points` as Bullet returns them (`bullet::hull_faces`).
fn hull_polygons(points: &[F3]) -> Result<Vec<Vec<usize>>, String> {
    let faces: Vec<Vec<usize>> = super::bullet::hull_faces(points).into_iter().filter(|f| f.len() > 2).collect();
    if faces.is_empty() {
        return Err("unsupported: skin: a branch hull of coplanar frames".into());
    }
    Ok(faces)
}

/// `BLI_heapsimple`: a binary min-heap where a node stays below an equal parent.
#[derive(Default)]
struct SimpleHeap {
    tree: Vec<(f32, usize)>,
}

impl SimpleHeap {
    fn insert(&mut self, value: f32, item: usize) {
        self.tree.push((value, item));
        let mut i = self.tree.len() - 1;
        while i > 0 {
            let p = (i - 1) >> 1;
            if value >= self.tree[p].0 {
                break;
            }
            self.tree[i] = self.tree[p];
            i = p;
        }
        self.tree[i] = (value, item);
    }

    fn pop_min(&mut self) -> Option<usize> {
        let top = self.tree.first()?.1;
        let active = self.tree.pop().expect("nonempty");
        if self.tree.is_empty() {
            return Some(top);
        }
        let size = self.tree.len();
        let mut i = 0;
        loop {
            let (l, r) = (2 * i + 1, 2 * i + 2);
            let mut smallest = i;
            let value = |k: usize, tree: &[(f32, usize)]| if k == i { active.0 } else { tree[k].0 };
            if l < size && self.tree[l].0 < active.0 {
                smallest = l;
            }
            if r < size && self.tree[r].0 < value(smallest, &self.tree) {
                smallest = r;
            }
            if smallest == i {
                break;
            }
            self.tree[i] = self.tree[smallest];
            i = smallest;
        }
        self.tree[i] = active;
        Some(top)
    }
}

/// The result of `quad_from_tris` over the triangles of edge `e`.
fn quad_from_tris(bm: &Bm, e: usize, adj: (usize, usize)) -> [usize; 4] {
    let (t0, t1) = (&bm.face_verts[adj.0], &bm.face_verts[adj.1]);
    let opp = *t1.iter().find(|v| !t0.contains(v)).expect("two triangles share an edge only");
    let [e1, e2] = bm.ends[e];
    let mut quad = Vec::with_capacity(4);
    for i in 0..3 {
        quad.push(t0[i]);
        let next = t0[(i + 1) % 3];
        if (t0[i] == e1 || t0[i] == e2) && (next == e1 || next == e2) {
            quad.push(opp);
        }
    }
    [quad[0], quad[1], quad[2], quad[3]]
}

struct Skin {
    bm: Bm,
    nodes: Vec<SkinNode>,
}

impl Skin {
    fn add_poly(&mut self, verts: &[usize]) {
        self.bm.face(verts);
    }

    fn crosses_symmetry_plane(&self, quad: [usize; 4]) -> bool {
        (0..3).filter(|axis| SYMMETRY_AXES & (1 << axis) != 0).any(|axis| {
            let (mut left, mut right) = (false, false);
            for &v in &quad {
                let c = self.bm.co[v][axis];
                left |= c < 0.0;
                right |= c > 0.0;
                if left && right {
                    return true;
                }
            }
            false
        })
    }

    fn quad_symmetric(&self, quad: [usize; 4]) -> bool {
        let threshold_squared = 0.0001f32 * 0.0001f32;
        let q = quad.map(|v| self.bm.co[v]);
        (0..3).filter(|axis| SYMMETRY_AXES & (1 << axis) != 0).any(|axis| {
            let flip = |mut a: F3| {
                a[axis] = -a[axis];
                a
            };
            if squared_distance(flip(q[0]), q[1]) < threshold_squared {
                squared_distance(flip(q[2]), q[3]) < threshold_squared
            } else if squared_distance(flip(q[0]), q[3]) < threshold_squared {
                squared_distance(flip(q[2]), q[1]) < threshold_squared
            } else {
                false
            }
        })
    }

    /// `hull_merge_triangles`: pairs of triangles sharing an edge become quads, best score first.
    fn merge_triangles(&mut self) {
        self.bm.untag();
        let mut heap = SimpleHeap::default();
        for e in self.bm.edges.slots() {
            let Some((a, b)) = self.bm.face_pair(e) else { continue };
            if self.bm.face_verts[a].len() != 3 || self.bm.face_verts[b].len() != 3 {
                continue;
            }
            let quad = quad_from_tris(&self.bm, e, (a, b));
            let mut score = (self.bm.area(a) + self.bm.area(b)) * dot(self.bm.normal(a), self.bm.normal(b));
            if self.crosses_symmetry_plane(quad) {
                if self.quad_symmetric(quad) {
                    score *= 10.0;
                } else {
                    continue;
                }
            }
            if !quad_convex(quad.map(|v| self.bm.co[v])) {
                continue;
            }
            heap.insert(-score, e);
        }
        while let Some(e) = heap.pop_min() {
            let Some((a, b)) = self.bm.face_pair(e) else { continue };
            if !self.bm.tag_face[a] && !self.bm.tag_face[b] && !self.bm.share_face(a, b) {
                let quad = quad_from_tris(&self.bm, e, (a, b));
                self.add_poly(&quad);
                self.bm.tag_face[a] = true;
                self.bm.tag_face[b] = true;
                self.bm.tag_edge[e] = true;
            }
        }
        self.bm.delete_tagged();
        self.bm.untag();
    }

    /// `skin_hole_target_face`: the face a detached frame's centre looks at (a ray along its
    /// reversed normal, fan-triangulated), unless a face centre is much nearer.
    fn hole_target_face(&self, verts: [usize; 4]) -> Option<usize> {
        let q = verts.map(|v| self.bm.co[v]);
        let center = scaled(add(add(add(q[0], q[1]), q[2]), q[3]), 0.25);
        let normal = normal_quad(q[3], q[2], q[1], q[0]);
        let (mut isect, mut nearest) = (None, None);
        let (mut best_isect, mut best_center) = (f32::MAX, f32::MAX);
        for f in self.bm.faces.slots() {
            let ring = self.bm.face_ring(f);
            let mut dist = f32::MAX;
            let mut hit = false;
            for k in 2..ring.len() {
                if let Some(d) = ray_triangle(center, normal, ring[0], ring[k - 1], ring[k]) {
                    if d < dist {
                        hit = true;
                        dist = d;
                    }
                }
            }
            if hit && dist < best_isect {
                isect = Some(f);
                best_isect = dist;
            }
            let sum = ring.iter().fold([0.0f32; 3], |s, &c| add(s, c));
            let d = distance(center, scaled(sum, 1.0 / ring.len() as f32));
            if d < best_center {
                nearest = Some(f);
                best_center = d;
            }
        }
        if isect.is_none() || best_center < best_isect / 2.0 { nearest } else { isect }
    }

    /// `skin_fix_hull_topology`: each detached frame gets its attached corners duplicated off the
    /// hull, then a hull face replaced by quads running to it, else a cap of its own.
    fn fix_hull_topology(&mut self) -> Result<(), String> {
        for v in 0..self.nodes.len() {
            for j in 0..self.nodes[v].frames.len() {
                let id = (v, j);
                if !self.frame(id).detached {
                    continue;
                }
                let before = self.frame(id).verts;
                let target = self.hole_target_face(before);
                let coincident = target.is_some_and(|t| !self.frame(id).inside_hull.contains(&true) && self.bm.face_verts[t].iter().any(|x| before.contains(x)));
                for k in 0..4 {
                    if !self.frame(id).inside_hull[k] {
                        let co = self.bm.co[before[k]];
                        let copy = self.bm.vert(co);
                        self.frame_mut(id).verts[k] = copy;
                    }
                }
                let verts = self.frame(id).verts;
                if let Some(t) = target.filter(|_| !coincident) {
                    let ring = &self.bm.face_verts[t];
                    if ring.len() != 4 {
                        return Err(format!("unsupported: skin: a detached frame beside a hull face of {} corners", ring.len()));
                    }
                    let ring = [ring[0], ring[1], ring[2], ring[3]];
                    let order = self.bridge_order(ring, verts);
                    self.bm.face_kill(t);
                    for i in 0..4 {
                        let n = (i + 1) % 4;
                        self.bm.face(&[ring[i], ring[n], verts[order[n]], verts[order[i]]]);
                    }
                } else {
                    // `f_cap`: `BM_face_create_verts` alone, never flagged smooth.
                    let cap = self.bm.face(&verts);
                    self.bm.flat[cap] = true;
                }
            }
        }
        Ok(())
    }

    fn frame(&self, id: (usize, usize)) -> &Frame {
        &self.nodes[id.0].frames[id.1]
    }

    fn frame_mut(&mut self, id: (usize, usize)) -> &mut Frame {
        &mut self.nodes[id.0].frames[id.1]
    }

    fn frame_len(&self, id: (usize, usize)) -> f32 {
        let f = self.frame(id);
        (distance(f.co[0], f.co[1]) + distance(f.co[1], f.co[2])) * 0.5
    }

    /// `merge_frame_corners`.
    fn merge_corners(&mut self, frames: &[(usize, usize)]) {
        for (i, &fi) in frames.iter().enumerate() {
            let side_a = self.frame_len(fi);
            for j in 0..4 {
                if self.frame(fi).merge[j].target.is_some() {
                    continue;
                }
                for &fk in &frames[i + 1..] {
                    let thresh = side_a.min(self.frame_len(fk)) / 2.0;
                    for l in 0..4 {
                        let k = self.frame(fk).merge[l];
                        if k.target.is_some() || k.is_target {
                            continue;
                        }
                        if distance(self.frame(fi).co[j], self.frame(fk).co[l]) < thresh {
                            let m = mid(self.frame(fi).co[j], self.frame(fk).co[l]);
                            self.frame_mut(fi).co[j] = m;
                            self.frame_mut(fk).co[l] = m;
                            self.frame_mut(fk).merge[l].target = Some(fi);
                            self.frame_mut(fk).merge[l].corner = j;
                            self.frame_mut(fi).merge[j].is_target = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    /// `build_hull`: the hull of the frames' vertices, the frames it leaves interior or open
    /// marked detached, the triangles filling the others deleted.
    fn build_hull(&mut self, frames: &[(usize, usize)]) -> Result<(), String> {
        self.bm.select.iter_mut().for_each(|selected| selected.fill(false));
        let mut input: Vec<usize> = frames.iter().flat_map(|&f| self.frame(f).verts).collect();
        input.sort_unstable();
        input.dedup();
        if input.len() < 3 {
            return Ok(());
        }
        let points: Vec<F3> = input.iter().map(|&v| self.bm.co[v]).collect();
        let polygons = hull_polygons(&points)?;
        let mut on_hull: HashSet<usize> = HashSet::new();
        let mut output_edges: Vec<usize> = Vec::new();
        for polygon in &polygons {
            for j in 2..polygon.len() {
                let tri = [input[polygon[0]], input[polygon[j - 1]], input[polygon[j]]];
                on_hull.extend(tri);
                let edges: Vec<usize> = (0..3).map(|k| self.bm.edge(tri[k], tri[(k + 1) % 3])).collect();
                let face = self.bm.face(&tri);
                self.bm.select_face(face);
                output_edges.extend(edges);
            }
        }
        // `geom_interior.out`: input vertices on no triangle, in vertex order.
        for &v in input.iter().filter(|v| !on_hull.contains(v)) {
            for &f in frames {
                let frame = self.frame_mut(f);
                if !frame.detached {
                    if let Some(j) = frame.verts.iter().position(|&x| x == v) {
                        frame.inside_hull[j] = true;
                        frame.detached = true;
                    }
                }
            }
        }
        for &f in frames {
            let verts = self.frame(f).verts;
            if !self.frame(f).detached && (0..4).any(|k| self.bm.edge_exists(verts[k], verts[(k + 1) % 4]).is_none()) {
                self.frame_mut(f).detached = true;
            }
        }
        self.bm.untag();
        for &f in frames {
            if self.frame(f).detached {
                continue;
            }
            let v = self.frame(f).verts;
            let diagonal = self.bm.edge_exists(v[0], v[2]).or_else(|| self.bm.edge_exists(v[1], v[3]));
            match diagonal.and_then(|d| self.bm.face_pair(d)) {
                Some((a, b)) => {
                    self.bm.tag_face[a] = true;
                    self.bm.tag_face[b] = true;
                }
                None => self.frame_mut(f).detached = true,
            }
        }
        for &e in &output_edges {
            if self.bm.radial[e].iter().all(|&f| self.bm.tag_face[f]) {
                self.bm.tag_edge[e] = true;
            }
        }
        self.bm.delete_tagged();
        self.bm.untag();
        Ok(())
    }

    /// `connect_frames`: the four quads between two frames, wound to face away from their centre.
    fn connect_frames(&mut self, a: [usize; 4], b: [usize; 4]) {
        let q = [[b[0], b[1], a[1], a[0]], [b[1], b[2], a[2], a[1]], [b[2], b[3], a[3], a[2]], [b[3], b[0], a[0], a[3]]];
        let co = |v: usize| self.bm.co[v];
        let sides: [F3; 4] = std::array::from_fn(|i| mid4(co(q[i][0]), co(q[i][1]), co(q[i][2]), co(q[i][3])));
        let center = mid4(sides[0], sides[1], sides[2], sides[3]);
        let mut total = 0.0f32;
        for i in 0..4 {
            let no = normal_quad(co(q[i][0]), co(q[i][1]), co(q[i][2]), co(q[i][3]));
            total += dot(no, sub(center, sides[i]));
        }
        let swap = total > 0.0;
        for face in q {
            if swap {
                self.add_poly(&[face[3], face[2], face[1], face[0]]);
            } else {
                self.add_poly(&face);
            }
        }
    }

    /// `skin_choose_quad_bridge_order`: the rotation or reflection of `b` with the shortest total edge.
    fn bridge_order(&self, a: [usize; 4], b: [usize; 4]) -> [usize; 4] {
        let mut best = [0; 4];
        let mut shortest = f32::MAX;
        for i in 0..8 {
            let order: [usize; 4] = std::array::from_fn(|j| if i < 4 { (j + i) % 4 } else { 3 - ((j + i) % 4) });
            let mut len = 0.0f32;
            for j in 0..4 {
                len += squared_distance(self.bm.co[a[j]], self.bm.co[b[order[j]]]);
            }
            if len < shortest {
                shortest = len;
                best = order;
            }
        }
        best
    }

    fn bridged(&self, a: [usize; 4], b: [usize; 4]) -> [usize; 4] {
        let order = self.bridge_order(a, b);
        order.map(|k| b[k])
    }
}

/// `isect_ray_tri_v3`: the distance along the ray to a hit on the triangle.
fn ray_triangle(origin: F3, direction: F3, v0: F3, v1: F3, v2: F3) -> Option<f32> {
    let epsilon = 0.00000001f32;
    let (e1, e2) = (sub(v1, v0), sub(v2, v0));
    let p = cross(direction, e2);
    let a = dot(e1, p);
    if a > -epsilon && a < epsilon {
        return None;
    }
    let f = 1.0 / a;
    let s = sub(origin, v0);
    let u = f * dot(s, p);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = f * dot(direction, q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let lambda = f * dot(e2, q);
    (lambda >= 0.0).then_some(lambda)
}

fn mid4(a: F3, b: F3, c: F3, d: F3) -> F3 {
    [(a[0] + b[0] + c[0] + d[0]) / 4.0, (a[1] + b[1] + c[1] + d[1]) / 4.0, (a[2] + b[2] + c[2] + d[2]) / 4.0]
}

/// `skin`: see the module. `radii` and `root` are the per-vertex skin layer.
pub fn skin(mesh: &IndexedMesh, radii: &[[f64; 2]], root: &[bool]) -> Result<Sourced, String> {
    mesh.validate()?;
    let n = mesh.positions.len();
    if radii.len() != n || root.len() != n {
        return Err(format!("skin: {} radii and {} roots for {n} vertices", radii.len(), root.len()));
    }
    let nodes: Vec<Node> = (0..n).map(|v| Node { co: mesh.positions[v].map(|x| x as f32), radius: radii[v].map(|x| x as f32), root: root[v] }).collect();
    let (nodes, edges) = subdivided(&nodes, &mesh.edges);
    let n = nodes.len();
    let mut vert_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (e, &[a, b]) in edges.iter().enumerate() {
        vert_edges[a].push(e);
        vert_edges[b].push(e);
    }
    let emat = edge_mats(&nodes, &edges, &vert_edges)?;
    let mut skin = Skin { bm: Bm::default(), nodes: build_frames(&nodes, &vert_edges, &emat) };

    let hull_frames = |skin: &Skin, v: usize| -> Vec<(usize, usize)> {
        vert_edges[v].iter().map(|&e| other_vert(edges[e], v)).filter(|&o| !skin.nodes[o].frames.is_empty()).map(|o| (o, 0)).collect()
    };
    let branches: Vec<usize> = (0..n).filter(|&v| skin.nodes[v].frames.is_empty()).collect();
    for &v in &branches {
        let frames = hull_frames(&skin, v);
        skin.merge_corners(&frames);
    }
    for v in 0..n {
        for k in 0..skin.nodes[v].frames.len() {
            for j in 0..4 {
                if skin.nodes[v].frames[k].merge[j].target.is_none() {
                    let co = skin.nodes[v].frames[k].co[j];
                    skin.nodes[v].frames[k].verts[j] = skin.bm.vert(co);
                }
            }
        }
    }
    for v in 0..n {
        for k in 0..skin.nodes[v].frames.len() {
            for j in 0..4 {
                if let Some(target) = skin.nodes[v].frames[k].merge[j].target {
                    let corner = skin.nodes[v].frames[k].merge[j].corner;
                    skin.nodes[v].frames[k].verts[j] = skin.frame(target).verts[corner];
                }
            }
        }
    }
    for &v in &branches {
        let frames = hull_frames(&skin, v);
        skin.build_hull(&frames)?;
    }
    skin.merge_triangles();
    skin.fix_hull_topology()?;
    for v in 0..n {
        let node = skin.nodes[v].clone();
        if node.flag & SEAM_FRAME != 0 {
            let (a, b) = (node.frames[0].verts, node.frames[1].verts);
            let b = skin.bridged(a, b);
            skin.connect_frames(a, b);
        } else if node.frames.len() == 2 {
            skin.connect_frames(node.frames[0].verts, node.frames[1].verts);
        }
        if node.flag & CAP_START != 0 {
            let f = node.frames[0].verts;
            skin.add_poly(&if node.flag & FLIP_NORMAL != 0 { [f[0], f[1], f[2], f[3]] } else { [f[3], f[2], f[1], f[0]] });
        }
        if node.flag & CAP_END != 0 {
            skin.add_poly(&node.frames[1].verts);
        }
    }
    for (e, &[a, b]) in edges.iter().enumerate() {
        let (na, nb) = (&skin.nodes[a], &skin.nodes[b]);
        if na.frames.is_empty() || nb.frames.is_empty() {
            continue;
        }
        let pick = |node: &SkinNode| if node.flag & SEAM_FRAME != 0 && Some(e) != node.seam_edges[0] { 1 } else { 0 };
        let (fa, fb) = (na.frames[pick(na)].verts, nb.frames[pick(nb)].verts);
        let seam = (na.flag | nb.flag) & SEAM_FRAME != 0;
        let (plain_a, plain_b) = (na.frames[0].verts, nb.frames[0].verts);
        if seam {
            let fb = skin.bridged(fa, fb);
            skin.connect_frames(fa, fb);
        } else {
            skin.connect_frames(plain_a, plain_b);
        }
    }
    skin.merge_triangles();

    let bm = &skin.bm;
    let mut out = Sourced::default();
    let mut vertex = vec![usize::MAX; bm.co.len()];
    for s in bm.verts.slots() {
        vertex[s] = out.vertex(Vec3::from_array(bm.co[s].map(|x| x as f64)), &[]);
    }
    for s in bm.edges.slots() {
        out.edge(vertex[bm.ends[s][0]], vertex[bm.ends[s][1]], &[]);
    }
    for f in bm.faces.slots() {
        out.face(&[], &bm.face_verts[f].iter().map(|&v| (vertex[v], Row::new())).collect::<Vec<_>>());
    }
    // The last hull's selection (`convex_hull` selects its faces), as the modifier leaves it.
    let kept = |pool: &Pool, selected: &[bool]| Some(pool.slots().into_iter().map(|s| selected[s]).collect());
    if bm.flat.contains(&true) {
        out.replaced.push(Attribute::flags("sharp_face", "FACE", bm.faces.slots().into_iter().map(|s| bm.flat[s]).collect()));
    }
    out.select = [kept(&bm.verts, &bm.select[0]), kept(&bm.edges, &bm.select[1]), kept(&bm.faces, &bm.select[2])];
    Ok(out)
}
