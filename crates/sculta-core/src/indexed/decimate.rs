//! The Decimate modifier's Collapse mode (`BM_mesh_decimate_collapse`) replayed on BMesh's own
//! cycles: quads are cut into triangles (beauty), every edge gets a quadric cost in double
//! precision, the cheapest edge collapses first in `BLI_heap` order with the neighbours' costs
//! updated in disk-cycle order, and the triangles of a cut quad that stay together join again.
//! Vertex, edge and UV values interpolate as the collapse does and are carried as weighted
//! sources. Ngons, vertex groups, symmetry, flag-like edge layers (`sharp_edge`, `uv_seam`,
//! `.hide_*`) and more than one UV map are refused.

use super::heap::Heap;
use super::offset::{face_normal32, mesh_vertex_normals32};
use super::sample::{cross, dot, sub, F3};
use super::{Attribute, IndexedMesh, Row, Sourced, Values};
use crate::math::Vec3;

const COST_INVALID: f32 = f32::MAX;

fn unit(a: F3) -> F3 {
    let d = dot(a, a);
    if d > 1.0e-35 { a.map(|x| x * (1.0 / d.sqrt())) } else { [0.0; 3] }
}

fn len_sq(a: F3, b: F3) -> f32 {
    let d = sub(b, a);
    dot(d, d)
}

/// `Quadric`: a2 ab ac ad b2 bc bd c2 cd d2.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn from_plane(v: [f64; 4]) -> Self {
        Quadric([v[0] * v[0], v[0] * v[1], v[0] * v[2], v[0] * v[3], v[1] * v[1], v[1] * v[2], v[1] * v[3], v[2] * v[2], v[2] * v[3], v[3] * v[3]])
    }
    fn add(&mut self, o: &Quadric) {
        self.0.iter_mut().zip(o.0).for_each(|(a, b)| *a += b);
    }
    fn sum(a: &Quadric, b: &Quadric) -> Quadric {
        let mut r = *a;
        r.add(&Quadric(b.0));
        r
    }
    fn evaluate(&self, v: [f64; 3]) -> f64 {
        let [a2, ab, ac, ad, b2, bc, bd, c2, cd, d2] = self.0;
        let (v00, v01, v02, v11, v12, v22) = (v[0] * v[0], v[0] * v[1], v[0] * v[2], v[1] * v[1], v[1] * v[2], v[2] * v[2]);
        (a2 * v00) + (ab * 2.0 * v01) + (ac * 2.0 * v02) + (ad * 2.0 * v[0]) + (b2 * v11) + (bc * 2.0 * v12) + (bd * 2.0 * v[1]) + (c2 * v22) + (cd * 2.0 * v[2]) + d2
    }
    /// `BLI_quadric_optimize`.
    fn optimize(&self, epsilon: f64) -> Option<[f64; 3]> {
        let [a2, ab, ac, ad, b2, bc, bd, c2, cd, _] = self.0;
        let det = a2 * (b2 * c2 - bc * bc) - ab * (ab * c2 - ac * bc) + ac * (ab * bc - ac * b2);
        if det.abs() <= epsilon {
            return None;
        }
        let inv = 1.0 / det;
        let m = [
            [(b2 * c2 - bc * bc) * inv, (ac * bc - ab * c2) * inv, (ab * bc - ac * b2) * inv],
            [(bc * ac - ab * c2) * inv, (a2 * c2 - ac * ac) * inv, (ac * ab - a2 * bc) * inv],
            [(ab * bc - b2 * ac) * inv, (ab * ac - a2 * bc) * inv, (a2 * b2 - ab * ab) * inv],
        ];
        let t = [ad, bd, cd];
        Some([0, 1, 2].map(|k| -(m[0][k] * t[0] + m[1][k] * t[1] + m[2][k] * t[2])))
    }
}

/// One UV value pair.
type Uv = [f32; 2];

/// Rows scaled by weights, equal sources summed.
fn mix(parts: &[(&Row, f32)]) -> Row {
    let mut row: Row = Row::new();
    for (r, w) in parts {
        for &(s, x) in r.iter() {
            let add = x * *w as f64;
            match row.iter_mut().find(|e| e.0 == s) {
                Some(e) => e.1 += add,
                None => row.push((s, add)),
            }
        }
    }
    row
}

struct Bm {
    co: Vec<F3>,
    no: Vec<F3>,
    vsel: Vec<bool>,
    vrow: Vec<Row>,
    valive: Vec<bool>,
    /// Per vertex: its edges from `v->e` on.
    disk: Vec<Vec<usize>>,
    ends: Vec<[usize; 2]>,
    esel: Vec<bool>,
    erow: Vec<Row>,
    /// `sharp_edge`, BMesh's flag on the edge itself, not custom data: it stays on the edge a collapse keeps, but a merge of the
    /// two edges of a collapsed triangle leaves the surviving one sharp only where both were. Empty when the mesh has no `sharp_edge`.
    sharp: Vec<bool>,
    ealive: Vec<bool>,
    /// Per edge: its loops from `e->l` on.
    radial: Vec<Vec<usize>>,
    lv: Vec<usize>,
    le: Vec<usize>,
    lf: Vec<usize>,
    lnext: Vec<usize>,
    lprev: Vec<usize>,
    lrow: Vec<Row>,
    luv: Vec<Uv>,
    ltag: Vec<i64>,
    lalive: Vec<bool>,
    fl: Vec<usize>,
    flen: Vec<usize>,
    fno: Vec<F3>,
    fsel: Vec<bool>,
    frow: Vec<Row>,
    falive: Vec<bool>,
    free_faces: Vec<usize>,
    totface: usize,
    do_vert: bool,
    do_edge: bool,
    do_loop: bool,
}

fn single(i: usize) -> Row {
    smallvec::smallvec![(i, 1.0)]
}

impl Bm {
    fn radial_next(&self, l: usize) -> usize {
        let r = &self.radial[self.le[l]];
        r[(r.iter().position(|&x| x == l).unwrap() + 1) % r.len()]
    }
    fn is_manifold(&self, e: usize) -> bool {
        self.radial[e].len() == 2
    }
    fn is_boundary(&self, e: usize) -> bool {
        self.radial[e].len() == 1
    }
    fn radial_append(&mut self, e: usize, l: usize) {
        let ring = &mut self.radial[e];
        if !ring.is_empty() {
            ring.rotate_left(1);
        }
        ring.insert(0, l);
        self.le[l] = e;
    }
    fn radial_remove(&mut self, l: usize) {
        let e = self.le[l];
        self.radial[e].retain(|&x| x != l);
    }
    fn other_vert(&self, e: usize, v: usize) -> usize {
        let [a, b] = self.ends[e];
        if a == v { b } else { a }
    }
    fn vert_in_edge(&self, e: usize, v: usize) -> bool {
        self.ends[e].contains(&v)
    }
    fn face_loops(&self, f: usize) -> Vec<usize> {
        let mut out = vec![self.fl[f]];
        while self.lnext[*out.last().unwrap()] != self.fl[f] {
            out.push(self.lnext[*out.last().unwrap()]);
        }
        out
    }
    fn edge_between(&self, a: usize, b: usize) -> Option<usize> {
        self.disk[a].iter().copied().find(|&e| self.vert_in_edge(e, b))
    }
    fn new_loop(&mut self, v: usize, f: usize, row: Row, uv: Uv) -> usize {
        self.lv.push(v);
        self.le.push(usize::MAX);
        self.lf.push(f);
        self.lnext.push(0);
        self.lprev.push(0);
        self.lrow.push(row);
        self.luv.push(uv);
        self.ltag.push(-1);
        self.lalive.push(true);
        self.lv.len() - 1
    }
    fn new_face(&mut self, len: usize, no: F3, row: Row) -> usize {
        self.totface += 1;
        let make = |me: &mut Bm, slot: usize| {
            me.fl[slot] = 0;
            me.flen[slot] = len;
            me.fno[slot] = no;
            me.fsel[slot] = false;
            me.frow[slot] = row.clone();
            me.falive[slot] = true;
        };
        match self.free_faces.pop() {
            Some(slot) => {
                make(self, slot);
                slot
            }
            None => {
                self.fl.push(0);
                self.flen.push(0);
                self.fno.push([0.0; 3]);
                self.fsel.push(false);
                self.frow.push(Row::new());
                self.falive.push(false);
                let slot = self.fl.len() - 1;
                make(self, slot);
                slot
            }
        }
    }
    /// A face over `ring` (vertex, edge, row, uv) per corner, edges existing.
    fn make_face(&mut self, ring: &[(usize, usize, Row, Uv)], no: F3, row: Row) -> usize {
        let f = self.new_face(ring.len(), no, row);
        let loops: Vec<usize> = ring.iter().map(|(v, _, r, uv)| self.new_loop(*v, f, r.clone(), *uv)).collect();
        for (k, &l) in loops.iter().enumerate() {
            self.lnext[l] = loops[(k + 1) % loops.len()];
            self.lprev[l] = loops[(k + loops.len() - 1) % loops.len()];
        }
        self.fl[f] = loops[0];
        for (k, &l) in loops.iter().enumerate() {
            self.radial_append(ring[k].1, l);
        }
        f
    }
    fn kill_face(&mut self, f: usize) {
        for l in self.face_loops(f) {
            self.radial_remove(l);
            self.lalive[l] = false;
        }
        self.falive[f] = false;
        self.totface -= 1;
        self.free_faces.push(f);
    }
    fn kill_edge(&mut self, e: usize) {
        while let Some(&l) = self.radial[e].first() {
            self.kill_face(self.lf[l]);
        }
        for v in self.ends[e] {
            self.disk[v].retain(|&x| x != e);
        }
        self.ealive[e] = false;
    }
    fn create_edge(&mut self, a: usize, b: usize) -> usize {
        self.ends.push([a, b]);
        self.esel.push(false);
        if !self.sharp.is_empty() {
            self.sharp.push(false);
        }
        self.erow.push(Row::new());
        self.ealive.push(true);
        self.radial.push(Vec::new());
        let e = self.ends.len() - 1;
        self.disk[a].push(e);
        self.disk[b].push(e);
        e
    }
    fn face_center(&self, f: usize) -> F3 {
        let mut c = [0.0f32; 3];
        for l in self.face_loops(f) {
            let p = self.co[self.lv[l]];
            (0..3).for_each(|k| c[k] += p[k]);
        }
        let s = 1.0 / self.flen[f] as f32;
        c.map(|x| x * s)
    }

    fn from_mesh(mesh: &IndexedMesh) -> Result<Self, String> {
        let (nv, ne, nf) = (mesh.positions.len(), mesh.edges.len(), mesh.face_sizes.len());
        let uv_layer = mesh.attributes.iter().find(|a| a.domain == "CORNER" && a.data_type == "FLOAT2" && !a.name.starts_with('.'));
        let uvs: Vec<Uv> = match uv_layer.map(|a| &a.values) {
            Some(Values::Float(v)) => (0..mesh.corner_verts.len()).map(|c| [v[2 * c], v[2 * c + 1]]).collect(),
            _ => vec![[0.0; 2]; mesh.corner_verts.len()],
        };
        let vertex_no = mesh_vertex_normals32(mesh);
        let at = |v: usize| mesh.positions[v].map(|x| x as f32);
        let mut bm = Bm {
            co: (0..nv).map(at).collect(),
            no: vertex_no,
            vsel: (0..nv).map(|v| mesh.select[0].get(v).copied().unwrap_or(false)).collect(),
            vrow: (0..nv).map(single).collect(),
            valive: vec![true; nv],
            disk: vec![Vec::new(); nv],
            ends: mesh.edges.clone().into_iter().map(|[a, b]| [a, b]).collect(),
            esel: (0..ne).map(|e| mesh.select[1].get(e).copied().unwrap_or(false)).collect(),
            erow: (0..ne).map(single).collect(),
            sharp: mesh.attributes.iter().find(|a| a.name == "sharp_edge" && a.domain == "EDGE").map_or_else(Vec::new, |a| match &a.values { Values::Bool(v) => v.clone(), _ => Vec::new() }),
            ealive: vec![true; ne],
            radial: vec![Vec::new(); ne],
            lv: Vec::new(),
            le: Vec::new(),
            lf: Vec::new(),
            lnext: Vec::new(),
            lprev: Vec::new(),
            lrow: Vec::new(),
            luv: Vec::new(),
            ltag: Vec::new(),
            lalive: Vec::new(),
            fl: vec![0; nf],
            flen: mesh.face_sizes.clone(),
            fno: vec![[0.0; 3]; nf],
            fsel: (0..nf).map(|f| mesh.select[2].get(f).copied().unwrap_or(false)).collect(),
            frow: (0..nf).map(single).collect(),
            falive: vec![true; nf],
            free_faces: Vec::new(),
            totface: nf,
            do_vert: mesh.attributes.iter().any(|a| a.domain == "POINT"),
            do_edge: mesh.attributes.iter().any(|a| a.domain == "EDGE" && a.name != "sharp_edge"),
            do_loop: uv_layer.is_some(),
        };
        for (e, &[a, b]) in mesh.edges.iter().enumerate() {
            bm.disk[a].push(e);
            bm.disk[b].push(e);
        }
        for (f, range) in mesh.faces().into_iter().enumerate() {
            let ring: Vec<F3> = range.clone().map(|c| at(mesh.corner_verts[c])).collect();
            bm.fno[f] = face_normal32(&ring);
            let loops: Vec<usize> = range.clone().map(|c| bm.new_loop(mesh.corner_verts[c], f, single(c), uvs[c])).collect();
            for (k, &l) in loops.iter().enumerate() {
                bm.lnext[l] = loops[(k + 1) % loops.len()];
                bm.lprev[l] = loops[(k + loops.len() - 1) % loops.len()];
                bm.radial_append(mesh.corner_edges[range.start + k], l);
            }
            bm.fl[f] = loops[0];
        }
        Ok(bm)
    }

    /// The loops of `v` as `BM_LOOPS_OF_VERT` yields them: per edge in disk order, per radial loop.
    fn loops_of_vert(&self, v: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for &e in &self.disk[v] {
            for &l in &self.radial[e] {
                out.push(if self.lv[l] == v { l } else { self.lnext[l] });
            }
        }
        out
    }

    // ---- triangulation -------------------------------------------------------------------

    /// `bm_decim_triangulate_begin`; true when any quad was cut.
    fn triangulate_begin(&mut self) -> Result<bool, String> {
        let original = self.fl.len();
        let mut cut = false;
        for f in 0..original {
            match self.flen[f] {
                3 => continue,
                4 => {}
                n => return Err(format!("unsupported: decimate_collapse: a face of {n} corners")),
            }
            cut = true;
            let l0 = self.fl[f];
            let (l1, l2, l3) = (self.lnext[l0], self.lnext[self.lnext[l0]], self.lprev[l0]);
            let (mut l_v1, mut l_v2) = (l1, l2);
            let split_24 = quad_split_02([l0, l1, l2, l3].map(|l| self.co[self.lv[l]]));
            if split_24 {
                l_v1 = l0;
            } else {
                l_v2 = l3;
            }
            let loops = [l_v1, self.lnext[l_v1], l_v2, self.lnext[l_v2]];
            let quad_no = self.fno[f];
            let face_row = self.frow[f].clone();
            let mut made = Vec::new();
            let mut new_edges = Vec::new();
            for tri in [[0, 1, 2], [0, 2, 3]] {
                let ltri = tri.map(|k| loops[k]);
                let vs = ltri.map(|l| self.lv[l]);
                let edges: Vec<usize> = (0..3)
                    .map(|k| match self.edge_between(vs[k], vs[(k + 1) % 3]) {
                        Some(e) => e,
                        None => self.create_edge(vs[k], vs[(k + 1) % 3]),
                    })
                    .collect();
                let ring: Vec<(usize, usize, Row, Uv)> = (0..3).map(|k| (vs[k], edges[k], self.lrow[ltri[k]].clone(), self.luv[ltri[k]])).collect();
                let nf = self.make_face(&ring, quad_no, face_row.clone());
                let first = self.fl[nf];
                for &other in self.radial[self.le[first]].iter() {
                    if other != first && self.flen[self.lf[other]] == 3 && self.lv[self.lprev[first]] == self.lv[self.lprev[other]] {
                        return Err("unsupported: decimate_collapse: a duplicate triangle".into());
                    }
                }
                if made.is_empty() {
                    new_edges = edges.into_iter().filter(|&e| self.radial[e].len() == 1).collect();
                }
                made.push(nf);
            }
            let (keep, last) = (made[0], made[1]);
            // `bmesh_face_swap_data(f, last)`: `f` takes the last triangle, which keeps the quad's normal; the quad's loops die with `last`.
            for l in self.face_loops(f) {
                self.lf[l] = last;
            }
            for l in self.face_loops(last) {
                self.lf[l] = f;
            }
            self.fl.swap(f, last);
            self.flen.swap(f, last);
            self.fno.swap(f, last);
            self.fsel.swap(f, last);
            self.kill_face(last);
            // The new face's normal is updated; the swapped-in one keeps the quad's.
            let ring: Vec<F3> = self.face_loops(keep).iter().map(|&l| self.co[self.lv[l]]).collect();
            self.fno[keep] = face_normal32(&ring);
            for e in new_edges {
                for &l in &self.radial[e].clone() {
                    self.ltag[l] = f as i64;
                }
            }
        }
        Ok(cut)
    }
}

struct Decimator {
    bm: Bm,
    quadric: Vec<Quadric>,
    heap: Heap,
    table: Vec<Option<usize>>,
    node_edge: Vec<usize>,
}

fn convex(v: [F3; 4]) -> bool {
    let plane = cross(sub(v[0], v[2]), sub(v[1], v[3]));
    if dot(plane, plane) < 1e-8f32 * 1e-8f32 {
        return false;
    }
    let proj: Vec<F3> = v
        .iter()
        .map(|&p| {
            let mul = dot(p, plane) / dot(plane, plane);
            [p[0] + plane[0] * -mul, p[1] + plane[1] * -mul, p[2] + plane[2] * -mul]
        })
        .collect();
    let dirs: Vec<F3> = (0..4).map(|i| sub(proj[i], proj[(i + 3) % 4])).collect();
    (0..4).all(|i| dot(plane, cross(dirs[i], dirs[(i + 1) % 4])) > 0.0)
}

impl Decimator {
    fn target_db(&self, e: usize) -> [f64; 3] {
        let [a, b] = self.bm.ends[e];
        let q = Quadric::sum(&self.quadric[a], &self.quadric[b]);
        q.optimize(1e-8).unwrap_or_else(|| [0, 1, 2].map(|k| 0.5 * (self.bm.co[a][k] as f64 + self.bm.co[b][k] as f64)))
    }

    fn drop_node(&mut self, e: usize) {
        if let Some(node) = self.table[e].take() {
            self.heap.remove(node);
        }
    }

    fn invalid(&mut self, e: usize) {
        self.node_edge.push(e);
        self.table[e] = Some(self.heap.insert(COST_INVALID));
    }

    /// `bm_decim_build_edge_cost_single`.
    fn cost_single(&mut self, e: usize) {
        let bm = &self.bm;
        let tri = |l: usize| bm.flen[bm.lf[l]] == 3;
        let ok = if bm.is_boundary(e) { tri(bm.radial[e][0]) } else if bm.is_manifold(e) { tri(bm.radial[e][0]) && tri(bm.radial[e][1]) } else { false };
        if !ok {
            return self.drop_node(e);
        }
        let [a, b] = bm.ends[e];
        let co = self.target_db(e);
        let mut cost = (self.quadric[a].evaluate(co) + self.quadric[b].evaluate(co)) as f32;
        cost = cost.abs();
        if cost < 1e-12 {
            let (p, q) = (bm.co[a], bm.co[b]);
            cost = dot(bm.no[a], bm.no[b]).abs() / (-len_sq(p, q)).min(-f32::EPSILON) - cost;
        }
        match self.table[e] {
            Some(node) => self.heap.update(node, cost),
            None => {
                self.node_edge.push(e);
                self.table[e] = Some(self.heap.insert(cost));
            }
        }
    }

    fn degenerate_flip(&self, e: usize, optimize: F3) -> bool {
        let bm = &self.bm;
        for v in bm.ends[e] {
            for l in bm.loops_of_vert(v) {
                if bm.le[l] != e && bm.le[bm.lprev[l]] != e {
                    let (prev, next) = (bm.co[bm.lv[bm.lprev[l]]], bm.co[bm.lv[bm.lnext[l]]]);
                    let other = sub(prev, next);
                    let exist = cross(other, sub(prev, bm.co[v]));
                    let optim = cross(other, sub(prev, optimize));
                    if dot(exist, optim) <= (dot(exist, exist) + dot(optim, optim)) * 0.01 {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn degenerate_topology(&self, e_first: usize) -> bool {
        let bm = &self.bm;
        let [v1, v2] = bm.ends[e_first];
        for v in [v1, v2] {
            if bm.disk[v].iter().any(|&e| !matches!(bm.radial[e].len(), 1 | 2)) {
                return true;
            }
        }
        use std::collections::HashSet;
        let (mut vtag, mut ftag): (HashSet<usize>, HashSet<usize>) = (HashSet::new(), HashSet::new());
        for &e in &bm.disk[v1] {
            vtag.extend(bm.ends[e]);
            ftag.extend(bm.radial[e].iter().map(|&l| bm.lf[l]));
        }
        for &l in &bm.radial[e_first] {
            ftag.remove(&bm.lf[l]);
            for m in bm.face_loops(bm.lf[l]) {
                vtag.remove(&bm.lv[m]);
            }
        }
        bm.disk[v2].iter().any(|&e| bm.ends[e].iter().any(|v| vtag.contains(v)) || bm.radial[e].iter().any(|&l| ftag.contains(&bm.lf[l])))
    }

    fn step_fan(&self, l: usize, e_step: &mut usize) -> Option<usize> {
        let bm = &self.bm;
        let e_next = if bm.le[l] == *e_step {
            bm.le[bm.lprev[l]]
        } else if bm.le[bm.lprev[l]] == *e_step {
            bm.le[l]
        } else {
            return None;
        };
        if !bm.is_manifold(e_next) {
            return None;
        }
        *e_step = e_next;
        let base = if bm.le[l] == e_next { l } else { bm.lprev[l] };
        let other = bm.radial_next(base);
        Some(if bm.lv[other] == bm.lv[l] { other } else { bm.lnext[other] })
    }

    /// `bm_edge_collapse_loop_customdata` for the UV map.
    fn collapse_loop_uv(&mut self, l: usize, v_clear: usize, fac: f32) {
        let manifold = self.bm.is_manifold(self.bm.le[l]);
        let (l_clear, l_other) = if self.bm.lv[l] == v_clear { (l, self.bm.lnext[l]) } else { (self.bm.lnext[l], l) };
        for side in 0..2 {
            let f_exit = if manifold { Some(self.bm.lf[self.bm.radial_next(l)]) } else { None };
            let mut e_prev = self.bm.le[l];
            let (first, src0, src1, w) = if side == 0 { (l_clear, l_clear, l_other, [fac, 1.0 - fac]) } else { (l_other, l_other, l_clear, [1.0 - fac, fac]) };
            let mut iter = first;
            loop {
                match self.step_fan(iter, &mut e_prev) {
                    Some(next) if next != first => iter = next,
                    _ => break,
                }
                if Some(self.bm.lf[iter]) == f_exit {
                    break;
                }
                let (a, b, c) = (self.bm.luv[src0], self.bm.luv[src1], self.bm.luv[iter]);
                let (dx, dy) = (a[0] - c[0], a[1] - c[1]);
                if dx * dx + dy * dy < 0.00001 {
                    let mut r = [0.0f32; 2];
                    for (k, s) in [a, b].iter().enumerate() {
                        r[0] += s[0] * w[k];
                        r[1] += s[1] * w[k];
                    }
                    self.bm.luv[iter] = r;
                    let row = mix(&[(&self.bm.lrow[src0], w[0]), (&self.bm.lrow[src1], w[1])]);
                    self.bm.lrow[iter] = row;
                }
            }
        }
    }

    fn interp_rows(rows: &mut [Row], src1: usize, src2: usize, dst: usize, fac: f32) {
        if fac <= 0.0 {
            if src1 != dst {
                rows[dst] = rows[src1].clone();
            }
        } else if fac >= 1.0 {
            if src2 != dst {
                rows[dst] = rows[src2].clone();
            }
        } else {
            rows[dst] = mix(&[(&rows[src1], 1.0 - fac), (&rows[src2], fac)]);
        }
    }

    /// `bm_edge_collapse`: false when the two faces' other edges overlap.
    fn collapse(&mut self, e: usize, v_clear: usize, fac: f32) -> bool {
        let v_other = self.bm.other_vert(e, v_clear);
        let loops: Vec<usize> = self.bm.radial[e].clone();
        if loops.is_empty() || loops.len() > 2 {
            return false;
        }
        let others = |bm: &Bm, l: usize| {
            let (p, n) = (bm.le[bm.lprev[l]], bm.le[bm.lnext[l]]);
            if bm.vert_in_edge(p, v_clear) { [p, n] } else { [n, p] }
        };
        let a = others(&self.bm, loops[0]);
        let b = loops.get(1).map(|&l| others(&self.bm, l));
        if let Some(b) = b {
            if b.contains(&a[0]) || b.contains(&a[1]) {
                return false;
            }
        }
        let pairs: Vec<[usize; 2]> = std::iter::once(a).chain(b).collect();
        if self.bm.do_vert {
            Self::interp_rows(&mut self.bm.vrow, v_other, v_clear, v_other, fac);
        }
        if self.bm.do_edge {
            for p in &pairs {
                Self::interp_rows(&mut self.bm.erow, p[1], p[0], p[1], fac);
            }
        }
        if self.bm.do_loop {
            for &l in &loops {
                self.collapse_loop_uv(l, v_clear, fac);
            }
        }
        self.bm.kill_edge(e);
        self.bm.vsel[v_other] |= self.bm.vsel[v_clear];
        while let Some(&e2) = self.bm.disk[v_clear].first() {
            for l in self.bm.radial[e2].clone() {
                if self.bm.lv[l] == v_clear {
                    self.bm.lv[l] = v_other;
                } else if self.bm.lv[self.bm.lnext[l]] == v_clear {
                    let n = self.bm.lnext[l];
                    self.bm.lv[n] = v_other;
                }
            }
            self.bm.disk[v_clear].remove(0);
            self.bm.ends[e2].iter_mut().filter(|v| **v == v_clear).for_each(|v| *v = v_other);
            self.bm.disk[v_other].push(e2);
        }
        self.bm.valive[v_clear] = false;
        for p in &pairs {
            self.bm.esel[p[1]] |= self.bm.esel[p[0]];
        }
        if !self.bm.sharp.is_empty() {
            for p in &pairs {
                self.bm.sharp[p[1]] &= self.bm.sharp[p[0]];
            }
        }
        for p in &pairs {
            while let Some(&l) = self.bm.radial[p[0]].first() {
                self.bm.radial_remove(l);
                self.bm.radial_append(p[1], l);
            }
            self.bm.kill_edge(p[0]);
        }
        true
    }

    /// `bm_decim_edge_collapse`.
    fn collapse_edge(&mut self, e: usize) {
        let [v_other, v_clear] = self.bm.ends[e];
        let v_clear_no = self.bm.no[v_clear];
        if self.degenerate_topology(e) {
            return self.invalid(e);
        }
        let optimize = self.target_db(e).map(|x| x as f32);
        if self.degenerate_flip(e, optimize) {
            return self.invalid(e);
        }
        let (c1, c2) = (self.bm.co[v_other], self.bm.co[v_clear]);
        let fac = if !(0..3).all(|k| (c1[k] - c2[k]).abs() <= f32::EPSILON) {
            let (u, h) = (sub(c2, c1), sub(optimize, c1));
            let d = dot(u, u);
            if d > 0.0 { dot(u, h) / d } else { 0.0 }
        } else {
            0.5
        };
        let pairs_before: Vec<usize> = {
            let bm = &self.bm;
            let others = |l: usize| {
                let (p, n) = (bm.le[bm.lprev[l]], bm.le[bm.lnext[l]]);
                if bm.vert_in_edge(p, v_clear) { p } else { n }
            };
            bm.radial[e].iter().map(|&l| others(l)).collect()
        };
        if !self.collapse(e, v_clear, fac) {
            return self.invalid(e);
        }
        self.bm.co[v_other] = optimize;
        for idx in pairs_before {
            self.drop_node(idx);
        }
        let moved = self.quadric[v_clear];
        self.quadric[v_other].add(&moved);
        let (a, b, s) = (self.bm.no[v_other], v_clear_no, 1.0 - fac);
        self.bm.no[v_other] = unit([0, 1, 2].map(|k| s * a[k] + fac * b[k]));
        for e_iter in self.bm.disk[v_other].clone() {
            self.cost_single(e_iter);
        }
        for l in self.bm.loops_of_vert(v_other) {
            if self.bm.flen[self.bm.lf[l]] == 3 {
                let outer = if self.bm.vert_in_edge(self.bm.le[self.bm.lprev[l]], self.bm.lv[l]) { self.bm.le[self.bm.lnext[l]] } else { self.bm.le[self.bm.lprev[l]] };
                self.cost_single(outer);
            }
        }
    }

    /// `bm_decim_triangulate_end`.
    fn rejoin(&mut self) -> Result<(), String> {
        let mut edges: Vec<usize> = Vec::new();
        {
            let bm = &self.bm;
            for e in 0..bm.ends.len() {
                if !bm.ealive[e] || !bm.is_manifold(e) {
                    continue;
                }
                let (la, lb) = (bm.radial[e][0], bm.radial[e][1]);
                let ia = bm.ltag[la];
                if ia == -1 || ia != bm.ltag[lb] || bm.lv[la] == bm.lv[lb] {
                    continue;
                }
                let can = |l: usize| {
                    let r = bm.radial_next(l);
                    bm.is_manifold(bm.le[l]) && bm.lv[l] != bm.lv[r] && bm.ltag[l] == ia && bm.ltag[r] == ia
                };
                if bm.flen[bm.lf[la]] == 3 && bm.flen[bm.lf[lb]] == 3 && !can(bm.lnext[la]) && !can(bm.lprev[la]) && !can(bm.lnext[lb]) && !can(bm.lprev[lb]) {
                    let far = |l: usize| if bm.vert_in_edge(e, bm.lv[bm.lnext[l]]) { bm.lv[bm.lprev[l]] } else { bm.lv[bm.lnext[l]] };
                    let quad = [bm.ends[e][0], far(la), bm.ends[e][1], far(lb)].map(|v| bm.co[v]);
                    if !convex(quad) {
                        continue;
                    }
                }
                edges.push(e);
            }
        }
        for e in edges {
            if !self.bm.is_manifold(e) {
                continue;
            }
            let (la, lb) = (self.bm.radial[e][0], self.bm.radial[e][1]);
            let faces = [self.bm.lf[la], self.bm.lf[lb]];
            let bm = &mut self.bm;
            let owner = |l: usize| bm.radial[bm.le[l]].iter().filter(|&&m| faces.contains(&bm.lf[m])).count();
            let boundary: Vec<usize> = faces.iter().flat_map(|&f| bm.face_loops(f)).filter(|&l| owner(l) == 1).collect();
            if faces.iter().flat_map(|&f| bm.face_loops(f)).any(|l| owner(l) > 2) {
                continue;
            }
            let first = bm.face_loops(faces[0]).into_iter().find(|&l| owner(l) == 1).ok_or("unsupported: decimate_collapse: a rejoin without a boundary")?;
            let mut ring = Vec::new();
            let mut l = first;
            loop {
                ring.push((bm.lv[l], bm.le[l], bm.lrow[l].clone(), bm.luv[l]));
                let next_v = bm.other_vert(bm.le[l], bm.lv[l]);
                match boundary.iter().copied().find(|&m| bm.lv[m] == next_v) {
                    Some(m) if m != first && ring.len() < boundary.len() => l = m,
                    _ => break,
                }
            }
            if ring.len() != boundary.len() {
                continue;
            }
            let mut key: Vec<usize> = ring.iter().map(|r| r.0).collect();
            key.sort_unstable();
            for l in bm.loops_of_vert(ring[0].0) {
                let f = bm.lf[l];
                if !faces.contains(&f) && bm.flen[f] == ring.len() {
                    let mut other: Vec<usize> = bm.face_loops(f).iter().map(|&m| bm.lv[m]).collect();
                    other.sort_unstable();
                    if other == key {
                        return Err("unsupported: decimate_collapse: a rejoin duplicating a face".into());
                    }
                }
            }
            let (no, row) = (bm.fno[faces[0]], bm.frow[faces[0]].clone());
            bm.make_face(&ring, no, row);
            bm.kill_face(faces[0]);
            bm.kill_face(faces[1]);
            if bm.radial[e].is_empty() {
                bm.kill_edge(e);
            }
        }
        Ok(())
    }
}

/// `BM_mesh_decimate_collapse` over `mesh`, for `ratio` of its faces.
pub fn decimate_collapse(mesh: &IndexedMesh, ratio: f64) -> Result<Sourced, String> {
    mesh.validate()?;
    let ratio = ratio as f32;
    if ratio == 1.0 {
        return Ok(Sourced::identity(mesh));
    }
    if mesh.face_sizes.len() <= 3 {
        return Err("unsupported: decimate_collapse: three faces or fewer".into());
    }
    let is_uv = |a: &super::Attribute| a.domain == "CORNER" && a.data_type == "FLOAT2" && !a.name.starts_with('.');
    for a in &mesh.attributes {
        let flaglike = a.name == "uv_seam" || a.name.starts_with(".hide");
        if flaglike || (a.domain == "CORNER" && !is_uv(a) && !a.name.starts_with(".uv_select")) {
            return Err(format!("unsupported: decimate_collapse: attribute {}", a.name));
        }
    }
    if mesh.attributes.iter().filter(|a| is_uv(a)).count() > 1 {
        return Err("unsupported: decimate_collapse: more than one UV map".into());
    }
    let mut bm = Bm::from_mesh(mesh)?;
    let cut = bm.triangulate_begin()?;
    let ne = bm.ends.len();
    let mut d = Decimator { quadric: vec![Quadric::default(); bm.co.len()], heap: Heap::default(), table: vec![None; ne], node_edge: Vec::new(), bm };
    // Vertex quadrics from the face planes, then the boundary edges' planes.
    for f in 0..d.bm.fl.len() {
        if !d.bm.falive[f] {
            continue;
        }
        let center = d.bm.face_center(f);
        let no = d.bm.fno[f].map(|x| x as f64);
        let plane = [no[0], no[1], no[2], -(no[0] * center[0] as f64 + no[1] * center[1] as f64 + no[2] * center[2] as f64)];
        let q = Quadric::from_plane(plane);
        for l in d.bm.face_loops(f) {
            d.quadric[d.bm.lv[l]].add(&q);
        }
    }
    for e in 0..ne {
        if d.bm.is_boundary(e) {
            let [a, b] = d.bm.ends[e];
            let f = d.bm.lf[d.bm.radial[e][0]];
            let (v1, v2) = (d.bm.co[a], d.bm.co[b]);
            let plane = cross(sub(v2, v1), d.bm.fno[f]).map(|x| x as f64);
            let len2 = plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2];
            let (plane, length) = if len2 > 1.0e-35 {
                let l = len2.sqrt();
                let m = 1.0 / l;
                (plane.map(|x| x * m), l)
            } else {
                ([0.0; 3], 0.0)
            };
            if length > f32::EPSILON as f64 {
                let mid = [0, 1, 2].map(|k| 0.5 * (v1[k] + v2[k]));
                let mut q = Quadric::from_plane([plane[0], plane[1], plane[2], -(plane[0] * mid[0] as f64 + plane[1] * mid[1] as f64 + plane[2] * mid[2] as f64)]);
                q.0.iter_mut().for_each(|x| *x *= 100.0);
                d.quadric[a].add(&q);
                d.quadric[b].add(&q);
            }
        }
    }
    for e in 0..ne {
        d.cost_single(e);
    }
    let target = (d.bm.totface as f32 * ratio) as usize;
    while d.bm.totface > target && d.heap.top().is_some_and(|(_, value)| value != COST_INVALID) {
        let node = d.heap.pop_min().unwrap();
        let e = d.node_edge[node];
        d.table[e] = None;
        d.collapse_edge(e);
    }
    if cut {
        d.rejoin()?;
    }
    let bm = d.bm;
    let mut out = Sourced::default();
    let mut vmap = vec![usize::MAX; bm.co.len()];
    let mut vsel = Vec::new();
    for v in (0..bm.co.len()).filter(|&v| bm.valive[v]) {
        vmap[v] = out.vertex(Vec3::new(bm.co[v][0] as f64, bm.co[v][1] as f64, bm.co[v][2] as f64), &bm.vrow[v]);
        vsel.push(bm.vsel[v]);
    }
    let mut esel = Vec::new();
    let mut sharp = Vec::new();
    for e in (0..bm.ends.len()).filter(|&e| bm.ealive[e]) {
        out.edge(vmap[bm.ends[e][0]], vmap[bm.ends[e][1]], &bm.erow[e]);
        sharp.extend(bm.sharp.get(e));
        esel.push(bm.esel[e]);
    }
    let mut fsel = Vec::new();
    for f in (0..bm.fl.len()).filter(|&f| bm.falive[f]) {
        let corners: Vec<(usize, Row)> = bm.face_loops(f).into_iter().map(|l| (vmap[bm.lv[l]], bm.lrow[l].clone())).collect();
        out.face(&bm.frow[f], &corners);
        fsel.push(bm.fsel[f]);
    }
    out.select = [Some(vsel), Some(esel), Some(fsel)];
    if !sharp.is_empty() {
        out.replaced.push(Attribute::flags("sharp_edge", "EDGE", sharp));
    }
    Ok(out)
}

/// `BLI_polyfill_edge_calc_rotate_beauty__area` through `BM_verts_calc_rotate_beauty`.
pub(super) fn rotate_beauty(co: [F3; 4]) -> f32 {
    let [v1, v2, v3, v4] = co;
    let cross_tri = |a: F3, b: F3, c: F3| cross(sub(a, b), sub(b, c));
    let (no_a, no_b) = (cross_tri(v2, v3, v4), cross_tri(v2, v4, v1));
    let no = [no_a[0] + no_b[0], no_a[1] + no_b[1], no_a[2] + no_b[2]];
    let d = dot(no, no);
    let (no, no_scale) = if d > 1.0e-35 {
        let s = d.sqrt();
        (no.map(|x| x * (1.0 / s)), s)
    } else {
        return f32::MAX;
    };
    let f = no[0] * no[0] + no[1] * no[1];
    let (b0, b1) = if f > f32::EPSILON {
        let d = 1.0 / f.sqrt();
        let b0 = [no[1] * d, -no[0] * d, 0.0];
        (b0, [-no[2] * b0[1], no[2] * b0[0], no[0] * b0[1] - no[1] * b0[0]])
    } else {
        ([if no[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0], [0.0, 1.0, 0.0])
    };
    let flat = |p: F3| [b0[0] * p[0] + b0[1] * p[1] + b0[2] * p[2], b1[0] * p[0] + b1[1] * p[1] + b1[2] * p[2]];
    let [v1, v2, v3, v4] = [v1, v2, v3, v4].map(flat);
    let cross2 = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (a[0] - b[0]) * (b[1] - c[1]) + (a[1] - b[1]) * (c[0] - b[0]);
    let sign = |a: f32| (a > 1e-5) as i32 - (a < -1e-5) as i32;
    if sign(cross2(v2, v3, v4) / no_scale) + sign(cross2(v2, v4, v1) / no_scale) == 0 {
        return f32::MAX;
    }
    let eps_zero_area = 1e-12f32;
    let (a234, a241, a123, a134) = (cross2(v2, v3, v4), cross2(v2, v4, v1), cross2(v1, v2, v3), cross2(v1, v3, v4));
    if (a123 >= 0.0) != (a134 >= 0.0) || a123.abs() <= eps_zero_area || a134.abs() <= eps_zero_area {
        return f32::MAX;
    }
    if (a234 >= 0.0) != (a241 >= 0.0) || a234.abs() <= eps_zero_area || a241.abs() <= eps_zero_area {
        return -f32::MAX;
    }
    let len = |a: [f32; 2], b: [f32; 2]| ((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1])).sqrt();
    let (l12, l23, l34, l41, l13, l24) = (len(v1, v2), len(v2, v3), len(v3, v4), len(v4, v1), len(v1, v3), len(v2, v4));
    let fac24 = (a234.abs() / (l23 + l34 + l24)) + (a241.abs() / (l41 + l12 + l24));
    let fac13 = (a123.abs() / (l12 + l23 + l13)) + (a134.abs() / (l34 + l41 + l13));
    fac24 - fac13
}

/// `BM_face_triangulate`'s beauty choice for a quad with corners `c` in order: whether it splits along the diagonal
/// from its first corner to its third (a concave quad splits at its reflex corner).
pub(super) fn quad_split_02(c: [F3; 4]) -> bool {
    let [c0, c1, c2, c3] = c;
    let d = |x: F3, y: F3| sub(x, y);
    if dot(cross(d(c1, c2), d(c2, c3)), cross(d(c3, c0), d(c0, c1))) < 0.0 {
        true
    } else if dot(cross(d(c2, c3), d(c3, c0)), cross(d(c0, c1), d(c1, c2))) < 0.0 {
        false
    } else {
        rotate_beauty([c1, c2, c3, c0]) > 0.0
    }
}

