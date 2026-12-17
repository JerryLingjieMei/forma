//! Bridge Edge Loops (`bmo_bridge_loops_exec`, type `SINGLE`): faces between consecutive open or closed
//! boundary loops of the selected edges. Loops are found as `BM_mesh_edgeloops_find` walks them and
//! paired in `BM_mesh_edgeloops_calc_order` order; each pair is flipped, rotated and, when the counts
//! differ, the shorter loop repeated to the longer one's length (`BM_edgeloop_expand`); the quads and
//! fan triangles between them are triangulated (`BM_face_triangulate`'s beauty quads) and their
//! diagonals rotated by angle beauty (`BM_mesh_beautify_fill` on the vertices' sides). Positions are
//! float32 as Blender computes them; the new faces, with their vertices and edges, are the selection.

use super::decimate::quad_split_02;
use super::heap::Heap;
use super::sample::{cross, dot, sub, F3};
use super::{check, IndexedMesh, Row, Sourced};
use std::collections::{HashMap, HashSet};

type Key = (usize, usize);
/// A corner of a face: its vertex and the input corner its values come from.
type Corner = (usize, Option<usize>);

fn key(a: usize, b: usize) -> Key {
    (a.min(b), a.max(b))
}

fn length(a: F3, b: F3) -> f32 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

/// `normalize_v3` in place; the length it divided by (zero for a vector too short).
fn normalize(v: &mut F3) -> f32 {
    let d = dot(*v, *v);
    if d > 1.0e-35 {
        let d = d.sqrt();
        *v = v.map(|x| x * (1.0 / d));
        d
    } else {
        *v = [0.0; 3];
        0.0
    }
}

fn normal_tri(a: F3, b: F3, c: F3) -> (F3, f32) {
    let mut n = cross(sub(a, b), sub(b, c));
    let d = normalize(&mut n);
    (n, d)
}

fn angle(a: F3, b: F3) -> f32 {
    let asin = |x: f32| x.clamp(-1.0, 1.0).asin();
    if dot(a, b) >= 0.0 {
        2.0 * asin(length(a, b) / 2.0)
    } else {
        std::f32::consts::PI - 2.0 * asin(length(a, b.map(|x| -x)) / 2.0)
    }
}

/// `bm_edge_calc_rotate_beauty__angle`: negative when rotating the diagonal of `v1 v2 v3 v4` (currently `v2 v4`) to `v1 v3` makes the
/// two triangles' normals closer.
fn rotate_angle(v1: F3, v2: F3, v3: F3, v4: F3) -> f32 {
    let angle_24 = angle(normal_tri(v2, v3, v4).0, normal_tri(v2, v4, v1).0);
    let (no_a, len_a) = normal_tri(v1, v2, v3);
    let (no_b, len_b) = normal_tri(v1, v3, v4);
    if len_a == 0.0 || len_b == 0.0 {
        return f32::MAX;
    }
    angle(no_a, no_b) - angle_24
}

/// An edge loop: its vertices in walk order.
struct Loop {
    verts: Vec<usize>,
    closed: bool,
    centre: F3,
    normal: F3,
}

impl Loop {
    /// `BM_EDGELINK_NEXT`: the following vertex, wrapping when closed.
    fn next(&self, k: usize) -> Option<usize> {
        match (k + 1 < self.verts.len(), self.closed) {
            (true, _) => Some(self.verts[k + 1]),
            (false, true) => Some(self.verts[0]),
            (false, false) => None,
        }
    }

    fn flip(&mut self) {
        self.normal = self.normal.map(|x| -x);
        self.verts.reverse();
    }
}

struct Face {
    ring: Vec<Corner>,
    /// The input face whose values the face carries.
    example: Option<usize>,
    tag: bool,
    out: bool,
}

struct Bridge<'m> {
    mesh: &'m IndexedMesh,
    co: Vec<F3>,
    faces: Vec<Option<Face>>,
    /// Freed face slots, the last freed taken first (a mempool).
    free: Vec<usize>,
    /// Each edge's faces from its loop head: the last face added first, then the others in order.
    radial: HashMap<Key, Vec<usize>>,
    /// Edges in creation order with the vertex sides `beautify` restricts rotations by.
    edges: Vec<Key>,
    alive: HashSet<Key>,
    /// Each vertex's faces.
    at_vert: Vec<Vec<usize>>,
    side: Vec<bool>,
}

impl<'m> Bridge<'m> {
    fn new(mesh: &'m IndexedMesh) -> Self {
        let mut bridge = Bridge {
            mesh,
            co: mesh.positions.iter().map(|p| p.map(|x| x as f32)).collect(),
            faces: Vec::new(),
            free: Vec::new(),
            radial: HashMap::new(),
            edges: mesh.edges.iter().map(|&[a, b]| key(a, b)).collect(),
            alive: mesh.edges.iter().map(|&[a, b]| key(a, b)).collect(),
            at_vert: vec![Vec::new(); mesh.positions.len()],
            side: vec![false; mesh.positions.len()],
        };
        for (f, range) in mesh.faces().into_iter().enumerate() {
            let ring = range.map(|c| (mesh.corner_verts[c], Some(c))).collect();
            bridge.add_face(ring, Some(f), false);
        }
        bridge
    }

    fn add_face(&mut self, ring: Vec<Corner>, example: Option<usize>, tag: bool) -> usize {
        let slot = self.free.pop().unwrap_or_else(|| {
            self.faces.push(None);
            self.faces.len() - 1
        });
        self.link(slot, &ring);
        self.faces[slot] = Some(Face { ring, example, tag, out: tag });
        slot
    }

    fn link(&mut self, slot: usize, ring: &[Corner]) {
        for c in ring {
            self.at_vert[c.0].push(slot);
        }
        for k in 0..ring.len() {
            let edge = key(ring[k].0, ring[(k + 1) % ring.len()].0);
            if self.alive.insert(edge) {
                self.edges.push(edge);
            }
            let faces = self.radial.entry(edge).or_default();
            if !faces.is_empty() {
                faces.rotate_left(1);
            }
            faces.insert(0, slot);
        }
    }

    fn unlink(&mut self, slot: usize) {
        let ring: Vec<Corner> = self.face(slot).ring.clone();
        for c in &ring {
            self.at_vert[c.0].retain(|&f| f != slot);
        }
        for k in 0..ring.len() {
            self.radial.get_mut(&key(ring[k].0, ring[(k + 1) % ring.len()].0)).expect("a linked edge").retain(|&f| f != slot);
        }
    }

    fn face(&self, slot: usize) -> &Face {
        self.faces[slot].as_ref().expect("a live face")
    }

    fn faces_of(&self, a: usize, b: usize) -> &[usize] {
        self.radial.get(&key(a, b)).map_or(&[], Vec::as_slice)
    }

    /// `bm_vert_loop_pair`: the corners of `v1` and `v2` in the first face on their edge.
    fn corner_pair(&self, v1: usize, v2: usize) -> Option<(usize, [Corner; 2])> {
        let &f = self.faces_of(v1, v2).first()?;
        let ring = &self.face(f).ring;
        let k = (0..ring.len()).find(|&k| key(ring[k].0, ring[(k + 1) % ring.len()].0) == key(v1, v2))?;
        let (here, next) = (ring[k], ring[(k + 1) % ring.len()]);
        Some((f, if here.0 == v1 { [here, next] } else { [next, here] }))
    }

    /// The first loop of `v`: its first input edge's head face, the corner at `v`.
    fn first_corner(&self, v: usize) -> Option<(usize, Corner)> {
        let e = self.mesh.edges.iter().position(|&[a, b]| (a == v || b == v) && !self.faces_of(a, b).is_empty())?;
        let [a, b] = self.mesh.edges[e];
        let f = *self.faces_of(a, b).first()?;
        Some((f, *self.face(f).ring.iter().find(|c| c.0 == v)?))
    }

    /// `BM_face_exists`: a face over exactly the vertices of `ring`.
    fn existing(&self, ring: &[Corner]) -> Option<usize> {
        self.at_vert[ring[0].0].iter().copied().find(|&f| self.face(f).ring.len() == ring.len() && ring.iter().all(|c| self.face(f).ring.iter().any(|d| d.0 == c.0)))
    }

    fn pair_edge(&self, a: usize, b: usize) -> bool {
        self.alive.contains(&key(a, b))
    }

    /// `bridge_loop_pair`, with `a` and `b` indices of `loops`.
    fn pair(&mut self, loops: &mut [Loop], mut a: usize, mut b: usize) {
        let closed = loops[a].closed && loops[b].closed;
        if loops[a].verts.len() < loops[b].verts.len() {
            std::mem::swap(&mut a, &mut b);
        }
        let (len_a, len_b) = (loops[a].verts.len(), loops[b].verts.len());
        let unequal = len_a != len_b;
        let dir = sub(loops[a].centre, loops[b].centre);
        let eps = 0.00001f32;
        if closed {
            for l in [a, b] {
                loops[l].normal = self.newell(&loops[l]);
            }
        } else {
            let end = |l: &Loop| sub(self.co[l.verts[0]], self.co[*l.verts.last().expect("a loop")]);
            let (orig_a, orig_b) = (end(&loops[a]), end(&loops[b]));
            let along = |orig: F3| cross(cross(orig, dir), dir);
            let (dir_a, dir_b) = (along(orig_a), along(orig_b));
            let (test_a, test_b) = if dir_a != [0.0; 3] && dir_b != [0.0; 3] { (dir_a, dir_b) } else { (orig_a, orig_b) };
            if dot(test_a, test_b) < 0.0 {
                loops[b].flip();
            }
            let mut unit = dir;
            normalize(&mut unit);
            for l in [a, b] {
                loops[l].normal = self.aligned(&loops[l], unit);
            }
        }
        let (dot_a, dot_b) = (dot(loops[a].normal, dir), dot(loops[b].normal, dir));
        if dot(dir, dir) < eps || (dot_a.abs() < eps && dot_b.abs() < eps) {
            if dot(loops[a].normal, loops[b].normal) < 0.0 {
                loops[b].flip();
            }
        } else if (dot_a < 0.0) != (dot_b < 0.0) {
            loops[b].flip();
        }
        let sum = [0, 1, 2].map(|k| loops[a].normal[k] + loops[b].normal[k]);
        if dot(sum, dir) < 0.0 {
            loops[a].flip();
            loops[b].flip();
        }
        if self.faces.iter().any(Option::is_some) {
            let mut votes = [0i32; 2];
            for (i, (l, sign)) in [(a, 1), (b, -1)].into_iter().enumerate() {
                for k in 0..loops[l].verts.len() {
                    let (v, Some(next)) = (loops[l].verts[k], loops[l].next(k)) else { continue };
                    if let [f] = *self.faces_of(v, next) {
                        let ring = &self.face(f).ring;
                        let at = ring.iter().position(|c| c.0 == v).expect("an edge corner");
                        votes[i] += if ring[(at + 1) % ring.len()].0 == next { sign } else { -sign };
                    }
                }
            }
            if votes != [0, 0] {
                let mut flip = [false; 2];
                for (i, d) in [dot_a, dot_b].into_iter().enumerate() {
                    if d.abs() < eps && votes[i] < 0 {
                        flip[i] = true;
                        votes[i] = -votes[i];
                    }
                }
                if votes[0] + votes[1] < 0 {
                    flip = flip.map(|f| !f);
                }
                for (i, l) in [a, b].into_iter().enumerate() {
                    if flip[i] {
                        loops[l].flip();
                    }
                }
            }
        }
        let mut shorter = loops[b].verts.clone();
        if unequal {
            shorter = expand(&shorter, len_a);
        }
        let first = loops[a].verts.clone();
        if closed {
            let best = self.best_rotation(&first, &shorter);
            shorter.rotate_left(best);
            if !unequal {
                loops[b].verts.clone_from(&shorter);
            }
        }
        if unequal {
            for f in self.faces.iter_mut().flatten() {
                f.tag = false;
            }
        }
        for k in 0.. {
            let next = |verts: &[usize]| if closed { Some(verts[(k + 1) % verts.len()]) } else { verts.get(k + 1).copied() };
            let (Some(a_next), Some(b_next)) = (next(&first), next(&shorter)) else { break };
            let (v_a, v_b) = (first[k], shorter[k]);
            let pair_a = self.corner_pair(v_a, a_next);
            let (lb, example) = if v_b != b_next {
                let pair_b = self.corner_pair(v_b, b_next);
                (pair_b.map(|p| p.1), pair_a.map(|p| p.0).or(pair_b.map(|p| p.0)))
            } else {
                let at_b = self.first_corner(v_b);
                (at_b.map(|(_, c)| [c, c]), pair_a.map(|p| p.0).or(at_b.map(|(f, _)| f)))
            };
            let la = pair_a.map(|p| p.1);
            let source = |c: Option<[Corner; 2]>, i: usize, v: usize| (v, c.and_then(|c| c[i].1));
            let ring: Vec<Corner> = if v_b != b_next {
                if [v_b, b_next].iter().any(|v| [a_next, v_a].contains(v)) {
                    Vec::new()
                } else {
                    vec![source(lb, 0, v_b), source(lb, 1, b_next), source(la, 1, a_next), source(la, 0, v_a)]
                }
            } else if [a_next, v_a].contains(&v_b) {
                Vec::new()
            } else {
                vec![source(lb, 0, v_b), source(la, 1, a_next), source(la, 0, v_a)]
            };
            if !ring.is_empty() {
                let example = example.and_then(|f| self.face(f).example);
                match self.existing(&ring) {
                    Some(f) => {
                        let face = self.face_mut(f);
                        (face.tag, face.out) = (true, true);
                        if example.is_some() {
                            face.example = example;
                        }
                    }
                    None => {
                        self.add_face(ring, example, true);
                    }
                }
            }
            if closed && k + 1 == first.len() {
                break;
            }
        }
        if unequal {
            self.triangulate();
            for &v in &loops[a].verts {
                self.side[v] = false;
            }
            for &v in &loops[b].verts {
                self.side[v] = true;
            }
            self.beautify();
        }
    }

    /// `BM_edgeloop_calc_normal` (Newell).
    fn newell(&self, l: &Loop) -> F3 {
        let mut n = [0.0f32; 3];
        let mut prev = self.co[*l.verts.last().expect("a loop")];
        for &v in &l.verts {
            let c = self.co[v];
            n[0] += (prev[1] - c[1]) * (prev[2] + c[2]);
            n[1] += (prev[2] - c[2]) * (prev[0] + c[0]);
            n[2] += (prev[0] - c[0]) * (prev[1] + c[1]);
            prev = c;
        }
        if normalize(&mut n) < 1e-10 {
            n[2] = 1.0;
        }
        n
    }

    /// `BM_edgeloop_calc_normal_aligned`.
    fn aligned(&self, l: &Loop, along: F3) -> F3 {
        let mut n = [0.0f32; 3];
        let mut prev = self.co[*l.verts.last().expect("a loop")];
        for &v in &l.verts {
            let c = self.co[v];
            let d = sub(c, prev);
            let x = cross(d, cross(along, d));
            (0..3).for_each(|k| n[k] += x[k]);
            prev = c;
        }
        if normalize(&mut n) < 1e-10 {
            n[2] = 1.0;
        }
        n
    }

    /// `bm_bridge_best_rotation`: the start of `b` whose distances to `a` sum least.
    fn best_rotation(&self, a: &[usize], b: &[usize]) -> usize {
        let (mut best, mut at) = (f32::MAX, 0);
        for start in 0..b.len() {
            let mut sum = 0.0f32;
            for (i, &v) in a.iter().enumerate() {
                sum += length(self.co[v], self.co[b[(start + i) % b.len()]]);
                if sum >= best {
                    break;
                }
            }
            if sum < best {
                (best, at) = (sum, start);
            }
        }
        at
    }

    /// The `triangulate` operator over the tagged faces: a quad splits by `BM_face_triangulate`'s beauty rule,
    /// its first triangle a new face and its second taking the quad's slot after a swap.
    fn triangulate(&mut self) {
        let slots: Vec<usize> = (0..self.faces.len()).filter(|&s| self.faces[s].as_ref().is_some_and(|f| f.tag && f.ring.len() == 4)).collect();
        for slot in slots {
            let (ring, example) = (self.face(slot).ring.clone(), self.face(slot).example);
            let at = |k: usize| self.co[ring[k].0];
            let (first, second): ([usize; 3], [usize; 3]) = if quad_split_02([0, 1, 2, 3].map(at)) { ([0, 1, 2], [0, 2, 3]) } else { ([1, 2, 3], [1, 3, 0]) };
            let (t0, t1) = (first.map(|k| ring[k]), second.map(|k| ring[k]));
            self.add_face(t0.to_vec(), example, true);
            let spare = self.add_face(t1.to_vec(), example, true);
            // `bmesh_face_swap_data(f, spare)` then killing `spare`: the quad's slot holds the second triangle.
            self.unlink(slot);
            self.faces[slot] = self.faces[spare].take();
            self.unlink_swapped(spare, slot);
            self.free.push(spare);
        }
    }

    /// The edges `spare` linked now belong to `slot`, which took its ring.
    fn unlink_swapped(&mut self, spare: usize, slot: usize) {
        let ring: Vec<Corner> = self.face(slot).ring.clone();
        for k in 0..ring.len() {
            let faces = self.radial.get_mut(&key(ring[k].0, ring[(k + 1) % ring.len()].0)).expect("a linked edge");
            for f in faces.iter_mut().filter(|f| **f == spare) {
                *f = slot;
            }
            for f in self.at_vert[ring[k].0].iter_mut().filter(|f| **f == spare) {
                *f = slot;
            }
        }
    }

    /// `BM_mesh_beautify_fill` over the edges between the tagged triangles, rotating by angle beauty where the
    /// new diagonal joins the two loops' vertices.
    fn beautify(&mut self) {
        let marked = |s: &Self, a: usize, b: usize| match *s.faces_of(a, b) {
            [f, g] => [f, g].iter().all(|&x| s.face(x).tag && s.face(x).ring.len() == 3),
            _ => false,
        };
        let mut array: Vec<Key> = self.edges.iter().copied().filter(|e| self.alive.contains(e) && marked(self, e.0, e.1) && self.opposite(*e).is_some()).collect();
        let mut position: HashMap<Key, usize> = array.iter().enumerate().map(|(i, &e)| (e, i)).collect();
        let mut seen: Vec<HashSet<(Key, Key)>> = vec![HashSet::new(); array.len()];
        let mut heap = Heap::default();
        let mut owner: Vec<usize> = Vec::new();
        let mut table: Vec<Option<usize>> = vec![None; array.len()];
        for (i, &e) in array.iter().enumerate() {
            table[i] = self.enqueue(&mut heap, &mut owner, i, e);
        }
        while let Some(node) = heap.pop_min() {
            let i = owner[node];
            table[i] = None;
            let e = array[i];
            let Some((p, q, a, b)) = self.rotation(e) else { continue };
            if self.pair_edge(a, b) {
                continue;
            }
            let [fa, fb] = [self.faces_of(e.0, e.1)[0], self.faces_of(e.0, e.1)[1]];
            self.rotate(e, [fa, fb], [p, q, a, b]);
            let fresh = key(a, b);
            position.remove(&e);
            position.insert(fresh, i);
            array[i] = fresh;
            seen[i].insert((key(a, b), key(p, q)));
            for neighbour in [key(p, a), key(a, q), key(p, b), key(b, q)] {
                let Some(&j) = position.get(&neighbour) else { continue };
                if let Some(old) = table[j].take() {
                    heap.remove(old);
                }
                let alternate = self.opposite(neighbour).map(|(x, y)| (key(x, y), neighbour));
                if alternate.is_some_and(|s| seen[j].contains(&s)) {
                    continue;
                }
                table[j] = self.enqueue(&mut heap, &mut owner, j, neighbour);
            }
            for f in [fa, fb] {
                self.faces[f].as_mut().expect("a live face").out = true;
            }
        }
    }

    /// The vertices opposite edge `e` in its two triangles, when it has exactly two and they differ.
    fn opposite(&self, e: Key) -> Option<(usize, usize)> {
        let [f, g] = *self.faces_of(e.0, e.1) else { return None };
        let third = |f: usize| self.face(f).ring.iter().map(|c| c.0).find(|&v| v != e.0 && v != e.1);
        let (x, y) = (third(f)?, third(g)?);
        (x != y).then_some((x, y))
    }

    /// `(p, q, a, b)`: the edge `p q` between triangles whose opposite vertices are `a` (first face's) and `b`.
    fn rotation(&self, e: Key) -> Option<(usize, usize, usize, usize)> {
        let (a, b) = self.opposite(e)?;
        let f = self.faces_of(e.0, e.1)[0];
        let ring = &self.face(f).ring;
        let k = ring.iter().position(|c| c.0 == a)?;
        // The first face reads `a, p, q` in ring order, the other `b, q, p`.
        let (p, q) = (ring[(k + 1) % 3].0, ring[(k + 2) % 3].0);
        Some((p, q, a, b))
    }

    /// The cost of rotating `e` (`bm_edge_calc_rotate_beauty` by angle with the vertex-side restriction), queued when negative.
    fn enqueue(&self, heap: &mut Heap, owner: &mut Vec<usize>, i: usize, e: Key) -> Option<usize> {
        let (p, q, a, b) = self.rotation(e)?;
        if self.side[a] == self.side[b] || a == b {
            return None;
        }
        let cost = rotate_angle(self.co[a], self.co[p], self.co[b], self.co[q]);
        (cost < 0.0).then(|| {
            let node = heap.insert(cost);
            owner.resize(node + 1, 0);
            owner[node] = i;
            node
        })
    }

    /// `BM_edge_rotate`: faces `[fa, fb]` hold `a p q` and `b q p`; they become `a p b` and `a b q`.
    fn rotate(&mut self, _: Key, [fa, fb]: [usize; 2], [p, _, a, b]: [usize; 4]) {
        let first = &self.face(fa).ring;
        let corner_a = *first.iter().find(|c| c.0 == a).expect("a corner");
        let corner_q = *first.iter().find(|c| c.0 != a && c.0 != p).expect("a corner");
        let second = &self.face(fb).ring;
        let corner_p = *second.iter().find(|c| c.0 == p).expect("a corner");
        let corner_b = *second.iter().find(|c| c.0 == b).expect("a corner");
        self.unlink(fa);
        self.unlink(fb);
        self.alive.remove(&key(p, corner_q.0));
        self.face_mut(fa).ring = vec![corner_a, corner_p, corner_b];
        self.face_mut(fb).ring = vec![corner_a, corner_b, corner_q];
        for f in [fa, fb] {
            let ring = self.face(f).ring.clone();
            self.link(f, &ring);
        }
    }

    fn face_mut(&mut self, slot: usize) -> &mut Face {
        self.faces[slot].as_mut().expect("a live face")
    }
}

/// `BM_edgeloop_expand` (without splitting): `verts` repeated to `target` entries, every vertex doubled while
/// that stays under the target, then evenly spaced vertices once more.
fn expand(verts: &[usize], target: usize) -> Vec<usize> {
    let mut out = verts.to_vec();
    while out.len() * 2 < target {
        out = out.into_iter().flat_map(|v| [v, v]).collect();
    }
    let (src, dst) = (out.len() as i64, (target - out.len()) as i64);
    if dst > 0 {
        let (src2, dst2) = (src * 2, dst * 2);
        let (mut error, mut i) = (dst2 - src, 0);
        let mut extra = Vec::new();
        loop {
            let delta = error.div_euclid(dst2);
            i -= delta;
            if i >= src {
                break;
            }
            extra.push(i as usize);
            error -= delta * dst2 + src2;
        }
        let mut doubled = Vec::with_capacity(target);
        for (k, &v) in out.iter().enumerate() {
            doubled.push(v);
            if extra.contains(&k) {
                doubled.push(v);
            }
        }
        out = doubled;
    }
    out
}

/// The edge loops of `mask` as `BM_mesh_edgeloops_find` walks them, over `mesh`'s edges in index order.
fn find_loops(mesh: &IndexedMesh, mask: &[bool]) -> Vec<(Vec<usize>, bool)> {
    let mut disk: Vec<Vec<usize>> = vec![Vec::new(); mesh.positions.len()];
    for (e, &[a, b]) in mesh.edges.iter().enumerate() {
        disk[a].push(e);
        disk[b].push(e);
    }
    let mut tag_edge = mask.to_vec();
    let mut tag_vert = vec![false; mesh.positions.len()];
    for &[a, b] in mesh.edges.iter().zip(mask).filter(|&(_, &m)| m).map(|(e, _)| e) {
        tag_vert[a] = true;
        tag_vert[b] = true;
    }
    let mut loops = Vec::new();
    for start in (0..mesh.edges.len()).filter(|&e| mask[e]) {
        if !tag_edge[start] {
            continue;
        }
        let [v1, v2] = mesh.edges[start];
        let mut list: std::collections::VecDeque<usize> = Default::default();
        let mut closed = false;
        let mut walk = |from: usize, mut v: usize, head: bool, list: &mut std::collections::VecDeque<usize>| -> bool {
            if !tag_vert[v] {
                return true;
            }
            let (first, mut prev) = (v, from);
            loop {
                if head { list.push_front(v) } else { list.push_back(v) }
                tag_vert[v] = false;
                let next: Vec<usize> = disk[v].iter().copied().filter(|&e| tag_edge[e] && mesh.edges[e].iter().find(|&&w| w != v).copied().unwrap_or(v) != prev).collect();
                match next.as_slice() {
                    [] => return true,
                    [e] => {
                        tag_edge[*e] = false;
                        let w = if mesh.edges[*e][0] == v { mesh.edges[*e][1] } else { mesh.edges[*e][0] };
                        if w == first {
                            closed = true;
                            return true;
                        }
                        (prev, v) = (v, w);
                    }
                    _ => return false,
                }
            }
        };
        if walk(v1, v2, true, &mut list) && walk(v2, v1, false, &mut list) && list.len() > 1 {
            loops.push((list.into_iter().collect(), closed));
        }
    }
    loops
}

/// `bmo_bridge_loops_exec` for `SINGLE` over the selected edges `mask`: the new faces, selected, with the
/// rest of the mesh as it was; fewer than two loops cancel, as Blender's operator does, and keep the mesh.
/// Selected faces (Blender deletes them first), merge, twist and cuts are refused.
pub fn bridge_edge_loops(mesh: &IndexedMesh, mask: &[bool]) -> Result<Sourced, String> {
    mesh.validate()?;
    check(mask, mesh.edges.len(), "bridge_edge_loops")?;
    if mesh.select[2].iter().any(|&s| s) {
        return Err("unsupported: bridge_edge_loops: selected faces".into());
    }
    if !mask.iter().any(|&m| m) {
        return Ok(Sourced::identity(mesh));
    }
    let found = find_loops(mesh, mask);
    if found.len() < 2 {
        return Ok(Sourced::identity(mesh));
    }
    let mut bridge = Bridge::new(mesh);
    let mut loops: Vec<Loop> = found.into_iter().map(|(verts, closed)| Loop { verts, closed, centre: [0.0; 3], normal: [0.0; 3] }).collect();
    for l in &mut loops {
        l.centre = centre(&bridge.co, &l.verts);
    }
    if loops.len() > 2 {
        loops = order(loops);
    }
    for i in 0..loops.len() - 1 {
        bridge.pair(&mut loops, i, i + 1);
    }
    let mut out = Sourced::start(mesh);
    let mut chosen = Vec::new();
    for f in bridge.faces.iter().flatten() {
        let row = |c: Option<usize>| -> Row { c.map(|c| (c, 1.0)).into_iter().collect() };
        let corners: Vec<(usize, Row)> = f.ring.iter().map(|&(v, c)| (v, row(c))).collect();
        let face: Vec<(usize, f64)> = f.example.map(|e| (e, 1.0)).into_iter().collect();
        out.face(&face, &corners);
        chosen.push(f.out);
    }
    out.select_faces(chosen);
    Ok(out)
}

/// `BM_edgeloop_calc_center`: the mean of the loop's vertices weighted by their two edge lengths.
fn centre(co: &[F3], verts: &[usize]) -> F3 {
    let n = verts.len();
    let (mut sum, mut total) = ([0.0f32; 3], 0.0f32);
    let mut previous = length(co[verts[n - 2]], co[verts[n - 1]]);
    for k in 0..n {
        let curr = co[verts[(k + n - 1) % n]];
        let current = length(curr, co[verts[k]]);
        let weight = current + previous;
        (0..3).for_each(|a| sum[a] += curr[a] * weight);
        total += weight;
        previous = current;
    }
    if total != 0.0 {
        sum = sum.map(|x| x * (1.0 / total));
    }
    sum
}

/// `BM_mesh_edgeloops_calc_order` without normals: the loop furthest from the centres' mean first, then each
/// time the nearest to the last.
fn order(mut loops: Vec<Loop>) -> Vec<Loop> {
    let n = loops.len() as f32;
    let mut mean = [0.0f32; 3];
    for l in &loops {
        (0..3).for_each(|a| mean[a] += l.centre[a]);
    }
    mean = mean.map(|x| x * (1.0 / n));
    let squared = |a: F3, b: F3| {
        let d = sub(a, b);
        dot(d, d)
    };
    let mut best = 0;
    let mut best_len = -1.0f32;
    for (i, l) in loops.iter().enumerate() {
        let d = squared(mean, l.centre);
        if d > best_len {
            (best, best_len) = (i, d);
        }
    }
    let mut ordered = vec![loops.remove(best)];
    while !loops.is_empty() {
        let last = ordered.last().expect("a loop").centre;
        let mut best = 0;
        let mut best_len = f32::MAX;
        for (i, l) in loops.iter().enumerate() {
            let d = squared(last, l.centre);
            if d < best_len {
                (best, best_len) = (i, d);
            }
        }
        ordered.push(loops.remove(best));
    }
    ordered
}
