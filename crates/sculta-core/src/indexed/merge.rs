//! Merges: limited and vertex dissolve, welding by distance and filling a selected loop.

use super::{check, IndexedMesh, Row, Sourced};
use crate::math::Vec3;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

type Ring = Vec<(usize, Row)>;

fn key(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

/// Faces of `mesh` as `(source face, ring)` with copied corners.
fn rings(mesh: &IndexedMesh) -> Vec<(usize, Ring)> {
    mesh.faces().into_iter().enumerate().map(|(f, range)| (f, range.map(|c| (mesh.corner_verts[c], smallvec::smallvec![(c, 1.0)])).collect())).collect()
}

/// Join each union-find group of faces into one face along its outline; a group whose outline is
/// not one simple loop stays as it was. The joined face takes its first face's sources.
fn join(faces: Vec<(usize, Ring)>, root: &mut [usize]) -> Vec<(usize, Ring)> {
    let mut groups: BTreeMap<usize, Vec<(usize, Ring)>> = BTreeMap::new();
    for (i, face) in faces.into_iter().enumerate() {
        groups.entry(super::components::find(root, i)).or_default().push(face);
    }
    let mut joined = Vec::new();
    for (_, group) in groups {
        let halves: Vec<(usize, usize, &Row)> = group
            .iter()
            .flat_map(|(_, ring)| (0..ring.len()).map(move |k| (ring[k].0, ring[(k + 1) % ring.len()].0, &ring[k].1)))
            .collect();
        let inside: std::collections::HashSet<(usize, usize)> = halves.iter().map(|&(a, b, _)| (a, b)).collect();
        let outline: Vec<_> = halves.iter().filter(|&&(a, b, _)| !inside.contains(&(b, a))).collect();
        let next: HashMap<usize, (usize, &Row)> = outline.iter().map(|&&(a, b, row)| (a, (b, row))).collect();
        let mut ring = Vec::new();
        if group.len() > 1 && next.len() == outline.len() && !outline.is_empty() {
            let mut v = outline[0].0;
            while ring.len() <= outline.len() {
                let (b, row) = next[&v];
                ring.push((v, row.clone()));
                v = b;
                if v == outline[0].0 {
                    break;
                }
            }
        }
        if ring.len() == outline.len() && ring.len() >= 3 {
            joined.push((group[0].0, ring));
        } else {
            joined.extend(group);
        }
    }
    joined.sort_by_key(|(f, _)| *f);
    joined
}

/// Collapse each candidate vertex left between exactly two edges into one edge, as Blender's
/// `BM_vert_collapse_edge` does: the vertex's first disk edge dies and its second edge stretches to
/// the far vertex. With `limit` (Limited Dissolve) vertices go in `BLI_heap` order of Blender's
/// single-precision bend cost while it stays under the limit, refusing a collapse that would flip or
/// swallow a corner; without it (Dissolve Vertices) they go in index order. A face left with two
/// corners is emptied (callers drop it) and an existing edge between the two far vertices merges
/// into the stretched one. Edges are kept only where faces still use them or the input had them
/// loose; returns the loose edges left.
fn collapse(mesh: &IndexedMesh, faces: &mut [(usize, Ring)], rank: &[usize], edge_rows: &mut HashMap<(usize, usize), Row>, candidate: &[bool], limit: Option<f64>, sharp: &HashSet<(usize, usize)>) -> BTreeSet<(usize, usize)> {
    let n = mesh.positions.len();
    let loops = |ring: &Ring| (0..ring.len()).map(|k| (ring[k].0, ring[(k + 1) % ring.len()].0)).collect::<Vec<_>>();
    let mut faces_of = vec![Vec::new(); n];
    let mut on_face = std::collections::HashSet::new();
    for (i, (_, ring)) in faces.iter().enumerate() {
        for (v, w) in loops(ring) {
            faces_of[v].push(i);
            on_face.insert(key(v, w));
        }
    }
    // Edges keep Blender's `(v1, v2)` order; each vertex lists its edges in disk order (input
    // edges by index, a stretched edge appended at its new end).
    let mut ends = mesh.edges.clone();
    let mut disk = vec![Vec::new(); n];
    let mut wires = BTreeSet::new();
    for (e, (&[a, b], users)) in mesh.edges.iter().zip(mesh.edge_corners()).enumerate() {
        if users.is_empty() {
            wires.insert(key(a, b));
        }
        if users.is_empty() || on_face.contains(&key(a, b)) {
            disk[a].push(e);
            disk[b].push(e);
        }
    }
    let mut normals: Vec<[f32; 3]> = faces.iter().map(|(_, ring)| face_normal(mesh, ring)).collect();
    let p32 = |v: usize| {
        let q = mesh.p(v);
        [q.x as f32, q.y as f32, q.z as f32]
    };
    let other = |[a, b]: [usize; 2], v: usize| if a == v { b } else { a };
    // Faces using edge `[a, b]` with the first corner of each on it, in radial order: the newest
    // face (Blender's `e->l`) first, then the rest oldest first.
    let radial = |[a, b]: [usize; 2], faces: &[(usize, Ring)], faces_of: &[Vec<usize>]| -> Vec<(usize, usize)> {
        let mut users: Vec<(usize, usize)> = Vec::new();
        for &f in &faces_of[a] {
            let ring = &faces[f].1;
            users.extend((0..ring.len()).filter(|&k| key(ring[k].0, ring[(k + 1) % ring.len()].0) == key(a, b)).map(|k| (f, k)));
        }
        users.dedup();
        users.sort_by_key(|&(f, _)| rank[f]);
        let turn = users.len().min(1);
        users.rotate_right(turn);
        users
    };
    // Blender's `bm_vert_edge_face_angle`: the bend between the two edges, scaled by the fold
    // across the first edge's faces unless the vertex touches a delimiting manifold edge: a flipped one,
    // or a sharp one under the SHARP delimit.
    let cost = |v: usize, disk: &[Vec<usize>], ends: &[[usize; 2]], faces: &[(usize, Ring)], faces_of: &[Vec<usize>], normals: &[[f32; 3]]| -> f32 {
        let unit = 90.0f32 * (std::f64::consts::PI / 180.0) as f32;
        let angle = match disk[v][..] {
            [e1, e2] => {
                let (a, b) = (unit_vector(sub(p32(v), p32(other(ends[e1], v)))), unit_vector(sub(p32(v), p32(other(ends[e2], v)))));
                std::f32::consts::PI - normalized_angle(a, b)
            }
            _ => unit,
        };
        let corner = |(f, k): (usize, usize)| faces[f].1[k].0;
        let delimits = disk[v].iter().any(|&e| matches!(radial(ends[e], faces, faces_of)[..], [l, m] if corner(l) == corner(m) || sharp.contains(&key(ends[e][0], ends[e][1]))));
        match radial(ends[disk[v][0]], faces, faces_of)[..] {
            [(f, _), (g, _)] if !delimits => ((angle * (1.0 / unit)) * (normalized_angle(normals[f], normals[g]) * (1.0 / unit))) * unit,
            _ => angle,
        }
    };
    let input: Vec<usize> = (0..n).filter(|&v| candidate[v] && !disk[v].is_empty()).collect();
    let mut node_of = vec![usize::MAX; n];
    for (i, &v) in input.iter().enumerate() {
        node_of[v] = i;
    }
    let limit = limit.map(|l| l as f32);
    let mut heap = Heap::new(input.iter().map(|&v| if limit.is_some() { cost(v, &disk, &ends, faces, &faces_of, &normals) } else { v as f32 }).collect());
    while let Some((node, _)) = heap.top().filter(|&(_, value)| value < limit.unwrap_or(f32::MAX)) {
        let v = input[node];
        let [e_kill, e_old] = disk[v][..] else {
            heap.update(node, f32::MAX);
            continue;
        };
        let (target, far) = (other(ends[e_kill], v), other(ends[e_old], v));
        let (old_key, stretched) = (key(ends[e_old][0], ends[e_old][1]), key(target, far));
        let wire = wires.contains(&key(v, target)) || wires.contains(&old_key);
        let (a, b) = (unit_vector(sub(p32(target), p32(v))), unit_vector(sub(p32(far), p32(v))));
        let straight = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).abs() >= 1.0 - f32::EPSILON;
        let refused = target == far || (limit.is_some() && !wire && !straight && faces_of[v].iter().any(|&i| faces[i].1.len() > 3 && degenerate(mesh, &faces[i].1, normals[i], v, &disk)));
        if refused {
            heap.update(node, f32::MAX);
            continue;
        }
        for i in faces_of[v].clone() {
            let ring = &mut faces[i].1;
            let at = ring.iter().position(|c| c.0 == v).unwrap();
            if ring[(at + 1) % ring.len()].0 == target {
                ring.remove(at);
            } else {
                let before = (at + ring.len() - 1) % ring.len();
                ring[at] = ring[before].clone();
                ring.remove(before);
            }
            if ring.len() < 3 {
                for &(u, _) in ring.iter() {
                    faces_of[u].retain(|&g| g != i);
                }
                ring.clear();
            } else {
                normals[i] = face_normal(mesh, ring);
            }
        }
        let row = edge_rows.get(&old_key).cloned().unwrap_or_default();
        edge_rows.insert(stretched, row);
        if wires.remove(&key(v, target)) & wires.remove(&old_key) {
            wires.insert(stretched);
        }
        if let Some(splice) = disk[target].iter().copied().find(|&e| other(ends[e], target) == far) {
            disk[target].retain(|&e| e != splice);
            disk[far].retain(|&e| e != splice);
        }
        disk[target].retain(|&e| e != e_kill);
        disk[target].push(e_old);
        ends[e_old] = ends[e_old].map(|u| if u == v { target } else { u });
        disk[v].clear();
        faces_of[v].clear();
        heap.remove(node);
        if limit.is_none() {
            continue;
        }
        for u in ends[e_old] {
            if node_of[u] != usize::MAX && heap.contains(node_of[u]) {
                heap.update(node_of[u], cost(u, &disk, &ends, faces, &faces_of, &normals));
            }
        }
        for (f, k) in radial(ends[e_old], faces, &faces_of) {
            let len = faces[f].1.len();
            for step in 2..len {
                let j = node_of[faces[f].1[(k + step) % len].0];
                if j != usize::MAX && heap.contains(j) && heap.value[j] == f32::MAX {
                    let u = input[j];
                    heap.update(j, cost(u, &disk, &ends, faces, &faces_of, &normals));
                }
            }
        }
    }
    wires
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Blender's `normalize_v3` in single precision.
fn unit_vector(n: [f32; 3]) -> [f32; 3] {
    let d = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if d > 1.0e-35 {
        let s = 1.0 / d.sqrt();
        [n[0] * s, n[1] * s, n[2] * s]
    } else {
        [0.0; 3]
    }
}

/// Blender's `angle_normalized_v3v3`: the angle between unit vectors through their chord.
fn normalized_angle(a: [f32; 3], b: [f32; 3]) -> f32 {
    let chord = |b: [f32; 3]| {
        let d = sub(a, b);
        2.0 * ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / 2.0).clamp(-1.0, 1.0).asin()
    };
    if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] >= 0.0 {
        chord(b)
    } else {
        std::f32::consts::PI - chord([-b[0], -b[1], -b[2]])
    }
}

/// Blender's `bm_loop_collapse_is_degenerate` in single precision: dropping `v` from `ring`
/// (projected by `axis_dominant_v3_to_m3` of the face normal) flips the corner before or after it,
/// or leaves another of the ring's vertices inside the ear.
fn degenerate(mesh: &IndexedMesh, ring: &Ring, normal: [f32; 3], v: usize, disk: &[Vec<usize>]) -> bool {
    let n = ring.len();
    let at = |k: usize| ring[k % n].0;
    let k = ring.iter().position(|c| c.0 == v).unwrap_or(0) + n;
    let f = normal[0] * normal[0] + normal[1] * normal[1];
    let (b0, b1) = if f > f32::EPSILON {
        let d = 1.0 / f.sqrt();
        let b0 = [normal[1] * d, -normal[0] * d, 0.0];
        (b0, [-normal[2] * b0[1], normal[2] * b0[0], normal[0] * b0[1] - normal[1] * b0[0]])
    } else {
        ([if normal[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0], [0.0, 1.0, 0.0])
    };
    let center = mesh.p(v);
    let flat = |u: usize| {
        let q = mesh.p(u);
        let d = sub([q.x as f32, q.y as f32, q.z as f32], [center.x as f32, center.y as f32, center.z as f32]);
        [b0[0] * d[0] + b0[1] * d[1] + b0[2] * d[2], b1[0] * d[0] + b1[1] * d[1] + b1[2] * d[2]]
    };
    let cross = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (a[0] - b[0]) * (b[1] - c[1]) + (a[1] - b[1]) * (c[0] - b[0]);
    let sign = |x: f32| (x > 0.0) as i8 - (x < 0.0) as i8;
    let side = |l1: [f32; 2], l2: [f32; 2], p: [f32; 2]| (l1[0] - p[0]) * (l2[1] - p[1]) - (l2[0] - p[0]) * (l1[1] - p[1]);
    let (prev, next) = (at(k - 1), at(k + 1));
    let mut tri = [flat(prev), [0.0, 0.0], flat(next)];
    if disk[prev].len() != 2 {
        let adjacent = flat(at(k - 2));
        if sign(cross(adjacent, tri[0], tri[1])) != sign(cross(adjacent, tri[0], tri[2])) {
            return true;
        }
    }
    if disk[next].len() != 2 {
        let adjacent = flat(at(k + 2));
        if sign(cross(adjacent, tri[2], tri[1])) != sign(cross(adjacent, tri[2], tri[0])) {
            return true;
        }
    }
    if cross(tri[0], tri[1], tri[2]) < 0.0 {
        tri.swap(1, 2);
    }
    (k + 2..k + n - 1).map(|i| flat(at(i))).any(|p| side(tri[0], tri[1], p) >= 0.0 && side(tri[1], tri[2], p) >= 0.0 && side(tri[2], tri[0], p) >= 0.0)
}

/// The result over `mesh`'s vertices: original edges still on a face or loose, the faces, and
/// only the vertices something still uses (or that nothing used before).
fn emit(mesh: &IndexedMesh, faces: &[(usize, Ring)], edge_rows: &HashMap<(usize, usize), Row>, wires: &BTreeSet<(usize, usize)>) -> Sourced {
    let mut out = Sourced::default();
    for v in 0..mesh.positions.len() {
        out.vertex(mesh.p(v), &[(v, 1.0)]);
    }
    let mut on_face = std::collections::HashSet::new();
    for (_, ring) in faces {
        for k in 0..ring.len() {
            on_face.insert(key(ring[k].0, ring[(k + 1) % ring.len()].0));
        }
    }
    for (e, &[a, b]) in mesh.edges.iter().enumerate() {
        if wires.contains(&key(a, b)) || on_face.contains(&key(a, b)) {
            out.edge(a, b, &[(e, 1.0)]);
        }
    }
    for &(a, b) in wires {
        out.edge(a, b, edge_rows.get(&key(a, b)).map_or(&[][..], |r| &r[..]));
    }
    for (_, ring) in faces {
        for k in 0..ring.len() {
            let (a, b) = (ring[k].0, ring[(k + 1) % ring.len()].0);
            out.edge(a, b, edge_rows.get(&key(a, b)).map_or(&[][..], |r| &r[..]));
        }
    }
    for (f, ring) in faces {
        out.face(&[(*f, 1.0)], ring);
    }
    let (mut used, mut had_edges) = (vec![false; mesh.positions.len()], vec![false; mesh.positions.len()]);
    for &[a, b] in &out.mesh.edges {
        (used[a], used[b]) = (true, true);
    }
    for &[a, b] in &mesh.edges {
        (had_edges[a], had_edges[b]) = (true, true);
    }
    let verts: Vec<bool> = (0..used.len()).map(|v| used[v] || !had_edges[v]).collect();
    out.retain(&verts, &vec![true; out.mesh.edges.len()], &vec![true; out.mesh.face_sizes.len()])
}

fn original_edge_rows(mesh: &IndexedMesh) -> HashMap<(usize, usize), Row> {
    mesh.edges.iter().enumerate().map(|(e, &[a, b])| (key(a, b), smallvec::smallvec![(e, 1.0)])).collect()
}

/// Blender's `BLI_heap`: a binary min-heap over nodes `0..n` whose ties break exactly as Blender's
/// do, so greedy passes driven by it visit equal costs in Blender's order.
struct Heap {
    tree: Vec<usize>,
    value: Vec<f32>,
    slot: Vec<usize>,
}

impl Heap {
    fn new(values: Vec<f32>) -> Self {
        let mut heap = Heap { tree: Vec::with_capacity(values.len()), slot: vec![usize::MAX; values.len()], value: values };
        for node in 0..heap.value.len() {
            heap.slot[node] = node;
            heap.tree.push(node);
            heap.up(node);
        }
        heap
    }
    fn swap(&mut self, i: usize, j: usize) {
        self.tree.swap(i, j);
        self.slot[self.tree[i]] = i;
        self.slot[self.tree[j]] = j;
    }
    fn up(&mut self, mut i: usize) {
        while i > 0 {
            let p = (i - 1) / 2;
            if self.value[self.tree[p]] < self.value[self.tree[i]] {
                break;
            }
            self.swap(p, i);
            i = p;
        }
    }
    fn down(&mut self, mut i: usize) {
        loop {
            let mut smallest = i;
            for child in [2 * i + 1, 2 * i + 2] {
                if child < self.tree.len() && self.value[self.tree[child]] < self.value[self.tree[smallest]] {
                    smallest = child;
                }
            }
            if smallest == i {
                break;
            }
            self.swap(i, smallest);
            i = smallest;
        }
    }
    fn top(&self) -> Option<(usize, f32)> {
        self.tree.first().map(|&n| (n, self.value[n]))
    }
    fn contains(&self, node: usize) -> bool {
        self.slot[node] != usize::MAX
    }
    fn remove(&mut self, node: usize) {
        let mut i = self.slot[node];
        while i > 0 {
            self.swap((i - 1) / 2, i);
            i = (i - 1) / 2;
        }
        let last = self.tree.len() - 1;
        self.swap(0, last);
        self.tree.pop();
        self.slot[node] = usize::MAX;
        if !self.tree.is_empty() {
            self.down(0);
        }
    }
    fn update(&mut self, node: usize, value: f32) {
        let old = std::mem::replace(&mut self.value[node], value);
        if value < old {
            self.up(self.slot[node]);
        } else if value > old {
            self.down(self.slot[node]);
        }
    }
}

/// Blender's `BM_face_calc_normal` in single precision, starting at the ring's first corner.
fn face_normal(mesh: &IndexedMesh, ring: &Ring) -> [f32; 3] {
    let p = |k: usize| {
        let q = mesh.p(ring[k % ring.len()].0);
        [q.x as f32, q.y as f32, q.z as f32]
    };
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let n = match ring.len() {
        3 => cross(sub(p(0), p(1)), sub(p(1), p(2))),
        4 => cross(sub(p(0), p(2)), sub(p(1), p(3))),
        len => (0..len).fold([0.0f32; 3], |n, k| {
            let (a, b) = (p(k + len - 1), p(k));
            [n[0] + (a[1] - b[1]) * (a[2] + b[2]), n[1] + (a[2] - b[2]) * (a[0] + b[0]), n[2] + (a[0] - b[0]) * (a[1] + b[1])]
        }),
    };
    let d = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if d > 1.0e-35 {
        let s = 1.0 / d.sqrt();
        [n[0] * s, n[1] * s, n[2] * s]
    } else {
        [0.0; 3]
    }
}

/// Blender's Limited Dissolve (`BM_mesh_decimate_dissolve_ex`, NORMAL delimit, and SHARP when `delimit_sharp`: an
/// edge marked `sharp_edge` neither dissolves nor lets a vertex on it bend its cost) over the selected
/// edges: face pairs across the flattest contiguous edges join greedily in `BLI_heap` order (a join
/// whose outline is not one simple loop is refused), then the selected vertices left between two
/// nearly straight edges collapse. Joined faces take Blender's face-pool slots and are selected.
pub fn dissolve_limited(mesh: &IndexedMesh, edge_mask: Option<&[bool]>, angle_limit: f64, delimit_sharp: bool) -> Result<Sourced, String> {
    mesh.validate()?;
    let angle_limit = angle_limit.min(std::f64::consts::FRAC_PI_2);
    let selected = edge_mask.map_or_else(|| vec![true; mesh.edges.len()], <[bool]>::to_vec);
    check(&selected, mesh.edges.len(), "dissolve")?;
    let mut slots: Vec<Option<(usize, Ring)>> = rings(mesh).into_iter().map(Some).collect();
    // Each slot's edge from every corner to the next.
    let mut slot_edges: Vec<Vec<usize>> = mesh.faces().into_iter().map(|range| mesh.corner_edges[range].to_vec()).collect();
    let mut normals: Vec<[f32; 3]> = slots.iter().flatten().map(|(_, ring)| face_normal(mesh, ring)).collect();
    // Creation order of each slot's face: input faces by index, joined faces after them.
    let mut rank: Vec<usize> = (0..slots.len()).collect();
    let mut created = slots.len();
    let mut free = Vec::new();
    // Each edge's radial cycle of `(face slot, loop vertex)` and its head, Blender's `e->l`.
    let mut radial: Vec<Vec<(usize, usize)>> = vec![Vec::new(); mesh.edges.len()];
    let mut head = vec![usize::MAX; mesh.edges.len()];
    let append = |radial: &mut [Vec<(usize, usize)>], head: &mut [usize], e: usize, f: usize, v: usize| {
        let at = radial[e].iter().position(|l| l.0 == head[e]).map_or(0, |i| i + 1);
        radial[e].insert(at, (f, v));
        head[e] = f;
    };
    for (f, slot) in slots.iter().enumerate() {
        for (corner, &e) in slot.as_ref().unwrap().1.iter().zip(&slot_edges[f]) {
            append(&mut radial, &mut head, e, f, corner.0);
        }
    }
    let sharp_edges: Vec<bool> = match mesh.attributes.iter().find(|a| delimit_sharp && a.name == "sharp_edge" && a.domain == "EDGE").map(|a| &a.values) {
        Some(super::Values::Bool(v)) => v.clone(),
        _ => vec![false; mesh.edges.len()],
    };
    let cost = |e: usize, radial: &[Vec<(usize, usize)>], normals: &[[f32; 3]]| -> f32 {
        let [(f, v), (g, w)] = radial[e][..] else { return f32::MAX };
        if sharp_edges[e] {
            return f32::MAX;
        }
        let (a, b) = (normals[f], normals[g]);
        if v == w {
            return f32::MAX;
        }
        -(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
    };
    let input: Vec<usize> = (0..mesh.edges.len()).filter(|&e| selected[e]).collect();
    let mut node_of = vec![usize::MAX; mesh.edges.len()];
    for (i, &e) in input.iter().enumerate() {
        node_of[e] = i;
    }
    let mut heap = Heap::new(input.iter().map(|&e| cost(e, &radial, &normals)).collect());
    let limit = -(angle_limit as f32).cos();
    // The boundary corner starting at each vertex while a join is tried.
    let mut start_of = vec![usize::MAX; mesh.positions.len()];
    while let Some((node, _)) = heap.top().filter(|&(_, value)| value < limit) {
        let e = input[node];
        let [(f, _), (g, _)] = radial[e][..] else {
            heap.update(node, f32::MAX);
            continue;
        };
        let (a, b) = if head[e] == f { (f, g) } else { (g, f) };
        let pair = [a, b];
        // `(vertex, next vertex, slot, corner)` of each corner whose edge only one of the pair uses.
        let mut boundary: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut valid = a != b;
        for f in pair {
            let ring = &slots[f].as_ref().unwrap().1;
            for k in 0..ring.len() {
                match radial[slot_edges[f][k]].iter().filter(|l| pair.contains(&l.0)).count() {
                    1 => boundary.push((ring[k].0, ring[(k + 1) % ring.len()].0, f, k)),
                    2 => {}
                    _ => valid = false,
                }
            }
        }
        // Blender's `bm_edges_sort_winding`: the boundary must be one loop through distinct vertices.
        for (i, &(v, ..)) in boundary.iter().enumerate() {
            valid &= std::mem::replace(&mut start_of[v], i) == usize::MAX;
        }
        let (mut ring, mut edges, mut closed) = (Ring::new(), Vec::new(), false);
        let mut i = 0;
        while valid && !closed && i != usize::MAX && ring.len() < boundary.len() {
            let (v, w, f, k) = boundary[i];
            ring.push((v, slots[f].as_ref().unwrap().1[k].1.clone()));
            edges.push(slot_edges[f][k]);
            i = start_of[w];
            closed = i == 0;
        }
        for &(v, ..) in &boundary {
            start_of[v] = usize::MAX;
        }
        if !closed || ring.len() != boundary.len() {
            heap.update(node, f32::MAX);
            continue;
        }
        let id = free.pop().unwrap_or_else(|| {
            slots.push(None);
            slot_edges.push(Vec::new());
            normals.push([0.0; 3]);
            rank.push(0);
            slots.len() - 1
        });
        let source = slots[a].as_ref().unwrap().0;
        normals[id] = face_normal(mesh, &ring);
        rank[id] = created;
        created += 1;
        for (corner, &e) in ring.iter().zip(&edges) {
            append(&mut radial, &mut head, e, id, corner.0);
        }
        for f in pair {
            for (corner, &e) in slots[f].take().unwrap().1.iter().zip(&slot_edges[f]) {
                let i = radial[e].iter().position(|&(g, u)| g == f && u == corner.0).unwrap();
                radial[e].remove(i);
                if head[e] == f {
                    head[e] = radial[e].get(i % radial[e].len().max(1)).map_or(usize::MAX, |l| l.0);
                }
            }
            free.push(f);
        }
        heap.remove(node);
        for &e in &edges {
            let j = node_of[e];
            if j != usize::MAX && heap.contains(j) {
                heap.update(j, cost(e, &radial, &normals));
            }
        }
        slots[id] = Some((source, ring));
        slot_edges[id] = edges;
    }
    let (mut faces, rank): (Vec<(usize, Ring)>, Vec<usize>) = slots.into_iter().zip(rank).filter_map(|(slot, r)| slot.map(|s| (s, r))).unzip();
    let mut candidate = vec![false; mesh.positions.len()];
    for (&[a, b], _) in mesh.edges.iter().zip(&selected).filter(|(_, &s)| s) {
        candidate[a] = true;
        candidate[b] = true;
    }
    let mut edge_rows = original_edge_rows(mesh);
    let sharp: HashSet<(usize, usize)> = mesh.edges.iter().zip(&sharp_edges).filter(|(_, &s)| s).map(|(&[a, b], _)| key(a, b)).collect();
    let wires = collapse(mesh, &mut faces, &rank, &mut edge_rows, &candidate, Some(angle_limit), &sharp);
    let (faces, region): (Vec<(usize, Ring)>, Vec<bool>) = faces.into_iter().zip(rank).filter(|((_, ring), _)| !ring.is_empty()).map(|(face, r)| (face, r >= mesh.face_sizes.len())).unzip();
    let mut out = emit(mesh, &faces, &edge_rows, &wires);
    out.carry_and_select_faces(mesh, &region);
    Ok(out)
}

/// `mesh.dissolve_verts`: the faces around each selected vertex join into one, and a selected vertex
/// left between two edges dissolves into one edge.
pub fn dissolve_verts(mesh: &IndexedMesh, selected: &[bool]) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.positions.len(), "dissolve")?;
    let ranges = mesh.faces();
    let mut root: Vec<usize> = (0..ranges.len()).collect();
    let mut fan: Vec<Option<usize>> = vec![None; mesh.positions.len()];
    for (f, range) in ranges.iter().enumerate() {
        for v in range.clone().map(|c| mesh.corner_verts[c]).filter(|&v| selected[v]) {
            match fan[v] {
                Some(g) => {
                    let (rf, rg) = (super::components::find(&mut root, f), super::components::find(&mut root, g));
                    root[rf.max(rg)] = rf.min(rg);
                }
                None => fan[v] = Some(f),
            }
        }
    }
    let mut faces = join(rings(mesh), &mut root);
    let mut edge_rows = original_edge_rows(mesh);
    let rank: Vec<usize> = (0..faces.len()).collect();
    let wires = collapse(mesh, &mut faces, &rank, &mut edge_rows, selected, None, &HashSet::new());
    faces.retain(|(_, ring)| !ring.is_empty());
    let mut out = emit(mesh, &faces, &edge_rows, &wires);
    out.select_faces(vec![false; out.mesh.face_sizes.len()]);
    Ok(out)
}

/// The vertices joined to `v` by an edge, with the faces on each: faces of the ring list or wire edges.
fn edge_ends(faces: &[(usize, Ring)], faces_of: &[Vec<usize>], wires: &BTreeSet<(usize, usize)>, v: usize) -> Vec<(usize, usize)> {
    let mut ends: BTreeMap<usize, usize> = BTreeMap::new();
    for &f in &faces_of[v] {
        let ring = &faces[f].1;
        for k in (0..ring.len()).filter(|&k| ring[k].0 == v) {
            *ends.entry(ring[(k + 1) % ring.len()].0).or_default() += 1;
            *ends.entry(ring[(k + ring.len() - 1) % ring.len()].0).or_default() += 1;
        }
    }
    for &(a, b) in wires {
        if a == v || b == v {
            ends.entry(if a == v { b } else { a }).or_default();
        }
    }
    ends.into_iter().collect()
}

/// How `bm_vert_dissolve_fan_or_chain_test` sorts a vertex: its fan of faces or its chain of two edges.
#[derive(Clone, Copy, PartialEq)]
enum Dissolve {
    InteriorFan,
    InteriorChain,
    BoundaryFan,
    WireChain,
}

fn face_exists(faces: &[(usize, Ring)], cycle: &[usize]) -> bool {
    let mut want = cycle.to_vec();
    want.sort_unstable();
    faces.iter().any(|(_, ring)| {
        let mut have: Vec<usize> = ring.iter().map(|c| c.0).collect();
        have.sort_unstable();
        have == want
    })
}

/// The ears of a fan vertex: per face at `v` its `(face, previous, next)`.
fn ears(faces: &[(usize, Ring)], faces_of: &[Vec<usize>], v: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for &f in &faces_of[v] {
        let ring = &faces[f].1;
        for k in (0..ring.len()).filter(|&k| ring[k].0 == v) {
            out.push((f, ring[(k + ring.len() - 1) % ring.len()].0, ring[(k + 1) % ring.len()].0));
        }
    }
    out
}

/// The ring a fan's ears leave when `v` dissolves, in face order, and whether it closes.
fn ear_ring(ears: &[(usize, usize, usize)]) -> Option<Vec<usize>> {
    let prev_of: HashMap<usize, usize> = ears.iter().map(|&(_, p, n)| (n, p)).collect();
    let tails: Vec<usize> = ears.iter().map(|e| e.2).filter(|n| !ears.iter().any(|e| e.1 == *n)).collect();
    let start = *tails.first().unwrap_or(&ears.first()?.2);
    let (mut ring, mut x) = (vec![start], start);
    while let Some(&p) = prev_of.get(&x) {
        if p == start {
            break;
        }
        ring.push(p);
        x = p;
        if ring.len() > ears.len() + 1 {
            return None;
        }
    }
    Some(ring)
}

fn dissolve_test(faces: &[(usize, Ring)], faces_of: &[Vec<usize>], wires: &BTreeSet<(usize, usize)>, v: usize, duplicates: bool) -> Option<Dissolve> {
    let ends = edge_ends(faces, faces_of, wires, v);
    if ends.len() > 4 {
        return None;
    }
    let count = |kind: usize| ends.iter().filter(|&&(_, n)| n == kind).count();
    let (wire, boundary, manifold) = (count(0), count(1), count(2));
    if wire + boundary + manifold != ends.len() {
        return None;
    }
    let method = if (ends.len() == 4 || ends.len() == 3) && boundary == 0 && manifold == ends.len() {
        Dissolve::InteriorFan
    } else if ends.len() == 3 && boundary == 2 && manifold == 1 {
        Dissolve::BoundaryFan
    } else if ends.len() == 2 && wire == 2 {
        Dissolve::WireChain
    } else if ends.len() == 2 && manifold == 2 {
        Dissolve::InteriorChain
    } else {
        return None;
    };
    if !duplicates || matches!(method, Dissolve::WireChain | Dissolve::InteriorChain) {
        return Some(method);
    }
    let ears = ears(faces, faces_of, v);
    if method == Dissolve::BoundaryFan {
        let far: Vec<usize> = ends.iter().filter(|&&(_, n)| n == 1).map(|e| e.0).collect();
        let spans = |a: usize, b: usize| faces.iter().any(|(_, ring)| (0..ring.len()).any(|k| key(ring[k].0, ring[(k + 1) % ring.len()].0) == key(a, b)));
        if spans(far[0], far[1]) {
            return None;
        }
    }
    if method == Dissolve::InteriorFan {
        if let Some(ring) = ear_ring(&ears) {
            if ring.len() >= 3 && face_exists(&faces.iter().filter(|(_, r)| !r.is_empty()).cloned().collect::<Vec<_>>(), &ring) {
                return None;
            }
        }
    }
    let mut remainders: Vec<Vec<usize>> = Vec::new();
    for &(f, p, n) in &ears {
        let ring = &faces[f].1;
        if ring.len() > 3 {
            if face_exists(faces, &[p, v, n]) {
                return None;
            }
            let mut rest: Vec<usize> = ring.iter().map(|c| c.0).filter(|&u| u != v).collect();
            rest.sort_unstable();
            if remainders.contains(&rest) {
                return None;
            }
            remainders.push(rest);
        }
    }
    Some(method)
}

fn dissolve(faces: &mut [(usize, Ring)], faces_of: &mut [Vec<usize>], wires: &mut BTreeSet<(usize, usize)>, edge_rows: &mut HashMap<(usize, usize), Row>, v: usize) -> Vec<(usize, Ring)> {
    let method = match dissolve_test(faces, faces_of, wires, v, true) {
        Some(m) => m,
        None => return Vec::new(),
    };
    let ends: Vec<usize> = edge_ends(faces, faces_of, wires, v).into_iter().map(|e| e.0).collect();
    let mut added: Vec<(usize, Ring)> = Vec::new();
    if matches!(method, Dissolve::WireChain | Dissolve::InteriorChain) {
        let row = edge_rows.get(&key(v, ends[1])).cloned().unwrap_or_default();
        edge_rows.insert(key(ends[0], ends[1]), row);
        if method == Dissolve::WireChain {
            wires.remove(&key(v, ends[0]));
            wires.remove(&key(v, ends[1]));
            wires.insert(key(ends[0], ends[1]));
        }
        for f in faces_of[v].clone() {
            faces[f].1.retain(|c| c.0 != v);
            if faces[f].1.len() < 3 {
                for u in faces[f].1.iter().map(|c| c.0).collect::<Vec<_>>() {
                    faces_of[u].retain(|&g| g != f);
                }
                faces[f].1.clear();
            }
        }
        faces_of[v].clear();
        return Vec::new();
    }
    let ears = ears(faces, faces_of, v);
    let ring = ear_ring(&ears).unwrap_or_default();
    let joined: Ring = ring.iter().filter_map(|&x| ears.iter().find_map(|&(f, _, _)| faces[f].1.iter().find(|c| c.0 == x).cloned())).collect();
    for &(f, p, n) in &ears {
        let rows = [edge_rows.get(&key(v, p)).cloned(), edge_rows.get(&key(v, n)).cloned()];
        if faces[f].1.len() > 3 {
            edge_rows.entry(key(p, n)).or_insert_with(|| rows[0].clone().or(rows[1].clone()).unwrap_or_default());
        }
    }
    let first = ears.first().map_or(0, |e| faces[e.0].0);
    let mut rest: Vec<(usize, Ring)> = Vec::new();
    for &(f, _, _) in &ears {
        if faces[f].1.len() > 3 {
            rest.push((faces[f].0, faces[f].1.iter().filter(|c| c.0 != v).cloned().collect()));
        }
    }
    for f in faces_of[v].clone() {
        for u in faces[f].1.iter().map(|c| c.0).collect::<Vec<_>>() {
            faces_of[u].retain(|&g| g != f);
        }
        faces[f].1.clear();
    }
    faces_of[v].clear();
    if ring.len() >= 3 {
        rest.push((first, joined));
    }
    added.extend(rest);
    added
}

/// `mesh.unsubdivide` (`BM_mesh_decimate_unsubdivide_ex`): per iteration the tagged vertices a fan or chain
/// of up to four edges allows are 2-coloured over the mesh from the first allowed one, and the vertices of the
/// colour that is not kept dissolve in index order, each as a fan (every face around it split into its ear,
/// the ears joined) or as a chain; a dissolve that would repeat a face is refused.
pub fn unsubdivide(mesh: &IndexedMesh, selected: &[bool], iterations: usize) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.positions.len(), "unsubdivide")?;
    let n = mesh.positions.len();
    let mut faces = rings(mesh);
    let mut edge_rows = original_edge_rows(mesh);
    let on_face: std::collections::HashSet<(usize, usize)> = faces.iter().flat_map(|(_, ring)| (0..ring.len()).map(move |k| key(ring[k].0, ring[(k + 1) % ring.len()].0))).collect();
    let mut wires: BTreeSet<(usize, usize)> = mesh.edges.iter().map(|&[a, b]| key(a, b)).filter(|k| !on_face.contains(k)).collect();
    let mut faces_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, (_, ring)) in faces.iter().enumerate() {
        for c in ring {
            faces_of[c.0].push(i);
        }
    }
    for _ in 0..iterations.max(1) {
        let mut state: Vec<i8> = (0..n).map(|v| if selected[v] && dissolve_test(&faces, &faces_of, &wires, v, false).is_some() { 0 } else { 1 }).collect();
        let mut marked = false;
        for v in 0..n {
            if state[v] != 0 {
                continue;
            }
            state[v] = 1;
            let mut keep = vec![v];
            loop {
                let mut collapse: Vec<usize> = Vec::new();
                for &u in &keep {
                    for (w, _) in edge_ends(&faces, &faces_of, &wires, u) {
                        if state[w] == 0 {
                            state[w] = -1;
                            collapse.push(w);
                        }
                    }
                }
                if collapse.is_empty() {
                    break;
                }
                marked = true;
                keep.clear();
                for &u in &collapse {
                    for (w, _) in edge_ends(&faces, &faces_of, &wires, u) {
                        if state[w] == 0 {
                            state[w] = 1;
                            keep.push(w);
                        }
                    }
                }
                if keep.is_empty() {
                    break;
                }
            }
        }
        if !marked {
            break;
        }
        for v in (0..n).filter(|&v| state[v] == -1) {
            let added = dissolve(&mut faces, &mut faces_of, &mut wires, &mut edge_rows, v);
            for face in added {
                let id = faces.len();
                for c in &face.1 {
                    faces_of[c.0].push(id);
                }
                faces.push(face);
            }
        }
        faces.retain(|(_, ring)| !ring.is_empty());
        faces_of = vec![Vec::new(); n];
        for (i, (_, ring)) in faces.iter().enumerate() {
            for c in ring {
                faces_of[c.0].push(i);
            }
        }
    }
    faces.retain(|(_, ring)| !ring.is_empty());
    let mut out = emit(mesh, &faces, &edge_rows, &wires);
    let verts: Vec<bool> = (0..out.mesh.positions.len()).map(|v| out.vertex.entries(v).any(|(s, _)| selected[s])).collect();
    let edges: Vec<bool> = out.mesh.edges.iter().map(|&[a, b]| verts[a] && verts[b]).collect();
    let face_sel: Vec<bool> = out.mesh.faces().into_iter().map(|r| r.into_iter().all(|c| verts[out.mesh.corner_verts[c]])).collect();
    out.select = [Some(verts), Some(edges), Some(face_sel)];
    Ok(out)
}

/// Merge by distance (`mesh_merge_by_distance_all`): each vertex of `mask` (every vertex without one)
/// within `distance` of an earlier kept vertex of `mask` merges into it; edges and corners that
/// collapse are dropped, and faces left below three corners go. With `mix` (the Weld modifier, Merge
/// by Distance) a merged vertex and a merged edge take the mean of their group's attributes and
/// positions; without it (BMesh remove doubles) the kept vertex and the first edge keep their own.
pub fn weld(mesh: &IndexedMesh, distance: f64, mask: Option<&[bool]>, mix: bool) -> Result<Sourced, String> {
    let nv = mesh.positions.len();
    if let Some(mask) = mask {
        check(mask, nv, "weld")?;
    }
    // Cells twice `distance` wide: a vertex's neighbours lie in its own cell or the one nearer it
    // along each axis, eight cells in all.
    let cell = (2.0 * distance).max(f64::MIN_POSITIVE);
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    let mut target: Vec<usize> = (0..nv).collect();
    for v in (0..nv).filter(|&v| mask.is_none_or(|m| m[v])) {
        let scaled = mesh.positions[v].map(|c| c / cell);
        let at = scaled.map(|c| c.floor() as i64);
        let side: [i64; 3] = std::array::from_fn(|k| if scaled[k] - at[k] as f64 >= 0.5 { 1 } else { -1 });
        let near = (0..8).flat_map(|i: i64| grid.get(&std::array::from_fn(|k| at[k] + side[k] * (i >> k & 1)))).flatten();
        match near.copied().filter(|&u| (mesh.p(u) - mesh.p(v)).len() <= distance).min() {
            Some(u) => target[v] = u,
            None => grid.entry(at).or_default().push(v),
        }
    }
    weld_onto(mesh, &target, mix)
}

/// The mesh with each vertex merged into `target[v]` (itself where it stays), as [`weld`] merges what it finds.
pub fn weld_onto(mesh: &IndexedMesh, target: &[usize], mix: bool) -> Result<Sourced, String> {
    mesh.validate()?;
    let nv = mesh.positions.len();
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for v in (0..nv).filter(|&v| mix || target[v] == v) {
        members[target[v]].push(v);
    }
    let mut out = Sourced::default();
    let mut kept = vec![usize::MAX; nv];
    for v in (0..nv).filter(|&v| target[v] == v) {
        let group = &members[v];
        let w = 1.0 / group.len() as f64;
        let p = if group.len() == 1 { mesh.p(v) } else { group.iter().fold(Vec3::ZERO, |sum, &u| sum + mesh.p(u)) * w };
        let row: Vec<(usize, f64)> = group.iter().map(|&u| (u, w)).collect();
        kept[v] = out.vertex(p, &row);
    }
    for v in 0..nv {
        kept[v] = kept[target[v]];
    }
    let mut merged: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut slot: HashMap<(usize, usize), usize> = HashMap::new();
    for (e, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(_, &[a, b])| kept[a] != kept[b]) {
        let key = (kept[a].min(kept[b]), kept[a].max(kept[b]));
        match slot.get(&key) {
            Some(&k) => merged[k].1.push(e),
            None => {
                slot.insert(key, merged.len());
                merged.push((e, vec![e]));
            }
        }
    }
    for (e, group) in merged {
        let [a, b] = mesh.edges[e];
        let row: Vec<(usize, f64)> = if mix { group.iter().map(|&s| (s, 1.0 / group.len() as f64)).collect() } else { vec![(e, 1.0)] };
        out.edge(kept[a], kept[b], &row);
    }
    // Consecutive corners that land on one vertex collapse into one: the first keeps its data, or
    // with `mix` the collapsed corners take their mean. A face pinched at a non-adjacent repeated
    // vertex splits into simple cycles (hairpins drop, figure-8s split), matching BMesh.
    use rayon::prelude::*;
    let collapse = |(_, ring): (usize, Vec<(usize, Row)>)| {
        let touched = ring.iter().any(|&(v, _)| members[target[v]].len() > 1);
        let mut groups: Vec<(usize, Vec<Row>)> = Vec::new();
        for (v, row) in ring {
            match groups.last_mut() {
                Some((last, rows)) if *last == kept[v] => rows.push(row),
                _ => groups.push((kept[v], vec![row])),
            }
        }
        if groups.len() > 1 && groups[0].0 == groups[groups.len() - 1].0 {
            let (_, mut tail) = groups.pop().unwrap();
            tail.append(&mut groups[0].1);
            groups[0].1 = tail;
        }
        let corners: Vec<(usize, Row)> = groups
            .into_iter()
            .map(|(v, rows)| {
                let w = 1.0 / rows.len() as f64;
                let row = if mix { rows.iter().flatten().map(|&(s, x)| (s, x * w)).collect() } else { rows[0].clone() };
                (v, row)
            })
            .collect();
        let mut stack: Vec<(usize, Row)> = Vec::with_capacity(corners.len());
        let mut simple: Vec<Vec<(usize, Row)>> = Vec::new();
        for corner in corners {
            if let Some(pos) = stack.iter().position(|(u, _)| *u == corner.0) {
                let cycle = stack.split_off(pos);
                let pivot = cycle[0].clone();
                if cycle.len() >= 3 {
                    simple.push(cycle);
                }
                stack.push(pivot);
            } else {
                stack.push(corner);
            }
        }
        if stack.len() >= 3 {
            simple.push(stack);
        }
        (touched, simple)
    };
    let all_rings = rings(mesh);
    let faces: Vec<(bool, Vec<Vec<(usize, Row)>>)> = if all_rings.len() < 4096 {
        all_rings.into_iter().map(collapse).collect()
    } else {
        all_rings.into_par_iter().map(collapse).collect()
    };
    // With `mix` (the Weld modifier's `weld_poly_find_doubles`) a face a merge touched is dropped when an earlier one runs through the same
    // vertices, either way round.
    let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
    for (f, (touched, cycles)) in faces.into_iter().enumerate() {
        for corners in cycles {
            if mix && touched {
                let ring: Vec<usize> = corners.iter().map(|c| c.0).collect();
                let start = (0..ring.len()).min_by_key(|&k| ring[k]).unwrap_or(0);
                let forward: Vec<usize> = (0..ring.len()).map(|k| ring[(start + k) % ring.len()]).collect();
                let backward: Vec<usize> = (0..ring.len()).map(|k| ring[(start + ring.len() - k) % ring.len()]).collect();
                if !seen.insert(forward.min(backward)) {
                    continue;
                }
            }
            out.face(&[(f, 1.0)], &corners);
        }
    }
    Ok(out)
}

/// `mesh.edge_face_add` (F): two selected vertices get an edge; more get a face along the loop of
/// edges between them, wound against the faces already on it.
pub fn edge_face_add(mesh: &IndexedMesh, selected: &[bool]) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.positions.len(), "edge_face_add")?;
    let mut out = Sourced::identity(mesh);
    let picked: Vec<usize> = (0..selected.len()).filter(|&v| selected[v]).collect();
    if let [a, b] = picked[..] {
        out.edge(a, b, &[]);
        return Ok(out);
    }
    let mut neighbours: HashMap<usize, Vec<usize>> = HashMap::new();
    for &[a, b] in mesh.edges.iter().filter(|&&[a, b]| selected[a] && selected[b]) {
        neighbours.entry(a).or_default().push(b);
        neighbours.entry(b).or_default().push(a);
    }
    if picked.len() < 3 || picked.iter().any(|v| neighbours.get(v).map_or(0, Vec::len) != 2) {
        return Err(format!("unsupported: edge_face_add: the {} selected vertices do not form one loop of edges", picked.len()));
    }
    let mut ring = vec![picked[0], neighbours[&picked[0]][0]];
    while ring.len() < picked.len() {
        let (prev, last) = (ring[ring.len() - 2], ring[ring.len() - 1]);
        let next = neighbours[&last].iter().copied().find(|&n| n != prev).unwrap();
        if next == picked[0] {
            return Err("unsupported: edge_face_add: the selected edges form more than one loop".into());
        }
        ring.push(next);
    }
    let along: std::collections::HashSet<(usize, usize)> = mesh
        .faces()
        .into_iter()
        .flat_map(|r| r.clone().map(move |c| (c, if c + 1 == r.end { r.start } else { c + 1 })))
        .map(|(c, d)| (mesh.corner_verts[c], mesh.corner_verts[d]))
        .collect();
    if (0..ring.len()).any(|k| along.contains(&(ring[k], ring[(k + 1) % ring.len()]))) {
        ring.reverse();
    }
    out.face(&[], &ring.into_iter().map(|v| (v, Row::new())).collect::<Vec<_>>());
    let added: Vec<bool> = (0..out.mesh.face_sizes.len()).map(|f| f + 1 == out.mesh.face_sizes.len()).collect();
    out.carry_and_select_faces(mesh, &added);
    Ok(out)
}

/// `mesh.fill_holes` (`holes_fill`): every loop of boundary edges (an edge of one face) of at most `sides` edges (`0`: any
/// number) gets one n-gon, wound against the faces on the loop, starting at the loop's lowest vertex; loops go in order of
/// their lowest vertex, each copying the face on its first edge. The new faces are selected.
/// A boundary vertex shared by two loops, or a loop that is open, fills as an edge net (`wirefill`).
pub fn fill_holes(mesh: &IndexedMesh, sides: usize) -> Result<Sourced, String> {
    let mut out = holes_fill(mesh, None, sides)?;
    let first = mesh.face_sizes.len();
    let added: Vec<bool> = (0..out.mesh.face_sizes.len()).map(|f| f >= first).collect();
    out.carry_and_select_faces(mesh, &added);
    Ok(out)
}

/// `bmesh.ops.holes_fill(edges=..., sides=sides)`: [`fill_holes`] over the boundary edges flagged in `edges` only (all
/// of them for `None`); a loop with an unflagged edge is not a hole of that selection and its flagged edges fill as an edge net (`wirefill`).
pub fn holes_fill(mesh: &IndexedMesh, edges: Option<&[bool]>, sides: usize) -> Result<Sourced, String> {
    mesh.validate()?;
    if edges.is_some_and(|e| e.len() != mesh.edges.len()) {
        return Err("holes_fill: one flag per edge".into());
    }
    let mut uses = vec![0usize; mesh.edges.len()];
    mesh.corner_edges.iter().for_each(|&e| uses[e] += 1);
    let mut next: HashMap<usize, usize> = HashMap::new();
    let mut face_of: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut net = false;
    for (f, range) in mesh.faces().into_iter().enumerate() {
        for c in range.clone() {
            let (u, v) = (mesh.corner_verts[c], mesh.corner_verts[if c + 1 == range.end { range.start } else { c + 1 }]);
            if uses[mesh.corner_edges[c]] == 1 && edges.is_none_or(|e| e[mesh.corner_edges[c]]) {
                net |= next.insert(v, u).is_some();
                face_of.insert(v, (f, if c + 1 == range.end { range.start } else { c + 1 }));
            }
        }
    }
    let mut loops: Vec<Vec<usize>> = Vec::new();
    if !net {
        let mut starts: Vec<usize> = next.keys().copied().collect();
        starts.sort_unstable();
        let mut seen = std::collections::HashSet::new();
        'loops: for start in starts {
            if seen.contains(&start) {
                continue;
            }
            let mut ring = vec![start];
            seen.insert(start);
            let mut at = next[&start];
            while at != start {
                let Some(&following) = next.get(&at).filter(|_| seen.insert(at)) else {
                    net = true;
                    break 'loops;
                };
                ring.push(at);
                at = following;
            }
            if sides == 0 || ring.len() <= sides {
                loops.push(ring);
            }
        }
    }
    let wire = (0..mesh.edges.len()).any(|e| uses[e] == 0 && edges.is_none_or(|flags| flags[e]));
    if net || wire {
        // Wire edges, edges shared by two loops and loops with an unflagged edge: `BM_mesh_edgenet` over the flagged
        // edges of at most one face, which holes_fill runs on them.
        let tag: Vec<bool> = (0..mesh.edges.len()).map(|e| uses[e] <= 1 && edges.is_none_or(|flags| flags[e])).collect();
        let rings: Vec<Vec<usize>> = mesh.faces().into_iter().map(|r| mesh.corner_verts[r].to_vec()).collect();
        let mut out = Sourced::identity(mesh);
        for ring in super::wirefill::wire_faces(&mesh.positions, &mesh.edges, &tag, &rings)?.iter().filter(|ring| sides == 0 || ring.len() <= sides) {
            out.face(&[], &ring.iter().map(|&v| (v, Row::new())).collect::<Vec<_>>());
        }
        let added: Vec<bool> = (0..out.mesh.face_sizes.len()).map(|f| f >= mesh.face_sizes.len()).collect();
        out.carry_and_select_faces(mesh, &added);
        return Ok(out);
    }
    let mut out = Sourced::identity(mesh);
    for ring in &loops {
        // The face on the loop's first edge is the example the new face copies its attributes from, each corner
        // the corner at its vertex of the face across the edge it starts (`BM_face_copy_shared`).
        out.face(&[(face_of[&ring[0]].0, 1.0)], &ring.iter().map(|&v| (v, smallvec::smallvec![(face_of[&v].1, 1.0)])).collect::<Vec<_>>());
    }
    Ok(out)
}
