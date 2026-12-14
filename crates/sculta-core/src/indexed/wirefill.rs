//! `bmesh.ops.holes_fill` of a net of wire edges (edges no face uses): `BM_mesh_edgenet`
//! (`bmesh_edgenet.cc`) replayed. Each tagged edge with fewer than two faces searches the shortest
//! loop of tagged edges back to itself (a breadth-first walk from both ends, cost one per level,
//! wire chains walked free), keeps the best path among its own edges, and makes one face of it.
//! Vertices keep the walk's state across searches, edges are read in their index order (BMesh's
//! disk cycle) and the edge queue is last-in first-out, as in BMesh.

type V3 = [f64; 3];

const MIXFACE: u8 = 1;

struct Net<'a> {
    edges: &'a [[usize; 2]],
    /// Per vertex: its edges in index order (the disk cycle).
    disk: Vec<Vec<usize>>,
    tag: Vec<bool>,
    /// Per edge: its loops in creation order, each a face id and the vertex the loop starts at.
    loops_on: Vec<Vec<(usize, usize)>>,
    rings: Vec<Vec<usize>>,
    pass: Vec<i64>,
    prev: Vec<usize>,
    face: Vec<i64>,
    flag: Vec<u8>,
}

impl Net<'_> {
    fn step_ok(&self, e: usize) -> bool {
        self.tag[e] && self.loops_on[e].len() <= 1
    }

    fn edge_face(&self, e: usize) -> i64 {
        self.loops_on[e].first().map_or(-1, |&(f, _)| f as i64)
    }

    fn other(&self, e: usize, v: usize) -> usize {
        let [a, b] = self.edges[e];
        if a == v { b } else { a }
    }

    fn edge_exists(&self, a: usize, b: usize) -> Option<usize> {
        self.disk[a].iter().copied().find(|&e| self.other(e, a) == b)
    }

    /// The faces whose loop on `e` starts at `v`, around the radial cycle: from the newest loop on
    /// to the oldest and up (`bmesh_radial_loop_append` links a loop after `e->l` and makes it `e->l`).
    fn radial(&self, e: usize, v: usize) -> impl Iterator<Item = usize> + '_ {
        let loops = &self.loops_on[e];
        loops.last().into_iter().chain(loops.iter().take(loops.len().saturating_sub(1))).filter(move |l| l.1 == v).map(|l| l.0)
    }

    /// `BM_FACES_OF_VERT`: the disk cycle's edges from the one the first face leaves `v` by, each
    /// walked around its radial cycle.
    fn faces_of(&self, v: usize) -> Vec<usize> {
        let disk = &self.disk[v];
        let Some(&(first, _)) = disk.iter().find_map(|&e| self.loops_on[e].last()) else { return Vec::new() };
        let at = disk.iter().position(|&e| self.loops_on[e].contains(&(first, v))).expect("a face leaves each of its vertices by one edge");
        let mut faces: Vec<usize> = self.radial(disk[at], v).collect();
        let start = faces.iter().position(|&f| f == first).expect("the edge holds the first face");
        faces.rotate_left(start);
        faces.extend(disk[at + 1..].iter().chain(&disk[..at]).flat_map(|&e| self.radial(e, v)));
        faces
    }

    /// `BM_face_exists_overlap_subset`: the verdict of the last face tested, as BMesh leaves it (a
    /// face found inside the path ends its vertex's walk only, untagged, and can be tested again).
    fn overlap(&self, path: &[usize]) -> bool {
        let in_path: std::collections::HashSet<usize> = path.iter().copied().collect();
        let mut tested = std::collections::HashSet::new();
        let mut overlap = false;
        for &v in path {
            for f in self.faces_of(v) {
                if self.rings[f].len() <= path.len() && !tested.contains(&f) {
                    overlap = self.rings[f].iter().all(|u| in_path.contains(u));
                    if overlap {
                        break;
                    }
                    tested.insert(f);
                }
            }
        }
        overlap
    }

    /// `bm_edgenet_path_step`: expands `v` into `next`; the edge joining the two passes, if found.
    fn step(&mut self, mut v: usize, next: &mut Vec<usize>) -> Option<usize> {
        loop {
            let (mut tot, mut pushed) = (0, 0);
            for e in self.disk[v].clone() {
                let w = self.other(e, v);
                if w == self.prev[v] {
                    continue;
                }
                if self.step_ok(e) && self.pass[v] != self.pass[w] {
                    if self.pass[v] == -self.pass[w] {
                        if (self.flag[v] | self.flag[w]) & MIXFACE != 0 {
                            // `bm_edgenet_path_check_overlap`: both halves from their roots, the far one first.
                            let met = [self.half(w), self.half(v)].concat();
                            if !self.overlap(&met) {
                                return Some(e);
                            }
                        }
                    } else {
                        self.face[w] = self.edge_face(e);
                        self.pass[w] = self.pass[v];
                        self.prev[w] = v;
                        self.flag[w] &= !MIXFACE;
                        if self.flag[v] & MIXFACE != 0 || self.face[w] == -1 || self.face[w] != self.face[v] {
                            self.flag[w] |= MIXFACE;
                        }
                        next.push(w);
                        pushed += 1;
                    }
                }
                tot += 1;
            }
            if pushed == 1 && tot == 1 {
                v = next.pop().unwrap();
            } else {
                return None;
            }
        }
    }

    /// The vertices from the root of `v`'s pass to `v`.
    fn half(&self, mut v: usize) -> Vec<usize> {
        let pass = self.pass[v];
        let mut out = Vec::new();
        loop {
            out.push(v);
            v = self.prev[v];
            if self.pass[v] != pass {
                break;
            }
        }
        out.reverse();
        out
    }

    /// The path through the joining edge `v1 v2` (`bm_edgenet_path_from_pass` twice): the second half
    /// from its root, then the first half's reverse.
    fn path_of(&self, v1: usize, v2: usize) -> Vec<usize> {
        let mut first = self.half(v1);
        first.reverse();
        let mut path = self.half(v2);
        path.extend(first);
        path
    }

    /// `bm_edgenet_path_calc`: the first path through `e`, with its cost; `None` after untagging `e`
    /// when no loop closes, or without when over `cost_max`.
    fn path_calc(&mut self, e: usize, pass_nr: i64, cost_max: usize) -> Option<(Vec<usize>, usize)> {
        let [a, b] = self.edges[e];
        let f = self.edge_face(e);
        self.pass[a] = pass_nr;
        self.pass[b] = -pass_nr;
        self.prev[a] = b;
        self.prev[b] = a;
        self.face[a] = f;
        self.face[b] = f;
        self.flag[a] = if f == -1 { MIXFACE } else { 0 };
        self.flag[b] = self.flag[a];
        let mut before = vec![a, b];
        let mut cost = 0;
        loop {
            let mut found = false;
            if cost >= cost_max {
                return None;
            }
            let mut next: Vec<usize> = Vec::new();
            while let Some(v) = before.pop() {
                let size = next.len();
                if let Some(joined) = self.step(v, &mut next) {
                    let [v1, v2] = self.edges[joined];
                    return Some((self.path_of(v1, v2), cost));
                }
                found |= next.len() != size;
            }
            cost += 1;
            before = next;
            if !found {
                break;
            }
        }
        self.tag[e] = false;
        None
    }

    /// `bm_edgenet_path_calc_best`: a path through `e` none of whose edges has a cheaper one.
    fn path_best(&mut self, e: usize, pass_nr: &mut i64) -> Option<Vec<usize>> {
        let found = self.path_calc(e, *pass_nr, usize::MAX);
        *pass_nr += 1;
        let (mut path, mut cost) = found?;
        if cost < 1 {
            return Some(path);
        }
        let verts = path.clone();
        let mut before = verts.len() - 1;
        for i in 0..verts.len() {
            let other = self.edge_exists(verts[i], verts[before]).unwrap();
            if other != e {
                let test = self.path_calc(other, *pass_nr, cost);
                *pass_nr += 1;
                if let Some((better, better_cost)) = test {
                    path = better;
                    cost = better_cost;
                }
            }
            before = i;
        }
        Some(path)
    }
}

/// The faces (vertex rings, outward, each from its path's first vertex, in creation order) `BM_mesh_edgenet`
/// makes over the `tag`ged edges of `edges` (every mesh edge, in index order) with `faces` already on the mesh.
pub fn wire_faces(positions: &[V3], edges: &[[usize; 2]], tag: &[bool], faces: &[Vec<usize>]) -> Result<Vec<Vec<usize>>, String> {
    let n = positions.len();
    let mut net = Net {
        edges,
        disk: vec![Vec::new(); n],
        tag: tag.to_vec(),
        loops_on: vec![Vec::new(); edges.len()],
        rings: faces.to_vec(),
        pass: vec![0; n],
        prev: vec![0; n],
        face: vec![0; n],
        flag: vec![0; n],
    };
    for (e, &[a, b]) in edges.iter().enumerate() {
        net.disk[a].push(e);
        net.disk[b].push(e);
    }
    for (f, ring) in faces.iter().enumerate() {
        for k in 0..ring.len() {
            let e = net.edge_exists(ring[k], ring[(k + 1) % ring.len()]).ok_or("unsupported: holes_fill: a face edge is missing")?;
            net.loops_on[e].push((f, ring[k]));
        }
    }
    let first_new = faces.len();
    let (mut queue, mut pass_nr) = (Vec::new(), 1i64);
    loop {
        let start = std::iter::from_fn(|| queue.pop()).find(|&e| net.step_ok(e)).or_else(|| (0..edges.len()).find(|&e| net.step_ok(e)));
        let Some(e) = start else { break };
        let Some(path) = net.path_best(e, &mut pass_nr) else { continue };
        let id = net.rings.len();
        for k in 0..path.len() {
            let (a, b) = (path[k], path[(k + 1) % path.len()]);
            let e = net.edge_exists(a, b).ok_or("unsupported: holes_fill: a path edge is missing")?;
            net.loops_on[e].push((id, a));
            if net.step_ok(e) {
                queue.push(e);
            }
        }
        net.rings.push(path);
    }
    let made = &net.rings[first_new..];
    // Blender's `bmo_recalc_face_normals` over the net and the faces it joins: per group of faces joined across two-face edges, the face holding the outermost
    // loop is set to point away from the group's centre and the others follow its winding; open groups orient the same way.
    let mesh = super::IndexedMesh {
        positions: positions.to_vec(),
        face_sizes: net.rings.iter().map(Vec::len).collect(),
        corner_verts: net.rings.iter().flatten().copied().collect(),
        ..Default::default()
    };
    let ranges = mesh.faces();
    let next = |c: usize, range: &std::ops::Range<usize>| if c + 1 == range.end { range.start } else { c + 1 };
    let mut users: std::collections::HashMap<(usize, usize), Vec<(usize, usize)>> = std::collections::HashMap::new();
    for (k, range) in ranges.iter().enumerate() {
        for c in range.clone() {
            let (a, b) = (mesh.corner_verts[c], mesh.corner_verts[next(c, range)]);
            users.entry((a.min(b), a.max(b))).or_default().push((k, c));
        }
    }
    // Per two-face edge of face `k`: the corner starting it, the face across and that face's corner starting it.
    let neighbours = |k: usize| {
        let (ranges, users, mesh) = (&ranges, &users, &mesh);
        ranges[k].clone().filter_map(move |c| {
            let (a, b) = (mesh.corner_verts[c], mesh.corner_verts[next(c, &ranges[k])]);
            let both = &users[&(a.min(b), a.max(b))];
            let &(g, d) = both.iter().find(|&&(g, _)| g != k)?;
            (both.len() == 2).then_some((c, g, d))
        })
    };
    let mut flip: Vec<Option<bool>> = vec![None; net.rings.len()];
    for first in 0..net.rings.len() {
        if flip[first].is_some() {
            continue;
        }
        let (mut faces, mut stack, mut seen) = (Vec::new(), vec![first], std::collections::HashSet::from([first]));
        while let Some(k) = stack.pop() {
            faces.push(k);
            for (_, g, _) in neighbours(k) {
                if seen.insert(g) {
                    stack.push(g);
                }
            }
        }
        if faces.iter().all(|&k| k < first_new) {
            faces.iter().for_each(|&k| flip[k] = Some(false));
            continue;
        }
        let (start, start_flip) = super::normals::find_start(&mesh, &faces, &ranges);
        flip[faces[start]] = Some(start_flip);
        let mut stack = vec![faces[start]];
        while let Some(k) = stack.pop() {
            let here = flip[k].unwrap_or_default();
            for (c, g, d) in neighbours(k) {
                if flip[g].is_none() {
                    flip[g] = Some((mesh.corner_verts[d] == mesh.corner_verts[c]) != here);
                    stack.push(g);
                }
            }
        }
    }
    Ok(made
        .iter()
        .enumerate()
        .map(|(k, ring)| {
            let mut ring = ring.clone();
            // `bmesh_kernel_loop_reverse`: the first loop stays first.
            if flip[first_new + k].unwrap_or_default() {
                ring[1..].reverse();
            }
            ring
        })
        .collect())
}
