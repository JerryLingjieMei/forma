//! BMesh's own cycles, replayed where an operator's result order is whatever BMesh's walks and
//! mempool leave: the Edge Split modifier (`BM_mesh_edgesplit`) and Separate by Loose Parts
//! (`BM_mesh_calc_edge_groups_as_arrays`).
//!
//! A BMesh made from a mesh has, per vertex, its edges in index order (the disk cycle, `v->e` first)
//! and, per edge, its loops in the radial cycle: each loop is inserted after the head and becomes
//! the head, so a cycle read from `e->l` is the last face, then the first, second and so on.
//! Edges live in a mempool: a freed slot is reused first-in-last-out, and a mesh reads edges in slot
//! order.

use super::offset::face_normal32;
use super::sample::{dot, F3};
use super::{edge_index, IndexedMesh, Sourced, Values, Weights};

struct Bm {
    /// Per edge slot: its two vertices, `None` once freed.
    ends: Vec<Option<[usize; 2]>>,
    free: Vec<usize>,
    /// Per edge slot: its loops (corners) from `e->l` on.
    radial: Vec<Vec<usize>>,
    /// Per vertex: its edges from `v->e` on.
    disk: Vec<Vec<usize>>,
    corner_vert: Vec<usize>,
    corner_edge: Vec<usize>,
    /// Per corner: its face's corner range.
    face_range: Vec<std::ops::Range<usize>>,
    tag_edge: Vec<bool>,
    tag_vert: Vec<bool>,
    /// Per edge slot: the input edge it copies, and whether it is a new copy; per vertex: the input vertex.
    edge_source: Vec<usize>,
    edge_new: Vec<bool>,
    vert_source: Vec<usize>,
    visit: Vec<bool>,
}

impl Bm {
    fn from_mesh(mesh: &IndexedMesh) -> Self {
        let (nv, ne) = (mesh.positions.len(), mesh.edges.len());
        let mut bm = Bm {
            ends: mesh.edges.iter().map(|&e| Some(e)).collect(),
            free: Vec::new(),
            radial: vec![Vec::new(); ne],
            disk: vec![Vec::new(); nv],
            corner_vert: mesh.corner_verts.clone(),
            corner_edge: mesh.corner_edges.clone(),
            face_range: vec![0..0; mesh.corner_verts.len()],
            tag_edge: vec![false; ne],
            tag_vert: vec![false; nv],
            edge_source: (0..ne).collect(),
            edge_new: vec![false; ne],
            vert_source: (0..nv).collect(),
            visit: vec![false; ne],
        };
        for (e, &[a, b]) in mesh.edges.iter().enumerate() {
            bm.disk[a].push(e);
            bm.disk[b].push(e);
        }
        for range in mesh.faces() {
            for c in range.clone() {
                bm.face_range[c] = range.clone();
                bm.radial_append(mesh.corner_edges[c], c);
            }
        }
        bm
    }

    fn next(&self, c: usize) -> usize {
        let r = &self.face_range[c];
        if c + 1 == r.end { r.start } else { c + 1 }
    }

    fn prev(&self, c: usize) -> usize {
        let r = &self.face_range[c];
        if c == r.start { r.end - 1 } else { c - 1 }
    }

    /// `bmesh_radial_loop_append`: after the head, becoming the head.
    fn radial_append(&mut self, e: usize, c: usize) {
        let ring = &mut self.radial[e];
        if !ring.is_empty() {
            ring.rotate_left(1);
        }
        ring.insert(0, c);
        self.corner_edge[c] = e;
    }

    fn radial_remove(&mut self, e: usize, c: usize) {
        self.radial[e].retain(|&x| x != c);
    }

    fn create_edge(&mut self, ends: [usize; 2], example: usize) -> usize {
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => {
                self.ends.push(None);
                self.radial.push(Vec::new());
                self.tag_edge.push(false);
                self.edge_source.push(0);
                self.edge_new.push(false);
                self.visit.push(false);
                self.ends.len() - 1
            }
        };
        self.ends[slot] = Some(ends);
        self.radial[slot].clear();
        self.tag_edge[slot] = self.tag_edge[example];
        self.edge_source[slot] = self.edge_source[example];
        self.edge_new[slot] = true;
        self.disk[ends[0]].push(slot);
        self.disk[ends[1]].push(slot);
        slot
    }

    fn kill_edge(&mut self, e: usize) {
        for v in self.ends[e].take().expect("a live edge") {
            self.disk[v].retain(|&x| x != e);
        }
        self.free.push(e);
    }

    /// `bmesh_kernel_edge_separate`: loop `c` moves onto a new copy of edge `e`.
    fn edge_separate(&mut self, e: usize, c: usize) -> usize {
        let copy = self.create_edge(self.ends[e].expect("a live edge"), e);
        self.radial_remove(e, c);
        self.radial_append(copy, c);
        copy
    }

    fn vert_in_edge_swap(&mut self, e: usize, to: usize, from: usize) {
        for c in self.radial[e].clone() {
            if self.corner_vert[c] == from {
                self.corner_vert[c] = to;
            } else {
                let n = self.next(c);
                if self.corner_vert[n] == from {
                    self.corner_vert[n] = to;
                }
            }
        }
        self.disk[from].retain(|&x| x != e);
        let ends = self.ends[e].as_mut().expect("a live edge");
        ends.iter_mut().filter(|v| **v == from).for_each(|v| *v = to);
        self.disk[to].push(e);
    }

    /// `bmesh_kernel_vert_separate`: every face fan but the last one found moves onto a new vertex.
    fn vert_separate(&mut self, v: usize) {
        let total = self.disk[v].len();
        for &e in &self.disk[v] {
            self.visit[e] = true;
        }
        let mut found = 0;
        while total > 0 {
            let start = self.disk[v][0];
            self.visit[start] = false;
            let (mut fan, mut search, mut e) = (Vec::new(), Vec::new(), start);
            loop {
                fan.push(e);
                found += 1;
                for &c in &self.radial[e] {
                    let adjacent = self.corner_edge[if self.corner_vert[c] == v { self.prev(c) } else { self.next(c) }];
                    if self.visit[adjacent] {
                        self.visit[adjacent] = false;
                        search.push(adjacent);
                    }
                }
                match search.pop() {
                    Some(next) => e = next,
                    None => break,
                }
            }
            if found == total {
                break;
            }
            self.tag_vert.push(false);
            self.disk.push(Vec::new());
            self.vert_source.push(self.vert_source[v]);
            let fresh = self.disk.len() - 1;
            while let Some(e) = fan.pop() {
                self.vert_in_edge_swap(e, fresh, v);
            }
        }
    }

    /// `BM_vert_separate_hflag`: the tagged edges around `v` leave one copy per face, the vertex
    /// splits by face fans, and the copies that ended on the same vertices merge back.
    fn vert_separate_tagged(&mut self, v: usize) {
        let mut e_iter = self.disk[v][0];
        let mut e_first = e_iter;
        let mut lists: Vec<Vec<usize>> = Vec::new();
        loop {
            if self.tag_edge[e_iter] && self.radial[e_iter].len() >= 2 {
                let mut copies = Vec::new();
                while self.radial[e_iter].len() >= 2 {
                    let copy = self.edge_separate(e_iter, self.radial[e_iter][0]);
                    if lists.is_empty() && copies.is_empty() {
                        e_first = copy;
                    }
                    copies.push(copy);
                }
                copies.push(e_iter);
                copies.reverse();
                lists.push(copies);
            }
            let ring = &self.disk[v];
            e_iter = ring[(ring.iter().position(|&x| x == e_iter).expect("on its disk") + 1) % ring.len()];
            if e_iter == e_first {
                break;
            }
        }
        self.vert_separate(v);
        for mut list in lists.into_iter().rev() {
            let mut i = 0;
            while i + 1 < list.len() {
                let keep = list[i];
                let mut j = i + 1;
                while j < list.len() {
                    if self.ends[list[j]] == self.ends[keep] {
                        let dead = list.remove(j);
                        while let Some(&c) = self.radial[dead].first() {
                            self.radial_remove(dead, c);
                            self.radial_append(keep, c);
                        }
                        self.kill_edge(dead);
                    } else {
                        j += 1;
                    }
                }
                i += 1;
            }
        }
    }
}

/// A selection table as BMesh writes it back: none stored when nothing is selected.
fn stored(picked: Vec<bool>) -> Option<Vec<bool>> {
    Some(if picked.contains(&true) { picked } else { Vec::new() })
}

/// The Edge Split modifier: an edge splits when it has three or more faces, or two faces whose
/// BMesh normals differ by more than `angle` (`use_angle`, float32 `cosf(angle + 1.75e-7)`; an angle
/// of zero splits every edge with two faces, a flat one `pi` none), or a face and is sharp
/// (`use_sharp`, the `sharp_edge` layer). Each end vertex then splits by the face fans the split edges
/// leave, and the order is BMesh's: new vertices after the input's, an edge's new copies in the
/// slots mempool frees give back first.
pub fn edge_split(mesh: &IndexedMesh, use_angle: bool, angle: f64, use_sharp: bool) -> Result<Sourced, String> {
    mesh.validate()?;
    let mut bm = Bm::from_mesh(mesh);
    let angle = angle as f32;
    let by_angle = use_angle && angle < std::f32::consts::PI;
    let all = by_angle && angle < f32::EPSILON;
    let threshold = (angle + 0.000000175).cos();
    let normals: Vec<F3> = if by_angle && !all {
        mesh.faces().iter().map(|r| face_normal32(&r.clone().map(|c| mesh.positions[mesh.corner_verts[c]].map(|x| x as f32)).collect::<Vec<_>>())).collect()
    } else {
        Vec::new()
    };
    let face_of: Vec<usize> = mesh.faces().iter().enumerate().flat_map(|(f, r)| r.clone().map(move |_| f)).collect();
    let sharp = mesh.attributes.iter().find(|a| a.name == "sharp_edge" && a.domain == "EDGE").and_then(|a| if let Values::Bool(v) = &a.values { Some(v) } else { None });
    let mut tagged = vec![false; mesh.edges.len()];
    for e in 0..mesh.edges.len() {
        let ring = &bm.radial[e];
        if by_angle && ring.len() >= 2 && (ring.len() > 2 || all || dot(normals[face_of[ring[0]]], normals[face_of[ring[1]]]) < threshold) {
            tagged[e] = true;
        }
        if use_sharp && !ring.is_empty() && sharp.is_some_and(|s| s[e]) {
            tagged[e] = true;
        }
    }
    bm.tag_edge[..tagged.len()].copy_from_slice(&tagged);
    for &[a, b] in mesh.edges.iter().zip(&tagged).filter(|(_, &on)| on).map(|(e, _)| e) {
        bm.tag_vert[a] = true;
        bm.tag_vert[b] = true;
    }
    let mut slot = 0;
    while slot < bm.ends.len() {
        if bm.tag_edge[slot] {
            for k in 0..2 {
                let Some(ends) = bm.ends[slot] else { break };
                if std::mem::take(&mut bm.tag_vert[ends[k]]) {
                    bm.vert_separate_tagged(ends[k]);
                }
            }
        }
        slot += 1;
    }
    let mut out = Sourced::identity(mesh);
    let mut index = vec![usize::MAX; bm.ends.len()];
    let live: Vec<usize> = (0..bm.ends.len()).filter(|&s| bm.ends[s].is_some()).collect();
    for (i, &s) in live.iter().enumerate() {
        index[s] = i;
    }
    out.mesh.positions = bm.vert_source.iter().map(|&v| mesh.positions[v]).collect();
    out.mesh.edges = live.iter().map(|&s| bm.ends[s].expect("live")).collect();
    out.mesh.corner_verts = bm.corner_vert.clone();
    out.mesh.corner_edges = bm.corner_edge.iter().map(|&e| index[e]).collect();
    let rows = |source: Vec<usize>| Weights { offsets: (0..=source.len()).collect(), weights: vec![1.0; source.len()], sources: source };
    out.vertex = rows(bm.vert_source.clone());
    out.edge = rows(live.iter().map(|&s| bm.edge_source[s]).collect());
    out.edge_ids = edge_index(&out.mesh);
    let was = |table: &[bool], i: usize| table.get(i) == Some(&true);
    out.select = [
        stored(bm.vert_source.iter().enumerate().map(|(v, &s)| v < mesh.positions.len() && was(&mesh.select[0], s)).collect()),
        stored(live.iter().map(|&s| !bm.edge_new[s] && was(&mesh.select[1], bm.edge_source[s])).collect()),
        stored((0..mesh.face_sizes.len()).map(|f| was(&mesh.select[2], f)).collect()),
    ];
    Ok(out)
}

/// `mesh.separate(type="LOOSE")`: one result per part joined by edges, ordered by lowest vertex. The
/// first part stays in the input's order; every other part is the walk `BM_mesh_calc_edge_groups_as_arrays`
/// makes (vertices pushed as found, depth first from the lowest unvisited one; edges and faces in
/// disk and radial order), which `BM_mesh_copy_arrays` copies in that order. Nothing is selected.
pub fn separate_loose(mesh: &IndexedMesh) -> Result<Vec<Sourced>, String> {
    mesh.validate()?;
    let bm = Bm::from_mesh(mesh);
    let (mut seen_v, mut seen_e, mut seen_f) = (vec![false; mesh.positions.len()], vec![false; mesh.edges.len()], vec![false; mesh.face_sizes.len()]);
    let face_of: Vec<usize> = mesh.faces().iter().enumerate().flat_map(|(f, r)| r.clone().map(move |_| f)).collect();
    let mut groups: Vec<[Vec<usize>; 3]> = Vec::new();
    for first in 0..mesh.positions.len() {
        if seen_v[first] {
            continue;
        }
        seen_v[first] = true;
        let mut group = [vec![first], Vec::new(), Vec::new()];
        let (mut stack, mut v) = (Vec::new(), Some(first));
        while let Some(at) = v {
            for &e in &bm.disk[at] {
                if std::mem::replace(&mut seen_e[e], true) {
                    continue;
                }
                group[1].push(e);
                for &c in &bm.radial[e] {
                    let f = face_of[c];
                    if !std::mem::replace(&mut seen_f[f], true) {
                        group[2].push(f);
                    }
                }
                let [a, b] = mesh.edges[e];
                let other = if a == at { b } else { a };
                if !std::mem::replace(&mut seen_v[other], true) {
                    group[0].push(other);
                    stack.push(other);
                }
            }
            v = stack.pop();
        }
        groups.push(group);
    }
    let ranges = mesh.faces();
    let mut parts = Vec::new();
    for (i, [verts, edges, faces]) in groups.into_iter().enumerate() {
        let part = if i == 0 {
            let flags = |n: usize, picked: &[usize]| {
                let mut f = vec![false; n];
                picked.iter().for_each(|&x| f[x] = true);
                f
            };
            Sourced::identity(mesh).retain(&flags(mesh.positions.len(), &verts), &flags(mesh.edges.len(), &edges), &flags(mesh.face_sizes.len(), &faces))
        } else {
            let mut at_vert = vec![usize::MAX; mesh.positions.len()];
            let mut at_edge = vec![usize::MAX; mesh.edges.len()];
            let mut out = Sourced::default();
            for (k, &v) in verts.iter().enumerate() {
                at_vert[v] = k;
                out.vertex(mesh.p(v), &[(v, 1.0)]);
            }
            for (k, &e) in edges.iter().enumerate() {
                at_edge[e] = k;
                out.mesh.edges.push(mesh.edges[e].map(|v| at_vert[v]));
                out.edge.push(&[(e, 1.0)]);
            }
            for &f in &faces {
                out.mesh.face_sizes.push(ranges[f].len());
                out.face.push(&[(f, 1.0)]);
                for c in ranges[f].clone() {
                    out.mesh.corner_verts.push(at_vert[mesh.corner_verts[c]]);
                    out.mesh.corner_edges.push(at_edge[mesh.corner_edges[c]]);
                    out.corner.push(&[(c, 1.0)]);
                }
            }
            out.edge_ids = edge_index(&out.mesh);
            out
        };
        let mut part = part;
        part.select = [Some(Vec::new()), Some(Vec::new()), Some(Vec::new())];
        part.carry_attributes(mesh)?;
        part.settle_select(mesh);
        parts.push(part);
    }
    Ok(parts)
}

/// `mesh.select_nth` over faces, every face selected (the mask procfunc makes) in face select mode:
/// faces at breadth-first depth `d` from the start face (`active`, else the first) are deselected
/// when `(offset + d) % (skip + nth) < skip` (skip and nth at least 1, the offset taken modulo their sum); a start face on a closed loop of faces
/// (each with exactly two selected neighbours) counts along the loop instead
/// (`walker_deselect_nth_face_chain`). Each deselection is `BM_face_select_set(false)`: the face's
/// edges no other selected face uses, then its vertices no other selected edge uses. Vertex and
/// edge domains, hidden elements and partial selections are refused.
pub fn select_nth_faces(mesh: &IndexedMesh, skip: i64, nth: i64, offset: i64, active: i64) -> Result<Sourced, String> {
    mesh.validate()?;
    if mesh.attributes.iter().any(|a| a.name.starts_with(".hide_")) {
        return Err("unsupported: select_nth over hidden elements".into());
    }
    let counts = [mesh.positions.len(), mesh.edges.len(), mesh.face_sizes.len()];
    let [mut select_v, mut select_e, mut select_f]: [Vec<bool>; 3] = std::array::from_fn(|d| if mesh.select[d].is_empty() { vec![false; counts[d]] } else { mesh.select[d].clone() });
    if counts[2] == 0 || select_f.contains(&false) {
        return Err("unsupported: select_nth needs every face selected".into());
    }
    if active >= counts[2] as i64 {
        return Err("unsupported: select_nth active face out of range".into());
    }
    let bm = Bm::from_mesh(mesh);
    let face_of: Vec<usize> = mesh.faces().iter().enumerate().flat_map(|(f, r)| r.clone().map(move |_| f)).collect();
    let ranges = mesh.faces();
    let start = active.max(0) as usize;
    let (skip, nth) = (skip.max(1), nth.max(1));
    let offset = offset.rem_euclid(skip + nth);
    let keep = |depth: i64| (offset + depth) % (skip + nth) >= skip;
    let faces_of_edge = |e: usize| bm.radial[e].iter().map(|&c| face_of[c]).collect::<Vec<_>>();
    let neighbours = |f: usize, select: &[bool]| -> usize { ranges[f].clone().map(|c| faces_of_edge(mesh.corner_edges[c]).into_iter().filter(|&g| g != f && select[g]).count()).sum() };
    let step = |f: usize, prev: Option<usize>, select: &[bool]| -> Option<usize> {
        let expected = if prev.is_some() { 1 } else { 2 };
        let (mut count, mut next) = (0, None);
        for c in ranges[f].clone() {
            for g in faces_of_edge(mesh.corner_edges[c]) {
                if g == f || Some(g) == prev || !select[g] {
                    continue;
                }
                count += 1;
                if count > expected {
                    return None;
                }
                next = Some(g);
            }
        }
        if count == expected { next } else { None }
    };
    let cyclic = {
        let (mut prev, mut at, mut steps) = (None, start, 0);
        loop {
            if neighbours(at, &select_f) != 2 || steps > counts[2] {
                break false;
            }
            let Some(next) = step(at, prev, &select_f) else { break false };
            (prev, at) = (Some(at), next);
            steps += 1;
            if at == start {
                break true;
            }
        }
    };
    let deselect = |f: usize, select_v: &mut Vec<bool>, select_e: &mut Vec<bool>, select_f: &mut Vec<bool>| {
        select_f[f] = false;
        for c in ranges[f].clone() {
            let e = mesh.corner_edges[c];
            if !bm.radial[e].iter().any(|&o| o != c && select_f[face_of[o]]) {
                select_e[e] = false;
            }
        }
        for c in ranges[f].clone() {
            let (v, e) = (mesh.corner_verts[c], mesh.corner_edges[c]);
            if !bm.disk[v].iter().any(|&o| o != e && select_e[o]) {
                select_v[v] = false;
            }
        }
    };
    if cyclic {
        let (mut prev, mut at, mut visited, mut depth) = (None, start, vec![false; counts[2]], 0);
        while !visited[at] {
            visited[at] = true;
            let next = step(at, prev, &select_f);
            if !keep(depth) {
                deselect(at, &mut select_v, &mut select_e, &mut select_f);
            }
            match next {
                Some(n) if n != start => (prev, at, depth) = (Some(at), n, depth + 1),
                _ => break,
            }
        }
    } else {
        let mut seen = vec![false; counts[2]];
        seen[start] = true;
        let mut queue = std::collections::VecDeque::from([(start, 0i64)]);
        while let Some((f, depth)) = queue.pop_front() {
            for c in ranges[f].clone() {
                let ring = &bm.radial[mesh.corner_edges[c]];
                let at = ring.iter().position(|&x| x == c).expect("its own edge's loop");
                let found = (1..ring.len()).map(|k| face_of[ring[(at + k) % ring.len()]]).find(|&g| g != f && !seen[g]);
                if let Some(g) = found {
                    seen[g] = true;
                    queue.push_back((g, depth + 1));
                }
            }
            if !keep(depth) {
                deselect(f, &mut select_v, &mut select_e, &mut select_f);
            }
        }
    }
    let mut out = Sourced::identity(mesh);
    out.select = [select_v, select_e, select_f].map(stored);
    Ok(out)
}
