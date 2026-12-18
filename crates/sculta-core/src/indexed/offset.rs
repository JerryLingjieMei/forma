//! Offset surfaces: solidify, inset (individual and region), region and edge extrusion.

use super::sample::{cross, dot, newell, sub, F3};
use super::{check, mean_value_weights, IndexedMesh, Row, Sourced};
use std::collections::HashMap;
use crate::math::Vec3;

/// The `(face, corner)` starting each edge that exactly one face in `region` uses.
fn boundary_corners(mesh: &IndexedMesh, region: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    let mut face_of = vec![0; mesh.corner_verts.len()];
    for (f, range) in mesh.faces().into_iter().enumerate() {
        face_of[range].fill(f);
    }
    mesh.edge_corners()
        .into_iter()
        .filter_map(|corners| {
            let mut inside = corners.into_iter().filter(|&c| region(face_of[c]));
            match (inside.next(), inside.next()) {
                (Some(c), None) => Some((face_of[c], c)),
                _ => None,
            }
        })
        .collect()
}

/// Quads `base(f, a), base(f, b), top(f, b), top(f, a)` along the boundary corners `a -> b` of face `f` (reversed when
/// `reversed`). A quad's data comes from `example(f, ca, cb)`: the face and the corners at `a` and `b` it copies.
fn sides(out: &mut Sourced, mesh: &IndexedMesh, boundary: &[(usize, usize)], base: &dyn Fn(usize, usize) -> usize, top: &dyn Fn(usize, usize) -> usize, reversed: bool, example: impl Fn(usize, usize, usize) -> (usize, usize, usize)) {
    let ranges = mesh.faces();
    for &(f, ca) in boundary {
        let cb = next_corner(&ranges[f], ca);
        let (a, b) = (mesh.corner_verts[ca], mesh.corner_verts[cb]);
        let (face, at_a, at_b) = example(f, ca, cb);
        let mut quad = vec![(base(f, a), smallvec::smallvec![(at_a, 1.0)]), (base(f, b), smallvec::smallvec![(at_b, 1.0)]), (top(f, b), smallvec::smallvec![(at_b, 1.0)]), (top(f, a), smallvec::smallvec![(at_a, 1.0)])];
        if reversed {
            quad.reverse();
        }
        out.face(&[(face, 1.0)], &quad);
    }
}

fn next_corner(range: &std::ops::Range<usize>, c: usize) -> usize {
    if c + 1 == range.end { range.start } else { c + 1 }
}

/// BMesh's extrude copy (`bm_extrude_copy_face_loop_attributes`): a side quad built on edge `e`
/// copies the face `other` that already uses `e` and that face's corners at `a` and `b`.
fn other_face_corners(mesh: &IndexedMesh, ranges: &[std::ops::Range<usize>], face_of: &[usize], other: usize, a: usize) -> (usize, usize, usize) {
    let f = face_of[other];
    let next = next_corner(&ranges[f], other);
    if mesh.corner_verts[other] == a { (f, other, next) } else { (f, next, other) }
}

/// Blender's Solidify modifier: the surface moved `thickness * (offset + 1) / 2` along its vertex
/// normals, a reversed copy `thickness` behind it (only its rim when `rim_only`), and rim quads
/// joining them along boundary edges when `use_rim`. Simple mode moves along vertex normals
/// (`simple_offsets`); with `nonmanifold` (`(merge threshold, constraints)`) the Complex mode moves
/// each side by its Fixed thickness (the mean face normal) or its Constraints solve
/// (`nonmanifold_offsets`) and gives each rim edge the data of the input edge Blender copies
/// (`rim_source`). Complex mode drops loose vertices and edges, leaves a mesh without faces as it is,
/// welds the edges under its threshold (`weld_short_edges`), and gives a vertex that joins several fans of faces one
/// vertex per edge group, as Blender does.
pub fn solidify(mesh: &IndexedMesh, thickness: f64, offset: f64, use_rim: bool, rim_only: bool, clamp: f64, angle_clamp: bool, nonmanifold: Option<(f64, bool)>) -> Result<Sourced, String> {
    mesh.validate()?;
    if nonmanifold.is_some() && mesh.face_sizes.is_empty() {
        return Ok(Sourced::identity(mesh));
    }
    if let Some((merge, constraints)) = nonmanifold {
        let (mut verts, mut edges) = (vec![false; mesh.positions.len()], vec![false; mesh.edges.len()]);
        for (&v, &e) in mesh.corner_verts.iter().zip(&mesh.corner_edges) {
            (verts[v], edges[e]) = (true, true);
        }
        let kept = if verts.contains(&false) || edges.contains(&false) {
            Sourced::identity(mesh).retain(&verts, &edges, &vec![true; mesh.face_sizes.len()])
        } else {
            Sourced::identity(mesh)
        };
        let normals = true_normals(&kept.mesh);
        let welded = match weld_short_edges(&kept.mesh, merge as f32) {
            Some(welded) => welded.over(&kept),
            None => kept,
        };
        return Ok(solidify_faces(&welded.mesh, thickness, offset, use_rim, rim_only, clamp, angle_clamp, Some((merge as f32, constraints, normals)))?.over(&welded));
    }
    solidify_faces(mesh, thickness, offset, use_rim, rim_only, clamp, angle_clamp, None)
}

/// Every face's normal as a Blender mesh stores it (`normals_calc_faces`, float32): +Z for a face without area.
fn true_normals(mesh: &IndexedMesh) -> Vec<F3> {
    mesh.faces()
        .into_iter()
        .map(|range| match newell(&mesh.corner_verts[range].iter().map(|&v| mesh.positions[v].map(|x| x as f32)).collect::<Vec<_>>()) {
            [0.0, 0.0, 0.0] => [0.0, 0.0, 1.0],
            normal => normal,
        })
        .collect()
}

/// Complex mode's first step: each edge no longer than `merge`, by index, welds its ends into the lower vertex, at
/// the mean of all the vertices welded there, unless a face around them would touch itself or keep fewer than two
/// other vertices. No face is lost, so face indices stay. `None` when no edge is that short.
fn weld_short_edges(mesh: &IndexedMesh, merge: f32) -> Option<Sourced> {
    let mut at: Vec<F3> = mesh.positions.iter().map(|p| p.map(|x| x as f32)).collect();
    let short = |at: &[F3], a: usize, b: usize| {
        let d = sub(at[b], at[a]);
        (dot(d, d) <= merge * merge).then_some(d)
    };
    mesh.edges.iter().find(|&&[a, b]| short(&at, a, b).is_some())?;
    let ranges = mesh.faces();
    let mut faces_at: Vec<Vec<usize>> = vec![Vec::new(); at.len()];
    for (f, range) in ranges.iter().enumerate() {
        range.clone().for_each(|c| faces_at[mesh.corner_verts[c]].push(f));
    }
    let mut root: Vec<usize> = (0..at.len()).collect();
    let mut members: Vec<Vec<usize>> = (0..at.len()).map(|v| vec![v]).collect();
    for &[a, b] in &mesh.edges {
        let (low, high) = (root[a].min(root[b]), root[a].max(root[b]));
        let Some(d) = short(&at, low, high).filter(|_| low != high) else { continue };
        let keeps_its_shape = |f: usize| {
            let ring: Vec<usize> = ranges[f].clone().map(|c| root[mesh.corner_verts[c]]).collect();
            let welds = |v: usize| v == low || v == high;
            let changes = (0..ring.len()).filter(|&k| welds(ring[k]) != welds(ring[(k + 1) % ring.len()])).count();
            let mut others = ring.iter().filter(|&&v| !welds(v));
            let first = others.next();
            changes == 0 || (changes == 2 && others.any(|v| Some(v) != first))
        };
        if !members[low].iter().chain(&members[high]).all(|&v| faces_at[v].iter().all(|&f| keeps_its_shape(f))) {
            continue;
        }
        let share = members[high].len() as f32 / (members[low].len() + members[high].len()) as f32;
        at[low] = [0, 1, 2].map(|k| at[low][k] + d[k] * share);
        let moved = std::mem::take(&mut members[high]);
        moved.iter().for_each(|&v| root[v] = low);
        members[low].extend(moved);
    }
    let mut out = Sourced::default();
    let mut vertex = vec![NONE; at.len()];
    for v in (0..at.len()).filter(|&v| root[v] == v) {
        vertex[v] = out.vertex(Vec3::from_array(at[v].map(|x| x as f64)), &[(v, 1.0)]);
    }
    for (e, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(_, &[a, b])| root[a] != root[b]) {
        out.edge(vertex[root[a]], vertex[root[b]], &[(e, 1.0)]);
    }
    for (f, range) in ranges.iter().enumerate() {
        // Blender keeps the corner where the first edge left starts, then the one after every other edge left.
        let place = |c: usize| root[mesh.corner_verts[c]];
        let left: Vec<usize> = range.clone().filter(|&c| place(c) != place(next_corner(range, c))).collect();
        let corners: Vec<(usize, Row)> = std::iter::once(left[0])
            .chain(left[..left.len() - 1].iter().map(|&c| c + 1))
            .map(|c| (vertex[place(c)], smallvec::smallvec![(c, 1.0)]))
            .collect();
        out.face(&[(f, 1.0)], &corners);
    }
    Some(out)
}

/// [`solidify`] of a mesh whose every vertex and edge Complex mode keeps: it drops those no face uses.
fn solidify_faces(mesh: &IndexedMesh, thickness: f64, offset: f64, use_rim: bool, rim_only: bool, clamp: f64, angle_clamp: bool, nonmanifold: Option<(f32, bool, Vec<F3>)>) -> Result<Sourced, String> {
    if !(thickness > 0.0) || !(-1.0..=1.0).contains(&offset) {
        return Err(format!("unsupported: solidify needs thickness > 0 and offset in [-1, 1], got {thickness} and {offset}"));
    }
    if rim_only && !use_rim {
        return Err("unsupported: solidify rim_only needs use_rim".into());
    }
    let users = mesh.edge_corners();
    if let Some(e) = users.iter().position(|u| (u.is_empty() && nonmanifold.is_some()) || (u.len() > 2 && nonmanifold.is_none())) {
        return Err(format!("unsupported: solidify edge {e} has {} faces; Simple mode takes manifold, boundary or loose edges, Complex mode no loose edge", users[e].len()));
    }
    let boundary = if use_rim { boundary_corners(mesh, |_| true) } else { Vec::new() };
    let mut on_boundary = vec![false; mesh.edges.len()];
    for &(_, c) in &boundary {
        on_boundary[mesh.corner_edges[c]] = true;
    }
    let complex = nonmanifold.is_some();
    let (front, back, split) = match nonmanifold {
        None => {
            let (front, back) = simple_offsets(mesh, thickness, offset, clamp, angle_clamp);
            (front, back, HashMap::new())
        }
        Some((merge, constraints, normals)) => nonmanifold_offsets(mesh, &users, normals, merge, thickness, offset, clamp, angle_clamp, constraints)?,
    };
    let moved = |v: usize, by: F3| Vec3::from_array([0, 1, 2].map(|k| (mesh.positions[v][k] as f32 + by[k]) as f64));
    let mut out = Sourced::default();
    for v in 0..mesh.positions.len() {
        out.vertex(moved(v, split.get(&v).map_or(front[v], |groups| groups[0].1)), &[(v, 1.0)]);
    }
    // A vertex split into groups: Blender gives each its own vertex, which a face side takes by its group.
    let mut slot: HashMap<(usize, usize), usize> = HashMap::new();
    let mut split_vertices: Vec<usize> = split.keys().copied().collect();
    split_vertices.sort_unstable();
    for &v in &split_vertices {
        for (k, (sides, dir, _)) in split[&v].iter().enumerate() {
            let at = if k == 0 { v } else { out.vertex(moved(v, *dir), &[(v, 1.0)]) };
            for &s in sides.iter() {
                slot.insert((v, s), at);
            }
        }
    }
    let mut copy = vec![usize::MAX; mesh.positions.len()];
    let ranges = mesh.faces();
    let mut face_of = vec![0; mesh.corner_verts.len()];
    for (f, range) in ranges.iter().enumerate() {
        face_of[range.clone()].fill(f);
    }
    let split_of = |v: usize, side: usize| slot.get(&(v, side)).copied();
    let front_at = |f: usize, v: usize| split_of(v, 2 * f).unwrap_or(v);
    // An edge is one per face beside it whose group vertices differ at an end: Blender makes each from the old edge.
    for (e, &[a, b]) in mesh.edges.iter().enumerate() {
        if users[e].is_empty() {
            out.edge(a, b, &[(e, 1.0)]);
        }
        for f in users[e].iter().map(|&c| face_of[c]) {
            out.edge(front_at(f, a), front_at(f, b), &[(e, 1.0)]);
        }
    }
    for (e, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(e, _)| !rim_only || on_boundary[e]) {
        for v in [a, b] {
            if copy[v] == usize::MAX && !split.contains_key(&v) {
                copy[v] = out.vertex(moved(v, back[v]), &[(v, 1.0)]);
            }
        }
        for f in users[e].iter().map(|&c| face_of[c]) {
            let back_of = |v: usize| split_of(v, 2 * f + 1).unwrap_or(copy[v]);
            out.edge(back_of(a), back_of(b), &[(e, 1.0)]);
        }
    }
    let back_at = |f: usize, v: usize| split_of(v, 2 * f + 1).unwrap_or(copy[v]);
    for (f, range) in ranges.iter().enumerate() {
        out.copy_face(mesh, f, range.clone(), |v| front_at(f, v));
    }
    if !rim_only {
        for (f, range) in ranges.iter().cloned().enumerate() {
            let corners: Vec<(usize, Row)> = range.rev().map(|c| (back_at(f, mesh.corner_verts[c]), smallvec::smallvec![(c, 1.0)])).collect();
            out.face(&[(f, 1.0)], &corners);
        }
    }
    if complex {
        let mut vertex_edges: Vec<smallvec::SmallVec<[usize; 4]>> = vec![Default::default(); mesh.positions.len()];
        for (e, &[a, b]) in mesh.edges.iter().enumerate() {
            vertex_edges[a].push(e);
            if b != a {
                vertex_edges[b].push(e);
            }
        }
        for &(f, c) in &boundary {
            let v = mesh.corner_verts[c];
            out.edge(front_at(f, v), back_at(f, v), &[(rim_source(mesh, &users, &face_of, &vertex_edges[v], v), 1.0)]);
        }
        // Blender's boundary faces: where one fan of faces about a vertex (faces joined by its edges, a `topo_group`)
        // has more than two open groups (an edge of three faces or more ends there), one face through each open
        // group's vertex, in group order, closes the gap between them.
        if use_rim {
            for &v in &split_vertices {
                let mut fan: HashMap<usize, usize> = HashMap::new();
                let find = |f: usize, fan: &HashMap<usize, usize>| {
                    let mut r = f;
                    while let Some(&up) = fan.get(&r).filter(|&&up| up != r) {
                        r = up;
                    }
                    r
                };
                for &e in &vertex_edges[v] {
                    let faces: Vec<usize> = users[e].iter().map(|&c| face_of[c]).collect();
                    for pair in faces.windows(2) {
                        let (a, b) = (find(pair[0], &fan), find(pair[1], &fan));
                        fan.insert(a, b);
                    }
                }
                let mut open: Vec<(usize, Vec<usize>)> = Vec::new();
                for (sides, _, closed) in &split[&v] {
                    let root = find(sides[0] / 2, &fan);
                    match open.iter_mut().find(|(r, _)| *r == root) {
                        Some(o) if !closed => o.1.push(sides[0]),
                        None if !closed => open.push((root, vec![sides[0]])),
                        _ => {}
                    }
                }
                for (_, sides) in open.into_iter().filter(|(_, sides)| sides.len() > 2) {
                    let f = sides[0] / 2;
                    let c = ranges[f].clone().find(|&c| mesh.corner_verts[c] == v).expect("a group's face holds its vertex");
                    let corners: Vec<(usize, Row)> = sides.iter().map(|&s| (slot[&(v, s)], smallvec::smallvec![(c, 1.0)])).collect();
                    out.face(&[(f, 1.0)], &corners);
                }
            }
        }
    }
    sides(&mut out, mesh, &boundary, &front_at, &back_at, true, |f, ca, cb| (f, ca, cb));
    Ok(out)
}

/// The input edge whose data Complex mode's rim edge at boundary vertex `v` copies: the first edge
/// of `v`'s first edge group in Blender's `MOD_solidify_nonmanifold`, replayed. Face sides are
/// `2 * face + reversed` (reversed: the face runs the edge from its first vertex); each edge gives
/// its sides in Blender's order, and the group grows from the first side of `v`'s lowest edge
/// (`edges`: `v`'s edges by index).
fn rim_source(mesh: &IndexedMesh, users: &[smallvec::SmallVec<[usize; 2]>], face_of: &[usize], edges: &[usize], v: usize) -> usize {
    let side = |c: usize, e: usize| 2 * face_of[c] + usize::from(mesh.corner_verts[c] == mesh.edges[e][0]);
    let mut refs: Vec<(usize, usize, Option<usize>)> = Vec::new();
    for &e in edges {
        match users[e][..] {
            [c] => refs.extend([(e, side(c, e), None), (e, side(c, e) ^ 1, None)]),
            [c0, c1] => refs.extend([(e, side(c1, e), Some(side(c0, e) ^ 1)), (e, side(c0, e), Some(side(c1, e) ^ 1))]),
            _ => {}
        }
    }
    let (e0, f0, f1) = refs[0];
    let mut track = if mesh.edges[e0][0] == v { [Some(f0), f1] } else { [f1, Some(f0)] };
    let (mut used, mut first) = (vec![false; refs.len()], 0);
    used[0] = true;
    while let Some((k, at_start, next)) = (0..refs.len()).filter(|&k| !used[k]).find_map(|k| {
        let (_, f0, f1) = refs[k];
        [(Some(f0) == track[1], false, f1), (Some(f0) == track[0], true, f1), (f1.is_some() && f1 == track[1], false, Some(f0)), (f1.is_some() && f1 == track[0], true, Some(f0))]
            .into_iter()
            .find(|m| m.0)
            .map(|(_, at_start, next)| (k, at_start, next))
    }) {
        used[k] = true;
        track[usize::from(!at_start)] = next;
        if at_start {
            first = k;
        }
    }
    refs[first].0
}

/// Simple mode's moves of the front and back surfaces, in float32: along the vertex normal
/// (`Mesh::vert_normals`, a loose vertex's is its normalized position), clamped like
/// `MOD_solidify_extrude`: a vertex whose shortest edge is under the offset limit (thickness times
/// the clamp) shrinks its move, with `angle_clamp` by half that edge over the cosine of half its
/// sharpest dihedral angle (signed about the edge, at least a right angle), measured from each side.
fn simple_offsets(mesh: &IndexedMesh, thickness: f64, offset: f64, clamp: f64, angle_clamp: bool) -> (Vec<F3>, Vec<F3>) {
    let (thickness, offset, clamp) = (thickness as f32, offset as f32, clamp as f32);
    let normals = mesh_vertex_normals32(mesh);
    let nv = normals.len();
    let at = |v: usize| mesh.positions[v].map(|x| x as f32);
    let (back, limit) = (-(((-offset + 1.0) * 0.5) * thickness), thickness.abs() * clamp);
    let front = thickness + back;
    let clamped = clamp != 0.0 && limit > f32::EPSILON;
    let mut lengths = vec![f32::MAX; nv];
    let mut angles = vec![std::f64::consts::FRAC_PI_2 as f32; nv];
    if clamped {
        for &[a, b] in &mesh.edges {
            let d = sub(at(a), at(b));
            let squared = dot(d, d);
            lengths[a] = lengths[a].min(squared);
            lengths[b] = lengths[b].min(squared);
        }
    }
    if clamped && angle_clamp {
        let ranges = mesh.faces();
        let face_no = true_normals(mesh);
        let mut pairs: Vec<[Option<usize>; 2]> = vec![[None; 2]; mesh.edges.len()];
        let mut valid = vec![true; mesh.edges.len()];
        for (f, r) in ranges.iter().enumerate() {
            for c in r.clone() {
                let e = mesh.corner_edges[c];
                let forward = (mesh.corner_verts[c] == mesh.edges[e][0]) as usize ^ 1;
                match pairs[e][forward] {
                    None => pairs[e][forward] = Some(f),
                    Some(_) => valid[e] = false,
                }
            }
        }
        for (e, &[a, b]) in mesh.edges.iter().enumerate() {
            if let (true, [Some(f0), Some(f1)]) = (valid[e], pairs[e]) {
                let axis = unit32(sub(at(a), at(b)));
                let project = |n: F3| {
                    let mul = dot(n, axis);
                    [0, 1, 2].map(|k| n[k] + axis[k] * -mul)
                };
                let (n0, n1) = (project(face_no[f0]), project(face_no[f1]));
                let angle = angle32(n0, n1);
                let angle = if dot(cross(n1, n0), axis) < 0.0 { std::f64::consts::TAU as f32 - angle } else { angle };
                angles[a] = angles[a].max(angle);
                angles[b] = angles[b].max(angle);
            }
        }
    }
    let scaled = |v: usize, ofs: f32, cos: f32| -> f32 {
        if !clamped {
            ofs
        } else if angle_clamp {
            let max_off = lengths[v].sqrt() * 0.5 / cos;
            if cos > 0.0 && max_off < limit * 0.5 { ofs * (max_off / limit * 2.0) } else { ofs }
        } else if lengths[v] < limit * limit {
            ofs * (lengths[v].sqrt() / limit)
        } else {
            ofs
        }
    };
    let front_cos = |v: usize| (((std::f64::consts::TAU - angles[v] as f64) * 0.5) as f32).cos();
    let moves = |ofs: f32, cos: &dyn Fn(usize) -> f32| (0..nv).map(|v| normals[v].map(|x| x * scaled(v, ofs, cos(v)))).collect();
    (moves(front, &front_cos), moves(back, &|v| (angles[v] * 0.5).cos()))
}

/// The Complex mode's thickness (`MOD_solidify_nonmanifold`, no boundary fix) where every vertex
/// has one fan of faces: each side moves by its fan's direction, never closer than 1e-5 to its
/// offset, clamped per side by its shortest edge and, with `angle_clamp`, by the widest free angle
/// around it on that side (`max(90 deg, ...)`, only past two edges). Fixed thickness takes the mean
/// of the group's face normals times that side's offset; `constraints` solves for the point at each
/// face's offset plane (`constrained_move`) over the faces of Blender's edge group. `normals` are the faces' before
/// their short edges were welded; one that could not be counts as no length.
fn nonmanifold_offsets(mesh: &IndexedMesh, users: &[smallvec::SmallVec<[usize; 2]>], normals32: Vec<F3>, merge: f32, thickness: f64, offset: f64, clamp: f64, angle_clamp: bool, constraints: bool) -> Result<Offsets, String> {
    let (thickness32, offset32, clamp32) = (thickness as f32, offset as f32, clamp as f32);
    let nonzero = |x: f32| if x < 0.0 { x.min(-1e-5) } else { x.max(1e-5) };
    let ofs_front = (offset32 + 1.0) * 0.5 * thickness32;
    let (ofs_front, ofs_back) = (nonzero(ofs_front), nonzero(ofs_front - thickness32 * offset32));
    let nv = mesh.positions.len();
    let ranges = mesh.faces();
    let at = |v: usize| mesh.positions[v].map(|x| x as f32);
    let mut face_of = vec![0; mesh.corner_verts.len()];
    for (f, range) in ranges.iter().enumerate() {
        face_of[range.clone()].fill(f);
    }
    let mut vertex_edges: Vec<smallvec::SmallVec<[usize; 4]>> = vec![Default::default(); nv];
    let mut length = vec![0.0f32; mesh.edges.len()];
    for (e, &[a, b]) in mesh.edges.iter().enumerate() {
        let d = sub(at(a), at(b));
        length[e] = if dot(d, d) <= merge * merge { 0.0 } else { dot(d, d).sqrt() };
        for v in [a, b] {
            vertex_edges[v].push(e);
        }
    }
    let limit = thickness32.abs() * clamp32;
    let (mut front_dir, mut back_dir) = (vec![[0.0f32; 3]; nv], vec![[0.0f32; 3]; nv]);
    let mut split: HashMap<usize, Vec<(Vec<usize>, F3, bool)>> = HashMap::new();
    // An edge's unit direction; one of no length lies across its neighbours: those at its end less those at its start.
    let direction = |e: usize| {
        let [a, b] = mesh.edges[e];
        if length[e] > f32::EPSILON {
            return sub(at(b), at(a)).map(|x| x * (1.0 / length[e]));
        }
        let reach = |v: usize| {
            vertex_edges[v].iter().filter(|&&k| k != e).fold([0.0f32; 3], |sum, &k| {
                let [p, q] = mesh.edges[k];
                let d = sub(at(if p == v { q } else { p }), at(b));
                [sum[0] + d[0], sum[1] + d[1], sum[2] + d[2]]
            })
        };
        match unit32(sub(reach(b), reach(a))) {
            [0.0, 0.0, 0.0] => [0.0, 0.0, 1.0],
            across => across,
        }
    };
    let edge_refs: Vec<Vec<NewEdge>> = (0..mesh.edges.len()).map(|e| new_edges(mesh, &users[e], &face_of, &normals32, direction(e), e)).collect();
    for v in 0..nv {
        let refs: Vec<NewEdge> = vertex_edges[v].iter().flat_map(|&e| edge_refs[e].iter().copied()).collect();
        let groups = edge_groups(mesh, &refs, v)?;
        let one_side = |edges: &[NewEdge]| edges.iter().all(|e| e.faces.iter().all(|&s| s == NONE || s & 1 == edges[0].faces[0] & 1));
        let regular = groups.len() == 2 && groups[0].0[0].faces[0] & 1 != groups[1].0[0].faces[0] & 1 && groups.iter().all(|g| one_side(&g.0));
        for (edges, closed) in groups {
            let front = edges[0].faces[0] & 1 == 0;
            // The face sides of the group in Blender's order: each even edge's two (or a trailing odd one's),
            // without those the group's first edge already gave.
            let mut sides: Vec<usize> = Vec::new();
            let mut first: Option<NewEdge> = None;
            for (k, edge) in edges.iter().enumerate() {
                if k & 1 == 0 || (!closed && k + 1 == edges.len()) {
                    sides.extend(edge.faces.into_iter().filter(|&s| s != NONE && first.is_none_or(|g| g.faces[0] != s && g.faces[1] != s)));
                    if (closed && k == 0) || (!closed && k + 3 >= edges.len()) {
                        first = Some(*edge);
                    }
                }
            }
            let dir = if constraints {
                let plane = |&s: &usize| {
                    let (sign, ofs) = if s & 1 == 1 { (-1.0, ofs_back) } else { (1.0, ofs_front) };
                    let n = normals32[s / 2];
                    [n[0] * sign, n[1] * sign, n[2] * sign, ofs]
                };
                constrained_move(sides.iter().map(plane).collect(), offset32, edges.len())?
            } else {
                // Fixed thickness: the front sides' mean move, plus the back sides' mean, halved when both exist.
                let (mut front_sum, mut back_sum) = ([0.0f32; 3], [0.0f32; 3]);
                let (mut front_count, mut back_count) = (0.0f32, 0.0f32);
                for &s in &sides {
                    let back = s & 1 == 1;
                    let ofs = if back { -ofs_back } else { ofs_front };
                    let sum = if back { &mut back_sum } else { &mut front_sum };
                    *sum = [0, 1, 2].map(|k| sum[k] + normals32[s / 2][k] * (1.0 * ofs));
                    if back { back_count += 1.0 } else { front_count += 1.0 }
                }
                let mut dir = front_sum;
                if front_count > f32::EPSILON {
                    dir = dir.map(|x| x * (1.0 / front_count));
                }
                if back_count > f32::EPSILON {
                    let back = back_sum.map(|x| x * (1.0 / back_count));
                    dir = [dir[0] + back[0], dir[1] + back[1], dir[2] + back[2]];
                    if front_count > f32::EPSILON {
                        dir = dir.map(|x| x * 0.5);
                    }
                }
                dir
            };
            let angle = edges.iter().fold(std::f64::consts::FRAC_PI_2 as f32, |a, e| a.max(e.angle));
            let shortest = edges.iter().map(|e| length[e.edge]).fold(f32::MAX, f32::min);
            let scale = if clamp32 == 0.0 {
                1.0
            } else if !angle_clamp {
                if shortest < limit { shortest / limit } else { 1.0 }
            } else {
                let cos = (angle * 0.5).cos();
                let most = shortest * 0.5 / cos;
                if edges.len() > 2 && cos > 0.0 && most < limit * 0.5 { most / limit * 2.0 } else { 1.0 }
            };
            let dir = dir.map(|x| x * scale);
            if !regular {
                let members = edges.iter().flat_map(|e| e.faces).filter(|&s| s != NONE).collect::<std::collections::BTreeSet<_>>();
                split.entry(v).or_default().push((members.into_iter().collect(), dir, closed));
            } else if front {
                front_dir[v] = dir
            } else {
                back_dir[v] = dir
            }
        }
    }
    Ok((front_dir, back_dir, split))
}

/// The front and back moves of every vertex, and, for a vertex whose face sides do not fall into one front and one
/// back group (faces wound against each other), each of its groups' face sides with that group's move and whether
/// the group is closed (no rim edge).
type Offsets = (Vec<F3>, Vec<F3>, HashMap<usize, Vec<(Vec<usize>, F3, bool)>>);

const NONE: usize = usize::MAX;

/// One new edge of Blender's solidify beside an input edge: the two face sides it joins (`2 * face`
/// is the front copy of a face, `2 * face + 1` its back copy; `NONE`: a rim).
#[derive(Clone, Copy)]
struct NewEdge {
    edge: usize,
    faces: [usize; 2],
    /// The angle the edge's two faces open at (zero for a rim edge).
    angle: f32,
}

/// The new edges of input edge `e` in Blender's order: a rim edge gives its two sides; an edge of two
/// faces gives them sorted by their angle about it (the second face first unless the angle is zero),
/// each paired with the other face's opposite side. `direction` is the edge's.
fn new_edges(mesh: &IndexedMesh, users: &[usize], face_of: &[usize], normals: &[F3], direction: F3, e: usize) -> Vec<NewEdge> {
    let a = mesh.edges[e][0];
    let side = |c: usize| 2 * face_of[c] + usize::from(mesh.corner_verts[c] == a);
    if let [c] = users[..] {
        let s = side(c);
        return vec![NewEdge { edge: e, faces: [s, NONE], angle: 0.0 }, NewEdge { edge: e, faces: [s ^ 1, NONE], angle: 0.0 }];
    }
    // Every face's side keyed by its signed angle about the edge from the first face's, then one new edge
    // between each face and the next around it (`sorted_faces`).
    let sides: Vec<usize> = users.iter().map(|&c| side(c)).collect();
    let mut reference = [0.0f32; 3];
    let mut angles = vec![0.0f32; sides.len()];
    for (j, &s) in sides.iter().enumerate() {
        let f = s / 2;
        let mut n = if s & 1 == 1 { normals[f].map(|x| -x) } else { normals[f] };
        let mut norm = 1.0;
        if mesh.face_sizes[f] > 3 {
            let along = dot(n, direction);
            n = [0, 1, 2].map(|k| n[k] - direction[k] * along);
            if along != 0.0 {
                norm = dot(n, n).sqrt();
                n = unit32(n);
            }
        }
        if norm == 0.0 {
            continue;
        }
        if j == 0 {
            reference = n;
        } else {
            let angle = dot(n, reference).clamp(-1.0, 1.0).acos();
            let angle = if dot(cross(n, reference), direction) >= 0.0 { (std::f64::consts::TAU - angle as f64) as f32 } else { angle };
            angles[j] = -angle;
        }
    }
    let mut order: Vec<usize> = (0..sides.len()).collect();
    order.sort_by(|&i, &j| angles[i].total_cmp(&angles[j]));
    (0..order.len())
        .map(|j| {
            let next = order[(j + 1) % order.len()];
            let gap = angles[next] - angles[order[j]];
            NewEdge { edge: e, faces: [sides[order[j]], sides[next] ^ 1], angle: if gap < 0.0 { (gap as f64 + std::f64::consts::TAU) as f32 } else { gap } }
        })
        .collect()
}

/// The edge groups around vertex `v` as Blender builds them (`MOD_solidify_nonmanifold`, the sorted
/// creation): from the first unused new edge a group grows both ways through the new edges that
/// share its end face side, each with whether the group stays closed (no rim edge); an open group
/// is followed by the group that starts at the other side of its rim.
fn edge_groups(mesh: &IndexedMesh, refs: &[NewEdge], v: usize) -> Result<Vec<(Vec<NewEdge>, bool)>, String> {
    let mut left: Vec<Option<NewEdge>> = refs.iter().copied().map(Some).collect();
    let mut groups: Vec<(Vec<NewEdge>, bool)> = vec![(Vec::new(), true)];
    let (mut track, mut last_open) = ([NONE; 2], NONE);
    let mut assigned = 0;
    while assigned < refs.len() {
        let group = groups.len() - 1;
        let found = if groups[group].0.is_empty() {
            let mut pick = left.iter().position(|r| r.is_some_and(|r| last_open == NONE || (r.faces[0] == last_open && r.faces[1] == NONE)));
            if pick.is_none() && last_open != NONE {
                last_open = NONE;
                pick = left.iter().position(Option::is_some);
            }
            let k = pick.ok_or("unsupported: solidify non-manifold edge group without a start")?;
            let r = left[k].unwrap();
            if last_open == NONE && mesh.edges[r.edge][0] == v {
                track = r.faces;
                if r.faces[1] == NONE {
                    last_open = r.faces[0] ^ 1;
                }
            } else {
                track = [r.faces[1], r.faces[0]];
            }
            Some((k, false))
        } else {
            left.iter().enumerate().find_map(|(k, r)| {
                let r = (*r)?;
                let [f0, f1] = r.faces;
                if f0 == track[1] {
                    track[1] = f1;
                    if f1 == NONE {
                        groups[group].1 = false;
                        last_open = f0 ^ 1;
                    }
                    Some((k, false))
                } else if f0 == track[0] {
                    track[0] = f1;
                    if f1 == NONE {
                        groups[group].1 = false;
                    }
                    Some((k, true))
                } else if f1 != NONE && f1 == track[1] {
                    track[1] = f0;
                    Some((k, false))
                } else if f1 != NONE && f1 == track[0] {
                    track[0] = f0;
                    Some((k, true))
                } else {
                    None
                }
            })
        };
        let Some((k, at_start)) = found else {
            groups.push((Vec::new(), true));
            track = [NONE; 2];
            continue;
        };
        let r = left[k].take().unwrap();
        let group = groups.len() - 1;
        if at_start { groups[group].0.insert(0, r) } else { groups[group].0.push(r) }
        if groups[group].0.last().unwrap().faces[1] != NONE {
            last_open = NONE;
        }
        assigned += 1;
    }
    groups.retain(|g| !g.0.is_empty());
    Ok(groups)
}

/// The point one edge group's planes (`[normal, offset]` of each face side) meet at, as the modifier's
/// Constraints mode solves it in float32: the two most different planes first, then the third most
/// different, nearly equal planes averaged away down to two; up to three planes meet exactly (the
/// third only along the line the first two leave free), more by least squares.
fn constrained_move(mut planes: Vec<[f32; 4]>, offset_fac: f32, edges_len: usize) -> Result<F3, String> {
    let dot4 = |a: &[f32; 4], b: &[f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if planes.len() > 2 {
        let (mut min_p, mut n0, mut n1) = (2.0f32, 0, 0);
        for k in 0..planes.len() {
            for m in k + 1..planes.len() {
                let p = dot4(&planes[k], &planes[m]);
                if p < min_p {
                    (min_p, n0, n1) = (p, k, m);
                }
            }
        }
        if n1 != 0 {
            planes.swap(n0, 0);
            planes.swap(n1, 1);
        } else {
            planes.swap(n0, 1);
        }
        let (mut min_p, mut n1) = (1.0f32, 2);
        for k in 2..planes.len() {
            let p = dot4(&planes[0], &planes[k]).max(dot4(&planes[1], &planes[k]));
            if p <= min_p {
                (min_p, n1) = (p, k);
            }
        }
        planes.swap(n1, 2);
    }
    while planes.len() > 2 {
        let (mut best_p, mut best_diff, mut n0, mut n1) = (-1.0f32, 0.0f32, 0, 0);
        for k in 0..planes.len() {
            for m in k + 1..planes.len() {
                let p = dot4(&planes[m], &planes[k]);
                let diff = (planes[m][3] - planes[k][3]).abs();
                if p > best_p + f32::EPSILON || (p >= best_p && diff < best_diff) {
                    (best_p, best_diff, n0, n1) = (p, diff, k, m);
                }
            }
        }
        if best_p < 0.98 {
            break;
        }
        let (b, o) = (planes[n0], planes[n1]);
        let sum = unit32([b[0] + o[0], b[1] + o[1], b[2] + o[2]]);
        planes[n0] = [sum[0], sum[1], sum[2], (b[3] + o[3]) * 0.5];
        planes.remove(n1);
    }
    let size = planes.len();
    let scaled = |p: &[f32; 4], f: f32| [p[0] * f, p[1] * f, p[2] * f];
    Ok(if size > 3 {
        let mut mat = [[0.0f32; 3]; 3];
        for k in 0..3 {
            for p in &planes {
                mat[k] = [0, 1, 2].map(|j| mat[k][j] + p[j] * p[k]);
            }
            mat[k][k] += 5e-5;
        }
        let m = &mat;
        let adjoint = [
            [m[1][1] * m[2][2] - m[1][2] * m[2][1], -m[0][1] * m[2][2] + m[0][2] * m[2][1], m[0][1] * m[1][2] - m[0][2] * m[1][1]],
            [-m[1][0] * m[2][2] + m[1][2] * m[2][0], m[0][0] * m[2][2] - m[0][2] * m[2][0], -m[0][0] * m[1][2] + m[0][2] * m[1][0]],
            [m[1][0] * m[2][1] - m[1][1] * m[2][0], -m[0][0] * m[2][1] + m[0][1] * m[2][0], m[0][0] * m[1][1] - m[0][1] * m[1][0]],
        ];
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[1][0] * (m[0][1] * m[2][2] - m[0][2] * m[2][1]) + m[2][0] * (m[0][1] * m[1][2] - m[0][2] * m[1][1]);
        let inverse = if det != 0.0 { adjoint.map(|row| row.map(|x| x * (1.0 / det))) } else { adjoint };
        let mut nor = [0.0f32; 3];
        for p in &planes {
            nor = [0, 1, 2].map(|k| nor[k] + p[k] * p[3]);
        }
        [0, 1, 2].map(|r| inverse[0][r] * nor[0] + inverse[1][r] * nor[1] + inverse[2][r] * nor[2])
    } else if size > 1 {
        let stop_explosion = 0.999 - offset_fac.abs() * 0.05;
        let q = dot4(&planes[0], &planes[1]);
        let mut d = 1.0 - q * q;
        let free = unit32(cross([planes[0][0], planes[0][1], planes[0][2]], [planes[1][0], planes[1][1], planes[1][2]]));
        let (p0, p1) = if d > f32::EPSILON * 10.0 && q < stop_explosion {
            d = 1.0 / d;
            (scaled(&planes[0], (planes[0][3] - planes[1][3] * q) * d), scaled(&planes[1], (planes[1][3] - planes[0][3] * q) * d))
        } else {
            d = 1.0 / (q.abs() + 1.0);
            (scaled(&planes[0], planes[0][3] * d), scaled(&planes[1], planes[1][3] * d))
        };
        let mut nor = [p0[0] + p1[0], p0[1] + p1[1], p0[2] + p1[2]];
        if size == 3 {
            let d = dot4(&planes[2], &[free[0], free[1], free[2], 0.0]);
            if d.abs() > 0.02 {
                let tmp = [0, 1, 2].map(|k| nor[k] + planes[2][k] * -planes[2][3]);
                let along = (planes[2][0] * tmp[0] + planes[2][1] * tmp[1] + planes[2][2] * tmp[2]) / d;
                nor = [0, 1, 2].map(|k| nor[k] - free[k] * along);
            }
        }
        nor
    } else if size == 1 {
        if edges_len > 2 {
            return Err("unsupported: solidify non-manifold corner of one plane over several edges".into());
        }
        scaled(&planes[0], planes[0][3])
    } else {
        return Err("unsupported: solidify non-manifold vertex without faces".into());
    })
}

/// `1 / |a . b|`: how far to move along `b` to clear a plane `a` faces by one unit (`shell_v3v3_normalized_to_dist`).
fn shell(a: Vec3, b: Vec3) -> f64 {
    let cos = a.dot(b).abs();
    if cos < 1e-7 { 1.0 } else { 1.0 / cos }
}

/// `normalize_v3` in float32.
fn unit32(a: F3) -> F3 {
    let d = dot(a, a);
    if d > 1.0e-35 { a.map(|x| x * (1.0 / d.sqrt())) } else { [0.0; 3] }
}

/// A face's BMesh normal (`BM_face_calc_normal`) from its ring in float32.
pub(super) fn face_normal32(ring: &[F3]) -> F3 {
    match ring[..] {
        [a, b, c] => unit32(cross(sub(a, b), sub(b, c))),
        [a, b, c, d] => unit32(cross(sub(a, c), sub(b, d))),
        _ => newell(ring),
    }
}

/// `safe_acos_approx` in float32.
fn safe_acos_approx(x: f32) -> f32 {
    let f = x.abs();
    let m = if f < 1.0 { 1.0 - (1.0 - f) } else { 1.0 };
    let a = (1.0 - m).sqrt() * (1.570_796_326_7 + m * (-0.213_300_989 + m * (0.077_980_478 + m * -0.021_640_95)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

/// `Mesh::vert_normals` in float32: each face's Newell normal weighted by its corner angle, summed in
/// face order and normalized by division; a loose vertex's is its normalized position.
pub fn mesh_vertex_normals32(mesh: &IndexedMesh) -> Vec<F3> {
    let at = |v: usize| mesh.positions[v].map(|x| x as f32);
    let unit_div = |a: F3| {
        let d = dot(a, a);
        if d > 1.0e-35 { a.map(|x| x / d.sqrt()) } else { [0.0; 3] }
    };
    let mut sum = vec![[0.0f32; 3]; mesh.positions.len()];
    let mut used = vec![false; mesh.positions.len()];
    for (range, normal) in mesh.faces().into_iter().zip(true_normals(mesh)) {
        for c in range.clone() {
            let (prev, v, next) = corner_ring(mesh, &range, c);
            let factor = safe_acos_approx(dot(unit_div(sub(prev, v)), unit_div(sub(next, v))));
            let n = &mut sum[mesh.corner_verts[c]];
            *n = [0, 1, 2].map(|k| n[k] + normal[k] * factor);
            used[mesh.corner_verts[c]] = true;
        }
    }
    (0..sum.len()).map(|v| unit_div(if used[v] { sum[v] } else { at(v) })).collect()
}

/// `shell_v3v3_normalized_to_dist` in float32.
fn shell32(a: F3, b: F3) -> f32 {
    let cos = dot(a, b).abs();
    if cos < 1.0e-8 { 1.0 } else { 1.0 / cos }
}

/// `shell_v3v3_mid_normalized_to_dist` in float32: the shell factor against the mid vector of two unit vectors.
fn shell_mid32(a: F3, b: F3) -> f32 {
    let sum = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    let mid = unit32(sum);
    let cos = if dot(sum, sum) > 1.0e-35 { dot(a, mid).abs() } else { 0.0 };
    if cos < 1.0e-8 { 1.0 } else { 1.0 / cos }
}

/// The inset options Blender's operator takes.
#[derive(Clone, Copy, serde::Deserialize)]
pub struct Inset {
    pub thickness: f64,
    pub depth: f64,
    pub individual: bool,
    pub even: bool,
    pub relative: bool,
    pub boundary: bool,
}

/// Blender's inset (`bmo_inset_individual_exec` / `bmo_inset_region_exec`, interpolating). The
/// selected faces keep their indices with their corners re-interpolated (mean value) in the old
/// face; the side faces follow all of them.
pub fn inset(mesh: &IndexedMesh, selected: &[bool], options: Inset) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.face_sizes.len(), "inset")?;
    let mut out = if options.individual { inset_individual(mesh, selected, options) } else { inset_region(mesh, selected, options) }?;
    out.select_faces((0..out.mesh.face_sizes.len()).map(|f| selected.get(f) == Some(&true)).collect());
    Ok(out)
}

/// Each selected face shrinks to an inner ring moved `thickness` inward (each corner along the
/// bisector of its edges' inward tangents, stretched to keep both edges' distance when `even`, scaled
/// by its edges' mean length when `relative`) and `depth` along the face normal.
fn inset_individual(mesh: &IndexedMesh, selected: &[bool], o: Inset) -> Result<Sourced, String> {
    let mut out = Sourced::start(mesh);
    let mut sides = Vec::new();
    for (f, range) in mesh.faces().into_iter().enumerate() {
        if !selected[f] {
            out.copy_face(mesh, f, range, |v| v);
            continue;
        }
        let ring: Vec<Vec3> = range.clone().map(|c| mesh.p(mesh.corner_verts[c])).collect();
        let normal = mesh.normal(range.clone());
        let n = ring.len();
        let inward: Vec<Vec3> = (0..n).map(|k| normal.cross(ring[(k + 1) % n] - ring[k]).normalized()).collect();
        let length = |k: usize| (ring[(k + 1) % n] - ring[k]).len();
        let inner: Vec<(usize, Row)> = (0..n)
            .map(|k| {
                let (prev, next) = (inward[(k + n - 1) % n], inward[k]);
                let bisector = (prev + next).normalized();
                let scale = if o.even { shell(next, bisector) } else { 1.0 };
                let relative = if o.relative { (length(k) + length((k + n - 1) % n)) / 2.0 } else { 1.0 };
                let flat = ring[k] + bisector * (o.thickness * scale * relative);
                let weights = mean_value_weights(&ring, normal, flat);
                let vertex_row: Row = range.clone().zip(&weights).map(|(c, &w)| (mesh.corner_verts[c], w)).collect();
                (out.vertex(flat + normal * (o.depth * relative), &vertex_row), range.clone().zip(weights).collect())
            })
            .collect();
        for k in 0..n {
            let (c, j) = (range.start + k, (k + 1) % n);
            out.edge(inner[k].0, inner[j].0, &[(mesh.corner_edges[c], 1.0)]);
            let cb = range.start + j;
            sides.push((f, vec![(mesh.corner_verts[c], smallvec::smallvec![(c, 1.0)]), (mesh.corner_verts[cb], smallvec::smallvec![(cb, 1.0)]), inner[j].clone(), inner[k].clone()]));
        }
        out.face(&[(f, 1.0)], &inner);
    }
    for (f, quad) in sides {
        out.face(&[(f, 1.0)], &quad);
    }
    Ok(out)
}

/// The selected region shrinks as one: every edge between it and the rest (and, with `boundary`, its
/// open edges) gets a side face, and each vertex on those edges splits, one copy per fan of
/// selected faces moved `thickness` along the bisector of its inset edges' inward tangents (Blender's
/// even, relative and one-edge rules). With `depth`, every region vertex then moves along its
/// normal, scaled by the shell factor when `even` and by the mean inset edge length when `relative`.
fn inset_region(mesh: &IndexedMesh, selected: &[bool], o: Inset) -> Result<Sourced, String> {
    let ranges = mesh.faces();
    let (nv, ne) = (mesh.positions.len(), mesh.edges.len());
    let mut face_of = vec![0; mesh.corner_verts.len()];
    for (f, r) in ranges.iter().enumerate() {
        face_of[r.clone()].fill(f);
    }
    let next = |c: usize| if c + 1 == ranges[face_of[c]].end { ranges[face_of[c]].start } else { c + 1 };
    let prev = |c: usize| if c == ranges[face_of[c]].start { ranges[face_of[c]].end - 1 } else { c - 1 };
    let normals: Vec<Vec3> = ranges.iter().map(|r| mesh.normal(r.clone())).collect();
    let users = mesh.edge_corners();
    let tagged_face = |c: usize| selected[face_of[c]];
    // The selected corner starting each inset edge, its inward tangent and its length.
    let inset_corner: Vec<Option<usize>> = users
        .iter()
        .map(|cs| match cs.iter().filter(|&&c| tagged_face(c)).collect::<Vec<_>>()[..] {
            [&c] if cs.len() > 1 || o.boundary => Some(c),
            _ => None,
        })
        .collect();
    let at32 = |v: usize| mesh.positions[v].map(|x| x as f32);
    let normals32: Vec<F3> = ranges.iter().map(|r| face_normal32(&r.clone().map(|c| at32(mesh.corner_verts[c])).collect::<Vec<_>>())).collect();
    let tangent = |e: usize| {
        let c = inset_corner[e].unwrap();
        unit32(cross(sub(at32(mesh.corner_verts[c]), at32(mesh.corner_verts[next(c)])), normals32[face_of[c]]))
    };
    let length = |e: usize| {
        let d = sub(at32(mesh.edges[e][0]), at32(mesh.edges[e][1]));
        dot(d, d).sqrt()
    };
    let mut split = vec![false; nv];
    for (_, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(e, _)| inset_corner[e].is_some()) {
        split[a] = true;
        split[b] = true;
    }
    // Fans: selected corners at a split vertex joined across edges that are not inset.
    let mut root: Vec<usize> = (0..mesh.corner_verts.len()).collect();    for c in (0..mesh.corner_verts.len()).filter(|&c| tagged_face(c) && split[mesh.corner_verts[c]]) {
        let e = mesh.corner_edges[c];
        if let (None, [x, y]) = (inset_corner[e], &users[e][..]) {
            let d = if *x == c { *y } else { *x };
            if tagged_face(d) {
                let at_v = if mesh.corner_verts[d] == mesh.corner_verts[c] { d } else { next(d) };
                super::components::union(&mut root, c, at_v);
            }
        }
    }
    let fan: Vec<usize> = (0..root.len()).map(|c| super::components::find(&mut root, c)).collect();
    let mut out = Sourced::start(mesh);
    let mut corner_vertex: Vec<usize> = mesh.corner_verts.clone();
    let mut fan_edges: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut fans: Vec<usize> = (0..mesh.corner_verts.len()).filter(|&c| tagged_face(c) && split[mesh.corner_verts[c]]).collect();
    fans.sort_by_key(|&c| (fan[c], c));
    let mut moved: HashMap<usize, usize> = HashMap::new();
    for &c in &fans {
        let r = fan[c];
        let edges = fan_edges.entry(r).or_default();
        for e in [mesh.corner_edges[c], mesh.corner_edges[prev(c)]] {
            if inset_corner[e].is_some() && !edges.contains(&e) {
                edges.push(e);
            }
        }
    }
    for &c in &fans {
        let r = fan[c];
        if let Some(&v) = moved.get(&r) {
            corner_vertex[c] = v;
            continue;
        }
        let edges = &fan_edges[&r];
        let v = mesh.corner_verts[c];
        let p = at32(v);
        let offset: F3 = match edges[..] {
            [a, b, ..] => {
                let (na, nb) = (tangent(a), tangent(b));
                let bisector = unit32([na[0] + nb[0], na[1] + nb[1], na[2] + nb[2]]);
                let scale = if o.even { shell_mid32(na, nb) } else { 1.0 };
                let relative = if o.relative { (length(a) + length(b)) / 2.0 } else { 1.0 };
                bisector.map(|x| x * scale * relative)
            }
            [a] => {
                let na = tangent(a);
                let direction = if o.even {
                    let at = fans.iter().copied().find(|&k| fan[k] == r && (mesh.corner_edges[k] == a || mesh.corner_edges[prev(k)] == a)).unwrap_or(c);
                    let other = if inset_corner[mesh.corner_edges[at]].is_none() { mesh.corner_edges[at] } else { mesh.corner_edges[prev(at)] };
                    let [x, y] = mesh.edges[other];
                    let toward = unit32(sub(at32(if x == v { y } else { x }), p));
                    let scale = shell32(na, toward);
                    toward.map(|x| x * scale)
                } else {
                    na
                };
                direction.map(|x| x * if o.relative { length(a) } else { 1.0 })
            }
            [] => continue,
        };
        let thickness = o.thickness as f32;
        let copy = out.vertex(Vec3::from_array([0, 1, 2].map(|k| (p[k] + offset[k] * thickness) as f64)), &[(v, 1.0)]);
        moved.insert(r, copy);
        corner_vertex[c] = copy;
    }
    let mut corner_row: Vec<Row> = (0..mesh.corner_verts.len()).map(|c| smallvec::smallvec![(c, 1.0)]).collect();
    for (f, range) in ranges.iter().enumerate() {
        if selected[f] && range.clone().any(|c| corner_vertex[c] != mesh.corner_verts[c]) {
            let ring: Vec<Vec3> = range.clone().map(|c| mesh.p(mesh.corner_verts[c])).collect();
            for c in range.clone() {
                let at = Vec3::from_array(out.mesh.positions[corner_vertex[c]]);
                corner_row[c] = range.clone().zip(mean_value_weights(&ring, normals[f], at)).collect();
            }
        }
        let corners: Vec<(usize, Row)> = range.clone().map(|c| (corner_vertex[c], corner_row[c].clone())).collect();
        out.face(&[(f, 1.0)], &corners);
    }
    let mut stale = normals32.clone();
    for e in 0..ne {
        let Some(c) = inset_corner[e] else { continue };
        let n = next(c);
        let mut side = vec![(corner_vertex[n], corner_row[n].clone()), (corner_vertex[c], corner_row[c].clone())];
        if corner_vertex[c] != mesh.corner_verts[c] {
            side.push((mesh.corner_verts[c], smallvec::smallvec![(c, 1.0)]));
        }
        if corner_vertex[n] != mesh.corner_verts[n] {
            side.push((mesh.corner_verts[n], smallvec::smallvec![(n, 1.0)]));
        }
        if side.len() > 2 {
            out.face(&[(face_of[c], 1.0)], &side);
            stale.push(normals32[face_of[c]]);
        }
    }
    let mut used = vec![false; out.mesh.edges.len()];
    for &e in &out.mesh.corner_edges {
        used[e] = true;
    }
    let edges: Vec<bool> = (0..used.len()).map(|e| used[e] || (e < ne && users[e].is_empty())).collect();
    let inset_edge_verts: Vec<[usize; 2]> = (0..ne)
        .filter_map(|e| {
            let c = inset_corner[e]?;
            let n = next(c);
            let (va, vb) = (corner_vertex[c], corner_vertex[n]);
            Some(if mesh.corner_verts[c] == mesh.edges[e][0] { [va, vb] } else { [vb, va] })
        })
        .collect();
    let mut out = out.retain(&vec![true; out.mesh.positions.len()], &edges, &vec![true; out.mesh.face_sizes.len()]);
    if o.depth != 0.0 {
        region_depth(mesh, selected, &mut out, &fan_edges, &moved, &inset_edge_verts, o, |e| (normals32[face_of[inset_corner[e].unwrap()]], length(e)), &stale)?;
    }
    Ok(out)
}

/// Moves every vertex of the inset region (`out`'s first faces, flagged in `selected`) by `depth`
/// along its normal in float32: a split copy's is the sum of its inset edges' face normals, any
/// other the mesh's vertex normal. `even` scales by Blender's shell factor
/// (`BM_vert_calc_shell_factor`, against the stale face normals `stale`), `relative` by the mean
/// length of the vertex's inset edges (propagated inward across region edges from `inset_edge_verts`
/// via Blender's `bm_edge_info_average_length_fallback` for interior vertices).
fn region_depth(mesh: &IndexedMesh, selected: &[bool], out: &mut Sourced, fan_edges: &HashMap<usize, Vec<usize>>, moved: &HashMap<usize, usize>, inset_edge_verts: &[[usize; 2]], o: Inset, edge: impl Fn(usize) -> (F3, f32), stale: &[F3]) -> Result<(), String> {
    let ranges = out.mesh.faces();
    let region: Vec<usize> = (0..selected.len()).filter(|&f| selected[f]).collect();
    let corners: Vec<(usize, usize)> = {
        let mut corners: Vec<(usize, usize)> = mesh.faces().iter().enumerate().flat_map(|(f, r)| r.clone().map(move |c| (c, f))).collect();
        corners.sort_unstable_by_key(|&(c, _)| (mesh.corner_edges[c], c));
        corners
    };
    let original_no: Vec<F3> = mesh.faces().iter().map(|r| face_normal32(&r.clone().map(|c| mesh.positions[mesh.corner_verts[c]].map(|x| x as f32)).collect::<Vec<_>>())).collect();
    let original = vertex_normals32(mesh, &original_no, &corners);
    let mut normal: HashMap<usize, F3> = HashMap::new();
    let mut lengths: HashMap<usize, f32> = HashMap::new();
    for (r, &v) in moved {
        let edges = &fan_edges[r];
        let sum = edges.iter().fold([0.0f32; 3], |s, &e| {
            let n = edge(e).0;
            [s[0] + n[0], s[1] + n[1], s[2] + n[2]]
        });
        // Blender normalizes it once per inset edge ending at it, skipping a vector already of unit length.
        normal.insert(v, edges.iter().fold(sum, |n, _| if dot(n, n) != 1.0 { unit32(n) } else { n }));
        lengths.insert(v, edges.iter().map(|&e| edge(e).1).sum::<f32>() / edges.len() as f32);
    }
    let mut members: Vec<usize> = region.iter().flat_map(|&f| out.mesh.corner_verts[ranges[f].clone()].iter().copied()).collect();
    members.sort_unstable();
    members.dedup();
    for &v in &members {
        normal.entry(v).or_insert_with(|| original[v]);
    }
    if o.relative && members.iter().any(|v| !lengths.contains_key(v)) {
        // Blender's `bm_edge_info_average_length_fallback` (`bmo_inset.cc`): wave-propagate
        // inset-edge lengths from tagged boundary vertices inward across region edges.
        let nv_out = out.mesh.positions.len();
        let mut is_member = vec![false; nv_out];
        for &v in &members {
            is_member[v] = true;
        }
        let mut region_edge = vec![false; out.mesh.edges.len()];
        for &f in &region {
            for c in ranges[f].clone() {
                region_edge[out.mesh.corner_edges[c]] = true;
            }
        }
        let mut region_adj: Vec<Vec<usize>> = vec![Vec::new(); nv_out];
        for (e, &[a, b]) in out.mesh.edges.iter().enumerate() {
            if region_edge[e] && is_member[a] && is_member[b] {
                region_adj[a].push(b);
                region_adj[b].push(a);
            }
        }
        let mut length_accum = vec![0.0f32; nv_out];
        let mut count = vec![0i32; nv_out];
        let mut vert_stack: Vec<usize> = Vec::with_capacity(members.len());
        for &[a, b] in inset_edge_verts {
            for v in [a, b] {
                if is_member[v] && count[v] == 0 {
                    if let Some(&len) = lengths.get(&v) {
                        vert_stack.push(v);
                        count[v] = 1;
                        length_accum[v] = len;
                    }
                }
            }
        }
        while !vert_stack.is_empty() {
            let mut stack_index = vert_stack.len();
            while stack_index > 0 {
                stack_index -= 1;
                let v = vert_stack.swap_remove(stack_index);
                let avg = length_accum[v] / count[v] as f32;
                length_accum[v] = avg;
                count[v] = -1;
                for &v_other in &region_adj[v] {
                    if count[v_other] >= 0 {
                        if count[v_other] == 0 {
                            vert_stack.push(v_other);
                        }
                        count[v_other] += 1;
                        length_accum[v_other] += avg;
                    }
                }
            }
        }
        for &v in &members {
            lengths.entry(v).or_insert_with(|| if count[v] == -1 { length_accum[v] } else { 1.0 });
        }
    }
    let mut corners_of: HashMap<usize, Vec<usize>> = HashMap::new();
    for (c, &v) in out.mesh.corner_verts.iter().enumerate() {
        corners_of.entry(v).or_default().push(c);
    }
    let corner_face: Vec<usize> = ranges.iter().enumerate().flat_map(|(f, r)| std::iter::repeat_n(f, r.len())).collect();
    let depth = o.depth as f32;
    let moves: Vec<(usize, [f64; 3])> = members
        .iter()
        .map(|&v| {
            let no = normal[&v];
            let factor = if o.even {
                let (mut shells, mut angles) = (0.0f32, 0.0f32);
                for &c in &corners_of[&v] {
                    let (prev, at, next) = corner_ring(&out.mesh, &ranges[corner_face[c]], c);
                    let angle = corner_angle32(prev, at, next);
                    shells += shell32(no, stale[corner_face[c]]) * angle;
                    angles += angle;
                }
                if angles != 0.0 { shells / angles } else { 1.0 }
            } else {
                1.0
            };
            let relative = if o.relative { lengths.get(&v).copied().unwrap_or(1.0) } else { 1.0 };
            let (at, distance) = (out.mesh.positions[v].map(|x| x as f32), depth * relative * factor);
            (v, [0, 1, 2].map(|k| (at[k] + no[k] * distance) as f64))
        })
        .collect();
    for (v, position) in moves {
        out.mesh.positions[v] = position;
    }
    Ok(())
}

/// The `(previous, current, next)` positions in float32 around corner `c` of the face whose corners are `range`.
fn corner_ring(m: &IndexedMesh, range: &std::ops::Range<usize>, c: usize) -> (F3, F3, F3) {
    let p = |k: usize| m.positions[m.corner_verts[k]].map(|x| x as f32);
    (p(if c == range.start { range.end - 1 } else { c - 1 }), p(c), p(next_corner(range, c)))
}

/// `angle_v3v3v3` in float32 (`BM_loop_calc_face_angle`).
fn corner_angle32(prev: F3, v: F3, next: F3) -> f32 {
    angle_normalized32(unit32(sub(v, prev)), unit32(sub(v, next)))
}

/// `angle_v3v3` in float32.
fn angle32(a: F3, b: F3) -> f32 {
    angle_normalized32(unit32(a), unit32(b))
}

/// `angle_normalized_v3v3` in float32.
fn angle_normalized32(a: F3, b: F3) -> f32 {
    let half = |d: F3| (dot(d, d).sqrt() / 2.0).clamp(-1.0, 1.0).asin();
    if dot(a, b) >= 0.0 { 2.0 * half(sub(a, b)) } else { std::f32::consts::PI - 2.0 * half(sub(a, b.map(|x| -x))) }
}

/// Vertex normals as `BM_vert_calc_normal_ex` sums them over `corners` (`(corner, face)` in disk
/// order): each face's normal weighted by its `safe_acos_approx` corner angle.
fn vertex_normals32(m: &IndexedMesh, face_no: &[F3], corners: &[(usize, usize)]) -> Vec<F3> {
    let ranges = m.faces();
    let mut normal = vec![[0.0f32; 3]; m.positions.len()];
    for &(c, f) in corners {
        let (prev, v, next) = corner_ring(m, &ranges[f], c);
        let x = -dot(unit32(sub(v, prev)), unit32(sub(next, v)));
        let angle = safe_acos_approx(x);
        let n = &mut normal[m.corner_verts[c]];
        *n = [0, 1, 2].map(|k| n[k] + face_no[f][k] * angle);
    }
    normal.into_iter().map(unit32).collect()
}

/// Blender's Extrude Region and Shrink/Fatten in face select mode, in its float32: each vertex of
/// the extruded faces moves from where it was along the normal of its selected faces
/// (`BM_vert_calc_normal_ex`: each face's BMesh normal weighted by its `safe_acos_approx` corner
/// angle, summed in disk order, that is by the edge leaving the vertex and then by face) by `value`,
/// times with `even` its shell factor (`BM_vert_calc_shell_factor_ex`, exact corner angles).
pub fn extrude_shrink_fatten(mesh: &IndexedMesh, selected: &[bool], value: f64, even: bool) -> Result<Sourced, String> {
    let mut out = extrude_region(mesh, selected, |_| Vec3::ZERO)?;
    let m = &out.mesh;
    let p = |v: usize| m.positions[v].map(|x| x as f32);
    let ranges = m.faces();
    let mut face_no = vec![[0.0f32; 3]; ranges.len()];
    let mut corners: Vec<(usize, usize)> = Vec::new();
    for (f, range) in ranges.iter().enumerate().filter(|&(f, _)| selected.get(f) == Some(&true)) {
        let ring: Vec<F3> = range.clone().map(|c| p(m.corner_verts[c])).collect();
        face_no[f] = face_normal32(&ring);
        corners.extend(range.clone().map(|c| (c, f)));
    }
    corners.sort_unstable_by_key(|&(c, _)| (m.corner_edges[c], c));
    let nv = m.positions.len();
    let normal = vertex_normals32(m, &face_no, &corners);
    let mut shell = vec![(0.0f32, 0.0f32); nv];
    if even {
        for &(c, f) in &corners {
            let (prev, v, next) = corner_ring(m, &ranges[f], c);
            let angle = corner_angle32(prev, v, next);
            let s = &mut shell[m.corner_verts[c]];
            *s = (s.0 + shell32(normal[m.corner_verts[c]], face_no[f]) * angle, s.1 + angle);
        }
    }
    let mut on = vec![false; nv];
    for &(c, _) in &corners {
        on[m.corner_verts[c]] = true;
    }
    let moved: Vec<(usize, [f64; 3])> = (0..nv)
        .filter(|&v| on[v])
        .map(|v| {
            let factor = if even && shell[v].1 != 0.0 { shell[v].0 / shell[v].1 } else { 1.0 };
            let (at, distance) = (p(v), value as f32 * factor);
            (v, [0, 1, 2].map(|k| (at[k] + normal[v][k] * distance) as f64))
        })
        .collect();
    for (v, position) in moved {
        out.mesh.positions[v] = position;
    }
    Ok(out)
}

/// `extrude_region_move`: the selected faces move (each new vertex by `offset` of its old one) onto
/// new vertices and side quads join the region's boundary to its old outline; old vertices and
/// edges only the region used are dropped.
pub fn extrude_region(mesh: &IndexedMesh, selected: &[bool], offset: impl Fn(usize) -> Vec3) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.face_sizes.len(), "extrude")?;
    let (nv, ne) = (mesh.positions.len(), mesh.edges.len());
    let ranges = mesh.faces();
    let boundary = boundary_corners(mesh, |f| selected[f]);
    let mut region = vec![false; nv];
    let mut region_edge = vec![false; ne];
    for range in ranges.iter().enumerate().filter(|&(f, _)| selected[f]).map(|(_, r)| r) {
        for c in range.clone() {
            region[mesh.corner_verts[c]] = true;
            region_edge[mesh.corner_edges[c]] = true;
        }
    }
    let mut kept_edge: Vec<bool> = region_edge.iter().map(|&r| !r).collect();
    let unselected = ranges.iter().enumerate().filter(|&(f, _)| !selected[f]).flat_map(|(_, r)| r.clone());
    let mut keep_original = true;
    for c in unselected {
        keep_original &= !region_edge[mesh.corner_edges[c]];
        kept_edge[mesh.corner_edges[c]] = true;
    }
    for &(_, c) in &boundary {
        kept_edge[mesh.corner_edges[c]] = true;
    }
    if keep_original {
        kept_edge.fill(true);
    }
    let mut out = Sourced::start(mesh);
    let mut top = vec![usize::MAX; nv];
    // Blender duplicates the region's edges in order, each copying its first then its second
    // vertex when not yet copied (`bmo_mesh_copy` with only edges and faces as input).
    for (e, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(e, _)| region_edge[e]) {
        for v in [a, b] {
            if top[v] == usize::MAX {
                top[v] = out.vertex(mesh.p(v) + offset(v), &[(v, 1.0)]);
            }
        }
        out.edge(top[a], top[b], &[(e, 1.0)]);
    }
    for (f, range) in ranges.iter().cloned().enumerate() {
        out.copy_face(mesh, f, range, |v| if selected[f] { top[v] } else { v });
    }
    for (f, range) in ranges.iter().enumerate().filter(|&(f, _)| keep_original && selected[f]) {
        let flipped = range.clone().take(1).chain(range.clone().skip(1).rev());
        let corners: Vec<(usize, Row)> = flipped.map(|c| (mesh.corner_verts[c], smallvec::smallvec![(c, 1.0)])).collect();
        out.face(&[(f, 1.0)], &corners);
    }
    let users = mesh.edge_corners();
    let mut face_of = vec![0; mesh.corner_verts.len()];
    for (f, range) in ranges.iter().enumerate() {
        face_of[range.clone()].fill(f);
    }
    sides(&mut out, mesh, &boundary, &|_, v| v, &|_, v| top[v], false, |f, ca, cb| match users[mesh.corner_edges[ca]].iter().find(|&&c| !selected[face_of[c]]) {
        Some(&other) => other_face_corners(mesh, &ranges, &face_of, other, mesh.corner_verts[ca]),
        None => (f, ca, cb),
    });
    let edges: Vec<bool> = (0..out.mesh.edges.len()).map(|e| e >= ne || kept_edge[e]).collect();
    let mut verts: Vec<bool> = (0..out.mesh.positions.len()).map(|v| v >= nv || keep_original || !region[v]).collect();
    for (&[a, b], _) in out.mesh.edges.iter().zip(&edges).filter(|(_, &kept)| kept) {
        verts[a] = true;
        verts[b] = true;
    }
    let mut out = out.retain(&verts, &edges, &vec![true; out.mesh.face_sizes.len()]);
    out.select_faces((0..out.mesh.face_sizes.len()).map(|f| selected.get(f) == Some(&true)).collect());
    Ok(out)
}

/// `extrude_edges_move`: every selected edge sweeps by `offset` into a quad, wound against the face
/// already on that edge; the swept edges share one new vertex per old vertex.
pub fn extrude_edges(mesh: &IndexedMesh, selected: &[bool], offset: Vec3) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.edges.len(), "extrude")?;
    let users = mesh.edge_corners();
    let ranges = mesh.faces();
    let mut face_of = vec![0; mesh.corner_verts.len()];
    for (f, range) in ranges.iter().enumerate() {
        face_of[range.clone()].fill(f);
    }
    let mut out = Sourced::identity(mesh);
    let mut top = vec![usize::MAX; mesh.positions.len()];
    let mut swept = Vec::new();
    for (e, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(e, _)| selected[e]) {
        for v in [a, b] {
            if top[v] == usize::MAX {
                top[v] = out.vertex(mesh.p(v) + offset, &[(v, 1.0)]);
            }
        }
        swept.push(out.edge(top[a], top[b], &[(e, 1.0)]));
        let (a, b) = match users[e].first() {
            Some(&c) if mesh.corner_verts[c] == a => (b, a),
            _ => (a, b),
        };
        match users[e].first() {
            Some(&other) => {
                let (f, at_a, at_b) = other_face_corners(mesh, &ranges, &face_of, other, a);
                let (ra, rb): (Row, Row) = (smallvec::smallvec![(at_a, 1.0)], smallvec::smallvec![(at_b, 1.0)]);
                out.face(&[(f, 1.0)], &[(a, ra.clone()), (b, rb.clone()), (top[b], rb), (top[a], ra)]);
            }
            None => out.face(&[], &[(a, Row::new()), (b, Row::new()), (top[b], Row::new()), (top[a], Row::new())]),
        }
    }
    let mut edges = vec![false; out.mesh.edges.len()];
    for e in swept {
        edges[e] = true;
    }
    let verts = (0..out.mesh.positions.len()).map(|v| v >= mesh.positions.len()).collect();
    out.select = [Some(verts), Some(edges), Some(vec![false; out.mesh.face_sizes.len()])];
    Ok(out)
}
