//! Make Normals Consistent: `bmo_recalc_face_normals_exec` in Blender's float32.

use super::sample::{cross, dot, newell, sub, F3};
use super::transform::flip_faces;
use super::{check, IndexedMesh, Sourced};

/// `normalize_v3`: the unit vector and the length, zero when `d <= 1e-35`.
fn normalize(a: F3) -> (F3, f32) {
    let d = dot(a, a);
    if d > 1.0e-35 {
        let d = d.sqrt();
        (a.map(|x| x * (1.0 / d)), d)
    } else {
        ([0.0; 3], 0.0)
    }
}

/// The outermost loop of a group of faces: Blender's `recalc_face_normals_find_index`. `faces` are the
/// group's faces in its walk order; returns the index in it of the face that holds the loop and whether
/// that face points toward the group's area weighted center.
pub(super) fn find_start(mesh: &IndexedMesh, faces: &[usize], ranges: &[std::ops::Range<usize>]) -> (usize, bool) {
    let eps = f32::EPSILON;
    let p = |c: usize| mesh.positions[mesh.corner_verts[c]].map(|x| x as f32);
    let length = |a: F3, b: F3| {
        let d = sub(b, a);
        dot(d, d).sqrt()
    };
    let (mut cent, mut area_sum) = ([0.0f32; 3], 0.0f32);
    let cent_fac = 1.0 / faces.len() as f32;
    for &f in faces {
        let r = &ranges[f];
        let ring: Vec<F3> = r.clone().map(p).collect();
        let mut n = [0.0f32; 3];
        let mut prev = ring[ring.len() - 1];
        for &curr in &ring {
            n[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
            n[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
            n[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
            prev = curr;
        }
        let area = dot(n, n).sqrt() * 0.5;
        let (mut f_cent, mut total) = ([0.0f32; 3], 0.0f32);
        let mut w_prev = length(ring[ring.len() - 1], ring[0]);
        for k in 0..ring.len() {
            let w_curr = length(ring[k], ring[(k + 1) % ring.len()]);
            let w = w_curr + w_prev;
            f_cent = [0, 1, 2].map(|i| f_cent[i] + ring[k][i] * w);
            total += w;
            w_prev = w_curr;
        }
        if total != 0.0 {
            f_cent = f_cent.map(|x| x * (1.0 / total));
        }
        cent = [0, 1, 2].map(|i| cent[i] + f_cent[i] * (cent_fac * area));
        area_sum += area;
    }
    if area_sum != 0.0 {
        cent = cent.map(|x| x * (1.0 / area_sum));
    }
    let (mut best, mut best_edge, mut best_loop) = (eps, -f32::MAX, -f32::MAX);
    let (mut start, mut flip) = (0, false);
    for (i, &f) in faces.iter().enumerate() {
        let r = &ranges[f];
        let face_no = newell(&r.clone().map(p).collect::<Vec<_>>());
        for c in r.clone() {
            let (next, prev) = (if c + 1 == r.end { r.start } else { c + 1 }, if c == r.start { r.end - 1 } else { c - 1 });
            let mut dir = sub(p(c), cent);
            let dist_sq = dot(dir, dir);
            let better_dist = dist_sq > best;
            if !(better_dist || dist_sq == best) {
                continue;
            }
            let scale = 1.0 / dist_sq.sqrt();
            dir = dir.map(|x| x * scale);
            let (to_next, next_len) = normalize(sub(p(next), p(c)));
            let (to_prev, prev_len) = normalize(sub(p(prev), p(c)));
            if !(next_len > eps && prev_len > eps) {
                continue;
            }
            let edge_dot = dot(dir, to_next).max(dot(dir, to_prev));
            let better_edge = edge_dot > best_edge;
            if !(better_dist || better_edge || edge_dot == best_edge) {
                continue;
            }
            let (mut loop_dir, loop_len) = normalize(cross(to_next, to_prev));
            if loop_len > eps {
                if dot(loop_dir, face_no) < 0.0 {
                    loop_dir = loop_dir.map(|x| -x);
                }
                let loop_dot = dot(dir, loop_dir);
                if better_dist || better_edge || loop_dot.abs() > best_loop {
                    (best, best_edge, best_loop) = (dist_sq, edge_dot, loop_dot.abs());
                    start = i;
                    flip = loop_dot < 0.0;
                }
            }
        }
    }
    (start, flip)
}

/// `mesh.normals_make_consistent` over the `selected` faces. Faces connect across edges of exactly
/// two faces, selected or not; in each such group the walk starts at the face holding the outermost
/// loop, set to point away from the group's center, and every other face follows its winding; only
/// selected faces are flipped. `inside` then reverses every selected face. A flipped face keeps its
/// first corner, as in `flip_faces`.
pub fn recalc_normals(mesh: &IndexedMesh, selected: &[bool], inside: bool) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.face_sizes.len(), "recalc_normals")?;
    let ranges = mesh.faces();
    // Per edge, the `(face, corner)` of each use.
    let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); mesh.edges.len()];
    for (f, range) in ranges.iter().enumerate() {
        for c in range.clone() {
            users[mesh.corner_edges[c]].push((f, c));
        }
    }
    // The face across the manifold edge of corner `c`, with its corner.
    let across = |f: usize, c: usize| -> Option<(usize, usize)> {
        let edge = &users[mesh.corner_edges[c]];
        if edge.len() == 2 { edge.iter().copied().find(|&(g, k)| (g, k) != (f, c)) } else { None }
    };
    let mut flip = vec![false; ranges.len()];
    let mut grouped = vec![false; ranges.len()];
    for first in 0..ranges.len() {
        if grouped[first] {
            continue;
        }
        let mut stack = vec![first];
        let mut faces = Vec::new();
        grouped[first] = true;
        while let Some(f) = stack.pop() {
            faces.push(f);
            for c in ranges[f].clone() {
                if let Some((g, _)) = across(f, c) {
                    if !grouped[g] {
                        grouped[g] = true;
                        stack.push(g);
                    }
                }
            }
        }
        if !faces.iter().any(|&f| selected[f]) {
            continue;
        }
        let (start, start_flip) = find_start(mesh, &faces, &ranges);
        let mut state = vec![None; ranges.len()];
        state[faces[start]] = Some(start_flip);
        let mut stack = vec![faces[start]];
        while let Some(f) = stack.pop() {
            let here = state[f].unwrap_or_default();
            for c in ranges[f].clone() {
                if let Some((g, k)) = across(f, c) {
                    if state[g].is_none() {
                        state[g] = Some((mesh.corner_verts[k] == mesh.corner_verts[c]) != here);
                        stack.push(g);
                    }
                }
            }
        }
        for &f in &faces {
            flip[f] = selected[f] && state[f].unwrap_or_default();
        }
    }
    for f in 0..ranges.len() {
        flip[f] ^= inside && selected[f];
    }
    flip_faces(mesh, &flip)
}
