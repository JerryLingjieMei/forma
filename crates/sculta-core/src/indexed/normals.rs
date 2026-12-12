//! Make Normals Consistent on closed shells.

use super::transform::flip_faces;
use super::{check, IndexedMesh, Sourced};
use crate::math::Vec3;

/// `mesh.normals_make_consistent` over the `selected` faces when each connected shell of them is
/// closed (every edge of its faces joins exactly two selected faces): the shell's faces are made to
/// agree, then point out of the shell (into it with `inside`) by the sign of its volume, which is
/// where Blender's outermost-face test ends on a closed shell. A flipped face keeps its first
/// corner, as in `flip_faces`. An open or non-manifold shell, a shell that cannot be oriented and a
/// shell without volume are refused.
pub fn recalc_normals(mesh: &IndexedMesh, selected: &[bool], inside: bool) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.face_sizes.len(), "recalc_normals")?;
    let ranges = mesh.faces();
    // Per edge, its faces and whether each walks it from its first vertex to its second.
    let mut users: Vec<Vec<(usize, bool)>> = vec![Vec::new(); mesh.edges.len()];
    for (f, range) in ranges.iter().enumerate() {
        for c in range.clone() {
            let next = if c + 1 == range.end { range.start } else { c + 1 };
            let forward = mesh.corner_verts[c] == mesh.edges[mesh.corner_edges[c]][0] && mesh.corner_verts[next] == mesh.edges[mesh.corner_edges[c]][1];
            users[mesh.corner_edges[c]].push((f, forward));
        }
    }
    let mut flip = vec![false; ranges.len()];
    let mut seen = vec![false; ranges.len()];
    for start in (0..ranges.len()).filter(|&f| selected[f]) {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut shell = vec![start];
        let mut at = 0;
        while at < shell.len() {
            let f = shell[at];
            at += 1;
            for c in ranges[f].clone() {
                let edge = &users[mesh.corner_edges[c]];
                if edge.len() != 2 || !edge.iter().all(|&(g, _)| selected[g]) {
                    return Err("unsupported: normals_make_consistent on an open or non-manifold shell".into());
                }
                let (g, g_forward) = *edge.iter().find(|&&(g, _)| g != f).ok_or("unsupported: normals_make_consistent over a self-adjacent face")?;
                let f_forward = edge.iter().find(|&&(h, _)| h == f).map(|&(_, forward)| forward).unwrap_or_default() != flip[f];
                // `g` must walk the shared edge against `f`'s walk.
                let flipped = g_forward == f_forward;
                if seen[g] {
                    if flip[g] != flipped {
                        return Err("unsupported: normals_make_consistent on a shell that cannot be oriented".into());
                    }
                } else {
                    seen[g] = true;
                    flip[g] = flipped;
                    shell.push(g);
                }
            }
        }
        let volume: f64 = shell
            .iter()
            .map(|&f| {
                let mut ring: Vec<Vec3> = mesh.corner_verts[ranges[f].clone()].iter().map(|&v| mesh.p(v)).collect();
                if flip[f] {
                    ring[1..].reverse();
                }
                (1..ring.len() - 1).map(|k| ring[0].dot(ring[k].cross(ring[k + 1]))).sum::<f64>() / 6.0
            })
            .sum();
        let extent = shell.iter().flat_map(|&f| mesh.corner_verts[ranges[f].clone()].iter()).fold(0.0f64, |m, &v| m.max(mesh.p(v).len()));
        if volume.abs() <= 1e-12 * extent.powi(3) {
            return Err("unsupported: normals_make_consistent on a shell without volume".into());
        }
        if (volume > 0.0) == inside {
            shell.iter().for_each(|&f| flip[f] = !flip[f]);
        }
    }
    flip_faces(mesh, &flip)
}
