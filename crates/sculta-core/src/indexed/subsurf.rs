//! The Subdivision Surface modifier, Catmull-Clark, on meshes with boundaries (Blender's boundary smoothing `ALL`): each level makes a face
//! point per face, an edge point per edge and a vertex point per vertex, and one quad per face corner. Edges of other than two faces and vertices
//! of other than two such edges take the boundary rules (edge midpoint; `(6v + a + b) / 8`; a corner stays). No creases, no UV smoothing:
//! corner values are interpolated linearly, and original edges' attributes are dropped.

use super::{IndexedMesh, Row, Sourced};
use crate::math::Vec3;
use std::collections::HashMap;

type Weighted = Vec<(usize, f64)>;

fn merged(mut row: Weighted) -> Weighted {
    row.sort_unstable_by_key(|r| r.0);
    row.dedup_by(|later, kept| later.0 == kept.0 && {
        kept.1 += later.1;
        true
    });
    row
}

fn point(mesh: &IndexedMesh, row: &[(usize, f64)]) -> Vec3 {
    row.iter().fold(Vec3::ZERO, |sum, &(v, w)| sum + mesh.p(v) * w)
}

fn once(mesh: &IndexedMesh) -> Result<Sourced, String> {
    mesh.validate()?;
    let faces = mesh.faces();
    let (n_verts, n_edges) = (mesh.positions.len(), mesh.edges.len());
    let mut edge_faces: Vec<Vec<usize>> = vec![vec![]; n_edges];
    let mut vertex_faces: Vec<Vec<usize>> = vec![vec![]; n_verts];
    for (f, range) in faces.iter().enumerate() {
        for c in range.clone() {
            edge_faces[mesh.corner_edges[c]].push(f);
            vertex_faces[mesh.corner_verts[c]].push(f);
        }
    }
    let mut vertex_edges: Vec<Vec<usize>> = vec![vec![]; n_verts];
    for (e, &[a, b]) in mesh.edges.iter().enumerate() {
        vertex_edges[a].push(e);
        vertex_edges[b].push(e);
    }
    let face_row = |f: usize| -> Weighted {
        let k = faces[f].len() as f64;
        faces[f].clone().map(|c| (mesh.corner_verts[c], 1.0 / k)).collect()
    };
    let other = |e: usize, v: usize| if mesh.edges[e][0] == v { mesh.edges[e][1] } else { mesh.edges[e][0] };
    let mut out = Sourced::default();
    for v in 0..n_verts {
        let edges = &vertex_edges[v];
        let boundary: Vec<usize> = edges.iter().copied().filter(|&e| edge_faces[e].len() != 2).collect();
        let n = edges.len() as f64;
        let row = if vertex_faces[v].is_empty() || (boundary.is_empty() && edges.len() < 3) {
            vec![(v, 1.0)]
        } else if boundary.is_empty() {
            let mut row = vec![(v, (n - 3.0) / n)];
            for &f in &vertex_faces[v] {
                row.extend(face_row(f).into_iter().map(|(u, w)| (u, w / (n * n))));
            }
            for &e in edges {
                row.extend([(v, 1.0 / (n * n)), (other(e, v), 1.0 / (n * n))]);
            }
            row
        } else if boundary.len() == 2 {
            vec![(v, 0.75), (other(boundary[0], v), 0.125), (other(boundary[1], v), 0.125)]
        } else {
            vec![(v, 1.0)]
        };
        let row = merged(row);
        out.vertex(point(mesh, &row), &row);
    }
    for (e, &[a, b]) in mesh.edges.iter().enumerate() {
        let row = match edge_faces[e].as_slice() {
            [f, g] => merged([(a, 0.25), (b, 0.25)].into_iter().chain(face_row(*f).into_iter().map(|(u, w)| (u, w / 4.0))).chain(face_row(*g).into_iter().map(|(u, w)| (u, w / 4.0))).collect()),
            _ => vec![(a, 0.5), (b, 0.5)],
        };
        out.vertex(point(mesh, &row), &row);
    }
    let mut face_point: HashMap<usize, usize> = HashMap::new();
    for f in 0..faces.len() {
        let row = face_row(f);
        face_point.insert(f, out.vertex(point(mesh, &row), &row));
    }
    for (f, range) in faces.iter().enumerate() {
        let corners: Vec<usize> = range.clone().collect();
        let k = corners.len();
        let centre: Row = corners.iter().map(|&c| (c, 1.0 / k as f64)).collect();
        for (i, &c) in corners.iter().enumerate() {
            let (next, previous) = (corners[(i + 1) % k], corners[(i + k - 1) % k]);
            let quad = [
                (mesh.corner_verts[c], smallvec::smallvec![(c, 1.0)]),
                (n_verts + mesh.corner_edges[c], smallvec::smallvec![(c, 0.5), (next, 0.5)]),
                (face_point[&f], centre.clone()),
                (n_verts + mesh.corner_edges[previous], smallvec::smallvec![(previous, 0.5), (c, 0.5)]),
            ];
            out.face(&[(f, 1.0)], &quad);
        }
    }
    Ok(out)
}

/// `levels` Catmull-Clark subdivisions of `mesh`.
pub fn subdivision_surface(mesh: &IndexedMesh, levels: usize) -> Result<Sourced, String> {
    let mut out = once(mesh)?;
    for _ in 1..levels {
        out = once(&out.mesh)?.over(&out);
    }
    Ok(out)
}
