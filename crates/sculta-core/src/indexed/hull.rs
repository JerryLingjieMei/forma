//! Convex hull by farthest-point insertion.

use super::{IndexedMesh, Row, Sourced};
use crate::math::Vec3;
use std::collections::{BTreeSet, HashMap, HashSet};

/// `mesh.convex_hull` of every vertex, as outward triangles over the hull's corners, joined into
/// quads as `join_triangles` does when `join` is given as `(face_threshold, shape_threshold)`. Each step
/// inserts the point farthest outside the hull, ties broken by distance from the centre: the
/// maximum of a strictly convex score over a hull face is one of its corners, so no point lying
/// on the hull becomes a vertex. Fewer than four non-coplanar points are refused.
pub fn convex_hull(mesh: &IndexedMesh, join: Option<(f64, f64)>) -> Result<Sourced, String> {
    mesh.validate()?;
    let p: Vec<Vec3> = (0..mesh.positions.len()).map(|v| mesh.p(v)).collect();
    let centre = p.iter().fold(Vec3::ZERO, |s, &q| s + q) * (1.0 / p.len().max(1) as f64);
    let scale = p.iter().fold(0.0f64, |m, &q| m.max((q - centre).len()));
    let eps = 1e-10 * scale.max(f64::MIN_POSITIVE);
    // The point with the largest `score`, among near-ties the one farthest from the centre.
    let farthest = |score: &dyn Fn(Vec3) -> f64| -> Option<(usize, f64)> {
        let best = p.iter().map(|&q| score(q)).fold(f64::NEG_INFINITY, f64::max);
        let tied = (0..p.len()).filter(|&v| score(p[v]) >= best - eps);
        tied.max_by(|&a, &b| (p[a] - centre).len().total_cmp(&(p[b] - centre).len())).map(|v| (v, best))
    };
    let degenerate = || "convex_hull: the points are coplanar or fewer than four".to_string();
    let (a, _) = farthest(&|q| (q - centre).len()).ok_or_else(degenerate)?;
    let (b, _) = farthest(&|q| (q - p[a]).len()).ok_or_else(degenerate)?;
    let (c, _) = farthest(&|q| (q - p[a]).cross(p[b] - p[a]).len()).ok_or_else(degenerate)?;
    let normal = (p[b] - p[a]).cross(p[c] - p[a]).normalized();
    let (d, height) = farthest(&|q| (q - p[a]).dot(normal).abs()).ok_or_else(degenerate)?;
    if height <= eps {
        return Err(degenerate());
    }
    let plane = |t: [usize; 3]| (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]).normalized();
    let outside = |t: [usize; 3], q: Vec3| (q - p[t[0]]).dot(plane(t));
    let mut tris = if (p[d] - p[a]).dot(normal) > 0.0 { vec![[a, c, b], [a, b, d], [b, c, d], [c, a, d]] } else { vec![[a, b, c], [a, d, b], [b, d, c], [c, d, a]] };
    loop {
        let (q, distance) = farthest(&|q| tris.iter().map(|&t| outside(t, q)).fold(f64::NEG_INFINITY, f64::max)).ok_or_else(degenerate)?;
        if distance <= eps {
            break;
        }
        let (visible, kept): (Vec<[usize; 3]>, Vec<[usize; 3]>) = tris.iter().partition(|&&t| outside(t, p[q]) > eps);
        let edges: HashSet<(usize, usize)> = visible.iter().flat_map(|t| (0..3).map(move |k| (t[k], t[(k + 1) % 3]))).collect();
        tris = kept;
        tris.extend(edges.iter().filter(|&&(u, w)| !edges.contains(&(w, u))).map(|&(u, w)| [u, w, q]));
        tris.sort_unstable();
    }
    let mut index = vec![usize::MAX; p.len()];
    let mut out = Sourced::default();
    for v in tris.iter().flatten().copied().collect::<BTreeSet<_>>() {
        index[v] = out.vertex(p[v], &[(v, 1.0)]);
    }
    for face in join.map_or_else(|| tris.iter().map(|t| t.to_vec()).collect(), |(face, shape)| joined(&p, &tris, face, shape)) {
        out.face(&[], &face.into_iter().map(|v| (index[v], Row::new())).collect::<Vec<_>>());
    }
    out.select_faces(vec![true; out.mesh.face_sizes.len()]);
    Ok(out)
}

/// Blender's `join_triangles` over outward triangles (no topology influence): an edge between two
/// triangles is a candidate when their normals differ by at most `face_threshold`, the quad is not
/// flipped and every corner is within `shape_threshold` of a right angle; candidates join greedily
/// by Blender's quad error (normal difference, corner squareness, concavity).
fn joined(p: &[Vec3], tris: &[[usize; 3]], face_threshold: f64, shape_threshold: f64) -> Vec<Vec<usize>> {
    let normal = |a: usize, b: usize, c: usize| (p[b] - p[a]).cross(p[c] - p[a]).normalized();
    let angle = |a: Vec3, b: Vec3| a.dot(b).clamp(-1.0, 1.0).acos();
    let mut owner: HashMap<(usize, usize), usize> = HashMap::new();
    for (t, tri) in tris.iter().enumerate() {
        for k in 0..3 {
            owner.insert((tri[k], tri[(k + 1) % 3]), t);
        }
    }
    let mut candidates: Vec<(f64, usize, usize, [usize; 4])> = Vec::new();
    for (a, tri) in tris.iter().enumerate() {
        for k in 0..3 {
            let (u, w, x) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
            let Some(&b) = owner.get(&(w, u)).filter(|&&b| b > a) else { continue };
            let y = tris[b].iter().copied().find(|&v| v != u && v != w).unwrap();
            let quad = [u, y, w, x];
            let [v1, v2, v3, v4] = quad.map(|v| p[v]);
            let d = [v1 - v2, v2 - v3, v3 - v4, v4 - v1];
            let flipped = d[0].cross(d[1]).dot(d[2].cross(d[3])) < 0.0 || d[1].cross(d[2]).dot(d[3].cross(d[0])) < 0.0;
            let sides = d.map(|e| e.normalized());
            let off_square = |i: usize| (angle(sides[i], sides[(i + 1) % 4]) - std::f64::consts::FRAC_PI_2).abs();
            if normal(u, w, x).dot(normal(w, u, y)) < face_threshold.cos() || flipped || (0..4).any(|i| off_square(i) > shape_threshold) {
                continue;
            }
            let tri_normal = |a: Vec3, b: Vec3, c: Vec3| (b - a).cross(c - a).normalized();
            let bent = (angle(tri_normal(v1, v2, v3), tri_normal(v1, v3, v4)) + angle(tri_normal(v2, v3, v4), tri_normal(v4, v1, v2))) / std::f64::consts::TAU;
            let square = (0..4).map(off_square).sum::<f64>() / std::f64::consts::TAU;
            let area = |a: Vec3, b: Vec3, c: Vec3| (b - a).cross(c - a).len() / 2.0;
            let (area_a, area_b) = (area(v1, v2, v3) + area(v1, v3, v4), area(v2, v3, v4) + area(v4, v1, v2));
            let concave = if area_a.max(area_b) > 0.0 { 1.0 - area_a.min(area_b) / area_a.max(area_b) } else { 1.0 };
            candidates.push((bent + square + concave, a, b, quad));
        }
    }
    candidates.sort_by(|x, y| x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))));
    let mut used = vec![false; tris.len()];
    let mut faces = Vec::new();
    for (_, a, b, quad) in candidates {
        if !used[a] && !used[b] {
            used[a] = true;
            used[b] = true;
            faces.push(quad.to_vec());
        }
    }
    faces.extend(tris.iter().zip(&used).filter(|(_, &u)| !u).map(|(t, _)| t.to_vec()));
    faces
}
