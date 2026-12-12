//! Poke Faces: a vertex at the centre of each selected face and a triangle fan around it.

use super::{check, mean_value_weights, newell, IndexedMesh, Row, Sourced};
use crate::math::Vec3;

/// `len_v3v3` in float32.
fn length(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d: [f32; 3] = std::array::from_fn(|k| a[k] - b[k]);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// A face's centre in float32 as `BM_face_calc_center_*` makes it: the median weighted by each
/// corner's two edge lengths, the plain median or the bounding box centre.
fn centre(ring: &[[f32; 3]], mode: &str) -> Result<[f32; 3], String> {
    let n = ring.len();
    match mode {
        "MEDIAN_WEIGHTED" => {
            let (mut sum, mut total) = ([0.0f32; 3], 0.0f32);
            let mut previous = length(ring[n - 1], ring[0]);
            for k in 0..n {
                let current = length(ring[k], ring[(k + 1) % n]);
                let weight = current + previous;
                (0..3).for_each(|a| sum[a] += ring[k][a] * weight);
                total += weight;
                previous = current;
            }
            if total == 0.0 {
                return centre(ring, "MEDIAN");
            }
            let scale = 1.0 / total;
            Ok(sum.map(|x| x * scale))
        }
        "MEDIAN" => {
            let mut sum = [0.0f32; 3];
            ring.iter().for_each(|p| (0..3).for_each(|a| sum[a] += p[a]));
            let scale = 1.0 / n as f32;
            Ok(sum.map(|x| x * scale))
        }
        "BOUNDS" => Ok(std::array::from_fn(|a| {
            let (low, high) = ring.iter().fold((f32::MAX, -f32::MAX), |(l, h), p| (l.min(p[a]), h.max(p[a])));
            0.5 * (low + high)
        })),
        other => Err(format!("unsupported: poke center mode {other}")),
    }
}

/// `mesh.poke` with no offset over the `selected` faces: the other faces keep their place, each
/// poked face becomes one triangle per corner (corner, next corner, centre) after them, the centre
/// vertex and its corners taking the face's values by mean value weights, and the new faces with
/// their vertices and edges are the selection.
pub fn poke(mesh: &IndexedMesh, selected: &[bool], mode: &str) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.face_sizes.len(), "poke")?;
    let mut out = Sourced::start(mesh);
    let ranges = mesh.faces();
    for (f, range) in ranges.iter().enumerate().filter(|&(f, _)| !selected[f]) {
        out.copy_face(mesh, f, range.clone(), |v| v);
    }
    let kept = out.mesh.face_sizes.len();
    for (f, range) in ranges.iter().enumerate().filter(|&(f, _)| selected[f]) {
        let ring: Vec<[f32; 3]> = range.clone().map(|c| mesh.positions[mesh.corner_verts[c]].map(|x| x as f32)).collect();
        let at = centre(&ring, mode)?;
        let wide: Vec<Vec3> = range.clone().map(|c| mesh.p(mesh.corner_verts[c])).collect();
        let p = Vec3::from_array(at.map(|x| x as f64));
        let weights = mean_value_weights(&wide, newell(&wide), p);
        let vertex_row: Vec<(usize, f64)> = range.clone().zip(&weights).map(|(c, &w)| (mesh.corner_verts[c], w)).collect();
        let middle = out.vertex(p, &vertex_row);
        let corner_row: Row = range.clone().zip(&weights).map(|(c, &w)| (c, w)).collect();
        for c in range.clone() {
            let next = if c + 1 == range.end { range.start } else { c + 1 };
            let corners = [
                (mesh.corner_verts[c], smallvec::smallvec![(c, 1.0)]),
                (mesh.corner_verts[next], smallvec::smallvec![(next, 1.0)]),
                (middle, corner_row.clone()),
            ];
            out.face(&[(f, 1.0)], &corners);
        }
    }
    let total = out.mesh.face_sizes.len();
    out.select_faces((0..total).map(|f| f >= kept).collect());
    Ok(out)
}
