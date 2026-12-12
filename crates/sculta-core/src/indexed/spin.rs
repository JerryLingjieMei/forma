//! Spin in Duplicate mode: copies of the whole mesh turned about an axis.

use super::{IndexedMesh, Row, Sourced};
use crate::math::Vec3;

/// `mul_m4_v3` in float32: `m[c][r]` is row `r` of column `c`, the fourth column the translation.
fn apply(m: &[[f32; 3]; 4], v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| v[0] * m[0][r] + v[1] * m[1][r] + m[2][r] * v[2] + m[3][r])
}

/// `axis_angle_normalized_to_mat3` in float32, its sine and cosine correctly rounded.
fn rotation(axis: [f32; 3], angle: f32) -> [[f32; 3]; 3] {
    let (si, co) = ((angle as f64).sin() as f32, (angle as f64).cos() as f32);
    let ico = 1.0 - co;
    let nsi = axis.map(|a| a * si);
    let (n00, n01, n11) = ((axis[0] * axis[0]) * ico, (axis[0] * axis[1]) * ico, (axis[1] * axis[1]) * ico);
    let (n02, n12, n22) = ((axis[0] * axis[2]) * ico, (axis[1] * axis[2]) * ico, (axis[2] * axis[2]) * ico);
    [[n00 + co, n01 + nsi[2], n02 - nsi[1]], [n01 - nsi[2], n11 + co, n12 + nsi[0]], [n02 + nsi[1], n12 - nsi[0], n22 + co]]
}

/// `mesh.spin` with `dupli` over the whole mesh: copy `k` of `steps` is the mesh turned by the
/// float32 angle (negated, as the operator does) times `k / steps` about `axis` through the
/// origin, positions moved as Blender's transform does (a centre away from the origin takes
/// further translation steps whose float32 rounding is not reproduced). The copies follow the mesh in order, the
/// last one left selected.
pub fn spin_duplicate(mesh: &IndexedMesh, steps: usize, angle: f64, axis: [f64; 3]) -> Result<Sourced, String> {
    mesh.validate()?;
    if steps == 0 {
        return Err("spin needs at least one step".into());
    }
    let axis = axis.map(|a| a as f32);
    let length = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if length <= 0.0 {
        return Err("spin needs a non-zero axis".into());
    }
    let unit = axis.map(|a| a * (1.0 / length));
    let (nv, ranges) = (mesh.positions.len(), mesh.faces());
    let mut out = Sourced::identity(mesh);
    for k in 1..=steps {
        let turn = rotation(unit, -(angle as f32) * (k as f32 / steps as f32));
        let turned = [turn[0], turn[1], turn[2], [0.0; 3]];
        for (v, p) in mesh.positions.iter().enumerate() {
            let q = apply(&turned, p.map(|x| x as f32));
            out.vertex(Vec3::from_array(q.map(|x| x as f64)), &[(v, 1.0)]);
        }
        for (e, &[a, b]) in mesh.edges.iter().enumerate() {
            out.edge(a + k * nv, b + k * nv, &[(e, 1.0)]);
        }
        for (f, range) in ranges.iter().enumerate() {
            let corners: Vec<(usize, Row)> = range.clone().map(|c| (mesh.corner_verts[c] + k * nv, smallvec::smallvec![(c, 1.0)])).collect();
            out.face(&[(f, 1.0)], &corners);
        }
    }
    let last = |count: usize, per: usize| (0..count).map(|i| i >= count - per).collect::<Vec<bool>>();
    out.select = [
        Some(last(out.mesh.positions.len(), nv)),
        Some(last(out.mesh.edges.len(), mesh.edges.len())),
        Some(last(out.mesh.face_sizes.len(), mesh.face_sizes.len())),
    ];
    Ok(out)
}
