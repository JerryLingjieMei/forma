//! Rigid edits: face flips, applied object transforms and linear arrays.

use super::{check, cut, merge, IndexedMesh, Row, Sourced};
use crate::math::Vec3;

type M3 = [[f64; 3]; 3];
/// A Blender `float[3][3]`: `m[c][r]` is row `r` of column (axis) `c`.
type B3 = [[f32; 3]; 3];
const UNIT: B3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// Each Euler order's axes and parity (`rotOrders`: `XYZ`, `XZY`, `YXZ`, `YZX`, `ZXY`, `ZYX`).
const ORDERS: [([usize; 3], bool); 6] = [([0, 1, 2], false), ([0, 2, 1], true), ([1, 0, 2], true), ([1, 2, 0], false), ([2, 0, 1], false), ([2, 1, 0], true)];

fn det(m: &M3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

// Blender's float32 matrix routines, term for term, so an applied transform lands on its bits.

/// `mul_m3_m3m3`: `a * b`.
fn mul(a: &B3, b: &B3) -> B3 {
    std::array::from_fn(|c| std::array::from_fn(|r| b[c][0] * a[0][r] + b[c][1] * a[1][r] + b[c][2] * a[2][r]))
}

/// `mul_v3_m3v3`: `m * v`.
fn apply(m: &B3, v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| m[0][r] * v[0] + m[1][r] * v[1] + m[2][r] * v[2])
}

/// `invert_m3_m3`: the adjoint over the determinant (the adjoint alone when it is zero).
fn inverse(m: &B3) -> B3 {
    let mut adjoint = [
        [m[1][1] * m[2][2] - m[1][2] * m[2][1], -m[0][1] * m[2][2] + m[0][2] * m[2][1], m[0][1] * m[1][2] - m[0][2] * m[1][1]],
        [-m[1][0] * m[2][2] + m[1][2] * m[2][0], m[0][0] * m[2][2] - m[0][2] * m[2][0], -m[0][0] * m[1][2] + m[0][2] * m[1][0]],
        [m[1][0] * m[2][1] - m[1][1] * m[2][0], -m[0][0] * m[2][1] + m[0][1] * m[2][0], m[0][0] * m[1][1] - m[0][1] * m[1][0]],
    ];
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[1][0] * (m[0][1] * m[2][2] - m[0][2] * m[2][1]) + m[2][0] * (m[0][1] * m[1][2] - m[0][2] * m[1][1]);
    if det != 0.0 {
        let scale = 1.0 / det;
        adjoint = adjoint.map(|column| column.map(|x| x * scale));
    }
    adjoint
}

/// `eulO_to_mat3`, in double.
fn euler(e: [f32; 3], mode: i32) -> B3 {
    let ([i, j, k], parity) = ORDERS[(mode - 1) as usize];
    let sign = if parity { -1.0 } else { 1.0 };
    let (ti, tj, th) = (sign * e[i] as f64, sign * e[j] as f64, sign * e[k] as f64);
    let (ci, cj, ch, si, sj, sh) = (ti.cos(), tj.cos(), th.cos(), ti.sin(), tj.sin(), th.sin());
    let (cc, cs, sc, ss) = (ci * ch, ci * sh, si * ch, si * sh);
    let mut m = [[0.0f32; 3]; 3];
    m[i][i] = (cj * ch) as f32;
    m[j][i] = (sj * sc - cs) as f32;
    m[k][i] = (sj * cc + ss) as f32;
    m[i][j] = (cj * sh) as f32;
    m[j][j] = (sj * ss + cc) as f32;
    m[k][j] = (sj * cs - sc) as f32;
    m[i][k] = (-sj) as f32;
    m[j][k] = (cj * si) as f32;
    m[k][k] = (cj * ci) as f32;
    m
}

/// `normalize_qt_qt` then `quat_to_mat3` (in double) of quaternion `w, x, y, z`; a zero
/// quaternion normalizes to `(0, 1, 0, 0)`, as Blender's does.
fn quaternion(q: [f32; 4]) -> B3 {
    let length = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let q = if length != 0.0 { q.map(|c| c * (1.0 / length)) } else { [0.0, 1.0, 0.0, 0.0] };
    let [q0, q1, q2, q3] = q.map(|c| std::f64::consts::SQRT_2 * c as f64);
    let (qda, qdb, qdc, qaa, qab, qac, qbb, qbc, qcc) = (q0 * q1, q0 * q2, q0 * q3, q1 * q1, q1 * q2, q1 * q3, q2 * q2, q2 * q3, q3 * q3);
    [
        [(1.0 - qbb - qcc) as f32, (qdc + qab) as f32, (-qdb + qac) as f32],
        [(-qdc + qab) as f32, (1.0 - qaa - qcc) as f32, (qda + qbc) as f32],
        [(qdb + qac) as f32, (-qda + qbc) as f32, (1.0 - qaa - qbb) as f32],
    ]
}

/// An object's placement as Blender stores it: location, delta location, rotation mode (0
/// quaternion, 1-6 Euler orders), Euler, delta Euler, quaternion, delta quaternion, scale, delta scale.
pub type Placement = ([f64; 3], [f64; 3], i32, [f64; 3], [f64; 3], [f64; 4], [f64; 4], [f64; 3], [f64; 3]);

/// `object.transform_apply` (`apply_objects_internal`) in Blender's float32 arithmetic: the affine
/// map (rows `[m00, m01, m02, t0]`, ...) that moves the applied parts of the object's matrix into
/// its positions (location kept as the unapplied parts see it), and whether it mirrors, which flips
/// faces. The caller maps its positions with [`affine`]'s arithmetic.
pub fn transform_apply(object: Placement, location: bool, rotation: bool, scale: bool) -> Result<([[f64; 4]; 3], bool), String> {
    let (loc, dloc, mode, rot, drot, q, dq, s, ds) = object;
    let f3 = |v: [f64; 3]| v.map(|x| x as f32);
    let f4 = |v: [f64; 4]| v.map(|x| x as f32);
    // `BKE_object_rot_to_mat3` with the delta, `BKE_object_scale_to_mat3`, `BKE_object_to_mat3`.
    let rotation_matrix = match mode {
        0 => mul(&quaternion(f4(dq)), &quaternion(f4(q))),
        1..=6 => mul(&euler(f3(drot), mode), &euler(f3(rot), mode)),
        _ => return Err(format!("unsupported: transform_apply rotation mode {mode} (axis-angle) is not supported")),
    };
    let mut scale_matrix = [[0.0f32; 3]; 3];
    for i in 0..3 {
        scale_matrix[i][i] = s[i] as f32 * ds[i] as f32;
    }
    let object_matrix = mul(&rotation_matrix, &scale_matrix);
    let mut rs = match (rotation, scale) {
        (true, true) => object_matrix,
        (false, true) => scale_matrix,
        (true, false) => mul(&mul(&inverse(&scale_matrix), &rotation_matrix), &scale_matrix),
        (false, false) => UNIT,
    };
    let mut t = [0.0f32; 3];
    if location {
        t = std::array::from_fn(|i| loc[i] as f32 + dloc[i] as f32);
        if !(rotation && scale) {
            t = apply(&mul(&rs, &inverse(&object_matrix)), t);
        }
    }
    // Blender leaves the mesh alone when the map is within 1e-6 of identity in every entry.
    let near = |a: f32, b: f32| (a - b).abs() <= 1e-6;
    if (0..3).all(|c| (0..3).all(|r| near(rs[c][r], UNIT[c][r])) && near(t[c], 0.0)) {
        (rs, t) = (UNIT, [0.0; 3]);
    }
    let rows: [[f64; 4]; 3] = std::array::from_fn(|r| [rs[0][r] as f64, rs[1][r] as f64, rs[2][r] as f64, t[r] as f64]);
    Ok((rows, det(&rows.map(|row| [row[0], row[1], row[2]])) < 0.0))
}

/// Blender's Flip: each selected face keeps its first corner and reverses the rest.
pub fn flip_faces(mesh: &IndexedMesh, selected: &[bool]) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.face_sizes.len(), "flip")?;
    // The topology stays: a reversed face keeps its first corner, and a corner's edge runs to the
    // next corner of the new order, which is the edge that next corner had.
    let mut out = Sourced::identity(mesh);
    for (_, range) in mesh.faces().into_iter().enumerate().filter(|&(f, _)| selected[f]) {
        let order: Vec<usize> = range.clone().take(1).chain(range.clone().skip(1).rev()).collect();
        let size = order.len();
        for (k, &c) in order.iter().enumerate() {
            out.mesh.corner_verts[range.start + k] = mesh.corner_verts[c];
            out.mesh.corner_edges[range.start + k] = mesh.corner_edges[order[(k + 1) % size]];
            out.corner.sources[range.start + k] = c;
        }
    }
    Ok(out)
}

/// The Mirror modifier's default `bisect_threshold`.
const BISECT_THRESHOLD: f64 = 0.001;

/// `BKE_mesh_mirror_bisect_on_mirror_plane_for_modifier`: the part of `mesh` on the positive side of `axis`'s origin plane (the negative
/// with `flip`), cut along it, the vertices within the threshold snapped onto it; with the vertices and faces the cut made, which BMesh
/// leaves unselected (`BM_edge_split` and `BM_face_split` make them anew).
fn bisected(mesh: &IndexedMesh, axis: usize, flip: bool) -> Result<(Sourced, Vec<bool>, Vec<bool>), String> {
    let mut normal = [0.0; 3];
    normal[axis] = if flip { 1.0 } else { -1.0 };
    let all = vec![true; mesh.face_sizes.len()];
    let (mut out, fresh_faces) = cut::bisect_marked(mesh, &all, true, Vec3::ZERO, Vec3::from_array(normal), false, false, false, BISECT_THRESHOLD)?;
    let limit = BISECT_THRESHOLD as f32;
    let outer: Vec<bool> = out.mesh.positions.iter().map(|p| (if flip { p[axis] as f32 } else { -(p[axis] as f32) }) - limit > 0.0).collect();
    for p in out.mesh.positions.iter_mut().filter(|p| (p[axis] as f32).abs() < limit) {
        p[axis] = 0.0;
    }
    let fresh_verts: Vec<bool> = (0..outer.len()).map(|v| out.vertex.entries(v).count() > 1).collect();
    let kept_faces: Vec<bool> = out.mesh.faces().into_iter().map(|r| r.into_iter().all(|c| !outer[out.mesh.corner_verts[c]])).collect();
    let keep: Vec<bool> = outer.iter().map(|&o| !o).collect();
    let cleared = out.retain(&keep, &vec![true; out.mesh.edges.len()], &vec![true; out.mesh.face_sizes.len()]);
    let pick = |flags: Vec<bool>, kept: &[bool]| flags.into_iter().zip(kept).filter(|&(_, &k)| k).map(|(f, _)| f).collect();
    Ok((cleared, pick(fresh_verts, &keep), pick(fresh_faces, &kept_faces)))
}

/// The Mirror modifier (`BKE_mesh_mirror_apply_mirror_on_axis`): for each axis in order, the mesh so far (first bisected along the axis plane
/// where `bisect` asks, keeping the negative side with `flip`) and a copy mirrored through that axis's origin plane, its faces reversed with
/// their first corner kept. With a `merge` distance each vertex lying within it of its mirror image merges with it, the original surviving.
/// The result's selection is the input's carried through, less what the bisect made.
pub fn mirror(mesh: &IndexedMesh, axes: [bool; 3], bisect: [bool; 3], flip: [bool; 3], merge: Option<f64>) -> Result<Sourced, String> {
    mesh.validate()?;
    let mut out = Sourced::identity(mesh);
    let mut select = std::mem::take(&mut out.mesh.select);
    for axis in (0..3).filter(|&axis| axes[axis]) {
        if bisect[axis] {
            // BMesh's conversion selects the vertices and edges of every selected face.
            let counts = [out.mesh.positions.len(), out.mesh.edges.len(), out.mesh.face_sizes.len()];
            select.iter_mut().zip(counts).for_each(|(table, count)| table.resize(count, false));
            let chosen: Vec<_> = out.mesh.faces().into_iter().enumerate().filter(|&(f, _)| select[2][f]).map(|(_, r)| r).collect();
            for range in chosen {
                for c in range {
                    select[0][out.mesh.corner_verts[c]] = true;
                    select[1][out.mesh.corner_edges[c]] = true;
                }
            }
            let (cut, fresh_verts, fresh_faces) = bisected(&out.mesh, axis, flip[axis])?;
            select = [0, 1, 2].map(|d| cut.carried(d, &select[d]));
            select[0].iter_mut().zip(&fresh_verts).filter(|(_, &fresh)| fresh).for_each(|(s, _)| *s = false);
            select[2].iter_mut().zip(&fresh_faces).filter(|(_, &fresh)| fresh).for_each(|(s, _)| *s = false);
            out = cut.over(&out);
        }
        let half = out.mesh.clone();
        let nv = half.positions.len();
        let mut doubled = Sourced::identity(&half);
        doubled.mesh.select = Default::default();
        for v in 0..nv {
            let mut p = half.positions[v];
            p[axis] = -p[axis];
            doubled.vertex(Vec3::from_array(p), &[(v, 1.0)]);
        }
        for (e, &[a, b]) in half.edges.iter().enumerate() {
            doubled.edge(a + nv, b + nv, &[(e, 1.0)]);
        }
        for (f, range) in half.faces().into_iter().enumerate() {
            let reversed = range.clone().take(1).chain(range.skip(1).rev());
            let corners: Vec<(usize, Row)> = reversed.map(|c| (half.corner_verts[c] + nv, smallvec::smallvec![(c, 1.0)])).collect();
            doubled.face(&[(f, 1.0)], &corners);
        }
        select = [0, 1, 2].map(|d| doubled.carried(d, &select[d]));
        out = doubled.over(&out);
        if let Some(distance) = merge {
            let limit = distance as f32 * distance as f32;
            let mut target: Vec<usize> = (0..2 * nv).collect();
            for v in 0..nv {
                let apart = (out.mesh.positions[v][axis] as f32) - (out.mesh.positions[nv + v][axis] as f32);
                if apart * apart < limit {
                    target[nv + v] = v;
                }
            }
            if (nv..2 * nv).any(|v| target[v] != v) {
                let welded = merge::weld_onto(&out.mesh, &target, true)?;
                select = [0, 1, 2].map(|d| welded.carried(d, &select[d]));
                out = welded.over(&out);
            }
        }
    }
    out.select = select.map(Some);
    Ok(out)
}

/// The Array modifier with a constant offset: `count` copies, copy `k` moved by `k * offset`.
pub fn array(mesh: &IndexedMesh, count: usize, offset: Vec3) -> Result<Sourced, String> {
    mesh.validate()?;
    if count == 0 {
        return Err("array needs at least one copy".into());
    }
    let (nv, ranges) = (mesh.positions.len(), mesh.faces());
    let mut out = Sourced::default();
    for k in 0..count {
        for v in 0..nv {
            out.vertex(mesh.p(v) + offset * k as f64, &[(v, 1.0)]);
        }
        for (e, &[a, b]) in mesh.edges.iter().enumerate() {
            out.edge(a + k * nv, b + k * nv, &[(e, 1.0)]);
        }
        for (f, range) in ranges.iter().enumerate() {
            out.copy_face(mesh, f, range.clone(), |v| v + k * nv);
        }
    }
    Ok(out)
}

/// Every position moved by the `[linear | translation]` rows of `affine` in Blender's float32
/// order (`((x a0 + y a1) + z a2) + t` per row); a mirroring matrix also flips every face, as
/// `transform_apply`'s corrective flip does.
pub fn affine(mesh: &IndexedMesh, affine: [[f64; 4]; 3]) -> Result<Sourced, String> {
    mesh.validate()?;
    let mut moved = Sourced::identity(mesh);
    for p in moved.mesh.positions.iter_mut() {
        // `math::transform_point` in float32.
        let q = p.map(|x| x as f32);
        *p = affine.map(|row| ((q[0] * row[0] as f32 + q[1] * row[1] as f32) + q[2] * row[2] as f32 + row[3] as f32) as f64);
    }
    if det(&affine.map(|row| [row[0], row[1], row[2]])) >= 0.0 {
        return Ok(moved);
    }
    let flipped = flip_faces(&moved.mesh, &vec![true; moved.mesh.face_sizes.len()])?;
    Ok(flipped.over(&moved))
}

/// `transform.rotate` of the `selected` vertices about the global `axis` (0, 1, 2) through the centre of
/// their bounding box: Blender's float32 `axis_angle_normalized_to_mat3` (`sinf`, `cosf`) applied
/// as `ElementRotation_ex` does, `p + ((M (p - c) + c) - p)`, term for term.
pub fn rotate(mesh: &IndexedMesh, selected: &[bool], axis: usize, angle: f64) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.positions.len(), "rotate")?;
    if axis > 2 {
        return Err(format!("forma rotate: axis {axis}"));
    }
    let mut out = Sourced::identity(mesh);
    let chosen: Vec<[f32; 3]> = mesh.positions.iter().zip(selected).filter(|(_, &on)| on).map(|(p, _)| p.map(|x| x as f32)).collect();
    if chosen.is_empty() {
        return Ok(out);
    }
    let low: [f32; 3] = std::array::from_fn(|k| chosen.iter().fold(f32::MAX, |m, p| m.min(p[k])));
    let high: [f32; 3] = std::array::from_fn(|k| chosen.iter().fold(f32::MIN, |m, p| m.max(p[k])));
    let centre: [f32; 3] = std::array::from_fn(|k| 0.5 * (low[k] + high[k]));
    let (si, co) = ((angle as f32).sin(), (angle as f32).cos());
    let ico = 1.0 - co;
    let unit: [f32; 3] = std::array::from_fn(|k| if k == axis { 1.0 } else { 0.0 });
    let nsi = unit.map(|u| u * si);
    let n = |i: usize, j: usize| unit[i] * unit[j] * ico;
    let m: B3 = [
        [n(0, 0) + co, n(0, 1) + nsi[2], n(0, 2) - nsi[1]],
        [n(0, 1) - nsi[2], n(1, 1) + co, n(1, 2) + nsi[0]],
        [n(0, 2) + nsi[1], n(1, 2) - nsi[0], n(2, 2) + co],
    ];
    for (p, _) in out.mesh.positions.iter_mut().zip(selected).filter(|(_, &on)| on) {
        let at = p.map(|x| x as f32);
        let moved = apply(&m, std::array::from_fn(|k| at[k] - centre[k]));
        *p = std::array::from_fn(|k| (at[k] + ((moved[k] + centre[k]) - at[k])) as f64);
    }
    Ok(out)
}

/// `transform.translate` over the `selected` vertices: each takes `offset` added in float32. With proportional editing,
/// `soft` (its falloff and size, `calculatePropRatio`), a vertex not selected whose nearest selected one is `d < size`
/// away moves by the falloff of `(size - d) / size` of it; connected and projected falloff and `RANDOM` are refused.
pub fn translate(mesh: &IndexedMesh, selected: &[bool], offset: [f64; 3], soft: Option<(&str, f64)>) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.positions.len(), "translate")?;
    let curve: fn(f32) -> f32 = match soft.map_or("CONSTANT", |(falloff, _)| falloff) {
        "SMOOTH" => |d| 3.0 * d * d - 2.0 * d * d * d,
        "SPHERE" => |d| (2.0 * d - d * d).sqrt(),
        "ROOT" => f32::sqrt,
        "SHARP" => |d| d * d,
        "LINEAR" => |d| d,
        "INVERSE_SQUARE" => |d| d * (2.0 - d),
        "CONSTANT" => |_| 1.0,
        falloff => return Err(format!("unsupported: proportional falloff {falloff}")),
    };
    let at = |v: usize| mesh.positions[v].map(|x| x as f32);
    let centres: Vec<[f32; 3]> = (0..selected.len()).filter(|&v| selected[v] && soft.is_some()).map(at).collect();
    let mut out = Sourced::identity(mesh);
    for (v, p) in out.mesh.positions.iter_mut().enumerate() {
        let factor = match soft {
            _ if selected[v] => 1.0,
            None => continue,
            Some((_, size)) => {
                let (q, size) = (at(v), size as f32);
                let nearest = centres.iter().map(|c| (0..3).map(|k| (q[k] - c[k]) * (q[k] - c[k])).sum::<f32>()).fold(f32::INFINITY, f32::min).sqrt();
                if nearest > size { 0.0 } else { curve((size - nearest) / size) }
            }
        };
        *p = std::array::from_fn(|k| (p[k] as f32 + offset[k] as f32 * factor) as f64);
    }
    Ok(out)
}
