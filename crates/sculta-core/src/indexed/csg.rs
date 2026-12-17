//! Solid CSG booleans on Blender-layout [`IndexedMesh`] values, backed directly by
//! [`crate::boolean::boolean_batch`] (`BoolOp::{Union, Difference, Intersect}`).
//!
//! Converts `IndexedMesh` operands (including posed transforms and multi-shell solids) into
//! [`PolyMesh`] with 1-based source-face provenance in `Face::lineage`, runs `sculta-core`'s
//! BVH-localized CSG boolean engine, and lifts the result back to [`IndexedMesh`] carrying
//! `material_index` (remapped through each tool's `material_map`), `sharp_face`, custom `FACE`
//! attributes, and mean-value-interpolated `CORNER` attributes (such as UVs) on subject faces.

pub use crate::boolean::BoolOp;

use super::components;
use super::compose::{self, AssemblyOptions, AssemblySource};
use super::ops::{Matrix, IDENTITY};
use super::{mean_value_weights, newell, Attribute, IndexedMesh, Values};
use crate::boolean::boolean_batch;
use crate::math::Vec3;
use crate::mesh::{Face, PolyMesh};
use smallvec::SmallVec;

/// One boolean operand: an indexed mesh, its 3x4 world transform, and an optional material-slot remap.
pub struct CsgOperand<'a> {
    pub mesh: &'a IndexedMesh,
    pub matrix: Matrix,
    pub material_map: &'a [i32],
}

#[inline]
pub fn det3(m: &Matrix) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Invert a 3x4 affine transform (`[R | t]`).
pub fn invert_affine(m: Matrix) -> Result<Matrix, String> {
    if m == IDENTITY {
        return Ok(IDENTITY);
    }
    let det = det3(&m);
    if !det.is_finite() || det.abs() < 1e-18 {
        return Err("boolean: singular operand transform".into());
    }
    let inv = 1.0 / det;
    let r = [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ];
    let t = [m[0][3], m[1][3], m[2][3]];
    let tx = -(r[0][0] * t[0] + r[0][1] * t[1] + r[0][2] * t[2]);
    let ty = -(r[1][0] * t[0] + r[1][1] * t[1] + r[1][2] * t[2]);
    let tz = -(r[2][0] * t[0] + r[2][1] * t[1] + r[2][2] * t[2]);
    Ok([
        [r[0][0], r[0][1], r[0][2], tx],
        [r[1][0], r[1][1], r[1][2], ty],
        [r[2][0], r[2][1], r[2][2], tz],
    ])
}

/// Compose two 3x4 affine transforms (`a * b`).
pub fn mul_affine(a: Matrix, b: Matrix) -> Matrix {
    if a == IDENTITY {
        return b;
    }
    if b == IDENTITY {
        return a;
    }
    let mut out = [[0.0; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
        out[r][3] = a[r][0] * b[0][3] + a[r][1] * b[1][3] + a[r][2] * b[2][3] + a[r][3];
    }
    out
}

#[inline]
fn apply_mat(m: &Matrix, p: [f64; 3]) -> Vec3 {
    if *m == IDENTITY {
        Vec3::from_array(p)
    } else {
        Vec3::new(
            m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
            m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
            m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
        )
    }
}

/// Whether `mesh` has any boundary edge (an edge incident to exactly one face).
pub fn is_open(mesh: &IndexedMesh) -> bool {
    let mut uses = vec![0usize; mesh.edges.len()];
    for &e in &mesh.corner_edges {
        if let Some(u) = uses.get_mut(e) {
            *u += 1;
        }
    }
    uses.contains(&1)
}

fn mat_indices_of(mesh: &IndexedMesh) -> Option<&[i32]> {
    mesh.attributes.iter().find(|a| a.name == "material_index").and_then(|a| match &a.values {
        Values::Int(v) => Some(v.as_slice()),
        _ => None,
    })
}

fn sharp_faces_of(mesh: &IndexedMesh) -> Option<&[bool]> {
    mesh.attributes.iter().find(|a| a.name == "sharp_face").and_then(|a| match &a.values {
        Values::Bool(v) => Some(v.as_slice()),
        _ => None,
    })
}

/// Convert `mesh` (transformed by `rel`) into one [`PolyMesh`] per connected shell, tagging every
/// face's `lineage` with `1 + face_offset + face_idx` and its `mat_id` with the remapped slot.
fn to_poly_shells(mesh: &IndexedMesh, rel: Matrix, face_offset: usize, material_map: &[i32]) -> Result<Vec<PolyMesh>, String> {
    if mesh.face_sizes.is_empty() || mesh.positions.is_empty() {
        return Ok(Vec::new());
    }
    mesh.validate()?;
    let nv = mesh.positions.len();
    let mirrored = det3(&rel) < 0.0;
    let labels = components::component_labels(&mesh.edges, nv)?;
    let num_shells = labels.iter().copied().max().map_or(0, |m| m + 1);
    let mat_src = mat_indices_of(mesh);
    let default_slot = material_map.first().copied().unwrap_or(0);
    let map_mat = |f: usize| -> u16 {
        let raw = mat_src.map_or(0, |v| v[f]);
        let mapped = if material_map.is_empty() {
            raw
        } else if raw >= 0 && (raw as usize) < material_map.len() {
            material_map[raw as usize]
        } else {
            default_slot
        };
        mapped.max(0) as u16
    };

    let mut shell_faces: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); num_shells];
    let mut at = 0usize;
    for (f, &sz) in mesh.face_sizes.iter().enumerate() {
        if sz >= 3 {
            let sid = labels[mesh.corner_verts[at]];
            shell_faces[sid].push((f, at, sz));
        }
        at += sz;
    }

    let mut out = Vec::new();
    let mut v_local = vec![usize::MAX; nv];
    let mut used_vs = Vec::new();
    for faces in shell_faces {
        if faces.is_empty() {
            continue;
        }
        used_vs.clear();
        let mut poly = PolyMesh::new();
        poly.faces.reserve(faces.len());
        for &(f, start, sz) in &faces {
            let mut ring: SmallVec<[usize; 4]> = SmallVec::with_capacity(sz);
            if mirrored {
                for c in (start..start + sz).rev() {
                    let gv = mesh.corner_verts[c];
                    let lv = if v_local[gv] == usize::MAX {
                        let id = poly.verts.len();
                        poly.verts.push(apply_mat(&rel, mesh.positions[gv]));
                        v_local[gv] = id;
                        used_vs.push(gv);
                        id
                    } else {
                        v_local[gv]
                    };
                    ring.push(lv);
                }
            } else {
                for c in start..start + sz {
                    let gv = mesh.corner_verts[c];
                    let lv = if v_local[gv] == usize::MAX {
                        let id = poly.verts.len();
                        poly.verts.push(apply_mat(&rel, mesh.positions[gv]));
                        v_local[gv] = id;
                        used_vs.push(gv);
                        id
                    } else {
                        v_local[gv]
                    };
                    ring.push(lv);
                }
            }
            let mut face = Face::new(ring, (1 + face_offset + f) as u64, 0);
            face.mat_id = map_mat(f);
            poly.faces.push(face);
        }
        for &gv in &used_vs {
            v_local[gv] = usize::MAX;
        }
        // Ensure outward winding for closed shells before passing to the solid CSG kernel.
        if poly.signed_volume() < 0.0 {
            for f in &mut poly.faces {
                f.verts.reverse();
            }
        }
        out.push(poly);
    }
    Ok(out)
}

/// Merge disjoint [`PolyMesh`] shells into one [`PolyMesh`] without running a CSG pass.
fn combine_shells(shells: Vec<PolyMesh>) -> PolyMesh {
    let mut iter = shells.into_iter();
    let Some(mut acc) = iter.next() else {
        return PolyMesh::new();
    };
    for s in iter {
        let base = acc.verts.len();
        acc.verts.extend(s.verts);
        for mut f in s.faces {
            for v in &mut f.verts {
                *v += base;
            }
            acc.faces.push(f);
        }
    }
    acc
}

/// Run a solid CSG boolean (`Union`, `Difference`, or `Intersect`) on `subject` against `tools`
/// in `subject`'s local coordinate frame using `sculta_core::boolean::boolean_batch`.
pub fn boolean_meshes(
    subject: &CsgOperand<'_>,
    tools: &[CsgOperand<'_>],
    op: BoolOp,
    self_intersect: bool,
) -> Result<IndexedMesh, String> {
    let inv_subj = invert_affine(subject.matrix)?;
    let has_subject = !subject.mesh.face_sizes.is_empty();
    let non_empty_tools: Vec<(&CsgOperand<'_>, Matrix)> = tools
        .iter()
        .filter(|t| !t.mesh.face_sizes.is_empty())
        .map(|t| (t, mul_affine(inv_subj, t.matrix)))
        .collect();

    if !has_subject {
        return match op {
            BoolOp::Union if !non_empty_tools.is_empty() => {
                let mats: Vec<[f32; 12]> = non_empty_tools.iter().map(|(_, m)| compose::matrix_to_f32(*m)).collect();
                let sources: Vec<AssemblySource<'_>> = non_empty_tools
                    .iter()
                    .zip(&mats)
                    .map(|((t, _), mat)| AssemblySource { mesh: t.mesh, transforms: std::slice::from_ref(mat), material_map: t.material_map })
                    .collect();
                compose::assemble(&sources, AssemblyOptions::default())
            }
            _ => Ok(IndexedMesh::default()),
        };
    }
    if non_empty_tools.is_empty() {
        return match op {
            BoolOp::Intersect => Ok(IndexedMesh::default()),
            BoolOp::Union | BoolOp::Difference => Ok(subject.mesh.clone()),
        };
    }

    // Track source face ranges for `[subject, tool_0, tool_1, ...]` so every output face's
    // `Face::lineage` resolves back to its exact operand and face index.
    let nf_subj = subject.mesh.face_sizes.len();
    let mut tool_offsets: Vec<(usize, usize, &CsgOperand<'_>)> = Vec::with_capacity(non_empty_tools.len());
    let mut face_cursor = nf_subj;

    let subj_shells = to_poly_shells(subject.mesh, IDENTITY, 0, subject.material_map)?;
    let subj_poly = if subj_shells.len() <= 1 {
        subj_shells.into_iter().next().unwrap_or_default()
    } else if self_intersect {
        boolean_batch(&subj_shells[0], &subj_shells[1..], BoolOp::Union, None, 0)?
    } else {
        combine_shells(subj_shells)
    };

    let mut tool_polys: Vec<PolyMesh> = Vec::new();
    for (tool, rel) in &non_empty_tools {
        let start = face_cursor;
        let nf_t = tool.mesh.face_sizes.len();
        face_cursor += nf_t;
        tool_offsets.push((start, nf_t, tool));

        let shells = to_poly_shells(tool.mesh, *rel, start, tool.material_map)?;
        if shells.is_empty() {
            continue;
        }
        match op {
            BoolOp::Intersect => {
                // One multi-shell tool object represents the union of its shells; across multiple
                // tool objects in a collection, Intersect intersects them sequentially.
                let merged = if shells.len() == 1 {
                    shells.into_iter().next().unwrap()
                } else {
                    boolean_batch(&shells[0], &shells[1..], BoolOp::Union, None, 0)?
                };
                tool_polys.push(merged);
            }
            BoolOp::Union | BoolOp::Difference => {
                tool_polys.extend(shells);
            }
        }
    }

    let result = boolean_batch(&subj_poly, &tool_polys, op, None, 0)?;
    if result.faces.is_empty() {
        return Ok(IndexedMesh::default());
    }

    let positions: Vec<[f64; 3]> = result.verts.iter().map(|v| v.to_array()).collect();
    let nf_out = result.faces.len();
    let mut face_sizes = Vec::with_capacity(nf_out);
    let mut corner_verts = Vec::with_capacity(nf_out * 3);
    for f in &result.faces {
        face_sizes.push(f.verts.len());
        corner_verts.extend_from_slice(&f.verts);
    }
    let mut out = IndexedMesh::from_topology(&positions, Vec::new(), &corner_verts, &face_sizes)?;

    // Build flat source tables for `material_index` and `sharp_face`.
    let has_any_mat = mat_indices_of(subject.mesh).is_some()
        || !subject.material_map.is_empty()
        || non_empty_tools.iter().any(|(t, _)| mat_indices_of(t.mesh).is_some() || !t.material_map.is_empty());

    let subj_mat = mat_indices_of(subject.mesh);
    let subj_sharp = sharp_faces_of(subject.mesh);
    let mut mat_out = if has_any_mat { Vec::with_capacity(nf_out) } else { Vec::new() };
    let mut sharp_out = Vec::with_capacity(nf_out);

    let find_tool = |src: usize| -> Option<(usize, &CsgOperand<'_>)> {
        let pos = tool_offsets.partition_point(|&(start, len, _)| start + len <= src);
        tool_offsets.get(pos).and_then(|&(start, len, t)| (src >= start && src < start + len).then_some((src - start, t)))
    };

    let mut src_faces: Vec<Option<usize>> = Vec::with_capacity(nf_out);
    for f in &result.faces {
        let src = if f.lineage > 0 { (f.lineage - 1) as usize } else { usize::MAX };
        if src < nf_subj {
            src_faces.push(Some(src));
            if has_any_mat {
                let raw = subj_mat.map_or(0, |v| v[src]);
                let mapped = if subject.material_map.is_empty() {
                    raw
                } else {
                    subject.material_map.get(raw as usize).copied().unwrap_or(0)
                };
                mat_out.push(mapped);
            }
            sharp_out.push(subj_sharp.is_none_or(|v| v[src]));
        } else if let Some((tf, tool)) = find_tool(src) {
            src_faces.push(None);
            if has_any_mat {
                let raw = mat_indices_of(tool.mesh).map_or(0, |v| v[tf]);
                let mapped = if tool.material_map.is_empty() {
                    raw
                } else {
                    tool.material_map.get(raw as usize).copied().unwrap_or(tool.material_map.first().copied().unwrap_or(0))
                };
                mat_out.push(mapped);
            }
            sharp_out.push(sharp_faces_of(tool.mesh).is_none_or(|v| v[tf]));
        } else {
            src_faces.push(None);
            if has_any_mat {
                mat_out.push(f.mat_id as i32);
            }
            sharp_out.push(true);
        }
    }

    // Replace default `sharp_face` from `from_topology` and attach carried attributes.
    out.attributes.clear();
    if sharp_out.iter().any(|&b| b) {
        out.attributes.push(Attribute {
            name: "sharp_face".into(),
            domain: "FACE".into(),
            data_type: "BOOLEAN".into(),
            width: 1,
            values: Values::Bool(sharp_out),
        });
    }
    if has_any_mat {
        out.attributes.push(Attribute {
            name: "material_index".into(),
            domain: "FACE".into(),
            data_type: "INT".into(),
            width: 1,
            values: Values::Int(mat_out),
        });
    }

    // Carry all non-internal FACE attributes from `subject` (zeros on tool-sourced faces).
    for attr in &subject.mesh.attributes {
        if attr.name.starts_with('.') || attr.name == "material_index" || attr.name == "sharp_face" {
            continue;
        }
        if attr.domain != "FACE" {
            continue;
        }
        let w = attr.width;
        let values = match &attr.values {
            Values::Float(v) => {
                let mut dst = vec![0.0f32; nf_out * w];
                for (fi, sf) in src_faces.iter().enumerate() {
                    if let Some(s) = sf {
                        dst[fi * w..(fi + 1) * w].copy_from_slice(&v[s * w..(s + 1) * w]);
                    }
                }
                Values::Float(dst)
            }
            Values::Int(v) => {
                let mut dst = vec![0i32; nf_out * w];
                for (fi, sf) in src_faces.iter().enumerate() {
                    if let Some(s) = sf {
                        dst[fi * w..(fi + 1) * w].copy_from_slice(&v[s * w..(s + 1) * w]);
                    }
                }
                Values::Int(dst)
            }
            Values::Bool(v) => {
                let mut dst = vec![false; nf_out * w];
                for (fi, sf) in src_faces.iter().enumerate() {
                    if let Some(s) = sf {
                        dst[fi * w..(fi + 1) * w].copy_from_slice(&v[s * w..(s + 1) * w]);
                    }
                }
                Values::Bool(dst)
            }
        };
        out.attributes.push(Attribute {
            name: attr.name.clone(),
            domain: attr.domain.clone(),
            data_type: attr.data_type.clone(),
            width: w,
            values,
        });
    }

    // Interpolate CORNER attributes (e.g. UVs) on subject-sourced faces via mean value weights.
    let corner_attrs: Vec<&Attribute> = subject
        .mesh
        .attributes
        .iter()
        .filter(|a| a.domain == "CORNER" && !a.name.starts_with('.'))
        .collect();
    if !corner_attrs.is_empty() {
        let subj_ranges = subject.mesh.faces();
        let subj_rings: Vec<(Vec<Vec3>, Vec3)> = subj_ranges
            .iter()
            .map(|r| {
                let ring: Vec<Vec3> = r.clone().map(|c| subject.mesh.p(subject.mesh.corner_verts[c])).collect();
                let n = newell(&ring);
                (ring, n)
            })
            .collect();
        let nc_out = out.corner_verts.len();
        let mut weights_per_corner: Vec<Option<(usize, SmallVec<[f64; 8]>)>> = Vec::with_capacity(nc_out);
        let mut c_at = 0usize;
        for (fi, &sz) in out.face_sizes.iter().enumerate() {
            let sf = src_faces[fi];
            for c in c_at..c_at + sz {
                if let Some(s) = sf {
                    let (ring, n) = &subj_rings[s];
                    let w = mean_value_weights(ring, *n, out.p(out.corner_verts[c]));
                    weights_per_corner.push(Some((subj_ranges[s].start, w)));
                } else {
                    weights_per_corner.push(None);
                }
            }
            c_at += sz;
        }
        for attr in corner_attrs {
            let w = attr.width;
            let values = match &attr.values {
                Values::Float(v) => {
                    let mut dst = vec![0.0f32; nc_out * w];
                    for (ci, entry) in weights_per_corner.iter().enumerate() {
                        if let Some((start, ws)) = entry {
                            for k in 0..w {
                                let mut acc = 0.0f32;
                                for (j, &wt) in ws.iter().enumerate() {
                                    acc += v[(start + j) * w + k] * wt as f32;
                                }
                                dst[ci * w + k] = acc;
                            }
                        }
                    }
                    Values::Float(dst)
                }
                Values::Int(v) => {
                    let mut dst = vec![0i32; nc_out * w];
                    for (ci, entry) in weights_per_corner.iter().enumerate() {
                        if let Some((start, ws)) = entry {
                            for k in 0..w {
                                let acc: f64 = ws.iter().enumerate().map(|(j, &wt)| v[(start + j) * w + k] as f64 * (wt as f32) as f64).sum();
                                dst[ci * w + k] = acc.round_ties_even() as i32;
                            }
                        }
                    }
                    Values::Int(dst)
                }
                Values::Bool(v) => {
                    let mut dst = vec![false; nc_out * w];
                    for (ci, entry) in weights_per_corner.iter().enumerate() {
                        if let Some((start, ws)) = entry {
                            for k in 0..w {
                                dst[ci * w + k] = ws.iter().enumerate().any(|(j, &wt)| v[(start + j) * w + k] && wt as f32 > 0.0);
                            }
                        }
                    }
                    Values::Bool(dst)
                }
            };
            out.attributes.push(Attribute {
                name: attr.name.clone(),
                domain: attr.domain.clone(),
                data_type: attr.data_type.clone(),
                width: w,
                values,
            });
        }
    }

    out.validate()?;
    Ok(out)
}
