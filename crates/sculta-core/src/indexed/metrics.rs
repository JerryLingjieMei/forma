//! Blender-layout polygon metrics (`bke::mesh::face_normal_calc`, `face_center_calc`,
//! `face_area_calc`) on float32 positions, term for term.

use super::IndexedMesh;

type F3 = [f32; 3];

/// All per-face metrics computed in a single pass over a mesh's faces ([`measure_faces`]).
#[derive(Debug, Clone, Default)]
pub struct FaceMetrics {
    pub normals: Vec<F3>,
    pub centers: Vec<F3>,
    pub areas: Vec<f32>,
}

#[inline]
fn sub(a: F3, b: F3) -> F3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross(a: F3, b: F3) -> F3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn dot(a: F3) -> f32 {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

#[inline]
fn corner_f32(mesh: &IndexedMesh, c: usize) -> F3 {
    let p = mesh.positions[mesh.corner_verts[c]];
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

/// `normalize_v3` (multiplying by reciprocal length); `(0, 0, 1)` for a vanishing vector.
#[inline]
fn unit(n: F3) -> F3 {
    let d = dot(n);
    if d > 1.0e-35 {
        let s = 1.0 / d.sqrt();
        n.map(|x| x * s)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// `math::normalize` (dividing by length); `(0, 0, 1)` for a vanishing vector.
#[inline]
fn unit_div(n: F3) -> F3 {
    let d = dot(n);
    if d > 1.0e-35 {
        let l = d.sqrt();
        n.map(|x| x / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// `normal_poly_v3` before normalizing: Newell's sum.
fn newell(ring: &[F3]) -> F3 {
    let mut n = [0.0f32; 3];
    let mut prev = ring[ring.len() - 1];
    for &curr in ring {
        n[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
        n[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
        n[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
        prev = curr;
    }
    n
}

/// Normal of a single face spanning `start..start + size` in `mesh`.
#[inline]
pub fn face_normal(mesh: &IndexedMesh, start: usize, size: usize, scratch: &mut Vec<F3>) -> F3 {
    match size {
        3 => {
            let p0 = corner_f32(mesh, start);
            let p1 = corner_f32(mesh, start + 1);
            let p2 = corner_f32(mesh, start + 2);
            unit_div(cross(sub(p1, p0), sub(p2, p1)))
        }
        4 => {
            let p0 = corner_f32(mesh, start);
            let p1 = corner_f32(mesh, start + 1);
            let p2 = corner_f32(mesh, start + 2);
            let p3 = corner_f32(mesh, start + 3);
            unit(cross(sub(p0, p2), sub(p1, p3)))
        }
        _ => {
            scratch.clear();
            for c in start..start + size {
                scratch.push(corner_f32(mesh, c));
            }
            unit(newell(scratch))
        }
    }
}

/// Centre of a single face spanning `start..start + size` in `mesh`.
#[inline]
pub fn face_center(mesh: &IndexedMesh, start: usize, size: usize) -> F3 {
    match size {
        3 => {
            let p0 = corner_f32(mesh, start);
            let p1 = corner_f32(mesh, start + 1);
            let p2 = corner_f32(mesh, start + 2);
            std::array::from_fn(|k| (p0[k] + p1[k] + p2[k]) / 3.0)
        }
        4 => {
            let p0 = corner_f32(mesh, start);
            let p1 = corner_f32(mesh, start + 1);
            let p2 = corner_f32(mesh, start + 2);
            let p3 = corner_f32(mesh, start + 3);
            std::array::from_fn(|k| (p0[k] + p1[k] + p2[k] + p3[k]) / 4.0)
        }
        n => {
            let w = 1.0 / n as f32;
            let mut c = [0.0f32; 3];
            for idx in start..start + n {
                let p = corner_f32(mesh, idx);
                for k in 0..3 {
                    c[k] += p[k] * w;
                }
            }
            c
        }
    }
}

/// Area of a single face spanning `start..start + size` in `mesh`.
#[inline]
pub fn face_area(mesh: &IndexedMesh, start: usize, size: usize, scratch: &mut Vec<F3>) -> f32 {
    let n = match size {
        3 => {
            let p0 = corner_f32(mesh, start);
            let p1 = corner_f32(mesh, start + 1);
            let p2 = corner_f32(mesh, start + 2);
            cross(sub(p0, p1), sub(p1, p2))
        }
        4 => {
            let ring = [
                corner_f32(mesh, start),
                corner_f32(mesh, start + 1),
                corner_f32(mesh, start + 2),
                corner_f32(mesh, start + 3),
            ];
            newell(&ring)
        }
        _ => {
            scratch.clear();
            for c in start..start + size {
                scratch.push(corner_f32(mesh, c));
            }
            newell(scratch)
        }
    };
    dot(n).sqrt() * 0.5
}

/// Normal, center, and area of a single face spanning `start..start + size`, reading corners once.
#[inline]
pub fn face_metrics(mesh: &IndexedMesh, start: usize, size: usize, scratch: &mut Vec<F3>) -> (F3, F3, f32) {
    match size {
        3 => {
            let p0 = corner_f32(mesh, start);
            let p1 = corner_f32(mesh, start + 1);
            let p2 = corner_f32(mesh, start + 2);
            let normal = unit_div(cross(sub(p1, p0), sub(p2, p1)));
            let center = std::array::from_fn(|k| (p0[k] + p1[k] + p2[k]) / 3.0);
            let area = dot(cross(sub(p0, p1), sub(p1, p2))).sqrt() * 0.5;
            (normal, center, area)
        }
        4 => {
            let p0 = corner_f32(mesh, start);
            let p1 = corner_f32(mesh, start + 1);
            let p2 = corner_f32(mesh, start + 2);
            let p3 = corner_f32(mesh, start + 3);
            let normal = unit(cross(sub(p0, p2), sub(p1, p3)));
            let center = std::array::from_fn(|k| (p0[k] + p1[k] + p2[k] + p3[k]) / 4.0);
            let area = dot(newell(&[p0, p1, p2, p3])).sqrt() * 0.5;
            (normal, center, area)
        }
        n => {
            let w = 1.0 / n as f32;
            let mut center = [0.0f32; 3];
            scratch.clear();
            for c in start..start + n {
                let p = corner_f32(mesh, c);
                for k in 0..3 {
                    center[k] += p[k] * w;
                }
                scratch.push(p);
            }
            let sum = newell(scratch);
            (unit(sum), center, dot(sum).sqrt() * 0.5)
        }
    }
}

/// Compute normals, centers, and areas for every face in a single pass.
pub fn measure_faces(mesh: &IndexedMesh) -> FaceMetrics {
    let nf = mesh.face_sizes.len();
    let mut normals = Vec::with_capacity(nf);
    let mut centers = Vec::with_capacity(nf);
    let mut areas = Vec::with_capacity(nf);
    let mut scratch = Vec::new();
    let mut start = 0usize;
    for &size in &mesh.face_sizes {
        let (n, c, a) = face_metrics(mesh, start, size, &mut scratch);
        normals.push(n);
        centers.push(c);
        areas.push(a);
        start += size;
    }
    FaceMetrics { normals, centers, areas }
}

/// Each face's normal (`face_normal_calc`).
pub fn normals(mesh: &IndexedMesh) -> Vec<F3> {
    let mut out = Vec::with_capacity(mesh.face_sizes.len());
    let mut scratch = Vec::new();
    let mut start = 0usize;
    for &size in &mesh.face_sizes {
        out.push(face_normal(mesh, start, size, &mut scratch));
        start += size;
    }
    out
}

/// Each face's centre (`face_center_calc`).
pub fn centers(mesh: &IndexedMesh) -> Vec<F3> {
    let mut out = Vec::with_capacity(mesh.face_sizes.len());
    let mut start = 0usize;
    for &size in &mesh.face_sizes {
        out.push(face_center(mesh, start, size));
        start += size;
    }
    out
}

/// Each face's area (`face_area_calc`).
pub fn areas(mesh: &IndexedMesh) -> Vec<f32> {
    let mut out = Vec::with_capacity(mesh.face_sizes.len());
    let mut scratch = Vec::new();
    let mut start = 0usize;
    for &size in &mesh.face_sizes {
        out.push(face_area(mesh, start, size, &mut scratch));
        start += size;
    }
    out
}

/// Each vertex's angle-weighted normal (`Mesh::vert_normals`) in float32.
pub fn vertex_normals(mesh: &IndexedMesh) -> Vec<F3> {
    super::offset::mesh_vertex_normals32(mesh)
}
