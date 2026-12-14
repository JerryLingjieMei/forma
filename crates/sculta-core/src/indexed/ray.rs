//! Ray casts against a face mesh: where each ray first meets a corner triangle
//! (`mathutils.bvhtree.BVHTree.ray_cast`), double sided, in float32.

use super::sample::{corner_triangles, cross, dot, sub, Kdop, F3};

/// For each of `origins`, the distance along the unit `directions` to the nearest corner triangle
/// of the faces (`face_sizes` over `corner_verts` into `positions`) within `max_distance`,
/// `None` where it meets none.
pub fn ray_cast(positions: &[[f64; 3]], face_sizes: &[usize], corner_verts: &[usize], origins: &[[f64; 3]], directions: &[[f64; 3]], max_distance: f64) -> Result<Vec<Option<f32>>, String> {
    if origins.len() != directions.len() {
        return Err("ray_cast: one direction per origin".into());
    }
    let mut tris: Vec<[F3; 3]> = Vec::new();
    let mut start = 0;
    for &size in face_sizes {
        let ring: Vec<F3> = corner_verts[start..start + size].iter().map(|&v| positions[v].map(|x| x as f32)).collect();
        tris.extend(corner_triangles(&ring).into_iter().map(|tri| tri.map(|k| ring[k])));
        start += size;
    }
    let limit = max_distance as f32;
    Ok(origins
        .iter()
        .zip(directions)
        .map(|(origin, direction)| {
            let (o, d) = (origin.map(|x| x as f32), direction.map(|x| x as f32));
            tris.iter().filter_map(|&[a, b, c]| hit(o, d, a, b, c)).filter(|&t| t <= limit).reduce(f32::min)
        })
        .collect())
}

/// Moller-Trumbore: the distance along `d` from `o` to triangle `abc`, where it is not behind `o`.
fn hit(o: F3, d: F3, a: F3, b: F3, c: F3) -> Option<f32> {
    let (e1, e2) = (sub(b, a), sub(c, a));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1.0e-12 {
        return None;
    }
    let inverse = 1.0 / det;
    let s = sub(o, a);
    let u = dot(s, p) * inverse;
    let q = cross(s, e1);
    let v = dot(d, q) * inverse;
    if u < 0.0 || v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inverse;
    (t >= 0.0).then_some(t)
}

/// Where a ray first meets the faces: `BVHTree.ray_cast`'s `(location, normal, index, distance)`.
pub struct Hit {
    pub distance: f32,
    pub face: usize,
    pub location: F3,
    pub normal: F3,
}

/// `BVHTree.FromPolygons(...).ray_cast(origin, direction, max_distances)` for each ray: the nearest
/// corner triangle ahead of the origin within `max_distances` (the lowest triangle winning a tie), its
/// face, the hit location and the triangle's `normal_tri_v3` normal; the direction is normalized.
pub fn first_hits(positions: &[[f64; 3]], face_sizes: &[usize], corner_verts: &[usize], origins: &[[f64; 3]], directions: &[[f64; 3]], max_distances: &[f64]) -> Result<Vec<Option<Hit>>, String> {
    if origins.len() != directions.len() || origins.len() != max_distances.len() {
        return Err("first_hits: one direction and one limit per origin".into());
    }
    let mut tris: Vec<[F3; 3]> = Vec::new();
    let mut owners: Vec<usize> = Vec::new();
    let mut start = 0;
    for (face, &size) in face_sizes.iter().enumerate() {
        let ring: Vec<F3> = corner_verts[start..start + size].iter().map(|&v| positions[v].map(|x| x as f32)).collect();
        for tri in corner_triangles(&ring) {
            tris.push(tri.map(|k| ring[k]));
            owners.push(face);
        }
        start += size;
    }
    let tree = Kdop::build(&tris);
    Ok(origins
        .iter()
        .zip(directions)
        .zip(max_distances)
        .map(|((origin, direction), &limit)| {
            let limit = limit as f32;
            let o = origin.map(|x| x as f32);
            let d = unit(direction.map(|x| x as f32));
            let reach = |i: usize| {
                let [a, b, c] = tris[i];
                hit(o, d, a, b, c)
            };
            tree.ray(o, d, limit, &reach).map(|(distance, i)| {
                let [a, b, c] = tris[i];
                Hit { distance, face: owners[i], location: [o[0] + d[0] * distance, o[1] + d[1] * distance, o[2] + d[2] * distance], normal: unit(cross(sub(a, b), sub(b, c))) }
            })
        })
        .collect())
}

/// `normalize_v3`: zero where the length is not usable.
fn unit(v: F3) -> F3 {
    let length = dot(v, v).sqrt();
    if length > 1.0e-35 { v.map(|x| x * (1.0 / length)) } else { [0.0; 3] }
}
