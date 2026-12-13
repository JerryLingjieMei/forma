//! Smoothing and deformation in Blender's float32: Smooth Vertices, the Smooth modifier, the
//! Displace modifier without a texture and Shrinkwrap onto the nearest surface point.

use super::offset::mesh_vertex_normals32;
use super::sample::{corner_triangles, Kdop, F3};
use super::{check, IndexedMesh, Sourced};

fn at(mesh: &IndexedMesh, v: usize) -> F3 {
    mesh.positions[v].map(|x| x as f32)
}

fn put(out: &mut Sourced, v: usize, p: F3) {
    out.mesh.positions[v] = p.map(f64::from);
}

/// `mesh.vertices_smooth` (`bmo_smooth_vert_exec`) run `repeat` times over the `selected` vertices:
/// each goes `factor` of the way to the mean of its edge neighbours, summed in edge order, a vertex
/// without edges staying; every pass reads the positions the last one left. Only the enabled axes
/// change.
pub fn vertices_smooth(mesh: &IndexedMesh, selected: &[bool], factor: f64, repeat: usize, axes: [bool; 3]) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.positions.len(), "vertices_smooth")?;
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); mesh.positions.len()];
    for &[a, b] in &mesh.edges {
        neighbours[a].push(b);
        neighbours[b].push(a);
    }
    let t = factor as f32;
    let mut out = Sourced::identity(mesh);
    let mut current: Vec<F3> = (0..mesh.positions.len()).map(|v| at(mesh, v)).collect();
    for _ in 0..repeat {
        let next: Vec<F3> = (0..current.len())
            .map(|v| {
                if !selected[v] || neighbours[v].is_empty() {
                    return current[v];
                }
                let mut sum = [0.0f32; 3];
                for &o in &neighbours[v] {
                    sum = [sum[0] + current[o][0], sum[1] + current[o][1], sum[2] + current[o][2]];
                }
                let scale = 1.0 / neighbours[v].len() as f32;
                let s = 1.0 - t;
                std::array::from_fn(|k| if axes[k] { s * current[v][k] + t * (sum[k] * scale) } else { current[v][k] })
            })
            .collect();
        current = next;
    }
    for (v, p) in current.into_iter().enumerate() {
        put(&mut out, v, p);
    }
    Ok(out)
}

/// The Smooth modifier (`smoothModifier_do`, no vertex group, every axis): `iterations` passes, each
/// moving a vertex to `(1 - factor)` of itself plus `factor` of the mean of its edges' midpoints.
pub fn smooth_modifier(mesh: &IndexedMesh, iterations: usize, factor: f64) -> Result<Sourced, String> {
    mesh.validate()?;
    let n = mesh.positions.len();
    let (new, orig) = (factor as f32, 1.0 - factor as f32);
    let mut out = Sourced::identity(mesh);
    let mut current: Vec<F3> = (0..n).map(|v| at(mesh, v)).collect();
    for _ in 0..iterations {
        let mut sum = vec![[0.0f32; 3]; n];
        let mut count = vec![0u32; n];
        for &[a, b] in &mesh.edges {
            let mid: F3 = std::array::from_fn(|k| 0.5 * (current[a][k] + current[b][k]));
            for v in [a, b] {
                count[v] += 1;
                sum[v] = [sum[v][0] + mid[0], sum[v][1] + mid[1], sum[v][2] + mid[2]];
            }
        }
        for v in 0..n {
            if count[v] > 0 {
                let scale = 1.0 / count[v] as f32;
                sum[v] = sum[v].map(|x| x * scale);
            }
            current[v] = std::array::from_fn(|k| orig * current[v][k] + new * sum[v][k]);
        }
    }
    for (v, p) in current.into_iter().enumerate() {
        put(&mut out, v, p);
    }
    Ok(out)
}

/// The Displace modifier without a texture or vertex group (`displaceModifier_do_task`): every vertex
/// moves `(1 - mid_level) * strength` along an axis (`axis` 0 to 2) or its vertex normal (3).
pub fn displace(mesh: &IndexedMesh, axis: usize, strength: f64, mid_level: f64) -> Result<Sourced, String> {
    mesh.validate()?;
    let mut out = Sourced::identity(mesh);
    if strength as f32 == 0.0 {
        return Ok(out);
    }
    let delta = ((1.0 - mid_level as f32) * strength as f32).clamp(-10000.0, 10000.0);
    let normals = if axis == 3 { mesh_vertex_normals32(mesh) } else { Vec::new() };
    for v in 0..mesh.positions.len() {
        let mut p = at(mesh, v);
        if axis == 3 {
            p = std::array::from_fn(|k| p[k] + normals[v][k] * delta);
        } else {
            p[axis] += delta;
        }
        put(&mut out, v, p);
    }
    Ok(out)
}

/// The Shrinkwrap modifier, nearest surface point type at zero offset (`shrinkwrap_calc_nearest_surface_point`):
/// each vertex with a weight (all 1 when `weights` is `None`) moves from where it is to the nearest point
/// of the `target` faces, by that weight. Vertices go in order, each search starting from the last hit as
/// Blender's heuristic does. A target without faces leaves the mesh as it is.
pub fn shrinkwrap(mesh: &IndexedMesh, target: &IndexedMesh, weights: Option<Vec<f32>>) -> Result<Sourced, String> {
    mesh.validate()?;
    target.validate()?;
    let mut out = Sourced::identity(mesh);
    let mut tris: Vec<[F3; 3]> = Vec::new();
    for range in target.faces() {
        let ring: Vec<F3> = range.map(|c| at(target, target.corner_verts[c])).collect();
        tris.extend(corner_triangles(&ring).into_iter().map(|tri| tri.map(|k| ring[k])));
    }
    if target.positions.is_empty() || tris.is_empty() {
        return Ok(out);
    }
    if weights.as_ref().is_some_and(|w| w.len() != mesh.positions.len()) {
        return Err("shrinkwrap weights do not cover the vertices".into());
    }
    let tree = Kdop::build(&tris);
    let mut previous = None;
    for v in 0..mesh.positions.len() {
        let weight = weights.as_ref().map_or(1.0, |w| w[v]);
        if weight == 0.0 {
            continue;
        }
        let co = at(mesh, v);
        let hit = tree.nearest(&tris, co, previous);
        if hit.0 == usize::MAX {
            continue;
        }
        previous = Some(hit);
        // The target space transform, the identity, still adds its zero translation.
        let s = 1.0 - weight;
        put(&mut out, v, std::array::from_fn(|k| s * co[k] + weight * (hit.1[k] + 0.0)));
    }
    Ok(out)
}
