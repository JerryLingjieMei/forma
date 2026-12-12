//! Cube projection UVs.

use super::{check, IndexedMesh, Values};

/// `normalize_v3` in float32.
fn normalized(n: [f32; 3]) -> [f32; 3] {
    let d = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if d > 1e-35 {
        let scale = 1.0 / d.sqrt();
        n.map(|x| x * scale)
    } else {
        [0.0; 3]
    }
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `BM_face_calc_normal` of a ring in float32: `normal_tri_v3`, `normal_quad_v3`, else Newell's.
fn face_normal(ring: &[[f32; 3]]) -> [f32; 3] {
    match ring {
        [a, b, c] => normalized(cross(sub(*a, *b), sub(*b, *c))),
        [a, b, c, d] => normalized(cross(sub(*a, *c), sub(*b, *d))),
        _ => {
            let mut n = [0.0f32; 3];
            let mut prev = ring[ring.len() - 1];
            for &v in ring {
                n[0] += (prev[1] - v[1]) * (prev[2] + v[2]);
                n[1] += (prev[2] - v[2]) * (prev[0] + v[0]);
                n[2] += (prev[0] - v[0]) * (prev[1] + v[1]);
                prev = v;
            }
            normalized(n)
        }
    }
}

/// `uv.cube_project` with the default cube size over the `faces`: each face takes the two axes its
/// normal does not dominate (`axis_dominant_v3`: z, then y, then x on ties), its corners' UV the
/// position there relative to the centre of the faces' bounding box, plus one half. UV layer `name`
/// (a face corner `FLOAT2` attribute, zeros where it is missing) keeps its values on other faces.
pub fn cube_project(mesh: &mut IndexedMesh, name: &str, faces: &[bool]) -> Result<(), String> {
    check(faces, mesh.face_sizes.len(), "cube_project")?;
    let ranges = mesh.faces();
    let point = |c: usize| mesh.positions[mesh.corner_verts[c]].map(|x| x as f32);
    let chosen = || ranges.iter().zip(faces).filter(|(_, &on)| on).map(|(r, _)| r);
    let (mut low, mut high) = ([f32::MAX; 3], [-f32::MAX; 3]);
    for c in chosen().flat_map(|r| r.clone()) {
        let p = point(c);
        (0..3).for_each(|k| {
            low[k] = low[k].min(p[k]);
            high[k] = high[k].max(p[k]);
        });
    }
    let center: [f32; 3] = std::array::from_fn(|k| 0.5 * (low[k] + high[k]));
    let mut values = match mesh.attributes.iter().find(|a| a.name == name).map(|a| &a.values) {
        Some(Values::Float(v)) => v.clone(),
        None => vec![0.0; 2 * mesh.corner_verts.len()],
        Some(_) => return Err(format!("unsupported: UV layer {name} is not float")),
    };
    for range in chosen() {
        let ring: Vec<[f32; 3]> = range.clone().map(point).collect();
        let [x, y, z] = face_normal(&ring).map(f32::abs);
        let (a, b) = if z >= x && z >= y { (0, 1) } else if y >= x && y >= z { (0, 2) } else { (1, 2) };
        for (c, p) in range.clone().zip(&ring) {
            values[2 * c] = 0.5 + (p[a] - center[a]);
            values[2 * c + 1] = 0.5 + (p[b] - center[b]);
        }
    }
    mesh.attribute(name.into(), "CORNER".into(), "FLOAT2".into(), 2)?.values = Values::Float(values);
    Ok(())
}
