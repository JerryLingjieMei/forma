//! Triangles to quads (`bmo_join_triangles_exec`, no topology influence): the triangle pairs across
//! manifold edges join best quad first, in `BLI_heap` order.

use super::heap::Heap;
use super::sample::{cross, dot, newell, sub, F3};
use super::{check, IndexedMesh, Row, Sourced};
use std::collections::HashSet;

/// `normalize_v3` in float32.
fn unit(a: F3) -> F3 {
    let d = dot(a, a);
    if d > 1.0e-35 { a.map(|x| x * (1.0 / d.sqrt())) } else { [0.0; 3] }
}

/// `angle_normalized_v3v3` in float32.
fn angle(a: F3, b: F3) -> f32 {
    let half = |d: F3| (dot(d, d).sqrt() / 2.0).clamp(-1.0, 1.0).asin();
    if dot(a, b) >= 0.0 { 2.0 * half(sub(a, b)) } else { std::f32::consts::PI - 2.0 * half(sub(a, b.map(|x| -x))) }
}

fn normal_tri(a: F3, b: F3, c: F3) -> F3 {
    unit(cross(sub(a, b), sub(b, c)))
}

fn area_tri(a: F3, b: F3, c: F3) -> f32 {
    let n = cross(sub(a, b), sub(b, c));
    dot(n, n).sqrt() * 0.5
}

/// `quad_calc_error`: how far the quad is from flat, rectangular and convex, in `0..3`.
fn quad_error(v: [F3; 4]) -> f32 {
    let two_pi = (std::f64::consts::PI * 2.0) as f32;
    let half_pi = std::f64::consts::FRAC_PI_2 as f32;
    let same = |a: F3, b: F3| (0..3).all(|k| (a[k] - b[k]).abs() <= f32::EPSILON);
    let tilt = |n1: F3, n2: F3| if same(n1, n2) { 0.0 } else { angle(n1, n2) };
    let angle_a = tilt(normal_tri(v[0], v[1], v[2]), normal_tri(v[0], v[2], v[3]));
    let angle_b = tilt(normal_tri(v[1], v[2], v[3]), normal_tri(v[3], v[0], v[1]));
    let mut error = (angle_a + angle_b) / two_pi;
    let edge = |k: usize| unit(sub(v[k], v[(k + 1) % 4]));
    let skew = |k: usize| (angle(edge(k), edge((k + 1) % 4)) - half_pi).abs();
    error += (skew(0) + skew(1) + skew(2) + skew(3)) / two_pi;
    let area_a = area_tri(v[0], v[1], v[2]) + area_tri(v[0], v[2], v[3]);
    let area_b = area_tri(v[1], v[2], v[3]) + area_tri(v[3], v[0], v[1]);
    let (low, high) = (area_a.min(area_b), area_a.max(area_b));
    error + if high != 0.0 { 1.0 - low / high } else { 1.0 }
}

/// A quad's vertex cycle in its smallest rotation and direction: equal for any face on the same vertices in order.
fn cycle(ring: [usize; 4]) -> [usize; 4] {
    let start = (0..4).min_by_key(|&k| ring[k]).unwrap();
    let forward: [usize; 4] = std::array::from_fn(|k| ring[(start + k) % 4]);
    let backward: [usize; 4] = std::array::from_fn(|k| ring[(start + 4 - k) % 4]);
    forward.min(backward)
}

/// `mesh.tris_convert_to_quads` over the selected triangles, delimited by the face angle (radians; at
/// or above pi no limit) and by the quad's corner angles away from right angles (the same): the
/// merged faces are the selection added to the input's. A joined quad takes the first face's sources
/// and the slot Blender's face pool hands it (the last freed one, else a new one after the faces).
pub fn tris_convert_to_quads(mesh: &IndexedMesh, selected: &[bool], face_threshold: f64, shape_threshold: f64) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.face_sizes.len(), "tris_convert_to_quads")?;
    let (face_threshold, shape_threshold) = (face_threshold as f32, shape_threshold as f32);
    let flat = (180.0f32 * (std::f64::consts::PI / 180.0) as f32).max(0.0);
    let by_face = face_threshold < flat;
    let by_shape = shape_threshold < flat;
    let cos_face = face_threshold.cos();
    let at = |v: usize| mesh.positions[v].map(|x| x as f32);
    let ranges = mesh.faces();
    // Each face slot's source face and ring of `(vertex, source corner)`, and Blender's normal of the face.
    type Slot = Option<(usize, Vec<(usize, usize)>)>;
    let mut slots: Vec<Slot> = ranges.iter().enumerate().map(|(f, r)| Some((f, r.clone().map(|c| (mesh.corner_verts[c], c)).collect()))).collect();
    let normals: Vec<F3> = slots
        .iter()
        .map(|s| {
            let ring: Vec<F3> = s.as_ref().unwrap().1.iter().map(|&(v, _)| at(v)).collect();
            match ring[..] {
                [a, b, c] => normal_tri(a, b, c),
                [a, b, c, d] => unit(cross(sub(a, c), sub(b, d))),
                _ => newell(&ring),
            }
        })
        .collect();
    // Per edge its loops `(face, corner)` in creation order: Blender's `e->l` is the last one.
    let mut radial: Vec<Vec<(usize, usize)>> = vec![Vec::new(); mesh.edges.len()];
    for (f, range) in ranges.iter().enumerate() {
        for (k, c) in range.clone().enumerate() {
            radial[mesh.corner_edges[c]].push((f, k));
        }
    }
    let triangle = |f: usize| selected[f] && ranges[f].len() == 3;
    let half_pi = std::f64::consts::FRAC_PI_2 as f32;
    let mut heap = Heap::default();
    let mut candidates: Vec<usize> = Vec::new();
    for e in 0..mesh.edges.len() {
        let [(fb, kb), (fa, ka)] = radial[e][..] else { continue };
        if !triangle(fa) || !triangle(fb) {
            continue;
        }
        if fa == fb {
            return Err("unsupported: tris_convert_to_quads: an edge twice in one face".into());
        }
        let (a, b) = (&slots[fa].as_ref().unwrap().1, &slots[fb].as_ref().unwrap().1);
        let quad = [a[ka].0, b[(kb + 2) % 3].0, a[(ka + 1) % 3].0, a[(ka + 2) % 3].0].map(at);
        if by_face && dot(normals[fa], normals[fb]) < cos_face {
            continue;
        }
        if by_shape {
            let flip = {
                let d = |k: usize| sub(quad[k], quad[(k + 1) % 4]);
                dot(cross(d(0), d(1)), cross(d(2), d(3))) < 0.0 || dot(cross(d(1), d(2)), cross(d(3), d(0))) < 0.0
            };
            let edge = |k: usize| unit(sub(quad[k], quad[(k + 1) % 4]));
            if flip || (0..4).any(|k| (angle(edge(k), edge((k + 1) % 4)) - half_pi).abs() > shape_threshold) {
                continue;
            }
        }
        let node = heap.insert(quad_error(quad));
        debug_assert_eq!(node, candidates.len());
        candidates.push(e);
    }
    let mut quads: HashSet<[usize; 4]> = slots.iter().flatten().filter(|s| s.1.len() == 4).map(|s| cycle([s.1[0].0, s.1[1].0, s.1[2].0, s.1[3].0])).collect();
    let mut free: Vec<usize> = Vec::new();
    let mut joined = vec![false; slots.len()];
    let mut dead_edges = vec![false; mesh.edges.len()];
    while let Some(node) = heap.pop_min() {
        let e = candidates[node];
        let [(fb, kb), (fa, ka)] = radial[e][..] else { unreachable!() };
        if slots[fa].as_ref().is_none_or(|s| s.1.len() != 3) || slots[fb].as_ref().is_none_or(|s| s.1.len() != 3) {
            continue;
        }
        let (a, b) = (slots[fa].as_ref().unwrap().1.clone(), slots[fb].as_ref().unwrap().1.clone());
        if a[ka].0 == b[kb].0 {
            return Err("unsupported: tris_convert_to_quads: mismatched winding".into());
        }
        let w = b[(kb + 2) % 3];
        if w.0 == a[(ka + 2) % 3].0 {
            return Err("unsupported: tris_convert_to_quads: a closed pair of triangles".into());
        }
        // The cycle `a_s, w, a_s+1, a_s+2` from the first corner of `a` off the shared edge; each
        // new corner takes the old corner at its vertex on the face that owns its outgoing edge.
        let around = [(a[ka].0, b[(kb + 1) % 3].1), w, a[(ka + 1) % 3], a[(ka + 2) % 3]];
        let start = around.iter().position(|&(v, _)| v == a[if ka == 0 { 1 } else { 0 }].0).unwrap();
        let ring: Vec<(usize, usize)> = (0..4).map(|k| around[(start + k) % 4]).collect();
        if !quads.insert(cycle([ring[0].0, ring[1].0, ring[2].0, ring[3].0])) {
            continue;
        }
        let id = free.pop().unwrap_or_else(|| {
            slots.push(None);
            joined.push(false);
            slots.len() - 1
        });
        slots[id] = Some((slots[fa].as_ref().unwrap().0, ring));
        joined[id] = true;
        slots[fa] = None;
        free.push(fa);
        slots[fb] = None;
        free.push(fb);
        dead_edges[e] = true;
    }
    let mut out = Sourced::start(mesh);
    let mut new = Vec::new();
    for (id, slot) in slots.iter().enumerate() {
        let Some((source, ring)) = slot else { continue };
        if joined[id] {
            let corners: Vec<(usize, Row)> = ring.iter().map(|&(v, c)| (v, smallvec::smallvec![(c, 1.0)])).collect();
            out.face(&[(*source, 1.0)], &corners);
        } else {
            out.copy_face(mesh, id, ranges[id].clone(), |v| v);
        }
        new.push(joined[id]);
    }
    let mut out = out.retain(&vec![true; mesh.positions.len()], &dead_edges.iter().map(|&d| !d).collect::<Vec<_>>(), &vec![true; new.len()]);
    out.carry_and_select_faces(mesh, &new);
    Ok(out)
}
