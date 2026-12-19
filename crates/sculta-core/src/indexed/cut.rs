//! Cuts across faces: triangulation, plane bisection and grid subdivision.

use super::{check, IndexedMesh, Row, Sourced};
use crate::math::Vec3;
use std::collections::HashMap;
use std::ops::Range;

type P2 = (f64, f64);

pub fn area(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

/// Positive when `d` lies inside the circumcircle of counter-clockwise `a, b, c`.
fn in_circle(a: P2, b: P2, c: P2, d: P2) -> f64 {
    let row = |p: P2| (p.0 - d.0, p.1 - d.1, (p.0 - d.0).powi(2) + (p.1 - d.1).powi(2));
    let ((ax, ay, aw), (bx, by, bw), (cx, cy, cw)) = (row(a), row(b), row(c));
    ax * (by * cw - bw * cy) - ay * (bx * cw - bw * cx) + aw * (bx * cy - by * cx)
}

/// Flip interior edges of a triangulation of `p` until every one is locally Delaunay.
fn beautify(p: &[P2], tris: &mut [[usize; 3]]) {
    let scale = p.iter().fold(0.0f64, |m, q| m.max(q.0.abs()).max(q.1.abs())).max(f64::MIN_POSITIVE);
    let eps = 1e-12 * scale.powi(4);
    let mut owner: HashMap<(usize, usize), usize> = HashMap::new();
    let mut stack = Vec::new();
    for (t, tri) in tris.iter().enumerate() {
        for k in 0..3 {
            owner.insert((tri[k], tri[(k + 1) % 3]), t);
            stack.push((tri[k], tri[(k + 1) % 3]));
        }
    }
    let third = |tri: [usize; 3], a: usize, b: usize| tri.into_iter().find(|&v| v != a && v != b).unwrap();
    while let Some((a, b)) = stack.pop() {
        let (Some(&t), Some(&u)) = (owner.get(&(a, b)), owner.get(&(b, a))) else { continue };
        let (c, d) = (third(tris[t], a, b), third(tris[u], b, a));
        if !(area(p[a], p[d], p[c]) > eps.sqrt() && area(p[d], p[b], p[c]) > eps.sqrt() && in_circle(p[a], p[b], p[c], p[d]) > eps) {
            continue;
        }
        for tri in [tris[t], tris[u]] {
            for k in 0..3 {
                owner.remove(&(tri[k], tri[(k + 1) % 3]));
            }
        }
        (tris[t], tris[u]) = ([a, d, c], [d, b, c]);
        for (tri, i) in [(tris[t], t), (tris[u], u)] {
            for k in 0..3 {
                owner.insert((tri[k], tri[(k + 1) % 3]), i);
            }
        }
        stack.extend([(a, d), (d, b), (b, c), (c, a)]);
    }
}

/// Triangles over the local corners of one face.
fn face_triangles(ring: &[Vec3], normal: Vec3, quad_method: &str, ngon_beauty: bool) -> Result<Vec<[usize; 3]>, String> {
    if ring.len() == 4 && quad_method != "BEAUTY" {
        let split_02 = match quad_method {
            "FIXED" => true,
            "FIXED_ALTERNATE" => false,
            "SHORTEST_DIAGONAL" => (ring[0] - ring[2]).len_sq() <= (ring[1] - ring[3]).len_sq(),
            "LONGEST_DIAGONAL" => (ring[0] - ring[2]).len_sq() >= (ring[1] - ring[3]).len_sq(),
            other => return Err(format!("unknown quad method {other}")),
        };
        return Ok(if split_02 { vec![[0, 1, 2], [0, 2, 3]] } else { vec![[1, 2, 3], [1, 3, 0]] });
    }
    let u = if normal.x.abs() < 0.9 { normal.cross(Vec3::X) } else { normal.cross(Vec3::Y) }.normalized();
    let v = normal.cross(u);
    let flat: Vec<P2> = ring.iter().map(|&p| (p.dot(u), p.dot(v))).collect();
    let local: Vec<usize> = (0..ring.len()).collect();
    let mut tris = crate::curves::ear_clip_2d(&flat, &local);
    if ngon_beauty || ring.len() == 4 {
        beautify(&flat, &mut tris);
    }
    Ok(tris)
}

/// The Triangulate modifier and `quads_convert_to_tris`: every selected face of `min_vertices` or
/// more corners becomes triangles; quads split by `quad_method` (`BEAUTY` keeps the split whose
/// triangles are Delaunay), n-gons by ear clipping, made Delaunay when `ngon_beauty`.
pub fn triangulate(mesh: &IndexedMesh, quad_method: &str, ngon_beauty: bool, min_vertices: usize, selected: Option<&[bool]>) -> Result<Sourced, String> {
    mesh.validate()?;
    if let Some(selected) = selected {
        check(selected, mesh.face_sizes.len(), "triangulate")?;
    }
    let mut out = Sourced::start(mesh);
    for (f, range) in mesh.faces().into_iter().enumerate() {
        if range.len() < min_vertices.max(4) || selected.is_some_and(|s| !s[f]) {
            out.copy_face(mesh, f, range, |v| v);
            continue;
        }
        let ring: Vec<Vec3> = range.clone().map(|c| mesh.p(mesh.corner_verts[c])).collect();
        for tri in face_triangles(&ring, mesh.normal(range.clone()), quad_method, ngon_beauty)? {
            let corners: Vec<(usize, Row)> = tri.iter().map(|&k| (mesh.corner_verts[range.start + k], smallvec::smallvec![(range.start + k, 1.0)])).collect();
            out.face(&[(f, 1.0)], &corners);
        }
    }
    let mut faces = out.carried(2, &mesh.select[2]);
    match selected {
        Some(_) => out.select_faces(faces),
        None => {
            // The modifier runs on a BMesh made from the mesh, its selection flushed down; a
            // split face's triangles and their new edges come out unselected.
            let (verts, edges) = super::subset::flushed_down(mesh);
            for (f, kept) in faces.iter_mut().enumerate() {
                *kept &= out.face.entries(f).all(|(s, _)| mesh.face_sizes[s] == out.mesh.face_sizes[f]);
            }
            out.select = [Some(out.carried(0, &verts)), Some(out.carried(1, &edges)), Some(faces)];
        }
    }
    Ok(out)
}

/// The points strictly inside the edge of corner `c` of face `range`, from its vertex on, as
/// `(vertex, corner sources)`; `inner[e]` lists them from `edges[e][0]` with their edge fractions.
fn along(mesh: &IndexedMesh, range: &Range<usize>, c: usize, inner: &[Vec<(usize, f64)>]) -> Vec<(usize, Row)> {
    let next = if c + 1 == range.end { range.start } else { c + 1 };
    let e = mesh.corner_edges[c];
    let forward = mesh.edges[e][0] == mesh.corner_verts[c];
    let points = inner[e].iter().map(|&(v, t)| (v, if forward { t } else { 1.0 - t }));
    let mut points: Vec<(usize, Row)> = points.map(|(v, t)| (v, smallvec::smallvec![(c, 1.0 - t), (next, t)])).collect();
    if !forward {
        points.reverse();
    }
    points
}

/// Face `range`'s ring with the inner edge points inserted.
fn ring_with(mesh: &IndexedMesh, range: &Range<usize>, inner: &[Vec<(usize, f64)>]) -> Vec<(usize, Row)> {
    range.clone().flat_map(|c| std::iter::once((mesh.corner_verts[c], smallvec::smallvec![(c, 1.0)])).chain(along(mesh, range, c, inner))).collect()
}

/// Split edge `e` at fractions `ts` from its first vertex into a chain carrying the edge's sources.
fn split_edge(out: &mut Sourced, mesh: &IndexedMesh, e: usize, ts: &[f64]) -> Vec<(usize, f64)> {
    let [a, b] = mesh.edges[e];
    let points: Vec<(usize, f64)> = ts.iter().map(|&t| (out.vertex(mesh.p(a).lerp(mesh.p(b), t), &[(a, 1.0 - t), (b, t)]), t)).collect();
    let chain: Vec<usize> = std::iter::once(a).chain(points.iter().map(|p| p.0)).chain([b]).collect();
    for pair in chain.windows(2) {
        out.edge(pair[0], pair[1], &[(e, 1.0)]);
    }
    points
}

/// `mesh.bisect`: selected faces (every element for `everything`) are cut by the plane through
/// `point` with `normal`, vertices within `threshold` counting as on it; then selected vertices
/// beyond `threshold` on a cleared side go with what uses them. With `fill`, each closed loop of
/// open edges on the plane gets one face, wound against its neighbours, its corners copying the
/// neighbouring corners at their vertices and its face data the face across its first cut edge.
#[allow(clippy::too_many_arguments)]
pub fn bisect(mesh: &IndexedMesh, faces: &[bool], everything: bool, point: Vec3, normal: Vec3, fill: bool, clear_inner: bool, clear_outer: bool, threshold: f64) -> Result<Sourced, String> {
    bisect_marked(mesh, faces, everything, point, normal, fill, clear_inner, clear_outer, threshold).map(|(out, _)| out)
}

/// [`bisect`], and which of the faces before any clearing or filling a split made anew: `BM_face_split` cuts from the lower corner to the
/// higher, makes the run from the higher round to the lower a new face and leaves the other to the original.
#[allow(clippy::too_many_arguments)]
pub fn bisect_marked(mesh: &IndexedMesh, faces: &[bool], everything: bool, point: Vec3, normal: Vec3, fill: bool, clear_inner: bool, clear_outer: bool, threshold: f64) -> Result<(Sourced, Vec<bool>), String> {
    mesh.validate()?;
    check(faces, mesh.face_sizes.len(), "bisect")?;
    if normal.normalized() == Vec3::ZERO {
        return Err("bisect: zero normal given".into());
    }
    // Blender's float32 arithmetic (`bmo_bisect_plane_exec`): the plane `(no, -no . co)` with the
    // normal as given, each vertex's side `co . no + w`, a split at `d1 / (d1 - d2)` placed at
    // `v1 + (v2 - v1) * fac`, and a cleared side tested against the plane moved by `threshold`, so
    // every cut vertex and every side lands on Blender's bits.
    let (no, w, eps) = {
        let no = normal.to_array().map(|x| x as f32);
        let co = point.to_array().map(|x| x as f32);
        (no, -(no[0] * co[0] + no[1] * co[1] + no[2] * co[2]), threshold as f32)
    };
    let normal = normal.normalized();
    let threshold = eps as f64;
    let f32s = |v: usize| mesh.positions[v].map(|x| x as f32);
    let (nv, ne) = (mesh.positions.len(), mesh.edges.len());
    let dot: Vec<f32> = (0..nv).map(f32s).map(|c| c[0] * no[0] + c[1] * no[1] + c[2] * no[2]).collect();
    let mut dist: Vec<f64> = dot.iter().map(|&d| (d + w) as f64).collect();
    let side = |d: f64| if d <= -threshold { -1 } else if d >= threshold { 1 } else { 0 };
    let ranges = mesh.faces();
    let mut sel_vert = vec![everything; nv];
    let mut sel_edge = vec![everything; ne];
    for range in ranges.iter().enumerate().filter(|&(f, _)| faces[f]).map(|(_, r)| r) {
        for c in range.clone() {
            sel_vert[mesh.corner_verts[c]] = true;
            sel_edge[mesh.corner_edges[c]] = true;
        }
    }
    // Every vertex, and every edge but those the plane splits, whose halves follow.
    let crossed: Vec<bool> = mesh.edges.iter().enumerate().map(|(e, &[a, b])| sel_edge[e] && side(dist[a]) * side(dist[b]) < 0).collect();
    let mut out = Sourced::default();
    let mut fresh: Vec<bool> = Vec::new();
    for v in 0..nv {
        out.vertex(mesh.p(v), &[(v, 1.0)]);
    }
    for (e, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(e, _)| !crossed[e]) {
        out.edge(a, b, &[(e, 1.0)]);
    }
    let mut inner = vec![Vec::new(); ne];
    for (e, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(e, _)| crossed[e]) {
        let (da, db) = (dist[a] as f32, dist[b] as f32);
        let fac = da / (da - db);
        inner[e] = split_edge(&mut out, mesh, e, &[fac as f64]);
        let (pa, pb) = (f32s(a), f32s(b));
        out.mesh.positions[inner[e][0].0] = [0, 1, 2].map(|k| (pa[k] + (pb[k] - pa[k]) * fac) as f64);
        dist.push(0.0);
    }
    for (f, range) in ranges.iter().enumerate() {
        let (mut below, mut above) = (false, false);
        for c in range.clone() {
            let d = side(dist[mesh.corner_verts[c]]);
            (below, above) = (below || d < 0, above || d > 0);
        }
        if !(below && above && (faces[f] || everything)) && range.clone().all(|c| inner[mesh.corner_edges[c]].is_empty()) {
            out.copy_face(mesh, f, range.clone(), |v| v);
            fresh.push(false);
            continue;
        }
        let ring = ring_with(mesh, range, &inner);
        let sides: Vec<i32> = ring.iter().map(|&(v, _)| if v >= nv { 0 } else { side(dist[v]) }).collect();
        let mut pieces = vec![((0..ring.len()).collect::<Vec<usize>>(), false)];
        if (faces[f] || everything) && sides.contains(&-1) && sides.contains(&1) {
            // Blender's `bm_face_bisect_verts`: the on-plane corners sorted across the face, each pair
            // between them split while inside; a corner whose neighbours lie on one side (or a span of
            // on-plane corners whose ends do) does not flip inside, and a pair joined by an edge is passed.
            let n = ring.len();
            let center = |k: usize| sides[k] == 0;
            let mut skip: Vec<bool> = (0..n).map(|k| center(k) && sides[(k + n - 1) % n] == sides[(k + 1) % n]).collect();
            let center_edge = (0..n).any(|k| center(k) && center((k + n - 1) % n));
            let mut on: Vec<usize> = (0..n).filter(|&k| center(k)).collect();
            if on.len() > 2 && center_edge {
                let first = (0..n).find(|&k| !center(k)).unwrap();
                let mut k = first;
                loop {
                    if !skip[k] && center(k) && center((k + 1) % n) {
                        let (prev, mut next) = ((k + n - 1) % n, (k + 2) % n);
                        while center(next) {
                            next = (next + 1) % n;
                        }
                        if sides[prev] == sides[next] {
                            let mut j = (prev + 1) % n;
                            while j != next {
                                skip[j] = true;
                                j = (j + 1) % n;
                            }
                        }
                        k = (next + n - 1) % n;
                    }
                    k = (k + 1) % n;
                    if k == first {
                        break;
                    }
                }
            }
            // Sorted in float32 as Blender does (Newell face normal, `cross(f->no, plane)`), so corners
            // the plane meets at one point keep Blender's order.
            let f32s = |p: [f64; 3]| p.map(|x| x as f32);
            let unit = |v: [f32; 3]| {
                let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                v.map(|x| x / length)
            };
            let mut face_no = [0f32; 3];
            let mut prev = f32s(mesh.positions[mesh.corner_verts[range.end - 1]]);
            for c in range.clone() {
                let cur = f32s(mesh.positions[mesh.corner_verts[c]]);
                face_no[0] += (prev[1] - cur[1]) * (prev[2] + cur[2]);
                face_no[1] += (prev[2] - cur[2]) * (prev[0] + cur[0]);
                face_no[2] += (prev[0] - cur[0]) * (prev[1] + cur[1]);
                prev = cur;
            }
            let (a, b) = (unit(face_no), unit(f32s(normal.to_array())));
            let across = unit([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]);
            let key = |k: usize| {
                let p = f32s(out.mesh.positions[ring[k].0]);
                across[0] * p[0] + across[1] * p[1] + across[2] * p[2]
            };
            on.sort_by(|&i, &j| key(i).total_cmp(&key(j)));
            let mut inside = on.len() == 2;
            for pair in on.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                if on.len() > 2 {
                    if center_edge && ((a + 1) % n == b || (b + 1) % n == a) {
                        continue;
                    }
                    inside ^= !skip[a];
                }
                if !inside {
                    continue;
                }
                let Some(i) = pieces.iter().position(|p| p.0.contains(&a) && p.0.contains(&b)) else { continue };
                let (pa, pb) = (pieces[i].0.iter().position(|&k| k == a).unwrap(), pieces[i].0.iter().position(|&k| k == b).unwrap());
                let (pa, pb) = (pa.min(pb), pa.max(pb));
                if pb - pa == 1 || pb - pa + 1 == pieces[i].0.len() {
                    continue;
                }
                // `BM_face_split(l_a, l_b)` makes the cut edge from the lower corner to the higher one, and a later cut interpolates along that direction.
                out.edge(ring[a].0, ring[b].0, &[]);
                let (piece, made) = pieces.swap_remove(i);
                pieces.push((piece[pa..=pb].to_vec(), made));
                pieces.push((piece[pb..].iter().chain(&piece[..=pa]).copied().collect(), true));
            }
        }
        for (piece, made) in pieces.into_iter().filter(|p| p.0.len() >= 3) {
            let corners: Vec<(usize, Row)> = piece.into_iter().map(|k| ring[k].clone()).collect();
            out.face(&[(f, 1.0)], &corners);
            fresh.push(made);
        }
    }
    if clear_inner || clear_outer {
        let verts: Vec<bool> = (0..out.mesh.positions.len())
            .map(|v| !(v < nv && sel_vert[v] && ((clear_outer && dot[v] + (w - eps) > 0.0) || (clear_inner && dot[v] + (w + eps) < 0.0))))
            .collect();
        out = out.retain(&verts, &vec![true; out.mesh.edges.len()], &vec![true; out.mesh.face_sizes.len()]);
    }
    let unfilled = out.mesh.face_sizes.len();
    let mut returned: Vec<usize> = Vec::new();
    if fill {
        let on = |v: usize| (Vec3::from_array(out.mesh.positions[v]) - point).dot(normal).abs() < threshold;
        let users = out.mesh.edge_corners();
        let mut face_of = vec![0; out.mesh.corner_verts.len()];
        let ranges = out.mesh.faces();
        for (f, range) in ranges.iter().enumerate() {
            face_of[range.clone()].fill(f);
        }
        let next_of = |c: usize| {
            let range = &ranges[face_of[c]];
            if c + 1 == range.end { range.start } else { c + 1 }
        };
        let mut cut = Vec::new();
        // Every edge on the plane is cut geometry, a loose one too (Blender tags it like the rest).
        for (e, &[a, b]) in out.mesh.edges.iter().enumerate().filter(|&(_, &[a, b])| on(a) && on(b)) {
            cut.push((e, a, b));
        }
        // The scan fill drops dangling edges (a vertex with one cut edge) again and again, so only
        // closed loops fill and an open chain leaves the mesh as it is. A cut with a vertex of three
        // edges goes to `scanfill` itself (`fill_network`); simple loops walk here.
        let mut around: HashMap<usize, Vec<usize>> = HashMap::new();
        for &(e, a, b) in &cut {
            around.entry(a).or_default().push(e);
            around.entry(b).or_default().push(e);
        }
        let branching = around.values().any(|edges| edges.len() > 2);
        let fills: Vec<Vec<usize>> = if branching {
            let fill_normal = if clear_outer && !clear_inner { -normal } else { normal };
            let (rings, matched) = fill_network(&out, &cut, fill_normal);
            returned = matched;
            rings
        } else {
        while let Some(v) = around.iter().find_map(|(&v, edges)| (edges.len() < 2).then_some(v)) {
            for e in around.remove(&v).unwrap() {
                let [a, b] = out.mesh.edges[e];
                if let Some(edges) = around.get_mut(&(if a == v { b } else { a })) {
                    edges.retain(|&k| k != e);
                }
            }
        }
        // Each loop walks against the winding of the first face on its lowest edge with a face (the one face a
        // cut edge has when a side is cleared), from its lowest vertex.
        let mut loops: Vec<Vec<usize>> = Vec::new();
        let mut walked: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut starts: Vec<usize> = around.keys().copied().collect();
        starts.sort_unstable();
        for start in starts {
            if walked.contains(&start) {
                continue;
            }
            let mut ring = vec![start];
            let mut ring_edges = Vec::new();
            let (mut previous, mut current) = (usize::MAX, start);
            loop {
                let e = *around[&current].iter().find(|&&e| e != previous).unwrap();
                let [a, b] = out.mesh.edges[e];
                let next = if a == current { b } else { a };
                ring_edges.push(e);
                if next == start {
                    break;
                }
                ring.push(next);
                (previous, current) = (e, next);
            }
            if ring.len() < 3 {
                return Err("unsupported: bisect fill over an open cut".into());
            }
            let Some(k) = (0..ring_edges.len()).filter(|&k| !users[ring_edges[k]].is_empty()).min_by_key(|&k| ring_edges[k]) else {
                return Err("unsupported: bisect fill over a loop of loose edges".into());
            };
            let c = users[ring_edges[k]][0];
            if out.mesh.corner_verts[c] == ring[k] {
                ring[1..].reverse();
                ring_edges.reverse();
            }
            walked.extend(ring.iter().copied());
            loops.push(ring);
        }
        let x = if normal.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
        let (u, w) = ((x - normal * normal.dot(x)).normalized(), normal.cross((x - normal * normal.dot(x)).normalized()));
        let flat = |v: usize| {
            let p = Vec3::from_array(out.mesh.positions[v]);
            (p.dot(u), p.dot(w))
        };
        let inside = |p: (f64, f64), ring: &[usize]| {
            let mut crossings = false;
            for k in 0..ring.len() {
                let (a, b) = (flat(ring[k]), flat(ring[(k + 1) % ring.len()]));
                if (a.1 > p.1) != (b.1 > p.1) && p.0 < a.0 + (p.1 - a.1) * (b.0 - a.0) / (b.1 - a.1) {
                    crossings = !crossings;
                }
            }
            crossings
        };
        // Even-odd, as Blender's fill: a loop inside an odd number of others is a hole of the smallest
        // filled loop around it. A loop with holes is bridged into one keyhole polygon, ear clipped, and its
        // triangles regrown into polygons that never repeat a vertex.
        let area = |ring: &[usize]| (0..ring.len()).map(|k| {
            let (a, b) = (flat(ring[k]), flat(ring[(k + 1) % ring.len()]));
            a.0 * b.1 - b.0 * a.1
        }).sum::<f64>() / 2.0;
        let edges_of = |ring: &[usize]| (0..ring.len()).map(|k| (flat(ring[k]), flat(ring[(k + 1) % ring.len()]))).collect::<Vec<_>>();
        // Loops that cross belong to overlapping shells (Blender's fill leaves them part-covered):
        // neither holes the other, each is capped.
        let areas: Vec<f64> = loops.iter().map(|ring| area(ring)).collect();
        let mut enclosing: Vec<Vec<usize>> = (0..loops.len()).map(|i| (0..loops.len()).filter(|&j| j != i && inside(flat(loops[i][0]), &loops[j])).collect()).collect();
        if enclosing.iter().any(|a| !a.is_empty()) {
            let sides: Vec<Vec<((f64, f64), (f64, f64))>> = loops.iter().map(|ring| edges_of(ring)).collect();
            let crossing = |i: usize, j: usize| sides[i].iter().any(|&(a, b)| sides[j].iter().any(|&(c, d)| crate::curves::segs_properly_intersect(a, b, c, d)));
            for i in 0..loops.len() {
                enclosing[i].retain(|&j| !crossing(i, j));
            }
        }
        let parent: Vec<Option<usize>> = (0..loops.len())
            .map(|i| if enclosing[i].len() % 2 == 1 { enclosing[i].iter().copied().filter(|&j| enclosing[j].len() % 2 == 0).min_by(|&a, &b| areas[a].abs().total_cmp(&areas[b].abs())) } else { None })
            .collect();
        let mut fills: Vec<Vec<usize>> = Vec::new();
        for (i, ring) in loops.iter().enumerate().filter(|&(i, _)| parent[i].is_none()) {
            let holes: Vec<&Vec<usize>> = (0..loops.len()).filter(|&j| parent[j] == Some(i)).map(|j| &loops[j]).collect();
            let polygons = if holes.is_empty() {
                vec![ring.clone()]
            } else {
                let sense = areas[i].signum();
                let local = |v: usize| (flat(v).0 * sense, flat(v).1);
                let outer: Vec<(f64, f64)> = ring.iter().map(|&v| local(v)).collect();
                let holes: Vec<Vec<usize>> = holes.iter().map(|h| if area(h) * sense > 0.0 { h.iter().rev().copied().collect() } else { h.to_vec() }).collect();
                let holes: Vec<crate::curves::HoleLoop2d> = holes.into_iter().map(|h| (h.iter().map(|&v| local(v)).collect(), h)).collect();
                let tris = crate::curves::triangulate_polygon_with_holes_2d(&outer, ring, &holes);
                let by_edge: HashMap<(usize, usize), usize> = tris.iter().enumerate().flat_map(|(t, &[a, b, c])| [((a, b), t), ((b, c), t), ((c, a), t)]).collect();
                let mut taken = vec![false; tris.len()];
                let mut polygons = Vec::new();
                for seed in 0..tris.len() {
                    if std::mem::replace(&mut taken[seed], true) {
                        continue;
                    }
                    let mut polygon = tris[seed].to_vec();
                    let mut members: std::collections::HashSet<usize> = polygon.iter().copied().collect();
                    'grow: loop {
                        for k in 0..polygon.len() {
                            let (a, b) = (polygon[k], polygon[(k + 1) % polygon.len()]);
                            let Some(&t) = by_edge.get(&(b, a)) else { continue };
                            let c = tris[t].into_iter().find(|v| *v != a && *v != b).unwrap();
                            if !taken[t] && members.insert(c) {
                                taken[t] = true;
                                polygon.insert(k + 1, c);
                                continue 'grow;
                            }
                        }
                        break;
                    }
                    polygons.push(polygon);
                }
                polygons
            };
            fills.extend(polygons);
        }
        fills
        };
        // `face_attribute_fill` copies a fill's corners in the winding triangle fill gave it (along
        // `normal`), then flips the face to its neighbours' winding: in that copy winding a corner
        // takes the corner at its vertex of the first face on the cut edge arriving at it
        // (`BM_face_copy_shared`; Blender's first corner takes the edge leaving it, but which
        // corner its scanfill and dissolve put first is not reproduced). A corner whose neighbour
        // is across a bridge, or whose cut edge lost its faces to the clear, takes its other cut
        // edge; with no faced cut edge it takes no source.
        let faced = |e: &usize| !users[*e].is_empty();
        let row = |v: usize, toward: usize| {
            let edges = &around[&v];
            let Some(e) = edges.iter().copied().filter(faced).find(|&e| out.mesh.edges[e].contains(&toward)).or_else(|| edges.iter().copied().find(faced)) else {
                return Row::new();
            };
            let c = users[e][0];
            out.corner.row(if out.mesh.corner_verts[c] == v { c } else { next_of(c) })
        };
        // Its face data (`BM_elem_attrs_copy`) comes from the face across its first faced cut edge.
        let faces: Vec<(Vec<(usize, f64)>, Vec<(usize, Row)>)> = fills
            .iter()
            .map(|polygon| {
                let n = polygon.len();
                let p = |j: usize| Vec3::from_array(out.mesh.positions[polygon[j % n]]);
                let flipped = (0..n).map(|j| p(j).cross(p(j + 1))).fold(Vec3::ZERO, |a, b| a + b).dot(normal) < 0.0;
                let toward = |j: usize| polygon[if flipped { (j + 1) % n } else { (j + n - 1) % n }];
                let edges = &around[&polygon[0]];
                let e = edges.iter().copied().filter(faced).find(|&e| out.mesh.edges[e].contains(&polygon[1])).or_else(|| polygon.iter().flat_map(|v| around[v].iter().copied()).find(faced));
                let source = e.map_or_else(Vec::new, |e| out.face.entries(face_of[users[e][0]]).collect());
                (source, (0..n).map(|j| (polygon[j], row(polygon[j], toward(j)))).collect())
            })
            .collect();
        for (source, corners) in faces {
            out.face(&source, &corners);
        }
    }
    let nf = out.mesh.face_sizes.len();
    let cut: Vec<bool> = (0..out.mesh.positions.len())
        .map(|v| ((Vec3::from_array(out.mesh.positions[v]) - point).dot(normal).abs() < threshold || out.vertex.entries(v).nth(1).is_some()) && out.vertex.entries(v).all(|(s, _)| sel_vert[s]))
        .collect();
    let along = out.mesh.edges.iter().map(|&[a, b]| cut[a] && cut[b]).collect();
    let filled = (0..nf).map(|f| f >= unfilled || returned.contains(&f)).collect();
    out.select = [Some(cut), Some(along), Some(filled)];
    Ok((out, fresh))
}

/// The faces `bmo_triangle_fill_exec` makes over the cut network `cut` (`(edge, a, b)`): the scan fill's
/// triangles, those equal to an existing face dropped (`BM_CREATE_NO_DOUBLE` returns that face), the
/// rest dissolved across their new edges, in the order the triangles made them, wherever the joined
/// ring repeats no vertex, and a joined ring equal to an existing face dropped too (the dissolve kills
/// the duplicate).
fn fill_network(out: &Sourced, cut: &[(usize, usize, usize)], normal: Vec3) -> (Vec<Vec<usize>>, Vec<usize>) {
    let positions: Vec<[f32; 3]> = out.mesh.positions.iter().map(|p| p.map(|x| x as f32)).collect();
    let edges: Vec<[usize; 2]> = cut.iter().map(|&(_, a, b)| [a, b]).collect();
    let key = |a: usize, b: usize| (a.min(b), a.max(b));
    let marked: std::collections::HashSet<(usize, usize)> = edges.iter().map(|&[a, b]| key(a, b)).collect();
    let sorted = |ring: &[usize]| {
        let mut s = ring.to_vec();
        s.sort_unstable();
        s
    };
    let existing: HashMap<Vec<usize>, usize> = out.mesh.faces().into_iter().enumerate().map(|(f, r)| (sorted(&out.mesh.corner_verts[r]), f)).collect();
    let mut matched: Vec<usize> = Vec::new();
    let triangles: Vec<[usize; 3]> = super::scanfill::triangles(&positions, &edges, normal.to_array().map(|x| x as f32))
        .into_iter()
        .filter(|t| match existing.get(&sorted(&t[..])) {
            Some(&f) => {
                matched.push(f);
                false
            }
            None => true,
        })
        .collect();
    let mut rings: Vec<Option<Vec<usize>>> = triangles.iter().map(|t| Some(t.to_vec())).collect();
    let mut diagonals: Vec<(usize, usize)> = Vec::new();
    for t in &triangles {
        for k in 0..3 {
            let d = key(t[k], t[(k + 1) % 3]);
            if !marked.contains(&d) && !diagonals.contains(&d) {
                diagonals.push(d);
            }
        }
    }
    // A piece of triangles whose outer boundary is one simple ring dissolves whole, whatever the order.
    let mut piece: Vec<usize> = (0..triangles.len()).collect();
    fn root(piece: &mut [usize], mut k: usize) -> usize {
        while piece[k] != k {
            piece[k] = piece[piece[k]];
            k = piece[k];
        }
        k
    }
    let mut by_diagonal: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (t, tri) in triangles.iter().enumerate() {
        for k in 0..3 {
            let d = key(tri[k], tri[(k + 1) % 3]);
            if !marked.contains(&d) {
                by_diagonal.entry(d).or_default().push(t);
            }
        }
    }
    for pair in by_diagonal.values().filter(|p| p.len() == 2) {
        let (a, b) = (root(&mut piece, pair[0]), root(&mut piece, pair[1]));
        piece[a.max(b)] = a.min(b);
    }
    for head in 0..triangles.len() {
        let members: Vec<usize> = (0..triangles.len()).filter(|&t| root(&mut piece, t) == head).collect();
        if members.len() < 2 {
            continue;
        }
        let next: HashMap<usize, Vec<usize>> = members.iter().flat_map(|&t| (0..3).map(move |k| (t, k))).filter(|&(t, k)| marked.contains(&key(triangles[t][k], triangles[t][(k + 1) % 3])) || by_diagonal[&key(triangles[t][k], triangles[t][(k + 1) % 3])].len() != 2).fold(HashMap::new(), |mut m, (t, k)| {
            m.entry(triangles[t][k]).or_default().push(triangles[t][(k + 1) % 3]);
            m
        });
        let total: usize = next.values().map(Vec::len).sum();
        if next.values().any(|to| to.len() != 1) {
            continue;
        }
        let start = *next.keys().min().unwrap();
        let mut ring = vec![start];
        while let Some(&v) = next.get(ring.last().unwrap()).map(|to| &to[0]) {
            if v == start || ring.len() > total {
                break;
            }
            ring.push(v);
        }
        if ring.len() == total && sorted(&ring).windows(2).all(|w| w[0] != w[1]) {
            for &t in &members {
                rings[t] = None;
            }
            rings[head] = Some(ring);
        }
    }
    for (a, b) in diagonals.into_iter().rev() {
        let holding = |rings: &[Option<Vec<usize>>], from: usize, to: usize| rings.iter().position(|r| r.as_ref().is_some_and(|r| (0..r.len()).any(|k| r[k] == from && r[(k + 1) % r.len()] == to)));
        let (Some(i), Some(j)) = (holding(&rings, a, b), holding(&rings, b, a)) else { continue };
        if i == j {
            continue;
        }
        let (first, second) = (rings[i].clone().unwrap(), rings[j].clone().unwrap());
        let (ka, kb) = (first.iter().position(|&v| v == a).unwrap(), second.iter().position(|&v| v == b).unwrap());
        let mut joined: Vec<usize> = (1..=first.len()).map(|k| first[(ka + k) % first.len()]).collect();
        joined.extend((2..second.len()).map(|k| second[(kb + k) % second.len()]));
        if sorted(&joined).windows(2).all(|w| w[0] != w[1]) {
            rings[i] = Some(joined);
            rings[j] = None;
        }
    }
    let rings = rings
        .into_iter()
        .flatten()
        .filter(|ring| !existing.contains_key(&sorted(ring)))
        .collect();
    (rings, matched)
}

/// The point mixing the corners of face `range` by `weights`, with its vertex and corner sources.
fn blend(out: &mut Sourced, mesh: &IndexedMesh, range: &Range<usize>, weights: &[f64]) -> (usize, Row) {
    let mixed: Vec<(usize, f64)> = range.clone().zip(weights.iter().copied()).filter(|&(_, w)| w != 0.0).collect();
    let position = mixed.iter().fold(Vec3::ZERO, |p, &(c, w)| p + mesh.p(mesh.corner_verts[c]) * w);
    let vertex_row: Row = mixed.iter().map(|&(c, w)| (mesh.corner_verts[c], w)).collect();
    (out.vertex(position, &vertex_row), mixed.into())
}

/// `mesh.subdivide(number_cuts=cuts)`: every edge of a selected face splits into `cuts + 1` equal
/// parts. Every face then takes BMesh's pattern for its cut edges (`bmo_subdivide_edges_exec`
/// with grid fill and straight corners): a triangle or quad cut on every edge fills with a grid,
/// a quad cut on three edges takes `quad_3edge`, a face cut on two edges that are not one
/// straight line is split by straight chords between their points (none when another face uses
/// both edges), and any other face only gains the edge points. The input's selected vertices and
/// every new one are left selected, with the edges and faces they span.
pub fn subdivide(mesh: &IndexedMesh, selected: &[bool], cuts: usize) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.face_sizes.len(), "subdivide")?;
    let mut cut_edge = vec![false; mesh.edges.len()];
    for range in mesh.faces().iter().enumerate().filter(|&(f, _)| selected[f]).map(|(_, r)| r) {
        for c in range.clone() {
            cut_edge[mesh.corner_edges[c]] = cuts > 0;
        }
    }
    let mut out = subdivide_flagged(mesh, &cut_edge, cuts)?;
    // `SUBDIV_SELECT_ORIG`: the input's vertices stay selected and every new vertex is too, then
    // edges and faces select from their vertices (`BM_mesh_select_flush_from_verts`).
    let (selected_verts, _) = super::subset::flushed_down(mesh);
    let verts: Vec<bool> = (0..out.mesh.positions.len()).map(|v| v >= mesh.positions.len() || selected_verts[v]).collect();
    let (verts, edges, faces) = super::subset::selection(&out.mesh, "VERT", &verts)?;
    out.select = [Some(verts), Some(edges), Some(faces)];
    Ok(out)
}

/// `bmesh.ops.subdivide_edges(edges=..., cuts=cuts, use_grid_fill=True)`: the `edges` split into
/// `cuts + 1` equal parts and every face takes the pattern of its cut edges, as [`subdivide`] (which
/// selects the edges of the faces it cuts) does; the selection carries over from the sources.
pub fn subdivide_edges(mesh: &IndexedMesh, edges: &[bool], cuts: usize) -> Result<Sourced, String> {
    mesh.validate()?;
    check(edges, mesh.edges.len(), "subdivide_edges")?;
    let cut_edge: Vec<bool> = edges.iter().map(|&e| e && cuts > 0).collect();
    let mut out = subdivide_flagged(mesh, &cut_edge, cuts)?;
    // Only the elements no cut touches keep their selection: the new vertices, the pieces of split edges and
    // the rebuilt faces come out unselected, the way BMesh leaves them.
    let was = |domain: usize, i: usize| mesh.select[domain].get(i).copied().unwrap_or(false);
    let verts: Vec<bool> = (0..out.mesh.positions.len()).map(|v| v < mesh.positions.len() && was(0, v)).collect();
    let mut edge_select: Vec<bool> = (0..mesh.edges.len()).filter(|&e| !cut_edge[e]).map(|e| was(1, e)).collect();
    edge_select.resize(out.mesh.edges.len(), false);
    let touched: Vec<bool> = mesh.faces().iter().map(|r| r.clone().any(|c| cut_edge[mesh.corner_edges[c]])).collect();
    let face_select: Vec<bool> = (0..out.mesh.face_sizes.len()).map(|i| out.face.entries(i).next().is_some_and(|(f, _)| !touched[f] && was(2, f))).collect();
    out.select = [Some(verts), Some(edge_select), Some(face_select)];
    Ok(out)
}

fn subdivide_flagged(mesh: &IndexedMesh, cut_edge: &[bool], cuts: usize) -> Result<Sourced, String> {
    let (ne, m) = (mesh.edges.len(), cuts + 1);
    let ranges = mesh.faces();
    let mut out = Sourced::default();
    for v in 0..mesh.positions.len() {
        out.vertex(mesh.p(v), &[(v, 1.0)]);
    }
    for (e, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(e, _)| !cut_edge[e]) {
        out.edge(a, b, &[(e, 1.0)]);
    }
    let ts: Vec<f64> = (1..m).map(|i| i as f64 / m as f64).collect();
    let inner: Vec<Vec<(usize, f64)>> = (0..ne).map(|e| if cut_edge[e] { split_edge(&mut out, mesh, e, &ts) } else { Vec::new() }).collect();
    // `subdivide_edge_addvert` splits each edge's remainder at `1 / (cuts + 1 - i)` in float32.
    for (e, points) in inner.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
        let [a, b] = mesh.edges[e];
        let (mut at, end) = (mesh.positions[a].map(|x| x as f32), mesh.positions[b].map(|x| x as f32));
        for (i, &(v, _)) in points.iter().enumerate() {
            let percent = 1.0 / (m - i) as f32;
            at = [0, 1, 2].map(|k| at[k] + (end[k] - at[k]) * percent);
            out.mesh.positions[v] = at.map(|x| x as f64);
        }
    }
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); ne];
    for (f, range) in ranges.iter().enumerate() {
        for c in range.clone() {
            users[mesh.corner_edges[c]].push(f);
        }
    }
    for (f, range) in ranges.iter().enumerate() {
        let n = range.len();
        let split: Vec<usize> = (0..n).filter(|&k| cut_edge[mesh.corner_edges[range.start + k]]).collect();
        if split.len() != n || !(3..=4).contains(&n) {
            let ring = ring_with(mesh, range, &inner);
            // Ring position of corner `k`: the corners before it and their edges' points.
            let at = |k: usize| k + cuts * split.iter().filter(|&&s| s < k).count();
            let edge = |k: usize| mesh.corner_edges[range.start + k];
            let chords: Vec<[usize; 2]> = match split[..] {
                [_, _, _] if n == 4 => {
                    // `quad_3edge_split`, its vertex list starting after the corner that follows the uncut edge.
                    let start = ((0..4).find(|k| !split.contains(k)).unwrap() + 1) % 4;
                    let v = |i: usize| (at(start) + 1 + i) % ring.len();
                    let mut chords = Vec::new();
                    let mut add = 0;
                    for i in 0..cuts {
                        if i == cuts / 2 {
                            if cuts % 2 != 0 {
                                chords.push([v(cuts - i - 1 + add), v(i + cuts + 1)]);
                            }
                            add = cuts * 2 + 2;
                        }
                        chords.push([v(cuts - i - 1 + add), v(i + cuts + 1)]);
                    }
                    chords.extend((0..cuts / 2 + 1).map(|i| [v(i), v(cuts - i + cuts * 2 + 1)]));
                    chords
                }
                [a, b] => {
                    let [ea, eb] = [edge(a), edge(b)];
                    let direction = |e: usize| (mesh.p(mesh.edges[e][1]) - mesh.p(mesh.edges[e][0])).normalized();
                    let shared = mesh.edges[ea].iter().any(|v| mesh.edges[eb].contains(v));
                    let straight = shared && (direction(ea).dot(direction(eb)) as f32).abs() > 1.0 - 0.00005;
                    let ambiguous = users[ea].iter().any(|&g| g != f && users[eb].contains(&g));
                    if straight || ambiguous { Vec::new() } else { (0..cuts).map(|j| [at(a) + 1 + j, at(b) + cuts - j]).collect() }
                }
                _ => Vec::new(),
            };
            let mut polygons = vec![(0..ring.len()).collect::<Vec<usize>>()];
            for [u, v] in chords {
                // `connect_smallest_face`: split the smallest piece holding both points.
                let found = polygons.iter().enumerate().filter_map(|(p, poly)| Some((p, poly.iter().position(|&x| x == u)?, poly.iter().position(|&x| x == v)?)));
                let Some((p, i, j)) = found.min_by_key(|&(p, ..)| polygons[p].len()) else { continue };
                let poly = &polygons[p];
                let (lo, hi) = (i.min(j), i.max(j));
                let piece: Vec<usize> = poly[hi..].iter().chain(&poly[..=lo]).copied().collect();
                polygons[p] = poly[lo..=hi].to_vec();
                polygons.push(piece);
            }
            for poly in polygons {
                out.face(&[(f, 1.0)], &poly.iter().map(|&k| ring[k].clone()).collect::<Vec<_>>());
            }
            continue;
        }
        let sides: Vec<Vec<(usize, Row)>> = (0..n)
            .map(|k| {
                let (c, next) = (range.start + k, range.start + (k + 1) % n);
                let ends = [(mesh.corner_verts[c], smallvec::smallvec![(c, 1.0)]), (mesh.corner_verts[next], smallvec::smallvec![(next, 1.0)])];
                std::iter::once(ends[0].clone()).chain(along(mesh, range, c, &inner)).chain([ends[1].clone()]).collect()
            })
            .collect();
        let side = |k: usize| &sides[k];
        let mut grid: HashMap<(usize, usize), (usize, Row)> = HashMap::new();
        let unit = m as f64;
        let cells: Vec<[(usize, usize); 4]> = if n == 4 {
            for k in 0..=m {
                grid.insert((k, 0), side(0)[k].clone());
                grid.insert((m, k), side(1)[k].clone());
                grid.insert((m - k, m), side(2)[k].clone());
                grid.insert((0, m - k), side(3)[k].clone());
            }
            for (i, j) in (1..m).flat_map(|i| (1..m).map(move |j| (i, j))) {
                let (u, v) = (i as f64 / unit, j as f64 / unit);
                grid.insert((i, j), blend(&mut out, mesh, range, &[(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v]));
            }
            // `quad_4edge_subdivide` splits each column's remainder from its first edge's point to the opposite edge's, in float32.
            for i in 1..m {
                let end = out.mesh.positions[grid[&(i, m)].0].map(|x| x as f32);
                let mut at = out.mesh.positions[grid[&(i, 0)].0].map(|x| x as f32);
                for j in 1..m {
                    at = [0, 1, 2].map(|k| at[k] + (end[k] - at[k]) * (1.0 / (m - j + 1) as f32));
                    out.mesh.positions[grid[&(i, j)].0] = at.map(|x| x as f64);
                }
            }
            (0..m).flat_map(|i| (0..m).map(move |j| [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)])).collect()
        } else {
            for k in 0..=m {
                grid.insert((k, 0), side(0)[k].clone());
                grid.insert((m - k, k), side(1)[k].clone());
                grid.insert((0, m - k), side(2)[k].clone());
            }
            for (i, j) in (1..m).flat_map(|i| (1..m - i).map(move |j| (i, j))) {
                let (u, v) = (i as f64 / unit, j as f64 / unit);
                grid.insert((i, j), blend(&mut out, mesh, range, &[1.0 - u - v, u, v]));
            }
            let up = (0..m).flat_map(|i| (0..m - i).map(move |j| [(i, j), (i + 1, j), (i, j + 1), (i, j + 1)]));
            let down = (0..m).flat_map(|i| (0..m - i - 1).map(move |j| [(i + 1, j), (i + 1, j + 1), (i, j + 1), (i, j + 1)]));
            up.chain(down).collect()
        };
        for cell in cells {
            let mut corners: Vec<(usize, Row)> = cell.iter().map(|key| grid[key].clone()).collect();
            corners.dedup_by_key(|c| c.0);
            out.face(&[(f, 1.0)], &corners);
        }
    }
    Ok(out)
}
