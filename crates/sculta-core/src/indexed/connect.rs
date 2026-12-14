//! `mesh.vert_connect_nonplanar` (`bmo_connect_verts_nonplanar_exec`): faces of more than three sides split along the
//! diagonal that makes the flattest pair of halves, until the halves bend no more than the angle limit.

use super::{check, IndexedMesh, Row, Sourced};

type V3 = [f32; 3];

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `BM_face_calc_normal_subset`: Newell's method over `ring`, closed from its last vertex, normalized (zero stays zero).
fn normal(ring: &[V3]) -> V3 {
    let mut n = [0.0f32; 3];
    let mut prev = ring[ring.len() - 1];
    for &cur in ring {
        n[0] += (prev[1] - cur[1]) * (prev[2] + cur[2]);
        n[1] += (prev[2] - cur[2]) * (prev[0] + cur[0]);
        n[2] += (prev[0] - cur[0]) * (prev[1] + cur[1]);
        prev = cur;
    }
    let d = dot(n, n);
    if d > 1.0e-35 { n.map(|x| x * (1.0 / d.sqrt())) } else { [0.0; 3] }
}

/// `bm_face_subset_calc_planar`: the summed height steps of `ring` along `no`.
fn planar_error(ring: &[V3], no: V3) -> f32 {
    let mut prev = dot(no, ring[ring.len() - 1]);
    ring.iter().map(|&p| { let z = dot(no, p); let d = (z - prev).abs(); prev = z; d }).sum()
}

/// `axis_dominant_v3_to_m3` rows: the plane basis `(x, y)` of a unit normal.
fn basis(n: V3) -> [V3; 2] {
    let f = n[0] * n[0] + n[1] * n[1];
    if f > f32::EPSILON {
        let d = 1.0 / f.sqrt();
        let n1 = [n[1] * d, -n[0] * d, 0.0];
        [n1, [-n[2] * n1[1], n[2] * n1[0], n[0] * n1[1] - n[1] * n1[0]]]
    } else {
        [[if n[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0], [0.0, 1.0, 0.0]]
    }
}

fn angle_pos(a: [f32; 2], b: [f32; 2]) -> f32 {
    let angle = (a[1] * b[0] - a[0] * b[1]).atan2(a[0] * b[0] + a[1] * b[1]);
    if angle < 0.0 { angle + std::f32::consts::TAU } else { angle }
}

fn unit2(v: [f32; 2]) -> [f32; 2] {
    let l = (v[0] * v[0] + v[1] * v[1]).sqrt();
    if l == 0.0 { [0.0; 2] } else { [v[0] / l, v[1] / l] }
}

/// `isect_seg_seg_v2` is a proper crossing.
fn crosses(v1: [f32; 2], v2: [f32; 2], v3: [f32; 2], v4: [f32; 2]) -> bool {
    let div = (v2[0] - v1[0]) * (v4[1] - v3[1]) - (v2[1] - v1[1]) * (v4[0] - v3[0]);
    if div == 0.0 {
        return false;
    }
    let lambda = ((v1[1] - v3[1]) * (v4[0] - v3[0]) - (v1[0] - v3[0]) * (v4[1] - v3[1])) / div;
    let mu = ((v1[1] - v3[1]) * (v2[0] - v1[0]) - (v1[0] - v3[0]) * (v2[1] - v1[1])) / div;
    (0.0..=1.0).contains(&lambda) && (0.0..=1.0).contains(&mu) && lambda != 0.0 && lambda != 1.0 && mu != 0.0 && mu != 1.0
}

/// `is_poly_convex_v2`.
fn convex(p: &[[f32; 2]]) -> bool {
    let n = p.len();
    let (mut prev, mut cur) = (p[n - 1], p[0]);
    let mut dir_prev = [p[n - 2][0] - prev[0], p[n - 2][1] - prev[1]];
    let mut sign = 0;
    for k in 0..n {
        let dir = [prev[0] - cur[0], prev[1] - cur[1]];
        let cross = dir_prev[0] * dir[1] - dir_prev[1] * dir[0];
        sign |= if cross < 0.0 { 1 } else if cross > 0.0 { 2 } else { 0 };
        if sign == 3 {
            return false;
        }
        dir_prev = dir;
        prev = cur;
        cur = p[(k + 1) % n];
    }
    true
}

/// `BM_face_splits_check_legal` for one split `(a, b)` of `ring` with unit normal `no`: a split of a concave face
/// must lie inside it.
fn legal(ring: &[V3], no: V3, a: usize, b: usize) -> bool {
    let [bx, by] = basis(no);
    let mut p: Vec<[f32; 2]> = ring.iter().map(|&c| [dot(bx, c), dot(by, c)]).collect();
    if convex(&p) {
        return true;
    }
    let n = p.len();
    let centre = p.iter().fold([0.0f32; 2], |s, q| [s[0] + q[0], s[1] + q[1]]).map(|x| x * (1.0 / n as f32));
    p.iter_mut().for_each(|q| *q = [q[0] - centre[0], q[1] - centre[1]]);
    if p[a] == p[b] {
        return true;
    }
    let pair_dir = unit2([p[b][0] - p[a][0], p[b][1] - p[a][1]]);
    for (side, &at) in [a, b].iter().enumerate() {
        let co = p[at];
        let (mut prev, mut next) = ((at + n - 1) % n, (at + 1) % n);
        let mut limit = n.saturating_sub(3);
        while p[prev] == co && limit > 0 {
            limit -= 1;
            prev = (prev + n - 1) % n;
        }
        limit = n.saturating_sub(3);
        while p[next] == co && limit > 0 {
            limit -= 1;
            next = (next + 1) % n;
        }
        let other = if side == 0 { pair_dir } else { [-pair_dir[0], -pair_dir[1]] };
        let dir_prev = unit2([p[prev][0] - co[0], p[prev][1] - co[1]]);
        let dir_next = unit2([p[next][0] - co[0], p[next][1] - co[1]]);
        if angle_pos(dir_prev, other) > angle_pos(dir_prev, dir_next) {
            return false;
        }
    }
    (0..n).all(|i| {
        let j = (i + n - 1) % n;
        [a, b].contains(&i) || [a, b].contains(&j) || !crosses(p[j], p[i], p[a], p[b])
    })
}

/// `bm_face_split_find`: the legal diagonal `(a, b)` of `ring` (positions of its loops) with the smallest summed
/// planarity error of its two halves, and the cosine between the halves' normals.
fn split_find(ring: &[V3]) -> Option<(usize, usize, f32)> {
    let n = ring.len();
    let no = normal(ring);
    let (mut best_err, mut best) = (f32::MAX, None);
    for a in 0..n {
        for b in a + 2..n {
            if a == 0 && b == n - 1 {
                continue;
            }
            let half_a: Vec<V3> = ring[a..=b].to_vec();
            let half_b: Vec<V3> = ring[b..].iter().chain(&ring[..=a]).copied().collect();
            let (no_a, no_b) = (normal(&half_a), normal(&half_b));
            if dot(no_a, no_a) == 0.0 || dot(no_b, no_b) == 0.0 {
                continue;
            }
            let err = planar_error(&half_a, no_a) + planar_error(&half_b, no_b);
            if err < best_err && legal(ring, no, a, b) {
                best_err = err;
                best = Some((a, b, dot(no_a, no_b)));
            }
        }
    }
    best
}

/// `mesh.vert_connect_nonplanar` over the `selected` faces with `angle_limit` (radians): each face of more than three
/// sides splits along its best diagonal while the halves' normals differ by more than the limit, the first half
/// keeping the face's place and the other appended; the split faces, with their vertices and edges, join the selection.
pub fn connect_verts_nonplanar(mesh: &IndexedMesh, selected: &[bool], angle_limit: f64) -> Result<Sourced, String> {
    mesh.validate()?;
    check(selected, mesh.face_sizes.len(), "connect_verts_nonplanar")?;
    let limit_cos = (angle_limit as f32).cos();
    let ranges = mesh.faces();
    let position = |c: usize| mesh.positions[mesh.corner_verts[c]].map(|x| x as f32);
    // Each face as the corners (indices into the input's) of its ring; splits append faces.
    let mut rings: Vec<Vec<usize>> = ranges.iter().map(|r| r.clone().collect()).collect();
    let mut owner: Vec<usize> = (0..rings.len()).collect();
    let mut diagonals: Vec<(usize, usize)> = Vec::new();
    let mut touched = vec![false; rings.len()];
    let mut stack: Vec<usize> = (0..rings.len()).filter(|&f| selected[f] && rings[f].len() > 3).collect();
    while let Some(f) = stack.pop() {
        let points: Vec<V3> = rings[f].iter().map(|&c| position(c)).collect();
        let Some((a, b, _)) = split_find(&points).filter(|s| s.2 < limit_cos) else { continue };
        let first: Vec<usize> = rings[f][a..=b].to_vec();
        let second: Vec<usize> = rings[f][b..].iter().chain(&rings[f][..=a]).copied().collect();
        diagonals.push((mesh.corner_verts[rings[f][a]], mesh.corner_verts[rings[f][b]]));
        let new = rings.len();
        rings[f] = first;
        rings.push(second);
        owner.push(owner[f]);
        touched[f] = true;
        touched.push(true);
        for piece in [f, new] {
            if rings[piece].len() > 3 {
                stack.push(piece);
            }
        }
    }
    let mut out = Sourced::start(mesh);
    for &(a, b) in &diagonals {
        out.edge(a, b, &[]);
    }
    for (ring, &source) in rings.iter().zip(&owner) {
        let corners: Vec<(usize, Row)> = ring.iter().map(|&c| (mesh.corner_verts[c], smallvec::smallvec![(c, 1.0)])).collect();
        out.face(&[(source, 1.0)], &corners);
    }
    out.carry_and_select_faces(mesh, &touched);
    Ok(out)
}
