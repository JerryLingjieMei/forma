//! Sampling a mesh surface at the points nearest given positions: the Proximity and Sample Nearest
//! Surface nodes' query, as Blender answers it in float32: its corner triangles in a binary
//! `BLI_kdopbvh` tree, searched depth first by `BLI_bvhtree_find_nearest`.

/// Where each query position meets the surface: its nearest point, the face holding it, that
/// point's barycentric weights on its corner triangle (`interp_weights_tri_v3`), with which Sample
/// Nearest Surface mixes a corner attribute, and so mixed its sampled `Normal`: the face's float32
/// Newell normal at each corner, on smooth meshes too (measured on Blender 5.2).
pub struct Nearest {
    pub positions: Vec<[f64; 3]>,
    pub faces: Vec<usize>,
    pub weights: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// The corners (indices into `corner_verts`) of that corner triangle, the ones `weights` mix.
    pub corners: Vec<[usize; 3]>,
}

/// The nearest surface point of the faces (`face_sizes` over `corner_verts` into `positions`) to
/// each of `queries`, and its face; where several triangles are as near, the one Blender's tree
/// search meets first.
pub fn nearest_surface(positions: &[[f64; 3]], face_sizes: &[usize], corner_verts: &[usize], queries: &[[f64; 3]]) -> Result<Nearest, String> {
    let positions: Vec<F3> = positions.iter().map(|p| p.map(|x| x as f32)).collect();
    let mut owners = Vec::new();
    let mut normals = Vec::new();
    let mut tris: Vec<[F3; 3]> = Vec::new();
    let mut tri_corners: Vec<[usize; 3]> = Vec::new();
    let mut start = 0;
    for (f, &size) in face_sizes.iter().enumerate() {
        let ring: Vec<F3> = corner_verts[start..start + size].iter().map(|&v| positions[v]).collect();
        normals.push(newell(&ring));
        for tri in corner_triangles(&ring) {
            owners.push(f);
            tris.push(tri.map(|k| ring[k]));
            tri_corners.push(tri.map(|k| start + k));
        }
        start += size;
    }
    if tris.is_empty() {
        return Err("unsupported: nearest surface of a mesh without faces".into());
    }
    let tree = Kdop::build(&tris);
    let answer = |chunk: &[[f64; 3]]| -> Vec<(usize, F3)> { chunk.iter().map(|q| tree.nearest(&tris, q.map(|x| x as f32), None)).collect() };
    let threads = if queries.len() < PARALLEL_QUERIES { 1 } else { super::threads() };
    let answers: Vec<(usize, F3)> = if threads == 1 {
        answer(queries)
    } else {
        std::thread::scope(|scope| {
            let workers: Vec<_> = queries.chunks(queries.len().div_ceil(threads)).map(|chunk| scope.spawn(move || answer(chunk))).collect();
            workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
        })
    };
    let weights: Vec<[f32; 3]> = answers.iter().map(|&(t, point)| barycentric(tris[t], point)).collect();
    Ok(Nearest {
        positions: answers.iter().map(|&(_, point)| point.map(f64::from)).collect(),
        faces: answers.iter().map(|&(t, _)| owners[t]).collect(),
        normals: answers.iter().zip(&weights).map(|(&(t, _), w)| normals[owners[t]].map(|n| (n * w[0] + n * w[1]) + n * w[2])).collect(),
        corners: answers.iter().map(|&(t, _)| tri_corners[t]).collect(),
        weights,
    })
}

/// Blender's `interp_weights_tri_v3`: signed areas in the plane of the normal's two minor axes,
/// over their sum; a third each where that sum is not usable.
fn barycentric([a, b, c]: [F3; 3], p: F3) -> [f32; 3] {
    let n = cross(sub(a, b), sub(b, c)).map(f32::abs);
    let (i, j) = if n[2] >= n[0] && n[2] >= n[1] { (0, 1) } else if n[1] >= n[0] && n[1] >= n[2] { (0, 2) } else { (1, 2) };
    let area = |u: F3, v: F3, w: F3| 0.5 * ((u[i] - v[i]) * (v[j] - w[j]) + (u[j] - v[j]) * (w[i] - v[i]));
    let w = [area(b, c, p), area(c, a, p), area(a, b, p)];
    let inverse = 1.0 / (w[0] + w[1] + w[2]);
    let w = w.map(|x| x * inverse);
    if w.iter().all(|x| x.is_finite()) { w } else { [1.0 / 3.0; 3] }
}

/// Below this many queries the search stays on the calling thread.
const PARALLEL_QUERIES: usize = 2048;

/// A node of `Kdop`: its x, y, z bounds as `[min, max]` pairs, its children (none for a leaf),
/// the axis it splits on and, for a leaf, its triangle.
#[derive(Clone, Default)]
struct Node {
    bv: [f32; 6],
    children: [usize; 2],
    count: usize,
    main_axis: usize,
    index: usize,
}

/// `BLI_bvhtree_new(n, 0, 2, 6)` over triangles inserted in order and balanced: leaves first, then
/// the implicit binary branches, the root at `n`.
pub(super) struct Kdop {
    nodes: Vec<Node>,
    root: usize,
}

impl Kdop {
    pub(super) fn build(tris: &[[F3; 3]]) -> Self {
        let n = tris.len();
        let mut nodes: Vec<Node> = tris
            .iter()
            .enumerate()
            .map(|(index, tri)| {
                let mut bv = [f32::MAX, -f32::MAX, f32::MAX, -f32::MAX, f32::MAX, -f32::MAX];
                for p in tri {
                    for a in 0..3 {
                        bv[2 * a] = bv[2 * a].min(p[a]);
                        bv[2 * a + 1] = bv[2 * a + 1].max(p[a]);
                    }
                }
                for a in 0..3 {
                    bv[2 * a] -= f32::EPSILON;
                    bv[2 * a + 1] += f32::EPSILON;
                }
                Node { bv, index, ..Node::default() }
            })
            .collect();
        let branches = (n as i64 - 1).max(1) as usize;
        nodes.resize(n + branches + 2, Node::default());
        // Branch `j` (from 1) is node `n - 1 + j`; `leafs` is permuted as the tree splits it.
        let branch = |j: usize| n - 1 + j;
        let mut leafs: Vec<usize> = (0..n).collect();
        let refit = |nodes: &mut Vec<Node>, leafs: &[usize], node: usize, begin: usize, end: usize| {
            let mut bv = [f32::MAX, -f32::MAX, f32::MAX, -f32::MAX, f32::MAX, -f32::MAX];
            for &leaf in &leafs[begin..end] {
                for a in 0..3 {
                    bv[2 * a] = bv[2 * a].min(nodes[leaf].bv[2 * a]);
                    bv[2 * a + 1] = bv[2 * a + 1].max(nodes[leaf].bv[2 * a + 1]);
                }
            }
            nodes[node].bv = bv;
            let size = [bv[1] - bv[0], bv[3] - bv[2], bv[5] - bv[4]];
            let largest = if size[0] > size[1] { if size[0] > size[2] { 1 } else { 5 } } else if size[1] > size[2] { 3 } else { 5 };
            nodes[node].main_axis = largest / 2;
            largest
        };
        let root = branch(1);
        if n == 1 {
            refit(&mut nodes, &leafs, root, 0, 1);
            nodes[root].children[0] = 0;
            nodes[root].count = 1;
            return Self { nodes, root };
        }
        // `build_implicit_tree_helper` and `implicit_leafs_index`.
        let mut per_child = vec![0i64; 33];
        let mut on_level = vec![0i64; 33];
        per_child[0] = 1;
        while per_child[0] < n as i64 {
            per_child[0] *= 2;
        }
        on_level[0] = 1;
        let mut depth = 1;
        while depth < 32 && per_child[depth - 1] != 0 {
            on_level[depth] = on_level[depth - 1] * 2;
            per_child[depth] = per_child[depth - 1] / 2;
            depth += 1;
        }
        let remain_leafs = 2 * (n as i64 - per_child[1]);
        let leaf_index = |depth: usize, child: i64| -> usize {
            let min = child * per_child[depth - 1];
            (if min <= remain_leafs {
                min
            } else if per_child[depth] != 0 {
                n as i64 - (on_level[depth - 1] - child) * per_child[depth]
            } else {
                remain_leafs
            }) as usize
        };
        let (mut i, mut depth) = (1, 1);
        while i <= branches {
            let first_of_next = 2 * i;
            for j in i..first_of_next.min(branches + 1) {
                let parent = branch(j);
                let begin = leaf_index(depth, (j - i) as i64);
                let end = leaf_index(depth, (j - i) as i64 + 1);
                let axis = refit(&mut nodes, &leafs, parent, begin, end);
                let mid = leaf_index(depth + 1, (2 * j + 1 - first_of_next) as i64);
                if begin < end {
                    let key = |leafs: &[usize], k: usize| nodes[leafs[k]].bv[axis];
                    nth_element(&mut leafs, begin, end, mid, &key);
                }
                let mut k = 0;
                while k < 2 {
                    let child = (2 * j + k - first_of_next) as i64;
                    let (b, e) = (leaf_index(depth + 1, child), leaf_index(depth + 1, child + 1));
                    nodes[parent].children[k] = match e.saturating_sub(b) {
                        0 => break,
                        1 => leafs[b],
                        _ => branch(2 * j + k),
                    };
                    k += 1;
                }
                nodes[parent].count = k;
            }
            i = first_of_next;
            depth += 1;
        }
        Self { nodes, root }
    }

    /// `BLI_bvhtree_find_nearest` with the corner-triangle callback: the triangle nearest `co` and
    /// its closest point; with a `previous` hit (Shrinkwrap's search heuristic) only a triangle strictly
    /// nearer than that point is taken, else the previous hit is returned.
    pub(super) fn nearest(&self, tris: &[[F3; 3]], co: F3, previous: Option<(usize, F3)>) -> (usize, F3) {
        let box_dist = |node: &Node| {
            let near = [0, 1, 2].map(|a| co[a].max(node.bv[2 * a]).min(node.bv[2 * a + 1]));
            let d = sub(near, co);
            dot(d, d)
        };
        let mut best = match previous {
            Some((index, point)) => {
                let d = sub(co, point);
                (index, dot(d, d), point)
            }
            None => (usize::MAX, f32::MAX, [0.0; 3]),
        };
        fn visit(tree: &Kdop, tris: &[[F3; 3]], co: F3, node: usize, best: &mut (usize, f32, F3), box_dist: &dyn Fn(&Node) -> f32) {
            let n = &tree.nodes[node];
            if n.count == 0 {
                let [a, b, c] = tris[n.index];
                let point = closest_on_tri(co, a, b, c);
                let d = sub(point, co);
                let dist = dot(d, d);
                if dist < best.1 {
                    *best = (n.index, dist, point);
                }
                return;
            }
            let forward = co[n.main_axis] <= tree.nodes[n.children[0]].bv[n.main_axis * 2 + 1];
            for k in 0..n.count {
                let child = n.children[if forward { k } else { n.count - 1 - k }];
                if box_dist(&tree.nodes[child]) < best.1 {
                    visit(tree, tris, co, child, best, box_dist);
                }
            }
        }
        if box_dist(&self.nodes[self.root]) < best.1 {
            visit(self, tris, co, self.root, &mut best, &box_dist);
        }
        (best.0, best.2)
    }

    /// `BLI_bvhtree_ray_cast`: the nearest triangle `hit` (its distance) meets along the unit `d` from
    /// `o` within `limit`, children visited near side first as `dfs_raycast` does; a triangle is taken
    /// only when strictly nearer than the best so far.
    pub(super) fn ray(&self, o: F3, d: F3, limit: f32, hit: &dyn Fn(usize) -> Option<f32>) -> Option<(f32, usize)> {
        let reaches = |node: &Node, best: f32| {
            let (mut near, mut far) = (0.0f32, best);
            for a in 0..3 {
                let (lo, hi) = (node.bv[2 * a], node.bv[2 * a + 1]);
                if d[a] == 0.0 {
                    if o[a] < lo || o[a] > hi {
                        return false;
                    }
                    continue;
                }
                let (t0, t1) = ((lo - o[a]) / d[a], (hi - o[a]) / d[a]);
                near = near.max(t0.min(t1));
                far = far.min(t0.max(t1));
            }
            near <= far
        };
        fn visit(tree: &Kdop, o: F3, d: F3, node: usize, best: &mut Option<(f32, usize)>, limit: f32, reaches: &dyn Fn(&Node, f32) -> bool, hit: &dyn Fn(usize) -> Option<f32>) {
            let n = &tree.nodes[node];
            if n.count == 0 {
                if let Some(t) = hit(n.index) {
                    if t < best.map_or(limit, |b| b.0) {
                        *best = Some((t, n.index));
                    }
                }
                return;
            }
            for k in 0..n.count {
                let child = n.children[if d[n.main_axis] > 0.0 { k } else { n.count - 1 - k }];
                if reaches(&tree.nodes[child], best.map_or(limit, |b| b.0)) {
                    visit(tree, o, d, child, best, limit, reaches, hit);
                }
            }
        }
        let mut best = None;
        if reaches(&self.nodes[self.root], limit) {
            visit(self, o, d, self.root, &mut best, limit, &reaches, hit);
        }
        best
    }
}

/// `partition_nth_element`: the introselect `BLI_kdopbvh` balances with, on `key`.
fn nth_element(a: &mut [usize], mut begin: usize, mut end: usize, n: usize, key: &dyn Fn(&[usize], usize) -> f32) {
    while end - begin > 3 {
        let (lo, mid, hi) = (begin, (begin + end) / 2, end - 1);
        let (kl, km, kh) = (key(a, lo), key(a, mid), key(a, hi));
        let pivot = if km < kl {
            if kh < km { km } else if kh < kl { kh } else { kl }
        } else if kh < km {
            if kh < kl { kl } else { kh }
        } else {
            km
        };
        let (mut i, mut j) = (begin, end);
        let cut = loop {
            while key(a, i) < pivot {
                i += 1;
            }
            j -= 1;
            while pivot < key(a, j) {
                j -= 1;
            }
            if i >= j {
                break i;
            }
            a.swap(i, j);
            i += 1;
        };
        if cut <= n {
            begin = cut;
        } else {
            end = cut;
        }
    }
    for i in begin..end {
        let (mut j, t, kt) = (i, a[i], key(a, i));
        while j != begin && kt < key(a, j - 1) {
            a[j] = a[j - 1];
            j -= 1;
        }
        a[j] = t;
    }
}

/// `closest_on_tri_to_point_v3` (Ericson), in float32 as Blender computes it.
fn closest_on_tri(p: F3, a: F3, b: F3, c: F3) -> F3 {
    let madd = |r: F3, d: F3, f: f32| [r[0] + d[0] * f, r[1] + d[1] * f, r[2] + d[2] * f];
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let ab_sq = d1 - d3;
        return if ab_sq == 0.0 { a } else { madd(a, ab, d1 / ab_sq) };
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let ac_sq = d2 - d6;
        return if ac_sq == 0.0 { a } else { madd(a, ac, d2 / ac_sq) };
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let bc_sq = (d4 - d3) + (d5 - d6);
        if bc_sq == 0.0 {
            return b;
        }
        let f = (d4 - d3) / bc_sq;
        let bc = sub(c, b);
        return [bc[0] * f + b[0], bc[1] * f + b[1], bc[2] * f + b[2]];
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    let acw = ac.map(|x| x * w);
    let r = madd(a, ab, v);
    [r[0] + acw[0], r[1] + acw[1], r[2] + acw[2]]
}

pub(super) type F3 = [f32; 3];

pub(super) fn sub(a: F3, b: F3) -> F3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(super) fn cross(a: F3, b: F3) -> F3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub(super) fn dot(a: F3, b: F3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A face's Newell normal in float32, normalized as `normalize_v3` (zero when degenerate).
pub(super) fn newell(ring: &[F3]) -> F3 {
    let mut normal = [0.0f32; 3];
    let mut prev = ring[ring.len() - 1];
    for &curr in ring {
        normal[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
        normal[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
        normal[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
        prev = curr;
    }
    let length_sq = dot(normal, normal);
    if length_sq > 1.0e-35 { normal.map(|x| x * (1.0 / length_sq.sqrt())) } else { [0.0; 3] }
}

/// `mesh.loop_triangles`: the corner indices of each triangle Blender tessellates the faces into, face by face.
pub fn loop_triangles(positions: &[[f64; 3]], face_sizes: &[usize], corner_verts: &[usize]) -> Vec<[usize; 3]> {
    let mut start = 0;
    let mut out = Vec::new();
    for &size in face_sizes {
        let ring: Vec<F3> = corner_verts[start..start + size].iter().map(|&v| positions[v].map(|x| x as f32)).collect();
        out.extend(corner_triangles(&ring).into_iter().map(|tri| tri.map(|k| start + k)));
        start += size;
    }
    out
}

/// The triangles of one face's `ring` as Blender's mesh corner triangles make them
/// (`mesh_calc_tessellation_for_face`), in its float32: a quad splits 0-2 unless that diagonal
/// folds it (`is_quad_flip_v3_first_third_fast`), an n-gon is ear clipped by `BLI_polyfill_calc`
/// in the plane of its Newell normal.
pub(super) fn corner_triangles(ring: &[F3]) -> Vec<[usize; 3]> {
    match ring.len() {
        0..=2 => Vec::new(),
        3 => vec![[0, 1, 2]],
        4 => {
            let (d12, d13, d14) = (sub(ring[1], ring[0]), sub(ring[2], ring[0]), sub(ring[3], ring[0]));
            if dot(cross(d12, d13), cross(d14, d13)) > 0.0 {
                vec![[0, 1, 3], [1, 2, 3]]
            } else {
                vec![[0, 1, 2], [0, 2, 3]]
            }
        }
        _ => {
            let normal = match newell(ring) {
                [0.0, 0.0, 0.0] => [0.0, 0.0, 1.0],
                normal => normal,
            };
            let axis = normal.map(|x| -x);
            let f = axis[0] * axis[0] + axis[1] * axis[1];
            let (u, v) = if f > f32::EPSILON {
                let d = 1.0 / f.sqrt();
                let u = [axis[1] * d, -axis[0] * d, 0.0];
                (u, [-axis[2] * u[1], axis[2] * u[0], axis[0] * u[1] - axis[1] * u[0]])
            } else {
                ([if axis[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0], [0.0, 1.0, 0.0])
            };
            polyfill(&ring.iter().map(|&p| [dot(u, p), dot(v, p)]).collect::<Vec<_>>())
        }
    }
}

const CONCAVE: i8 = -1;
const TANGENTIAL: i8 = 0;
const CONVEX: i8 = 1;

/// `BLI_polyfill_calc` (clockwise input, even clipping with sweep, concave vertices tested for
/// lying in each candidate ear): the same triangles, in its order.
fn polyfill(coords: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let n = coords.len();
    let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
    let span_sign = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
        // `span_tri_v2_sign(a, b, c)`: the sign of `area_tri_signed_v2_alt_2x(c, b, a)`.
        let (d2, d3) = ([b[0] - c[0], b[1] - c[1]], [a[0] - c[0], a[1] - c[1]]);
        let area = d2[0] * d3[1] - d3[0] * d2[1];
        if area > 0.0 { CONVEX } else if area == 0.0 { TANGENTIAL } else { CONCAVE }
    };
    let sign_of = |i: usize, next: &[usize], prev: &[usize]| span_sign(coords[prev[i]], coords[i], coords[next[i]]);
    let mut sign: Vec<i8> = (0..n).map(|i| sign_of(i, &next, &prev)).collect();
    let mut concave = sign.iter().filter(|&&s| s != CONVEX).count();
    let mut alive = vec![true; n];
    let (mut head, mut count) = (0, n);
    let mut tris = Vec::with_capacity(n - 2);
    let blocked = |tip: usize, next: &[usize], prev: &[usize], sign: &[i8], alive: &[bool]| {
        let vs = [coords[tip], coords[next[tip]], coords[prev[tip]]];
        let edge = [0, 1, 2].map(|i| [vs[(i + 1) % 3][0] - vs[i][0], vs[(i + 1) % 3][1] - vs[i][1]]);
        let c = [0, 1, 2].map(|i| edge[i][0] * vs[i][1] - vs[i][0] * edge[i][1]);
        let inside = |co: [f32; 2]| [1, 2, 0].iter().all(|&i| edge[i][1] * co[0] - edge[i][0] * co[1] + c[i] >= 0.0);
        (0..n).any(|k| alive[k] && sign[k] != CONVEX && k != tip && k != next[tip] && k != prev[tip] && inside(coords[k]))
    };
    let (mut init, mut reverse) = (0, false);
    while count > 3 {
        let mut ear = None;
        'find: for accept in [CONVEX, TANGENTIAL] {
            let mut tip = init;
            for _ in 0..count {
                if concave == 0 || (sign[tip] == accept && !blocked(tip, &next, &prev, &sign, &alive)) {
                    ear = Some(tip);
                    break 'find;
                }
                tip = if reverse { prev[tip] } else { next[tip] };
            }
        }
        let ear = ear.unwrap_or_else(|| {
            let mut tip = init;
            for _ in 0..count {
                if sign[tip] != CONCAVE {
                    return tip;
                }
                tip = next[tip];
            }
            tip
        });
        if sign[ear] != CONVEX {
            concave -= 1;
        }
        let (p, q) = (prev[ear], next[ear]);
        tris.push([p, ear, q]);
        next[p] = q;
        prev[q] = p;
        alive[ear] = false;
        if head == ear {
            head = q;
        }
        count -= 1;
        for k in [p, q] {
            if sign[k] != CONVEX {
                sign[k] = sign_of(k, &next, &prev);
                if sign[k] == CONVEX {
                    concave -= 1;
                }
            }
        }
        init = if reverse { prev[p] } else { next[q] };
        if sign[init] != CONVEX {
            init = if reverse { prev[init] } else { next[init] };
            reverse = !reverse;
        }
    }
    tris.push([head, next[head], next[next[head]]]);
    tris
}
