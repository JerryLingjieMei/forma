//! `BLI_scanfill_calc_ex` as `bmo_triangle_fill_exec` calls it (holes, polys and loose-edge removal, the
//! plane normal given), in float32: the triangles Blender's scan fill makes of an edge network, whose
//! shared edges, holes and dangling edges it sorts out by sweeping the plane top to bottom.

use super::sample::{dot, F3};

const SF_EPSILON: f32 = 0.00003;
const NEW: u8 = 0;
const AVAILABLE: u8 = 1;
const INTERNAL: u8 = 2;

#[derive(Clone)]
struct PolyFill {
    edges: usize,
    verts: usize,
    min: [f32; 2],
    max: [f32; 2],
    valid: bool,
    nr: usize,
}

struct Fill {
    xy: Vec<[f32; 2]>,
    edge_count: Vec<usize>,
    flag: Vec<u8>,
    poly: Vec<usize>,
    edge: Vec<[usize; 2]>,
    edge_flag: Vec<u8>,
    edge_poly: Vec<usize>,
}

fn unit(a: F3) -> F3 {
    let d = dot(a, a);
    if d > 1.0e-35 { a.map(|x| x * (1.0 / d.sqrt())) } else { [0.0; 3] }
}

/// `compare_v2v2`: both coordinates within `eps`.
fn near(a: [f32; 2], b: [f32; 2], eps: f32) -> bool {
    (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps
}

/// `testedgeside`: whether `p` is on the inner side of the edge `a`-`b`.
fn edge_side(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> bool {
    let inp = (b[0] - a[0]) * (a[1] - p[1]) + (a[1] - b[1]) * (a[0] - p[0]);
    if inp < 0.0 {
        return false;
    }
    !(inp == 0.0 && (a == p || b == p))
}

fn cos_at(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    let norm = |v: [f32; 2]| {
        let d = v[0] * v[0] + v[1] * v[1];
        if d > 1.0e-35 { v.map(|x| x * (1.0 / d.sqrt())) } else { [0.0; 2] }
    };
    let (u, w) = (norm([b[0] - a[0], b[1] - a[1]]), norm([b[0] - c[0], b[1] - c[1]]));
    u[0] * w[0] + u[1] * w[1]
}

impl Fill {
    /// `vergscdata`: the order vertices sweep in, top to bottom then left to right.
    fn before(&self, a: usize, b: usize) -> std::cmp::Ordering {
        let (p, q) = (self.xy[a], self.xy[b]);
        if p[1] < q[1] {
            std::cmp::Ordering::Greater
        } else if p[1] > q[1] {
            std::cmp::Ordering::Less
        } else if p[0] > q[0] {
            std::cmp::Ordering::Greater
        } else if p[0] < q[0] {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    }

    /// `addedgetoscanlist`: edge `e` turned top-left first and put in order in its first vertex's list;
    /// whether it was new there.
    fn add_edge(&mut self, lists: &mut [Vec<usize>], sweep: &[usize], e: usize) -> Option<usize> {
        let [a, b] = self.edge[e];
        let (p, q) = (self.xy[a], self.xy[b]);
        if (p[1] == q[1] && p[0] > q[0]) || p[1] < q[1] {
            self.edge[e] = [b, a];
        }
        let [v1, v2] = self.edge[e];
        let at = sweep.iter().position(|&v| v == v1)?;
        let list = &lists[at];
        if list.is_empty() {
            lists[at].push(e);
            return None;
        }
        let (x, y) = (self.xy[v1][0], self.xy[v1][1]);
        let key = |w: usize| {
            let fac = self.xy[w][1] - y;
            if fac == 0.0 { 1.0e10 * (self.xy[w][0] - x) } else { (x - self.xy[w][0]) / fac }
        };
        let fac1 = key(v2);
        let mut place = list.len();
        for (k, &ed) in list.iter().enumerate() {
            if self.edge[ed][1] == v2 {
                return Some(at);
            }
            if key(self.edge[ed][1]) > fac1 {
                place = k;
                break;
            }
        }
        lists[at].insert(place, e);
        None
    }
}

/// The triangles (as indices into `co`) `BLI_scanfill_calc_ex` makes of `edges`, projected along `normal`.
pub fn triangles(co: &[F3], edges: &[[usize; 2]], normal: F3) -> Vec<[usize; 3]> {
    let mut seen = vec![usize::MAX; co.len()];
    let mut verts: Vec<usize> = Vec::new();
    let mut fill = Fill { xy: Vec::new(), edge_count: Vec::new(), flag: Vec::new(), poly: Vec::new(), edge: Vec::new(), edge_flag: Vec::new(), edge_poly: Vec::new() };
    for &[a, b] in edges {
        let pair = [a, b].map(|v| {
            if seen[v] == usize::MAX {
                seen[v] = verts.len();
                verts.push(v);
            }
            seen[v]
        });
        fill.edge.push(pair);
        fill.edge_flag.push(NEW);
        fill.edge_poly.push(usize::MAX);
    }
    // `axis_dominant_v3_to_m3_negate`: the plane's two axes from `ortho_basis_v3v3_v3` of the negated normal.
    let axis = unit(normal).map(|x| -x);
    let f = axis[0] * axis[0] + axis[1] * axis[1];
    let (right, up) = if f > f32::EPSILON {
        let d = 1.0 / f.sqrt();
        let u = [axis[1] * d, -axis[0] * d, 0.0];
        (u, [-axis[2] * u[1], axis[2] * u[0], axis[0] * u[1] - axis[1] * u[0]])
    } else {
        ([if axis[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0], [0.0, 1.0, 0.0])
    };
    fill.xy = verts.iter().map(|&v| [dot(right, co[v]), dot(up, co[v])]).collect();
    let nv = verts.len();
    fill.edge_count = vec![0; nv];
    fill.flag = vec![NEW; nv];
    fill.poly = vec![usize::MAX; nv];
    // Step 1: the connected pieces, numbered by their first vertex.
    let mut polys = 0;
    for v in 0..nv {
        if fill.poly[v] != usize::MAX {
            continue;
        }
        fill.poly[v] = polys;
        let mut changed = true;
        while changed {
            changed = false;
            for e in 0..fill.edge.len() {
                let [a, b] = fill.edge[e];
                if fill.poly[a] == usize::MAX && fill.poly[b] == polys {
                    fill.poly[a] = polys;
                    fill.edge_poly[e] = polys;
                    changed = true;
                } else if fill.poly[b] == usize::MAX && fill.poly[a] == polys {
                    fill.poly[b] = polys;
                    fill.edge_poly[e] = polys;
                    changed = true;
                } else if fill.edge_poly[e] == usize::MAX && fill.poly[a] == polys && fill.poly[b] == polys {
                    fill.edge_poly[e] = polys;
                    changed = true;
                }
            }
        }
        polys += 1;
    }
    // Step 2: strip dangling edges, each vertex first moved onto an edge it lies on.
    let mut alive = vec![true; fill.edge.len()];
    let mut gone = vec![false; nv];
    for e in 0..fill.edge.len() {
        let [a, b] = fill.edge[e];
        fill.edge_count[a] += 1;
        fill.edge_count[b] += 1;
    }
    for v in 0..nv {
        if fill.edge_count[v] != 1 {
            continue;
        }
        let first = (0..fill.edge.len()).find(|&e| alive[e] && fill.edge[e].contains(&v)).unwrap();
        if fill.edge[first][0] == v {
            fill.edge[first].swap(0, 1);
        }
        for e in 0..fill.edge.len() {
            let [a, b] = fill.edge[e];
            if !alive[e] || a == v || b == v || fill.poly[v] != fill.edge_poly[e] {
                continue;
            }
            if near(fill.xy[v], fill.xy[a], SF_EPSILON) {
                fill.edge[first][1] = a;
                fill.edge_count[a] += 1;
                fill.edge_count[v] = 0;
                break;
            }
            if near(fill.xy[v], fill.xy[b], SF_EPSILON) {
                fill.edge[first][1] = b;
                fill.edge_count[b] += 1;
                fill.edge_count[v] = 0;
                break;
            }
            let (p, q) = (fill.xy[a], fill.xy[b]);
            let inside = fill.xy[v][0] >= p[0].min(q[0]) && fill.xy[v][0] <= p[0].max(q[0]) && fill.xy[v][1] >= p[1].min(q[1]) && fill.xy[v][1] <= p[1].max(q[1]);
            if inside {
                let (d, w) = ([q[0] - p[0], q[1] - p[1]], [fill.xy[v][0] - p[0], fill.xy[v][1] - p[1]]);
                let length = d[0] * d[0] + d[1] * d[1];
                let lambda = if length > 0.0 { (w[0] * d[0] + w[1] * d[1]) / length } else { 0.0 };
                let closest = [p[0] + lambda * d[0], p[1] + lambda * d[1]];
                let dist = (closest[0] - fill.xy[v][0]).powi(2) + (closest[1] - fill.xy[v][1]).powi(2);
                if dist < SF_EPSILON * SF_EPSILON {
                    fill.edge.push([a, v]);
                    fill.edge_flag.push(NEW);
                    fill.edge_poly.push(fill.edge_poly[e]);
                    alive.push(true);
                    fill.edge[e][0] = v;
                    fill.edge_count[v] = 3;
                    break;
                }
            }
        }
    }
    let mut stripped = true;
    while stripped {
        stripped = false;
        for e in 0..fill.edge.len() {
            if !alive[e] {
                continue;
            }
            let [a, b] = fill.edge[e];
            if fill.edge_count[a] == 1 {
                fill.edge_count[b] -= 1;
                gone[a] = true;
                alive[e] = false;
                stripped = true;
            } else if fill.edge_count[b] == 1 {
                fill.edge_count[a] -= 1;
                gone[b] = true;
                alive[e] = false;
                stripped = true;
            }
        }
    }
    if !alive.iter().any(|&a| a) {
        return Vec::new();
    }
    // Step 3 and 4: bounds per piece, pieces whose bounds touch joined into one.
    let mut pf: Vec<PolyFill> = (0..polys).map(|nr| PolyFill { edges: 0, verts: 0, min: [1.0e20; 2], max: [-1.0e20; 2], valid: false, nr }).collect();
    for e in (0..fill.edge.len()).filter(|&e| alive[e]) {
        pf[fill.edge_poly[e]].edges += 1;
    }
    for v in (0..nv).filter(|&v| !gone[v]) {
        let p = &mut pf[fill.poly[v]];
        p.verts += 1;
        for k in 0..2 {
            p.min[k] = p.min[k].min(fill.xy[v][k]);
            p.max[k] = p.max[k].max(fill.xy[v][k]);
        }
        if fill.edge_count[v] > 2 {
            p.valid = true;
        }
    }
    if polys > 1 {
        let touches = |a: &PolyFill, b: &PolyFill| a.edges != 0 && b.edges != 0 && !(a.max[0] < b.min[0] || a.max[1] < b.min[1] || a.min[0] > b.max[0] || a.min[1] > b.max[1]);
        let mut target: Vec<usize> = (0..polys).collect();
        fn spread(pf: &[PolyFill], target: &mut [usize], goal: usize, test: usize, touches: &dyn Fn(&PolyFill, &PolyFill) -> bool) {
            for b in goal + 1..pf.len() {
                if target[b] != b {
                    continue;
                }
                if touches(&pf[test], &pf[b]) {
                    target[b] = goal;
                    spread(pf, target, goal, b, touches);
                }
            }
        }
        for a in 0..polys {
            if target[a] == a {
                spread(&pf, &mut target, a, a, &touches);
            }
        }
        for a in 0..polys {
            if target[a] != a {
                let (src, dst) = (pf[a].clone(), target[a]);
                for v in 0..nv {
                    if fill.poly[v] == src.nr {
                        fill.poly[v] = pf[dst].nr;
                    }
                }
                for e in 0..fill.edge.len() {
                    if fill.edge_poly[e] == src.nr {
                        fill.edge_poly[e] = pf[dst].nr;
                    }
                }
                let d = &mut pf[dst];
                d.verts += src.verts;
                d.edges += src.edges;
                for k in 0..2 {
                    d.max[k] = d.max[k].max(src.max[k]);
                    d.min[k] = d.min[k].min(src.min[k]);
                }
                d.valid |= src.valid;
                pf[a].verts = 0;
                pf[a].edges = 0;
            }
        }
    }
    // Step 5: the sweep over each piece.
    let mut out = Vec::new();
    let given = fill.edge.len();
    for p in pf.iter().filter(|p| p.edges > 1) {
        let vs: Vec<usize> = (0..nv).filter(|&v| !gone[v] && fill.poly[v] == p.nr).collect();
        let es: Vec<usize> = (0..given).filter(|&e| alive[e] && fill.edge_poly[e] == p.nr).collect();
        for tri in sweep(&mut fill, &vs, &es, !p.valid) {
            out.push(tri.map(|v| verts[v]));
        }
    }
    out
}

/// `scanfill`: the sweep over one piece's vertices `vs` and edges `es`; `two_connected` when no vertex of
/// it has more than two edges.
fn sweep(fill: &mut Fill, vs: &[usize], es: &[usize], two_connected: bool) -> Vec<[usize; 3]> {
    let mut order: Vec<usize> = vs.to_vec();
    order.sort_by(|&a, &b| fill.before(a, b));
    for &v in &order {
        fill.flag[v] = NEW;
    }
    let verts = order.len();
    let mut lists: Vec<Vec<usize>> = vec![Vec::new(); verts];
    for &e in es {
        if fill.edge[e][0] != fill.edge[e][1] {
            fill.add_edge(&mut lists, &order, e);
        }
    }
    let max_faces = 2 * verts;
    let mut tris = Vec::new();
    let mut a = 0;
    while a < verts {
        let mut k = 0;
        while k < lists[a].len() {
            let ed1 = lists[a][k];
            let [v1, v2] = fill.edge[ed1];
            if fill.edge_count[v1] == 1 || fill.edge_count[v2] == 1 {
                lists[a].remove(k);
                for v in [v1, v2] {
                    if fill.edge_count[v] > 1 {
                        fill.edge_count[v] -= 1;
                    }
                }
            } else {
                fill.flag[v2] = AVAILABLE;
                k += 1;
            }
        }
        while !lists[a].is_empty() {
            let ed1 = lists[a][0];
            if tris.len() >= max_faces {
                a = verts;
                break;
            }
            if lists[a].len() == 1 {
                lists[a].clear();
                let [p, q] = fill.edge[ed1];
                fill.flag[q] = NEW;
                fill.edge_count[p] -= 1;
                fill.edge_count[q] -= 1;
            } else {
                let ed2 = lists[a][1];
                let (t1, t2, t3) = (fill.edge[ed1][1], fill.edge[ed1][0], fill.edge[ed2][1]);
                if t1 == t2 || t2 == t3 {
                    break;
                }
                let (p1, p2, p3) = (fill.xy[t1], fill.xy[t2], fill.xy[t3]);
                let min_y = p1[1].min(p3[1]);
                let mut best: Option<usize> = None;
                let mut best_cos = -1.0f32;
                let mut first = false;
                for b in a + 1..verts {
                    let w = order[b];
                    if fill.flag[w] != NEW {
                        continue;
                    }
                    if fill.xy[w][1] <= min_y {
                        break;
                    }
                    let p = fill.xy[w];
                    if edge_side(p1, p2, p) && edge_side(p2, p3, p) && edge_side(p3, p1, p) {
                        match best {
                            None => best = Some(b),
                            Some(held) => {
                                if !first {
                                    best_cos = cos_at(p2, p1, fill.xy[order[held]]);
                                    first = true;
                                }
                                let test = cos_at(p2, p1, p);
                                if test > best_cos {
                                    best = Some(b);
                                    best_cos = test;
                                }
                            }
                        }
                    }
                }
                if let Some(b) = best {
                    let target = order[b];
                    fill.edge.push([t2, target]);
                    fill.edge_flag.push(INTERNAL);
                    fill.edge_poly.push(fill.edge_poly[ed1]);
                    let ed3 = fill.edge.len() - 1;
                    lists[a].insert(1, ed3);
                    fill.flag[target] = AVAILABLE;
                    fill.edge_count[t2] += 1;
                    fill.edge_count[target] += 1;
                } else {
                    tris.push([t1, t2, t3]);
                    lists[a].remove(0);
                    fill.flag[t1] = NEW;
                    fill.edge_count[t2] -= 1;
                    fill.edge_count[t1] -= 1;
                    if fill.edge_flag[ed2] == NEW && two_connected {
                        let at2 = lists[a].iter().position(|&e| e == ed2).unwrap();
                        lists[a].remove(at2);
                        let [p, q] = fill.edge[ed2];
                        fill.flag[q] = NEW;
                        fill.edge_count[p] -= 1;
                        fill.edge_count[q] -= 1;
                    }
                    fill.edge.push([t1, t3]);
                    fill.edge_flag.push(INTERNAL);
                    fill.edge_poly.push(fill.edge_poly[ed1]);
                    let ed3 = fill.edge.len() - 1;
                    fill.edge_count[t1] += 1;
                    fill.edge_count[t3] += 1;
                    if let Some(found) = fill.add_edge(&mut lists, &order, ed3) {
                        fill.edge_count[t1] -= 1;
                        fill.edge_count[t3] -= 1;
                        if let Some(k) = lists[found].iter().position(|&e| fill.edge[e] == [t1, t3] || fill.edge[e] == [t3, t1]) {
                            if two_connected {
                                let e = lists[found].remove(k);
                                let [p, q] = fill.edge[e];
                                fill.edge_count[p] -= 1;
                                fill.edge_count[q] -= 1;
                            }
                        }
                    }
                }
            }
            let mut k = 0;
            while k < lists[a].len() {
                let [p, q] = fill.edge[lists[a][k]];
                if fill.edge_count[p] < 2 || fill.edge_count[q] < 2 {
                    lists[a].remove(k);
                    for v in [p, q] {
                        if fill.edge_count[v] > 1 {
                            fill.edge_count[v] -= 1;
                        }
                    }
                } else {
                    k += 1;
                }
            }
        }
        a += 1;
    }
    tris
}
