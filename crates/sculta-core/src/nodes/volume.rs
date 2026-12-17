//! OpenVDB's `volumeToMesh` (`VolumeToMesh.h`), as Blender's `Grid to Mesh` and Cities' signed-distance contours use it:
//! one vertex per surface cell (or per leaf of cells, by `adaptivity`), one quad per lattice edge the surface cuts.

use rayon::prelude::*;

const NO_VERTEX: u32 = u32::MAX;

/// Lattice nodes: `counts` per axis, x slowest; node `i` has index `origin + i`, at `index * scale + translation`
/// (OpenVDB's linear transform).
#[derive(Clone, Copy)]
pub struct Nodes {
    pub origin: [i64; 3],
    pub scale: [f64; 3],
    pub translation: [f64; 3],
    pub counts: [usize; 3],
}

fn product(n: [usize; 3]) -> usize {
    n[0] * n[1] * n[2]
}

fn unravel(index: usize, n: [usize; 3]) -> [usize; 3] {
    [index / (n[1] * n[2]), index / n[2] % n[1], index % n[2]]
}

/// The cube's corners as OpenVDB numbers them, as `(x, y, z)` offsets.
const CORNERS: [[usize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]];
/// The cube's edges as pairs of those corners, in the order `EDGE_GROUPS` lists them, each from the corner its zero
/// crossing is measured from.
const EDGES: [[usize; 2]; 12] = [[0, 1], [1, 2], [3, 2], [0, 3], [4, 5], [5, 6], [7, 6], [4, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
/// The cube's faces as their four corners.
const FACES: [[usize; 4]; 6] = [[0, 1, 4, 5], [1, 2, 5, 6], [2, 3, 6, 7], [0, 3, 4, 7], [0, 1, 2, 3], [4, 5, 6, 7]];
/// Cells per leaf side: surface cells merge only within a leaf, as in OpenVDB's `volumeToMesh`.
const LEAF: usize = 8;

type Cell = ([usize; 3], Surface);
type Leaf = (Vec<[f64; 3]>, Vec<Cell>);
type Polygons = (Vec<[u32; 4]>, Vec<[u32; 3]>);
pub type Contour = (Vec<[f64; 3]>, Vec<[u32; 4]>, Vec<[u32; 3]>);

/// One surface cell: the vertex of each of its edge groups and its corner signs.
#[derive(Clone, Copy)]
struct Surface {
    ids: [u32; 4],
    signs: u8,
}

fn at(values: &[f64], n: [usize; 3], i: [isize; 3]) -> f64 {
    if (0..3).any(|a| i[a] < 0 || i[a] >= n[a] as isize) {
        return OUTSIDE;
    }
    values[(i[0] as usize * n[1] + i[1] as usize) * n[2] + i[2] as usize]
}

/// The field beyond the lattice: positive, so outside.
const OUTSIDE: f64 = 1.0;

/// The sign byte of the cube of side `dim` nodes at `origin`: bit `v` set when its corner `v` is inside.
fn cube_signs(values: &[f64], n: [usize; 3], origin: [usize; 3], dim: usize) -> u8 {
    (0..8).fold(0, |bits, v| bits | u8::from(at(values, n, std::array::from_fn(|a| (origin[a] + CORNERS[v][a] * dim) as isize)) < 0.0) << v)
}

/// Whether the cube of side `dim` at `origin` cannot become one cell: its corner signs are ambiguous
/// or a sample inside it contradicts them (OpenVDB's `isNonManifold`).
fn non_manifold(values: &[f64], n: [usize; 3], origin: [usize; 3], dim: usize) -> bool {
    let signs = cube_signs(values, n, origin, dim);
    if !ADAPTABLE[usize::from(signs)] {
        return true;
    }
    let corner = |v: usize| (signs >> v) & 1 == 1;
    let inside = |corners: &[usize]| -> bool {
        let at_mean = |a: usize| origin[a] + dim * corners.iter().map(|&v| CORNERS[v][a]).sum::<usize>() / corners.len();
        at(values, n, std::array::from_fn(|a| at_mean(a) as isize)) < 0.0
    };
    let contradicts = |corners: &[usize]| corners.iter().all(|&v| corner(v) != inside(corners));
    EDGES.iter().any(|e| contradicts(e)) || FACES.iter().any(|f| contradicts(f)) || contradicts(&[0, 1, 2, 3, 4, 5, 6, 7])
}

/// Whether the corner signs make a cell with one surface patch (no corner pair joined only across a
/// diagonal): inside and outside corners each form one piece along cube edges.
fn adaptable_signs() -> [bool; 256] {
    let pieces = |signs: usize, side: bool| -> usize {
        let members: Vec<usize> = (0..8).filter(|&v| ((signs >> v) & 1 == 1) == side).collect();
        let mut seen = [false; 8];
        let mut count = 0;
        for &start in &members {
            if seen[start] {
                continue;
            }
            count += 1;
            let mut stack = vec![start];
            while let Some(v) = stack.pop() {
                if std::mem::replace(&mut seen[v], true) {
                    continue;
                }
                stack.extend(members.iter().copied().filter(|&w| (0..3).map(|a| CORNERS[v][a].abs_diff(CORNERS[w][a])).sum::<usize>() == 1));
            }
        }
        count
    };
    std::array::from_fn(|signs| pieces(signs, true) <= 1 && pieces(signs, false) <= 1)
}

static ADAPTABLE: std::sync::LazyLock<[bool; 256]> = std::sync::LazyLock::new(adaptable_signs);

/// The leaf's surface cells: per leaf cell its vertices and the leaf's vertex positions.
fn leaf_vertices(values: &[f64], raw: &[f64], iso: f64, lattice: &Nodes, leaf: [usize; 3], adaptivity: f64) -> Leaf {
    let n = lattice.counts;
    let cells = n.map(|c| c - 1);
    let origin = leaf.map(|l| l * LEAF);
    let local = |i: [usize; 3]| ((i[0] - origin[0]) * LEAF + (i[1] - origin[1])) * LEAF + (i[2] - origin[2]);
    let mut surface: Vec<([usize; 3], u8)> = Vec::new();
    for x in origin[0]..(origin[0] + LEAF).min(cells[0]) {
        for y in origin[1]..(origin[1] + LEAF).min(cells[1]) {
            for z in origin[2]..(origin[2] + LEAF).min(cells[2]) {
                let signs = cube_signs(values, n, [x, y, z], 1);
                if signs != 0 && signs != 255 {
                    surface.push(([x, y, z], signs));
                }
            }
        }
    }
    let groups = |signs: u8| EDGE_GROUPS[usize::from(signs)].iter().copied().max().unwrap_or_default();
    let mut region = vec![0_u32; LEAF * LEAF * LEAF];
    if adaptivity > 1e-7 && !surface.is_empty() {
        let mut masked = vec![false; LEAF * LEAF * LEAF];
        let block = |i: [usize; 3], dim: usize| -> [usize; 3] { std::array::from_fn(|a| origin[a] + (i[a] - origin[a]) / dim * dim) };
        for &(i, signs) in &surface {
            // A crossing edge from the cell's corner whose ring of four cells leaves the lattice cannot merge.
            let open = (0..3).any(|a| {
                let (u, v) = ((a + 1) % 3, (a + 2) % 3);
                let neighbour = [1, 4, 3][a];
                (signs & 1 != (signs >> neighbour) & 1) && (i[u] == 0 || i[v] == 0)
            });
            if !ADAPTABLE[usize::from(signs)] || groups(signs) > 1 || open {
                masked[local(block(i, 2))] = true;
            }
        }
        let normal = |i: [usize; 3]| -> [f64; 3] {
            let at = |d: [isize; 3]| at(values, n, std::array::from_fn(|a| i[a] as isize + d[a]));
            let g: [f64; 3] = std::array::from_fn(|a| at(std::array::from_fn(|b| isize::from(a == b))) - at(std::array::from_fn(|b| -isize::from(a == b))));
            let length = g.iter().map(|x| x * x).sum::<f64>().sqrt();
            g.map(|x| x / length)
        };
        let normals: Vec<([usize; 3], [f64; 3])> = surface.iter().filter(|(i, _)| !masked[local(block(*i, 2))]).map(|&(i, _)| (i, normal(i))).collect();
        let mut next = 1;
        let mut dim = 2;
        while dim <= LEAF {
            for bx in (0..LEAF).step_by(dim) {
                for by in (0..LEAF).step_by(dim) {
                    for bz in (0..LEAF).step_by(dim) {
                        let start = [origin[0] + bx, origin[1] + by, origin[2] + bz];
                        let inner: Vec<[f64; 3]> = normals.iter().filter(|(i, _)| (0..3).all(|a| (start[a]..start[a] + dim).contains(&i[a]))).map(|(_, g)| *g).collect();
                        let flat = inner.iter().all(|p| inner.iter().all(|q| 1.0 - p.iter().zip(q).map(|(a, b)| a * b).sum::<f64>() <= adaptivity));
                        if masked[local(start)] || non_manifold(values, n, start, dim) || (adaptivity < 1.0 && !flat) {
                            masked[local(block(start, 2 * dim))] = true;
                        } else {
                            for x in start[0]..start[0] + dim {
                                for y in start[1]..start[1] + dim {
                                    for z in start[2]..start[2] + dim {
                                        region[local([x, y, z])] = next;
                                    }
                                }
                            }
                            next += 1;
                        }
                    }
                }
            }
            dim *= 2;
        }
    }
    // The vertices of an edge group: the mean of the zero crossings of its edges in the cell's own coordinates, then carried
    // to the cell's index and through the transform, in OpenVDB's arithmetic (`computePoint`)
    let group_points = |i: [usize; 3], signs: u8| -> Vec<[f64; 3]> {
        (1..=groups(signs))
            .map(|g| {
                let (mut avg, mut samples) = ([0.0_f64; 3], 0);
                for (pair, _) in EDGES.iter().zip(EDGE_GROUPS[usize::from(signs)]).filter(|(_, group)| *group == g) {
                    let [a, b] = pair.map(|v| CORNERS[v]);
                    let value = |c: [usize; 3]| at(raw, n, std::array::from_fn(|k| (i[k] + c[k]) as isize));
                    let (va, vb) = (value(a), value(b));
                    let t = (iso - va) / (vb - va);
                    (0..3).for_each(|k| avg[k] += if a[k] == b[k] { a[k] as f64 } else { t });
                    samples += 1;
                }
                if samples > 1 {
                    let w = 1.0 / f64::from(samples);
                    avg = avg.map(|x| x * w);
                }
                std::array::from_fn(|k| (avg[k] + (lattice.origin[k] + i[k] as i64) as f64) * lattice.scale[k] + lattice.translation[k])
            })
            .collect()
    };
    let mut positions = Vec::new();
    let mut out = Vec::new();
    let mut merged: std::collections::BTreeMap<u32, Vec<([usize; 3], u8)>> = Default::default();
    for &(i, signs) in &surface {
        let id = region[local(i)];
        if id != 0 {
            merged.entry(id).or_default().push((i, signs));
            continue;
        }
        let mut ids = [NO_VERTEX; 4];
        for (slot, point) in ids.iter_mut().zip(group_points(i, signs)) {
            *slot = positions.len() as u32;
            positions.push(point);
        }
        out.push((i, Surface { ids, signs }));
    }
    for cells in merged.into_values() {
        let id = positions.len() as u32;
        let mean: [f64; 3] = std::array::from_fn(|k| cells.iter().map(|&(i, signs)| group_points(i, signs)[0][k]).sum::<f64>() / cells.len() as f64);
        positions.push(mean);
        out.extend(cells.into_iter().map(|(i, signs)| (i, Surface { ids: [id, NO_VERTEX, NO_VERTEX, NO_VERTEX], signs })));
    }
    (positions, out)
}

/// The contour of `raw` at `iso` (below it inside) over the lattice: vertices, then quads and triangles
/// wound counter-clockwise seen from outside, where `adaptivity` merges the surface cells of a leaf
/// into one vertex as OpenVDB's `volumeToMesh` does (cells whose normals stay within it, whose
/// corner signs are unambiguous).
pub fn surface_nets(lattice: &Nodes, raw: &[f64], iso: f64, adaptivity: f64) -> Contour {
    let values: Vec<f64> = raw.iter().map(|v| v - iso).collect();
    let values = &values[..];
    let n = lattice.counts;
    let cells = n.map(|c| c - 1);
    let leaves = cells.map(|c| c.div_ceil(LEAF));
    let built: Vec<Leaf> = (0..product(leaves))
        .into_par_iter()
        .map(|k| leaf_vertices(values, raw, iso, lattice, unravel(k, leaves), adaptivity))
        .collect();
    let mut positions = Vec::new();
    let mut slot = vec![u32::MAX; product(cells)];
    let mut surfaces: Vec<Surface> = Vec::new();
    for (points, found) in built {
        let base = positions.len() as u32;
        positions.extend(points);
        for (i, mut surface) in found {
            surface.ids.iter_mut().filter(|id| **id != NO_VERTEX).for_each(|id| *id += base);
            slot[(i[0] * cells[1] + i[1]) * cells[2] + i[2]] = surfaces.len() as u32;
            surfaces.push(surface);
        }
    }
    // The lattice edge from node `i` along `axis` cuts the four cells around it, listed
    // counter-clockwise about the axis when the edge leaves the negative side.
    let polygons: Vec<Polygons> = (0..n[0])
        .into_par_iter()
        .map(|x| {
            let (mut quads, mut triangles) = (Vec::new(), Vec::new());
            for y in 0..n[1] {
                for z in 0..n[2] {
                    let i = [x, y, z];
                    for axis in 0..3 {
                        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                        if i[axis] + 1 >= n[axis] || i[u] == 0 || i[v] == 0 || i[u] + 1 >= n[u] || i[v] + 1 >= n[v] {
                            continue;
                        }
                        let mut next = i;
                        next[axis] += 1;
                        let (inside, outside) = (at(values, n, i.map(|c| c as isize)) < 0.0, at(values, n, next.map(|c| c as isize)) < 0.0);
                        if inside == outside {
                            continue;
                        }
                        let around = |du: usize, dv: usize| -> u32 {
                            let mut cell = i;
                            cell[u] -= 1 - du;
                            cell[v] -= 1 - dv;
                            let surface = surfaces[slot[(cell[0] * cells[1] + cell[1]) * cells[2] + cell[2]] as usize];
                            let corner = |p: [usize; 3]| CORNERS.iter().position(|c| (0..3).all(|a| c[a] == p[a] - cell[a])).unwrap_or_default();
                            let (a, b) = (corner(i), corner(next));
                            let edge = EDGES.iter().position(|e| (e[0] == a && e[1] == b) || (e[0] == b && e[1] == a)).unwrap_or_default();
                            surface.ids[usize::from(EDGE_GROUPS[usize::from(surface.signs)][edge]).saturating_sub(1)]
                        };
                        let ring = [around(0, 0), around(1, 0), around(1, 1), around(0, 1)];
                        let [a, b, c, d] = if inside { ring } else { [ring[3], ring[2], ring[1], ring[0]] };
                        let distinct = |p: u32, q: u32| p != q;
                        if distinct(a, b) && distinct(a, c) && distinct(a, d) && distinct(b, c) && distinct(b, d) && distinct(c, d) {
                            quads.push([a, b, c, d]);
                        } else if a == d && distinct(b, c) && distinct(b, a) && distinct(c, a) {
                            triangles.push([a, b, c]);
                        } else if b == c && distinct(a, d) && distinct(a, b) && distinct(d, b) {
                            triangles.push([a, b, d]);
                        } else if a == b && distinct(c, d) && distinct(c, a) && distinct(d, a) {
                            triangles.push([a, c, d]);
                        } else if c == d && distinct(a, b) && distinct(a, c) && distinct(b, c) {
                            triangles.push([a, b, c]);
                        }
                    }
                }
            }
            (quads, triangles)
        })
        .collect();
    let (quads, triangles): (Vec<_>, Vec<_>) = polygons.into_iter().unzip();
    (positions, quads.concat(), triangles.concat())
}


/// OpenVDB's edge groups: for each corner-sign byte, the group of each edge of `EDGES` (0 when the surface misses it).
const EDGE_GROUPS: [[u8; 12]; 256] = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    [1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0],
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0],
    [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0],
    [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1],
    [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1],
    [0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1],
    [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1],
    [1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0],
    [1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0],
    [1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0],
    [0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0],
    [0, 1, 1, 0, 2, 0, 0, 2, 2, 0, 1, 0],
    [1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0],
    [1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0],
    [0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1],
    [1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1],
    [2, 1, 1, 2, 1, 0, 0, 1, 2, 1, 0, 1],
    [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1],
    [0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1],
    [1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1],
    [1, 0, 0, 1, 2, 0, 0, 2, 1, 2, 2, 2],
    [0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1],
    [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0],
    [1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0],
    [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0],
    [0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0],
    [2, 2, 1, 1, 1, 1, 0, 0, 1, 2, 1, 0],
    [1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0],
    [0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0],
    [0, 0, 2, 2, 1, 1, 0, 0, 0, 1, 0, 2],
    [1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1],
    [0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1],
    [0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1],
    [1, 1, 0, 0, 2, 2, 0, 0, 2, 1, 2, 2],
    [1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1],
    [0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1],
    [0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0],
    [1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
    [1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0],
    [1, 1, 2, 2, 0, 2, 0, 2, 0, 1, 2, 0],
    [1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0],
    [0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0],
    [0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1],
    [1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1],
    [1, 2, 2, 1, 0, 2, 0, 2, 1, 0, 0, 2],
    [0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1],
    [0, 2, 0, 2, 0, 1, 0, 1, 2, 2, 1, 1],
    [2, 2, 0, 0, 0, 1, 0, 1, 0, 2, 1, 1],
    [2, 0, 0, 2, 0, 1, 0, 1, 2, 0, 1, 1],
    [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0],
    [1, 0, 0, 1, 0, 2, 2, 0, 1, 0, 2, 0],
    [1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0],
    [0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0],
    [0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0],
    [1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0],
    [0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1],
    [1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1],
    [1, 2, 2, 1, 0, 1, 1, 0, 0, 1, 2, 1],
    [0, 1, 1, 0, 0, 2, 2, 0, 2, 2, 1, 2],
    [0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1],
    [1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1],
    [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1],
    [0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0],
    [1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0],
    [1, 1, 0, 0, 2, 2, 1, 1, 1, 2, 1, 0],
    [0, 2, 0, 2, 1, 1, 2, 2, 0, 1, 2, 0],
    [0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0],
    [2, 2, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0],
    [2, 0, 2, 0, 1, 1, 2, 2, 2, 1, 0, 0],
    [0, 0, 1, 1, 2, 2, 1, 1, 0, 2, 0, 0],
    [0, 0, 1, 1, 1, 1, 2, 2, 1, 0, 1, 2],
    [2, 0, 2, 0, 2, 2, 1, 1, 0, 0, 2, 1],
    [3, 2, 2, 3, 4, 4, 1, 1, 3, 4, 2, 1],
    [0, 2, 2, 0, 1, 1, 3, 3, 0, 1, 2, 3],
    [0, 2, 0, 2, 2, 2, 1, 1, 2, 0, 0, 1],
    [1, 1, 0, 0, 1, 1, 2, 2, 0, 0, 0, 2],
    [1, 0, 0, 1, 2, 2, 3, 3, 1, 2, 0, 3],
    [0, 0, 0, 0, 1, 1, 2, 2, 0, 1, 0, 2],
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0],
    [1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0],
    [1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
    [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0],
    [0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0],
    [1, 1, 2, 2, 2, 0, 2, 0, 2, 1, 0, 0],
    [1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0],
    [0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1],
    [2, 0, 2, 0, 1, 0, 1, 0, 1, 2, 2, 1],
    [2, 1, 1, 2, 2, 0, 2, 0, 0, 0, 1, 2],
    [0, 2, 2, 0, 1, 0, 1, 0, 1, 0, 2, 1],
    [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1],
    [2, 2, 0, 0, 1, 0, 1, 0, 1, 2, 0, 1],
    [1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0],
    [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0],
    [1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0],
    [0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
    [0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0],
    [2, 2, 1, 1, 0, 0, 1, 1, 0, 2, 0, 0],
    [1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
    [0, 0, 2, 2, 0, 0, 1, 1, 2, 2, 2, 1],
    [1, 0, 1, 0, 0, 0, 2, 2, 0, 1, 1, 2],
    [2, 1, 1, 2, 0, 0, 3, 3, 2, 0, 1, 3],
    [0, 1, 1, 0, 0, 0, 2, 2, 0, 0, 1, 2],
    [0, 1, 0, 1, 0, 0, 2, 2, 1, 1, 0, 2],
    [1, 1, 0, 0, 0, 0, 2, 2, 0, 1, 0, 2],
    [1, 0, 0, 1, 0, 0, 2, 2, 1, 0, 0, 2],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1],
    [1, 1, 0, 0, 0, 0, 2, 2, 0, 1, 0, 2],
    [0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1],
    [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1],
    [1, 1, 2, 2, 0, 0, 1, 1, 1, 0, 1, 2],
    [1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1],
    [0, 0, 1, 1, 0, 0, 2, 2, 2, 2, 2, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
    [1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0],
    [1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0],
    [0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0],
    [0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
    [1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0],
    [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1],
    [1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1],
    [1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1],
    [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1],
    [0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1],
    [2, 2, 1, 1, 2, 0, 2, 0, 0, 0, 2, 1],
    [1, 0, 1, 0, 2, 0, 2, 0, 1, 2, 2, 1],
    [0, 0, 2, 2, 1, 0, 1, 0, 0, 1, 1, 2],
    [0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0],
    [1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0],
    [1, 2, 2, 1, 2, 0, 2, 0, 1, 2, 0, 0],
    [0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0],
    [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0],
    [1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
    [2, 0, 0, 2, 1, 0, 1, 0, 2, 1, 1, 0],
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0],
    [0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1],
    [1, 0, 0, 1, 2, 1, 1, 2, 2, 1, 0, 1],
    [1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1],
    [0, 2, 0, 2, 1, 2, 2, 1, 1, 0, 0, 2],
    [0, 1, 1, 0, 1, 2, 2, 1, 0, 1, 2, 1],
    [1, 1, 3, 3, 2, 4, 4, 2, 2, 1, 4, 3],
    [2, 0, 2, 0, 2, 1, 1, 2, 0, 0, 1, 2],
    [0, 0, 1, 1, 2, 3, 3, 2, 2, 0, 3, 1],
    [0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0],
    [2, 0, 2, 0, 1, 2, 2, 1, 1, 2, 0, 0],
    [2, 1, 1, 2, 2, 1, 1, 2, 0, 0, 0, 0],
    [0, 1, 1, 0, 2, 1, 1, 2, 2, 0, 0, 0],
    [0, 2, 0, 2, 2, 1, 1, 2, 0, 2, 1, 0],
    [1, 1, 0, 0, 3, 2, 2, 3, 3, 1, 2, 0],
    [1, 0, 0, 1, 1, 2, 2, 1, 0, 0, 2, 0],
    [0, 0, 0, 0, 2, 1, 1, 2, 2, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1],
    [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1],
    [1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1],
    [0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1],
    [0, 2, 2, 0, 0, 1, 1, 0, 2, 2, 1, 2],
    [1, 1, 2, 2, 0, 3, 3, 0, 0, 1, 3, 2],
    [1, 0, 1, 0, 0, 2, 2, 0, 1, 0, 2, 1],
    [0, 0, 1, 1, 0, 2, 2, 0, 0, 0, 2, 1],
    [0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0],
    [2, 1, 1, 2, 0, 1, 1, 0, 2, 0, 0, 0],
    [0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 1, 0, 2, 2, 0, 1, 1, 2, 0],
    [1, 1, 0, 0, 0, 2, 2, 0, 0, 1, 2, 0],
    [1, 0, 0, 1, 0, 2, 2, 0, 1, 0, 2, 0],
    [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1],
    [1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1],
    [1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1],
    [0, 2, 0, 2, 0, 1, 0, 1, 1, 1, 2, 2],
    [0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1],
    [2, 2, 1, 1, 0, 2, 0, 2, 2, 0, 0, 1],
    [1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1],
    [0, 0, 2, 2, 0, 1, 0, 1, 1, 1, 0, 2],
    [0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0],
    [1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0],
    [2, 1, 1, 2, 0, 2, 0, 2, 0, 2, 1, 0],
    [0, 2, 2, 0, 0, 1, 0, 1, 1, 1, 2, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0],
    [1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1],
    [1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1],
    [2, 2, 0, 0, 1, 1, 0, 0, 2, 1, 2, 2],
    [0, 1, 0, 1, 2, 2, 0, 0, 0, 2, 1, 1],
    [0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1],
    [1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 0, 2],
    [1, 0, 1, 0, 2, 2, 0, 0, 1, 2, 0, 1],
    [0, 0, 2, 2, 1, 1, 0, 0, 0, 1, 0, 2],
    [0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0],
    [1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0],
    [1, 2, 2, 1, 3, 3, 0, 0, 1, 3, 2, 0],
    [0, 1, 1, 0, 2, 2, 0, 0, 0, 2, 1, 0],
    [0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0],
    [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
    [2, 0, 0, 2, 1, 1, 0, 0, 2, 1, 0, 0],
    [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1],
    [2, 0, 0, 2, 1, 0, 0, 1, 1, 2, 2, 2],
    [1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1],
    [0, 1, 0, 1, 2, 0, 0, 2, 2, 0, 1, 1],
    [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1],
    [1, 1, 3, 3, 2, 0, 0, 2, 2, 1, 0, 3],
    [1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1],
    [0, 0, 2, 2, 1, 0, 0, 1, 1, 0, 0, 2],
    [0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0],
    [1, 0, 1, 0, 2, 0, 0, 2, 2, 1, 1, 0],
    [1, 2, 2, 1, 1, 0, 0, 1, 0, 0, 2, 0],
    [0, 1, 1, 0, 2, 0, 0, 2, 2, 0, 1, 0],
    [0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0],
    [1, 1, 0, 0, 2, 0, 0, 2, 2, 1, 0, 0],
    [1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1],
    [1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1],
    [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1],
    [0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1],
    [1, 1, 2, 2, 0, 0, 0, 0, 0, 1, 0, 2],
    [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1],
    [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0],
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0],
    [1, 2, 2, 1, 0, 0, 0, 0, 1, 0, 2, 0],
    [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];
