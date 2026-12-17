//! OpenVDB level-set grids of Geometry Nodes, held dense over the narrow band's box (a voxel is active when its value is inside
//! the band, inactive ones hold the band value, signed): `Mesh to SDF Grid` (`meshToLevelSet`), `SDF Grid Fillet` and `SDF Grid Mean`
//! (`LevelSetFilter`, then `LevelSetTracker::track`) and `Grid to Mesh` (`volumeToMesh`, [`super::volume`]).
//! A node this module does not hold answers `Unsupported`.

use super::{unsupported, Const, Error, Eval, Geometry, In, Mesh, Node, Outputs, R};
use crate::indexed::IndexedMesh;
use rayon::prelude::*;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

pub fn holds(kind: &str) -> bool {
    matches!(kind, "GeometryNodeMeshToSDFGrid" | "GeometryNodeSDFGridMean" | "GeometryNodeSDFGridFillet" | "GeometryNodeGridToMesh")
}

/// Voxel `(origin + i) * voxel` holds `values[i]`; `band` voxels either side of the surface are active, beyond them the value is `+-band * voxel`.
#[derive(Clone)]
pub struct Grid {
    pub voxel: f64,
    pub band: f64,
    pub origin: [i64; 3],
    pub dims: [usize; 3],
    pub values: Vec<f32>,
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(v: V3) -> V3 {
    let n = dot(v, v).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

/// The squared distance from `p` to the triangle `abc` (Ericson, Real-Time Collision Detection 5.1.5).
fn triangle_distance2(p: V3, a: V3, b: V3, c: V3) -> f64 {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let at = |q: V3| {
        let d = sub(p, q);
        dot(d, d)
    };
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return at(a);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return at(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return at([a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]]);
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return at(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return at([a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return at([b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])]);
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    at([a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w])
}

/// The closest point of triangle `abc` to `p`.
fn closest_point(p: V3, a: V3, b: V3, c: V3) -> V3 {
    let n = unit(cross(sub(b, a), sub(c, a)));
    let height = dot(sub(p, a), n);
    let foot = [p[0] - height * n[0], p[1] - height * n[1], p[2] - height * n[2]];
    let side = |u: V3, v: V3| dot(cross(sub(v, u), sub(foot, u)), n) >= 0.0;
    if side(a, b) && side(b, c) && side(c, a) {
        return foot;
    }
    let edge = |u: V3, v: V3| {
        let e = sub(v, u);
        let t = (dot(sub(p, u), e) / dot(e, e)).clamp(0.0, 1.0);
        [u[0] + t * e[0], u[1] + t * e[1], u[2] + t * e[2]]
    };
    [edge(a, b), edge(b, c), edge(c, a)].into_iter().min_by(|x, y| dot(sub(p, *x), sub(p, *x)).total_cmp(&dot(sub(p, *y), sub(p, *y)))).unwrap_or(a)
}

/// The mesh's corner triangles, as Blender triangulates its faces.
fn triangles(mesh: &IndexedMesh) -> Vec<[V3; 3]> {
    crate::indexed::sample::loop_triangles(&mesh.positions, &mesh.face_sizes, &mesh.corner_verts).into_iter().map(|t| t.map(|corner| mesh.positions[mesh.corner_verts[corner]])).collect()
}

struct Dense {
    dims: [usize; 3],
}

impl Dense {
    fn len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    fn slot(&self, i: [usize; 3]) -> usize {
        (i[0] * self.dims[1] + i[1]) * self.dims[2] + i[2]
    }

    fn unslot(&self, k: usize) -> [usize; 3] {
        [k / (self.dims[1] * self.dims[2]), (k / self.dims[2]) % self.dims[1], k % self.dims[2]]
    }

    /// The voxel `d` away from `i`, if it is in the lattice.
    fn step(&self, i: [usize; 3], d: [i64; 3]) -> Option<usize> {
        let j: [i64; 3] = std::array::from_fn(|a| i[a] as i64 + d[a]);
        (0..3).all(|a| j[a] >= 0 && j[a] < self.dims[a] as i64).then(|| self.slot(std::array::from_fn(|a| j[a] as usize)))
    }
}

const FACES: [[i64; 3]; 6] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

fn neighbours26() -> Vec<[i64; 3]> {
    (-1..=1).flat_map(|x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| [x, y, z]))).filter(|d| *d != [0; 3]).collect()
}

/// `math::GodunovsNormSqrd` of the backward differences `m` and forward differences `p`.
fn godunov(outside: bool, m: [f32; 3], p: [f32; 3]) -> f32 {
    (0..3)
        .map(|a| {
            if outside {
                m[a].max(0.0).powi(2).max(p[a].min(0.0).powi(2))
            } else {
                m[a].min(0.0).powi(2).max(p[a].max(0.0).powi(2))
            }
        })
        .sum()
}

/// `math::WENO5` (`FiniteDifference.h`) as the scalar template computes it: float differences in, double weights, float out.
fn weno5(v1: f32, v2: f32, v3: f32, v4: f32, v5: f32) -> f32 {
    let (c, eps) = (13.0f64 / 12.0, 1.0e-6f64 * f64::from(0.01f32));
    let sq = |x: f64| x * x;
    let (d1, d2, d3, d4, d5) = (f64::from(v1), f64::from(v2), f64::from(v3), f64::from(v4), f64::from(v5));
    let (f1, f2, f3, f4, f5) = (v1, v2, v3, v4, v5);
    let b1 = c * f64::from((f1 - 2.0 * f2 + f3) * (f1 - 2.0 * f2 + f3)) + 0.25 * sq(f64::from(f1 - 4.0 * f2) + 3.0 * d3) + eps;
    let b2 = c * f64::from((f2 - 2.0 * f3 + f4) * (f2 - 2.0 * f3 + f4)) + 0.25 * f64::from((f2 - f4) * (f2 - f4)) + eps;
    let b3 = c * f64::from((f3 - 2.0 * f4 + f5) * (f3 - 2.0 * f4 + f5)) + 0.25 * sq(3.0 * d3 - f64::from(4.0 * f4) + d5) + eps;
    let (a1, a2, a3) = (0.1 / sq(b1), 0.6 / sq(b2), 0.3 / sq(b3));
    let numerator = (a1 * (2.0 * d1 - 7.0 * d2 + 11.0 * d3) + a2 * (5.0 * d3 - d2 + 2.0 * d4) + a3 * (2.0 * d3 + 5.0 * d4 - d5)) as f32;
    (f64::from(numerator) / (6.0 * (a1 + a2 + a3))) as f32
}

const LEAF: i64 = 8;

/// `ExpandNarrowband` (`MeshToVolume.h`): per 8-voxel leaf of the mask, each mask voxel takes the distance to the nearest of the
/// polygons that own an active voxel within Manhattan distance 5 (first layer) or 6 (second layer, the leaf's 26-neighbours of
/// first-layer voxels), and activates its face neighbours while `distance + voxel < width`; at most `max_iterations` rounds.
#[allow(clippy::too_many_arguments)]
fn expand_narrowband(grid: &Dense, origin: [i64; 3], tris: &[[V3; 3]], inside: &[bool], (voxel, width, max_iterations): (f32, f32, usize), active: &mut [bool], value: &mut [f32], prim: &mut [u32]) {
    let cells = grid.len();
    let coord = |k: usize| -> [i64; 3] {
        let i = grid.unslot(k);
        std::array::from_fn(|a| origin[a] + i[a] as i64)
    };
    let slot_of = |c: [i64; 3]| -> Option<usize> {
        let i: [i64; 3] = std::array::from_fn(|a| c[a] - origin[a]);
        (0..3).all(|a| i[a] >= 0 && i[a] < grid.dims[a] as i64).then(|| grid.slot(std::array::from_fn(|a| i[a] as usize)))
    };
    let leaf_of = |c: [i64; 3]| -> [i64; 3] { c.map(|x| x.div_euclid(LEAF)) };
    let offsets: Vec<[i64; 3]> = FACES.iter().copied().chain(neighbours26().into_iter().filter(|d| d.iter().filter(|x| **x != 0).count() > 1)).collect();
    let mut mask: Vec<usize> = (0..cells).filter(|&k| !active[k] && FACES.iter().any(|d| grid.step(grid.unslot(k), *d).is_some_and(|n| active[n]))).collect();
    for _ in 0..max_iterations {
        mask.retain(|&k| !active[k]);
        if mask.is_empty() {
            break;
        }
        let mut leaves: std::collections::BTreeMap<[i64; 3], Vec<usize>> = Default::default();
        for &k in &mask {
            leaves.entry(leaf_of(coord(k))).or_default().push(k);
        }
        let leaves: Vec<([i64; 3], Vec<usize>)> = leaves.into_iter().collect();
        let (act, idx) = (&*active, &*prim);
        let results: Vec<(Vec<(usize, f32, u32)>, Vec<usize>)> = leaves
            .par_iter()
            .map(|(key, voxels)| {
                let local = |c: [i64; 3]| ((c[0].rem_euclid(LEAF) << 6) | (c[1].rem_euclid(LEAF) << 3) | c[2].rem_euclid(LEAF)) as usize;
                let mut voxels = voxels.clone();
                voxels.sort_by_key(|&k| local(coord(k)));
                let (mut lo, mut hi) = ([i64::MAX; 3], [i64::MIN; 3]);
                for &k in &voxels {
                    let c = coord(k);
                    (0..3).for_each(|a| {
                        lo[a] = lo[a].min(c[a] - 1);
                        hi[a] = hi[a].max(c[a] + 1);
                    });
                }
                let mut fragments: Vec<(u32, [i64; 3])> = vec![];
                for x in lo[0]..=hi[0] {
                    for y in lo[1]..=hi[1] {
                        for z in lo[2]..=hi[2] {
                            if let Some(n) = slot_of([x, y, z]).filter(|&n| act[n]) {
                                fragments.push((idx[n], [x, y, z]));
                            }
                        }
                    }
                }
                fragments.sort_by_key(|f| f.0);
                let update = |k: usize, manhattan_limit: i64| -> Option<(f32, u32, bool)> {
                    let c = coord(k);
                    let centre = c.map(|x| x as f64);
                    let (mut best, mut closest, mut last) = (f64::MAX, 0u32, u32::MAX);
                    for (p, f) in &fragments {
                        if *p == last || (0..3).map(|a| (f[a] - c[a]).abs()).sum::<i64>() > manhattan_limit {
                            continue;
                        }
                        last = *p;
                        let t = &tris[*p as usize];
                        let d = triangle_distance2(centre, t[0], t[2], t[1]);
                        if d < best {
                            best = d;
                            closest = *p;
                        }
                    }
                    let distance = (best.sqrt() as f32) * voxel;
                    (distance < width).then(|| (if inside[k] { -distance } else { distance }, closest, distance + voxel < width))
                };
                let (mut updates, mut next): (Vec<(usize, f32, u32)>, Vec<usize>) = (vec![], vec![]);
                let mut second = [false; 512];
                for &k in &voxels {
                    let Some((v, p, spread)) = update(k, 5) else { continue };
                    updates.push((k, v, p));
                    if spread {
                        let c = coord(k);
                        for (n, d) in offsets.iter().enumerate() {
                            let nc: [i64; 3] = std::array::from_fn(|a| c[a] + d[a]);
                            if leaf_of(nc) == *key {
                                second[local(nc)] = true;
                            } else if n < 6 {
                                next.extend(slot_of(nc));
                            }
                        }
                    }
                }
                if !updates.is_empty() {
                    let done: std::collections::HashSet<usize> = updates.iter().map(|u| u.0).collect();
                    for pos in (0..512).filter(|&p| second[p]) {
                        let c: [i64; 3] = std::array::from_fn(|a| key[a] * LEAF + [(pos >> 6) & 7, (pos >> 3) & 7, pos & 7][a] as i64);
                        let Some(k) = slot_of(c).filter(|&k| !act[k] && !done.contains(&k)) else { continue };
                        let Some((v, p, spread)) = update(k, 6) else { continue };
                        updates.push((k, v, p));
                        if spread {
                            next.extend(FACES.iter().filter_map(|d| slot_of(std::array::from_fn(|a| c[a] + d[a]))));
                        }
                    }
                }
                (updates, next)
            })
            .collect();
        let mut next: Vec<usize> = vec![];
        for (updates, spread) in results {
            for (k, v, p) in updates {
                active[k] = true;
                value[k] = v;
                prim[k] = p;
            }
            next.extend(spread);
        }
        next.sort_unstable();
        next.dedup();
        mask = next;
    }
}

/// `meshToLevelSet` (OpenVDB `MeshToVolume.h`): the polygons' voxels signed by their neighbours, the band expanded by exact distance,
/// the values renormalized (offset by 0.8 voxel, one Godunov step, min-combined, offset back) and trimmed to the band.
fn mesh_to_sdf(mesh: &IndexedMesh, voxel: f32, band: f32) -> R<Grid> {
    let vox = f64::from(voxel);
    let world = triangles(mesh);
    if world.is_empty() {
        return unsupported("GeometryNodeMeshToSDFGrid of a mesh without faces");
    }
    let inverse = 1.0 / vox;
    let tris: Vec<[V3; 3]> = world.iter().map(|t| t.map(|p| p.map(|x| (x * inverse) as f32 as f64))).collect();
    let reach = f64::from(band) + 2.0;
    let (lo, hi) = tris.iter().flatten().fold(([f64::MAX; 3], [f64::MIN; 3]), |(lo, hi), p| (std::array::from_fn(|a| lo[a].min(p[a])), std::array::from_fn(|a| hi[a].max(p[a]))));
    let pad = reach.ceil() as i64 + 2;
    let origin: [i64; 3] = std::array::from_fn(|a| lo[a].floor() as i64 - pad);
    let dims: [usize; 3] = std::array::from_fn(|a| (hi[a].ceil() as i64 + pad - origin[a] + 1) as usize);
    let grid = Dense { dims };
    let cells = grid.len();
    let near = neighbours26();
    let centre = |i: [usize; 3]| -> V3 { std::array::from_fn(|a| (origin[a] + i[a] as i64) as f64) };
    let nearest: Vec<AtomicU64> = (0..cells).map(|_| AtomicU64::new(u64::MAX)).collect();
    // `VoxelizePolygons::voxelizeTriangle`: a polygon reaches the voxels within 0.75 of it (a flood from its first vertex's voxel)
    // and their 26 neighbours, and each of them keeps the nearest polygon that reached it.
    tris.par_iter().enumerate().for_each(|(n, t)| {
        let ranges: [(usize, usize); 3] = std::array::from_fn(|a| {
            let (low, high) = (t.iter().map(|p| p[a]).fold(f64::MAX, f64::min) - 2.0, t.iter().map(|p| p[a]).fold(f64::MIN, f64::max) + 2.0);
            let first = ((low.ceil() as i64) - origin[a]).max(0) as usize;
            (first, (((high.floor() as i64) - origin[a]).min(dims[a] as i64 - 1) + 1).max(first as i64) as usize)
        });
        let local = Dense { dims: std::array::from_fn(|a| ranges[a].1 - ranges[a].0) };
        let at = |k: usize| -> [usize; 3] {
            let i = local.unslot(k);
            std::array::from_fn(|a| ranges[a].0 + i[a])
        };
        let d: Vec<f32> = (0..local.len()).map(|k| triangle_distance2(centre(at(k)), t[0], t[2], t[1]) as f32).collect();
        let first = t[0].map(|x| x.floor() as i64);
        for k in 0..local.len() {
            let i = at(k);
            let reached = d[k] <= 0.75 || near.iter().any(|o| local.step(local.unslot(k), *o).is_some_and(|m| d[m] <= 0.75)) || (0..3).all(|a| origin[a] + i[a] as i64 == first[a]);
            if reached {
                nearest[grid.slot(i)].fetch_min((u64::from(d[k].to_bits()) << 32) | n as u64, Ordering::Relaxed);
            }
        }
    });
    let (d2, mut prim): (Vec<f32>, Vec<u32>) = nearest.iter().map(|a| a.load(Ordering::Relaxed)).map(|b| if b == u64::MAX { (f32::MAX, u32::MAX) } else { (f32::from_bits((b >> 32) as u32), b as u32) }).unzip();
    let inside = winding_inside(&tris, origin, dims);
    let touching: Vec<bool> = d2.iter().map(|d| *d <= 0.75).collect();
    let mut active: Vec<bool> = (0..cells).into_par_iter().map(|k| touching[k] || near.iter().any(|d| grid.step(grid.unslot(k), *d).is_some_and(|n| touching[n]))).collect();
    // Sign markers as `meshToVolume` keeps them: squared distance, negative outside.
    let mut marker: Vec<f32> = (0..cells).map(|k| if !active[k] { f32::MAX } else if inside[k] || touching[k] { d2[k] } else { -d2[k] }).collect();
    let flipped: Vec<bool> = (0..cells)
        .into_par_iter()
        .map(|k| {
            if !active[k] || !touching[k] {
                return false;
            }
            let (i, p) = (grid.unslot(k), centre(grid.unslot(k)));
            near.iter().filter_map(|d| grid.step(i, *d)).filter(|&n| active[n] && marker[n] < -0.75).any(|n| {
                let t = &tris[prim[n] as usize];
                let c = closest_point(centre(grid.unslot(n)), t[0], t[1], t[2]);
                dot(unit(sub(centre(grid.unslot(n)), c)), unit(sub(p, c))) > 0.0
            })
        })
        .collect();
    for k in 0..cells {
        if flipped[k] {
            marker[k] = -marker[k];
        }
    }
    let negative_neighbour = |k: usize| near.iter().filter_map(|d| grid.step(grid.unslot(k), *d)).any(|n| active[n] && marker[n] < 0.0);
    let pushed: Vec<bool> = (0..cells).into_par_iter().map(|k| active[k] && marker[k] >= 0.0 && marker[k] <= 0.75 && !negative_neighbour(k)).collect();
    for k in 0..cells {
        if pushed[k] {
            marker[k] = 0.75 + 1.0e-7;
        }
    }
    let removed: Vec<bool> = (0..cells)
        .into_par_iter()
        .map(|k| active[k] && marker[k] > 0.75 && !near.iter().filter_map(|d| grid.step(grid.unslot(k), *d)).any(|n| active[n] && !(marker[n] > 0.75)))
        .collect();
    for k in 0..cells {
        if removed[k] {
            active[k] = false;
        }
    }
    let width = band * voxel;
    let mut value: Vec<f32> = (0..cells).map(|k| if !active[k] { 0.0 } else if marker[k] < 0.0 { voxel * marker[k].abs().sqrt() } else { -voxel * marker[k].sqrt() }).collect();
    let min_band = voxel * 2.0;
    if width > min_band {
        let max_iterations = (2.0 * f64::from(((width - min_band) / voxel).ceil())) as usize;
        expand_narrowband(&grid, origin, &tris, &inside, (voxel, width, max_iterations), &mut active, &mut value, &mut prim);
    }
    let fill = |k: usize| if inside[k] { -width } else { width };
    let shift = (0.8 * vox) as f32;
    let inv_voxel = 1.0f32 / voxel;
    let phi: Vec<f32> = (0..cells).map(|k| if active[k] { value[k] - shift } else { fill(k) }).collect();
    let at = |i: [usize; 3], d: [i64; 3]| grid.step(i, d).map_or(width, |n| phi[n]);
    let renormalized: Vec<f32> = (0..cells)
        .into_par_iter()
        .map(|k| {
            if !active[k] {
                return phi[k];
            }
            let (i, phi0) = (grid.unslot(k), phi[k]);
            let up: [f32; 3] = std::array::from_fn(|a| at(i, FACES[2 * a]) - phi0);
            let down: [f32; 3] = std::array::from_fn(|a| phi0 - at(i, FACES[2 * a + 1]));
            let norm = godunov(phi0 > 0.0, down, up);
            let s = phi0 / (phi0 * phi0 + norm).sqrt();
            let flow = phi0 - voxel * s * (norm.sqrt() * inv_voxel - 1.0);
            phi0.min(flow) + (shift - 1.0e-7)
        })
        .collect();
    let trim = band < 4.0;
    let values = (0..cells)
        .map(|k| {
            if !active[k] {
                return fill(k);
            }
            let v = renormalized[k];
            if trim && v <= -width {
                -width
            } else if trim && v >= width {
                width
            } else {
                v
            }
        })
        .collect();
    Ok(Grid { voxel: vox, band: f64::from(band), origin, dims, values })
}

/// Whether each voxel centre is inside the shells: the winding along x is not zero (lines shifted off the lattice).
fn winding_inside(tris: &[[V3; 3]], origin: [i64; 3], dims: [usize; 3]) -> Vec<bool> {
    let (shift_y, shift_z) = (1.0e-4 * 0.7071067811865476, 1.0e-4 * 0.3141592653589793);
    let line = |j: usize, k: usize| (j * dims[2] + k) as u32;
    let lines = |axis: usize, t: &[V3; 3], shift: f64| -> (usize, usize) {
        let low = t.iter().map(|p| p[axis]).fold(f64::MAX, f64::min);
        let high = t.iter().map(|p| p[axis]).fold(f64::MIN, f64::max);
        let first = ((low - shift).ceil() as i64 - origin[axis]).max(0);
        let last = ((high - shift).floor() as i64 - origin[axis]).min(dims[axis] as i64 - 1);
        (first as usize, (last + 1).max(first) as usize)
    };
    let mut crossings: Vec<(u32, f64, i8)> = tris
        .par_iter()
        .flat_map_iter(|t| {
            let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
            let mut found = Vec::new();
            if n[0] == 0.0 {
                return found;
            }
            let (ys, zs) = (lines(1, t, shift_y), lines(2, t, shift_z));
            for j in ys.0..ys.1 {
                for k in zs.0..zs.1 {
                    let (y, z) = ((origin[1] + j as i64) as f64 + shift_y, (origin[2] + k as i64) as f64 + shift_z);
                    let edge = |p: V3, q: V3| (q[1] - p[1]) * (z - p[2]) - (q[2] - p[2]) * (y - p[1]);
                    let positive = n[0] > 0.0;
                    if [edge(t[0], t[1]), edge(t[1], t[2]), edge(t[2], t[0])].iter().all(|e| (*e > 0.0) == positive) {
                        found.push((line(j, k), t[0][0] - ((y - t[0][1]) * n[1] + (z - t[0][2]) * n[2]) / n[0], if positive { 1 } else { -1 }));
                    }
                }
            }
            found
        })
        .collect();
    crossings.par_sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut starts = vec![0usize; dims[1] * dims[2] + 1];
    for c in &crossings {
        starts[c.0 as usize + 1] += 1;
    }
    for i in 1..starts.len() {
        starts[i] += starts[i - 1];
    }
    let mut inside = vec![false; dims[0] * dims[1] * dims[2]];
    for j in 0..dims[1] {
        for k in 0..dims[2] {
            let line = &crossings[starts[j * dims[2] + k]..starts[j * dims[2] + k + 1]];
            let (mut next, mut winding) = (0, 0i32);
            for x in 0..dims[0] {
                let at = (origin[0] + x as i64) as f64;
                while next < line.len() && line[next].1 < at {
                    winding += i32::from(line[next].2);
                    next += 1;
                }
                inside[(x * dims[1] + j) * dims[2] + k] = winding != 0;
            }
        }
    }
    inside
}

/// `LevelSetTracker::track`: the band dilated by a voxel, renormalized three times (HJ-WENO5, one Euler step of 0.3 voxel) and trimmed to the band.
fn track(g: &mut Grid) {
    let (grid, voxel) = (Dense { dims: g.dims }, g.voxel as f32);
    let gamma = voxel * g.band as f32;
    let cells = grid.len();
    let on: Vec<bool> = g.values.iter().map(|v| v.abs() < gamma).collect();
    let dilated: Vec<usize> = (0..cells).filter(|&k| on[k] || FACES.iter().any(|d| grid.step(grid.unslot(k), *d).is_some_and(|n| on[n]))).collect();
    let (dt, inv_voxel) = (0.3 * voxel, 1.0f32 / voxel);
    for _ in 0..3 {
        let old = g.values.clone();
        let at = |i: [usize; 3], a: usize, o: i64| -> f32 {
            let mut d = [0; 3];
            d[a] = o;
            grid.step(i, d).map_or(gamma, |n| old[n])
        };
        let updated: Vec<f32> = dilated
            .par_iter()
            .map(|&k| {
                let i = grid.unslot(k);
                let phi0 = old[k];
                let diff = |a: usize, lo: i64, hi: i64| at(i, a, hi) - at(i, a, lo);
                let down: [f32; 3] = std::array::from_fn(|a| weno5(diff(a, -3, -2), diff(a, -2, -1), diff(a, -1, 0), diff(a, 0, 1), diff(a, 1, 2)));
                let up: [f32; 3] = std::array::from_fn(|a| weno5(diff(a, 2, 3), diff(a, 1, 2), diff(a, 0, 1), diff(a, -1, 0), diff(a, -2, -1)));
                let norm = godunov(phi0 > 0.0, down, up);
                let v = phi0 / ((phi0 * phi0 + norm).sqrt() + 1.0e-8);
                phi0 - dt * v * (norm.sqrt() * inv_voxel - 1.0)
            })
            .collect();
        for (&k, v) in dilated.iter().zip(updated) {
            g.values[k] = v;
        }
    }
    for &k in &dilated {
        let v = &mut g.values[k];
        if *v <= -gamma {
            *v = -gamma;
        } else if *v >= gamma {
            *v = gamma;
        }
    }
}

/// `LevelSetFilter::fillet`: the least principal curvature, where it is negative, moves the voxel by `dx^2 / 3` times it; then `track`.
fn fillet(g: &mut Grid) {
    let (grid, voxel) = (Dense { dims: g.dims }, g.voxel as f32);
    let gamma = voxel * g.band as f32;
    let (inv2dx, dt) = (0.5 / voxel, voxel * voxel / 3.0);
    let inv_dx2 = 4.0 * inv2dx * inv2dx;
    let old = g.values.clone();
    let updated: Vec<f32> = (0..old.len())
        .into_par_iter()
        .map(|k| {
            if old[k].abs() >= gamma {
                return old[k];
            }
            let i = grid.unslot(k);
            let v = |d: [i64; 3]| grid.step(i, d).map_or(gamma, |n| old[n]);
            let (m, p) = (|a: usize| v(FACES[2 * a + 1]), |a: usize| v(FACES[2 * a]));
            let c = old[k];
            let corner = |a: usize, b: usize, sa: i64, sb: i64| {
                let mut d = [0; 3];
                d[a] = sa;
                d[b] = sb;
                v(d)
            };
            let g1: [f64; 3] = std::array::from_fn(|a| f64::from(0.5 * (p(a) - m(a))));
            let g2: [f64; 3] = std::array::from_fn(|a| f64::from(p(a) - 2.0 * c + m(a)));
            let mixed = |a: usize, b: usize| f64::from(0.25 * (corner(a, b, 1, 1) - corner(a, b, 1, -1) + corner(a, b, -1, -1) - corner(a, b, -1, 1)));
            let (dx, dy, dz) = (g1[0], g1[1], g1[2]);
            let norm2 = dx * dx + dy * dy + dz * dz;
            if norm2 <= 1.0e-15 {
                return old[k];
            }
            let (dxx, dyy, dzz, dxy, dxz, dyz) = (g2[0], g2[1], g2[2], mixed(0, 1), mixed(0, 2), mixed(1, 2));
            let alpha_m = dx * dx * (dyy + dzz) + dy * dy * (dxx + dzz) + dz * dz * (dxx + dyy) - 2.0 * (dx * (dy * dxy + dz * dxz) + dy * dz * dyz);
            let alpha_g = dx * dx * (dyy * dzz - dyz * dyz) + dy * dy * (dxx * dzz - dxz * dxz) + dz * dz * (dxx * dyy - dxy * dxy) + 2.0 * (dy * dz * (dxy * dxz - dyz * dxx) + dx * dz * (dxy * dyz - dxz * dyy) + dx * dy * (dxz * dyz - dxy * dzz));
            let norm = norm2.sqrt();
            let mean = alpha_m * f64::from(inv2dx) / (norm * norm * norm);
            let kappa = (mean - (mean * mean - alpha_g * f64::from(inv_dx2) / ((norm * norm) * (norm * norm))).sqrt()) as f32;
            if kappa < 0.0 {
                old[k] + dt * kappa
            } else {
                old[k]
            }
        })
        .collect();
    g.values = updated;
    track(g);
}

/// `LevelSetFilter::mean`: three one-dimensional box passes (x, z, y) over the band's voxels, then `track`.
fn mean(g: &mut Grid, width: i64) {
    let (grid, voxel) = (Dense { dims: g.dims }, g.voxel as f32);
    let gamma = voxel * g.band as f32;
    let frac = 1.0 / (2 * width + 1) as f32;
    for axis in [0usize, 2, 1] {
        let old = g.values.clone();
        g.values = (0..old.len())
            .into_par_iter()
            .map(|k| {
                if old[k].abs() >= gamma {
                    return old[k];
                }
                let i = grid.unslot(k);
                let mut sum = 0.0f32;
                for o in -width..=width {
                    let mut d = [0; 3];
                    d[axis] = o;
                    sum += grid.step(i, d).map_or(gamma, |n| old[n]);
                }
                sum * frac
            })
            .collect();
    }
    track(g);
}

/// `volumeToMesh` at `threshold`: triangles, then quads, as Blender's `fill_mesh_from_openvdb_data` writes them, with
/// no selection and one empty material slot.
fn to_mesh(g: &Grid, threshold: f64, adaptivity: f64) -> R<Mesh> {
    if g.dims.iter().any(|&n| n < 3) {
        return Err(Error::Value("a grid needs at least 3 voxels a side to contour".into()));
    }
    let nodes = super::volume::Nodes { origin: g.origin, scale: [g.voxel; 3], translation: [0.0; 3], counts: g.dims };
    let values: Vec<f64> = g.values.iter().map(|v| f64::from(*v)).collect();
    let (positions, quads, tris) = super::volume::surface_nets(&nodes, &values, threshold, adaptivity);
    let faces: Vec<Vec<usize>> = tris.iter().map(|t| t.iter().map(|&i| i as usize).collect()).chain(quads.iter().map(|q| q.iter().map(|&i| i as usize).collect())).collect();
    let mut mesh = IndexedMesh::from_pydata(&positions, vec![], &faces).map_err(Error::Value)?;
    mesh.select = Default::default();
    Ok(Mesh::primitive(mesh))
}

fn grid_out(g: Grid) -> R<Outputs> {
    Ok(vec![("grid".into(), In::Value(Const::Geometry(Geometry::Grid(Rc::new(g)))))])
}

pub fn run(eval: &Eval, node: &Rc<Node>) -> R<Outputs> {
    let number = |name: &str, default: f64| eval.number(node, name, default);
    let grid = || -> R<Grid> {
        match eval.geometry(node, "Grid")? {
            Geometry::Grid(g) => Ok((*g).clone()),
            _ => super::type_error(format!("{} needs a grid", node.kind)),
        }
    };
    match node.kind.as_str() {
        "GeometryNodeMeshToSDFGrid" => {
            let source = eval.mesh(node, "Mesh")?;
            let (voxel, band) = (number("Voxel Size", 0.3)? as f32, number("Band Width", 3.0)?.max(1.0).floor() as f32);
            if voxel <= 0.0 {
                return unsupported("GeometryNodeMeshToSDFGrid with a voxel size of zero or less");
            }
            grid_out(mesh_to_sdf(&source.mesh, voxel, band)?)
        }
        "GeometryNodeSDFGridMean" => {
            let mut g = grid()?;
            let width = number("Width", 1.0)? as i64;
            if width > 0 {
                (0..number("Iterations", 1.0)? as i64).for_each(|_| mean(&mut g, width));
            }
            grid_out(g)
        }
        "GeometryNodeSDFGridFillet" => {
            let mut g = grid()?;
            (0..number("Iterations", 1.0)? as i64).for_each(|_| fillet(&mut g));
            grid_out(g)
        }
        "GeometryNodeGridToMesh" => Ok(vec![("mesh".into(), In::Value(Const::Geometry(Geometry::Mesh(Rc::new(to_mesh(&grid()?, number("Threshold", 0.1)?, number("Adaptivity", 0.0)?)?)))))]),
        other => unsupported(other.to_string()),
    }
}
