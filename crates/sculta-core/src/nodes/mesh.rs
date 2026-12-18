//! Geometry Nodes on concrete meshes and instances, each ported from Blender and compared with its
//! 5.2 dumps (`tests/gn_nodes.rs`): `Subdivide Mesh`, `Mesh Line`, `Grid`, `Instance on Points` with
//! `Realize Instances`, `Delete Geometry`, `Merge by Distance`, `Store Named Attribute`, and the
//! queries of `Proximity` / `Sample Nearest Surface`. A node this module does not hold answers
//! `Unsupported`.

use super::{field, type_error, unsupported, Const, Error, Eval, Geometry, In, Mesh, Node, Outputs, R};
use crate::indexed::ops::Object;
use crate::indexed::{Attribute, IndexedMesh, Values};
use std::rc::Rc;

type V = [f32; 3];
/// A Blender `float4x4`: `m[column][row]`.
pub type Mat = [[f32; 4]; 4];

pub fn holds(kind: &str) -> bool {
    matches!(
        kind,
        "GeometryNodeSubdivideMesh"
            | "GeometryNodeMeshLine"
            | "GeometryNodeMeshGrid"
            | "GeometryNodeInstanceOnPoints"
            | "GeometryNodeDeleteGeometry"
            | "GeometryNodeSeparateGeometry"
            | "GeometryNodeMergeByDistance"
            | "GeometryNodeStoreNamedAttribute"
    )
}

fn to_f32(p: [f64; 3]) -> V {
    p.map(|x| x as f32)
}

fn mesh_out(m: Mesh) -> In {
    In::Value(Const::Geometry(Geometry::Mesh(Rc::new(m))))
}

// ---- matrices -----------------------------------------------------------------------------------

pub const IDENTITY_MAT: Mat = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// `eul_to_quat` (XYZ euler), as `(w, x, y, z)`.
fn euler_quaternion(e: V) -> [f32; 4] {
    let (ti, tj, th) = (e[0] * 0.5, e[1] * 0.5, e[2] * 0.5);
    let (ci, cj, ch, si, sj, sh) = (ti.cos(), tj.cos(), th.cos(), ti.sin(), tj.sin(), th.sin());
    let (cc, cs, sc, ss) = (ci * ch, ci * sh, si * ch, si * sh);
    [cj * cc + sj * ss, cj * sc - sj * cs, cj * ss + sj * cc, cj * cs - sj * sc]
}

/// `quat_to_mat3`: double precision inside, as Blender does.
fn quaternion_matrix(q: [f32; 4]) -> [[f32; 3]; 3] {
    let s = std::f64::consts::SQRT_2;
    let (q0, q1, q2, q3) = (s * q[0] as f64, s * q[1] as f64, s * q[2] as f64, s * q[3] as f64);
    let (qda, qdb, qdc) = (q0 * q1, q0 * q2, q0 * q3);
    let (qaa, qab, qac) = (q1 * q1, q1 * q2, q1 * q3);
    let (qbb, qbc, qcc) = (q2 * q2, q2 * q3, q3 * q3);
    [
        [(1.0 - qbb - qcc) as f32, (qdc + qab) as f32, (-qdb + qac) as f32],
        [(-qdc + qab) as f32, (1.0 - qaa - qcc) as f32, (qda + qbc) as f32],
        [(qdb + qac) as f32, (-qda + qbc) as f32, (1.0 - qaa - qbb) as f32],
    ]
}

/// `math::from_loc_rot_scale<float4x4>` of an XYZ euler rotation.
pub fn loc_rot_scale(loc: V, euler: V, scale: V) -> Mat {
    let r = quaternion_matrix(euler_quaternion(euler));
    let mut m = IDENTITY_MAT;
    for c in 0..3 {
        for k in 0..3 {
            m[c][k] = r[c][k] * scale[c];
        }
        m[3][c] = loc[c];
    }
    m
}

/// `a * b`: `b` first, then `a`.
pub fn mat_mul(a: &Mat, b: &Mat) -> Mat {
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (0..4).fold(0.0, |s, k| s + a[k][r] * b[c][k]);
        }
    }
    out
}

pub fn transform_point(m: &Mat, p: V) -> V {
    [0, 1, 2].map(|k| p[0] * m[0][k] + p[1] * m[1][k] + m[2][k] * p[2] + m[3][k])
}

/// `transform_mesh`: the positions carried by `m`, in float32.
pub fn transform_mesh(mesh: &mut IndexedMesh, m: &Mat) {
    for p in &mut mesh.positions {
        *p = transform_point(m, to_f32(*p)).map(|x| x as f64);
    }
}

/// A point carried by a mesh object's world matrix, in float32 as Blender's join does.
fn moved(p: [f64; 3], m: &crate::indexed::ops::Matrix) -> [f64; 3] {
    let q = p.map(|x| x as f32);
    m.map(|row| ((q[0] * row[0] as f32 + q[1] * row[1] as f32) + q[2] * row[2] as f32 + row[3] as f32) as f64)
}

/// `m`'s mesh carried by its matrix, in float32 as Blender's join leaves it.
pub fn baked(m: &Mesh) -> IndexedMesh {
    let mut mesh = m.mesh.clone();
    if m.matrix != crate::indexed::ops::IDENTITY {
        mesh.positions.iter_mut().for_each(|p| *p = moved(*p, &m.matrix));
    }
    mesh
}

/// The non-empty meshes joined as Blender joins mesh objects: each carried by its matrix, the material slots merged by id in
/// first-seen order (`-1` for a mesh with none) and `material_index` remapped to them, positions in float32.
pub fn joined(parts: &[Rc<Mesh>]) -> R<Mesh> {
    let parts: Vec<&Rc<Mesh>> = parts.iter().filter(|p| !p.mesh.positions.is_empty()).collect();
    match parts.len() {
        0 => return Ok(Mesh::default()),
        1 => return Ok((**parts[0]).clone()),
        _ => {}
    }
    let (mut slots, mut meshes, mut material): (Vec<i64>, Vec<IndexedMesh>, Vec<i32>) = (vec![], vec![], vec![]);
    for p in parts {
        let ids: Vec<i64> = if p.materials.is_empty() { vec![-1] } else { p.materials.clone() };
        let table: Vec<i32> = ids
            .iter()
            .map(|id| match slots.iter().position(|s| s == id) {
                Some(k) => k as i32,
                None => {
                    slots.push(*id);
                    slots.len() as i32 - 1
                }
            })
            .collect();
        let mut mesh = baked(p);
        let last = table.len() as i32 - 1;
        match mesh.attributes.iter().position(|a| a.name == "material_index") {
            Some(k) => match mesh.attributes.remove(k).values {
                Values::Int(v) => material.extend(v.iter().map(|&i| if i <= last { table[i as usize] } else { 0 })),
                _ => return unsupported("material_index is not an integer layer"),
            },
            None => material.extend(std::iter::repeat_n(table[0], mesh.face_sizes.len())),
        }
        meshes.push(mesh);
    }
    let mut mesh = IndexedMesh::joined_all(&meshes.iter().collect::<Vec<_>>()).map_err(Error::Value)?;
    if material.iter().any(|&m| m != 0) {
        mesh.attributes.insert(
            0,
            Attribute {
                name: "material_index".into(),
                domain: "FACE".into(),
                data_type: "INT".into(),
                width: 1,
                values: Values::Int(material),
            },
        );
    }
    for p in &mut mesh.positions {
        *p = p.map(|x| x as f32 as f64);
    }
    Ok(Mesh { mesh, materials: slots, ..Mesh::default() })
}

// ---- Subdivide Mesh -----------------------------------------------------------------------------

fn gather_values(values: &Values, width: usize, rows: &[usize]) -> Values {
    let pick = |i: usize| (0..width).map(move |k| i * width + k);
    match values {
        Values::Float(v) => Values::Float(rows.iter().flat_map(|&i| pick(i).map(|j| v[j])).collect()),
        Values::Int(v) => Values::Int(rows.iter().flat_map(|&i| pick(i).map(|j| v[j])).collect()),
        Values::Bool(v) => Values::Bool(rows.iter().flat_map(|&i| pick(i).map(|j| v[j])).collect()),
    }
}

fn fill_values(values: &Values, width: usize, count: usize) -> Values {
    match values {
        Values::Float(_) => Values::Float(vec![0.0; count * width]),
        Values::Int(_) => Values::Int(vec![0; count * width]),
        Values::Bool(_) => Values::Bool(vec![false; count * width]),
    }
}

/// One level of `Subdivide Mesh` (OpenSubdiv's simple scheme at resolution 3): every edge gets a
/// midpoint and every face a centre, and each corner of a face becomes a quad of corner, edge
/// midpoint, centre and previous edge midpoint, in the vertex, edge and corner order of
/// `subdiv_mesh_layout.cc`.
pub fn subdivide_once(m: &IndexedMesh) -> Result<IndexedMesh, String> {
    let (nv, ne, nf) = (m.positions.len(), m.edges.len(), m.face_sizes.len());
    let mut used = vec![false; ne];
    for e in &m.corner_edges {
        used[*e] = true;
    }
    if used.iter().any(|u| !u) {
        return Err("Subdivide Mesh of a mesh with loose edges".into());
    }
    if m.attributes.iter().any(|a| a.domain == "POINT" || a.domain == "CORNER") {
        return Err("Subdivide Mesh of a mesh with point or corner attributes".into());
    }
    let p: Vec<V> = m.positions.iter().map(|p| to_f32(*p)).collect();
    let mut positions = m.positions.clone();
    for [a, b] in &m.edges {
        positions.push([0, 1, 2].map(|k| ((p[*a][k] + p[*b][k]) * 0.5) as f64));
    }
    let mut starts = Vec::with_capacity(nf);
    let mut at = 0;
    for n in &m.face_sizes {
        let ring = &m.corner_verts[at..at + n];
        let sum = ring.iter().fold([0.0f32; 3], |s, v| [s[0] + p[*v][0], s[1] + p[*v][1], s[2] + p[*v][2]]);
        positions.push(sum.map(|x| (x / *n as f32) as f64));
        starts.push(at);
        at += n;
    }
    let mut edges: Vec<[usize; 2]> = Vec::with_capacity(2 * ne + m.corner_verts.len());
    for (e, [a, b]) in m.edges.iter().enumerate() {
        edges.push([*a, nv + e]);
        edges.push([nv + e, *b]);
    }
    let inner = 2 * ne;
    let mut face_of_edge = Vec::new();
    for (f, n) in m.face_sizes.iter().enumerate() {
        for c in 0..*n {
            edges.push([nv + m.corner_edges[starts[f] + c], nv + ne + f]);
            face_of_edge.push(f);
        }
    }
    let (mut corner_verts, mut corner_edges, mut source_face) = (Vec::new(), Vec::new(), Vec::new());
    for (f, n) in m.face_sizes.iter().enumerate() {
        for c in 0..*n {
            let (here, prev) = (starts[f] + c, starts[f] + (c + n - 1) % n);
            let (vert, edge, prev_vert, prev_edge) =
                (m.corner_verts[here], m.corner_edges[here], m.corner_verts[prev], m.corner_edges[prev]);
            let flip = m.edges[edge][1] == vert;
            let e0 = 2 * edge + flip as usize;
            let e3 = 2 * prev_edge + (prev_vert == m.edges[prev_edge][0]) as usize;
            let inner_edge = |k: usize| inner + starts[f] + k;
            let values = [vert, nv + edge, nv + ne + f, nv + prev_edge];
            let edge_ids = [e0, inner_edge(c), inner_edge((c + n - 1) % n), e3];
            let rot = if *n == 4 { c } else { 0 };
            for k in 0..4 {
                let from = (k + 4 - rot) % 4;
                corner_verts.push(values[from]);
                corner_edges.push(edge_ids[from]);
            }
            source_face.push(f);
        }
    }
    let attributes = m
        .attributes
        .iter()
        .map(|a| {
            let values = match a.domain.as_str() {
                "FACE" => gather_values(&a.values, a.width, &source_face),
                _ => {
                    let base: Vec<usize> = (0..ne).flat_map(|e| [e, e]).collect();
                    let mut v = gather_values(&a.values, a.width, &base);
                    let tail = fill_values(&a.values, a.width, face_of_edge.len());
                    match (&mut v, tail) {
                        (Values::Float(x), Values::Float(y)) => x.extend(y),
                        (Values::Int(x), Values::Int(y)) => x.extend(y),
                        (Values::Bool(x), Values::Bool(y)) => x.extend(y),
                        _ => unreachable!("one attribute has one type"),
                    }
                    v
                }
            };
            Attribute { values, ..a.clone() }
        })
        .collect();
    let face_sizes = vec![4; source_face.len()];
    Ok(IndexedMesh { positions, edges, face_sizes, corner_verts, corner_edges, select: Default::default(), attributes })
}

// ---- primitives ---------------------------------------------------------------------------------

fn line(start: V, delta: V, count: usize) -> IndexedMesh {
    let positions = (0..count).map(|i| [0, 1, 2].map(|k| (start[k] + delta[k] * i as f32) as f64)).collect();
    IndexedMesh { positions, edges: (0..count.saturating_sub(1)).map(|i| [i, i + 1]).collect(), ..Default::default() }
}

fn grid(vx: usize, vy: usize, size: [f32; 2]) -> IndexedMesh {
    let (ex, ey) = (vx - 1, vy - 1);
    let dx = if ex == 0 { 0.0 } else { size[0] / ex as f32 };
    let dy = if ey == 0 { 0.0 } else { size[1] / ey as f32 };
    let (xs, ys) = (ex as f32 / 2.0, ey as f32 / 2.0);
    let mut positions = Vec::with_capacity(vx * vy);
    for x in 0..vx {
        for y in 0..vy {
            positions.push([((x as f32 - xs) * dx) as f64, ((y as f32 - ys) * dy) as f64, 0.0]);
        }
    }
    let mut edges = Vec::new();
    for x in 0..vx {
        edges.extend((0..ey).map(|y| [x * vy + y, x * vy + y + 1]));
    }
    for y in 0..vy {
        edges.extend((0..ex).map(|x| [x * vy + y, x * vy + y + vy]));
    }
    let x_start = vx * ey;
    let (mut corner_verts, mut corner_edges) = (Vec::new(), Vec::new());
    for x in 0..ex {
        for y in 0..ey {
            let vert = x * vy + y;
            corner_verts.extend([vert, (x + 1) * vy + y, (x + 1) * vy + y + 1, vert + 1]);
            corner_edges.extend([x_start + ex * y + x, ey * (x + 1) + y, x_start + ex * (y + 1) + x, ey * x + y]);
        }
    }
    let faces = ex * ey;
    let attributes = vec![Attribute {
        name: "sharp_face".into(),
        domain: "FACE".into(),
        data_type: "BOOLEAN".into(),
        width: 1,
        values: Values::Bool(vec![true; faces]),
    }];
    IndexedMesh {
        positions,
        edges,
        face_sizes: vec![4; faces],
        corner_verts,
        corner_edges,
        attributes,
        ..Default::default()
    }
}

const GRID_UV: &str = "__grid_uv_map";

/// Mesh Grid's `UV Map` (`calculate_uvs`): each corner its vertex's position over the size, kept on the vertices as a field on the points reads it.
fn grid_uv(mesh: &IndexedMesh, size: [f32; 2]) -> Attribute {
    let scale = size.map(|s| if s == 0.0 { 0.0 } else { 1.0 / s });
    let corners: Vec<[f32; 2]> = mesh
        .corner_verts
        .iter()
        .map(|&v| [0, 1].map(|k| (mesh.positions[v][k] as f32 + size[k] * 0.5) * scale[k]))
        .collect();
    let uv = corner_to_point(&mesh.corner_verts, mesh.positions.len(), &corners);
    Attribute {
        name: GRID_UV.into(),
        domain: "POINT".into(),
        data_type: "FLOAT_VECTOR".into(),
        width: 3,
        values: Values::Float(uv.iter().flat_map(|[u, v]| [*u, *v, 0.0]).collect()),
    }
}

/// Blender's corner-to-point adaptation (`DefaultMixer`): each vertex the sum of its corners' values in corner order times the reciprocal of their count; a vertex of no face reads zero.
fn corner_to_point(corner_verts: &[usize], points: usize, values: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let (mut sum, mut weight) = (vec![[0.0f32; 2]; points], vec![0.0f32; points]);
    for (&v, value) in corner_verts.iter().zip(values) {
        sum[v] = [sum[v][0] + value[0], sum[v][1] + value[1]];
        weight[v] += 1.0;
    }
    sum.iter().zip(&weight).map(|(s, &w)| if w > 0.0 { s.map(|x| x * (1.0 / w)) } else { [0.0; 2] }).collect()
}

// ---- instances ----------------------------------------------------------------------------------

/// Instances: per instance a reference (`handles` into `refs`) and its matrix.
#[derive(Clone)]
pub struct Instances {
    pub refs: Vec<Geometry>,
    pub handles: Vec<usize>,
    pub matrices: Vec<Mat>,
}

fn points_of(g: &Geometry) -> R<Vec<V>> {
    match g {
        Geometry::Mesh(m) => Ok(m.mesh.positions.iter().map(|p| to_f32(*p)).collect()),
        Geometry::Curves(c) => Ok(c.pos.clone()),
        _ => type_error("Instance on Points needs a mesh or curve of points"),
    }
}

fn instance_on_points(eval: &Eval, node: &Node) -> R<Outputs> {
    let points = eval.geometry(node, "Points")?;
    let instance = eval.geometry(node, "Instance")?;
    let pos = points_of(&points)?;
    let n = pos.len();
    let attrs: Vec<Attribute> = match &points {
        Geometry::Mesh(m) => m.mesh.attributes.clone(),
        Geometry::Curves(c) => super::points::curve_context(c),
        _ => vec![],
    };
    let field = |name: &str, dim: usize| -> R<Option<Vec<Vec<f32>>>> {
        match node.input(name, 0) {
            None => Ok(None),
            Some(v) => {
                let f = field::evaluate_on(eval, v, &pos, &attrs, "POINT")?;
                Ok(Some((0..dim).map(|k| f.component(k)).collect()))
            }
        }
    };
    let selection = field("Selection", 1)?;
    let pick = field("Pick Instance", 1)?;
    let index = field("Instance Index", 1)?;
    let rotation = field("Rotation", 3)?;
    let scale = field("Scale", 3)?;
    let at = |f: &Option<Vec<Vec<f32>>>, i: usize, k: usize, default: f32| f.as_ref().map_or(default, |f| f[k][i]);
    let source = match &instance {
        Geometry::Instances(i) => Some(i.clone()),
        _ => None,
    };
    let (mut refs, mut handles, mut matrices) = (vec![instance.clone()], vec![], vec![]);
    let mut mapped: Vec<Option<usize>> = vec![];
    for i in 0..n {
        if !field::as_bool(at(&selection, i, 0, 1.0)) {
            continue;
        }
        let m = loc_rot_scale(
            pos[i],
            [0, 1, 2].map(|k| at(&rotation, i, k, 0.0)),
            [0, 1, 2].map(|k| at(&scale, i, k, 1.0)),
        );
        let picked = field::as_bool(at(&pick, i, 0, 0.0));
        match (&source, picked) {
            (Some(src), true) => {
                let count = src.handles.len() as i64;
                let wanted = at(&index, i, 0, i as f32).round() as i64;
                let j = wanted.rem_euclid(count.max(1)) as usize;
                if (j as i64) < count {
                    if mapped.is_empty() {
                        mapped = vec![None; src.refs.len()];
                    }
                    let h = src.handles[j];
                    let id = *mapped[h].get_or_insert_with(|| {
                        refs.push(src.refs[h].clone());
                        refs.len() - 1
                    });
                    handles.push(id);
                    matrices.push(mat_mul(&m, &src.matrices[j]));
                    continue;
                }
                return unsupported("Instance on Points: an empty reference");
            }
            (_, false) => {
                handles.push(0);
                matrices.push(m);
            }
            (None, true) => return unsupported("Instance on Points: picking from a single geometry"),
        }
    }
    Ok(vec![(
        "instances".into(),
        In::Value(Const::Geometry(Geometry::Instances(Rc::new(Instances { refs, handles, matrices })))),
    )])
}

/// `Realize Instances` of every depth: each instance's geometry carried by its matrix, joined in order.
pub fn realize(i: &Instances, parent: &Mat, out: &mut Vec<Rc<Mesh>>) -> R<()> {
    for (h, m) in i.handles.iter().zip(&i.matrices) {
        let m = mat_mul(parent, m);
        match &i.refs[*h] {
            Geometry::Mesh(mesh) => {
                let mut moved = mesh.mesh.clone();
                transform_mesh(&mut moved, &m);
                out.push(Rc::new(Mesh {
                    mesh: moved,
                    matrix: crate::indexed::ops::IDENTITY,
                    materials: mesh.materials.clone(),
                }));
            }
            Geometry::Instances(inner) => realize(inner, &m, out)?,
            _ => return unsupported("Realize Instances of a curve or a grid"),
        }
    }
    Ok(())
}

/// The geometry `to_mesh_object` makes of `g`: its instances realized, a mesh without the attributes the evaluator keeps
/// for itself (named `__`).
pub fn finished(g: &Geometry) -> R<Geometry> {
    Ok(match realize_geometry(g)? {
        Geometry::Mesh(m) if m.mesh.attributes.iter().any(|a| a.name.starts_with("__")) => {
            let mut m = (*m).clone();
            m.mesh.attributes.retain(|a| !a.name.starts_with("__"));
            Geometry::Mesh(Rc::new(m))
        }
        other => other,
    })
}

/// `g` with its instances realized: a mesh of every instance, joined; any other geometry as it is.
pub fn realize_geometry(g: &Geometry) -> R<Geometry> {
    let Geometry::Instances(i) = g else { return Ok(g.clone()) };
    let mut parts = vec![];
    realize(i, &IDENTITY_MAT, &mut parts)?;
    Ok(Geometry::Mesh(Rc::new(joined(&parts)?)))
}

// ---- Delete Geometry ----------------------------------------------------------------------------

fn rank(keep: &[bool]) -> Vec<usize> {
    let mut next = 0;
    keep.iter()
        .map(|k| {
            let r = next;
            next += *k as usize;
            r
        })
        .collect()
}

fn indices(keep: &[bool]) -> Vec<usize> {
    keep.iter().enumerate().filter(|(_, k)| **k).map(|(i, _)| i).collect()
}

/// `Delete Geometry` on `delete` (the elements of `domain` to remove): `None` leaves the mesh as it is.
pub fn delete(m: &IndexedMesh, delete: &[bool], domain: &str, mode: &str) -> Result<Option<IndexedMesh>, String> {
    let keep: Vec<bool> = delete.iter().map(|d| !d).collect();
    let (nv, ne, nf) = (m.positions.len(), m.edges.len(), m.face_sizes.len());
    let mut starts = vec![];
    let mut at = 0;
    for n in &m.face_sizes {
        starts.push(at);
        at += n;
    }
    let faces = |f: usize| starts[f]..starts[f] + m.face_sizes[f];
    let all_of = |f: usize, ids: &[usize], k: &[bool]| faces(f).all(|c| k[ids[c]]);
    let (mut vk, mut ek, fk);
    match domain {
        "POINT" => {
            vk = keep.clone();
            ek = m.edges.iter().map(|[a, b]| keep[*a] && keep[*b]).collect::<Vec<_>>();
            fk = (0..nf).map(|f| all_of(f, &m.corner_verts, &keep)).collect::<Vec<_>>();
        }
        "EDGE" => {
            ek = keep.clone();
            vk = vec![false; nv];
            for ([a, b], k) in m.edges.iter().zip(&keep) {
                if *k {
                    vk[*a] = true;
                    vk[*b] = true;
                }
            }
            fk = (0..nf).map(|f| all_of(f, &m.corner_edges, &keep)).collect::<Vec<_>>();
        }
        "FACE" => {
            fk = keep.clone();
            vk = vec![false; nv];
            ek = vec![false; ne];
            for f in (0..nf).filter(|f| keep[*f]) {
                for c in faces(f) {
                    vk[m.corner_verts[c]] = true;
                    ek[m.corner_edges[c]] = true;
                }
            }
        }
        other => return Err(format!("unsupported: Delete Geometry in the {other} domain")),
    }
    match mode {
        "ALL" => {
            if vk.iter().all(|k| *k) && ek.iter().all(|k| *k) && fk.iter().all(|k| *k) {
                return Ok(None);
            }
            if !vk.iter().any(|k| *k) {
                return Ok(Some(IndexedMesh::default()));
            }
        }
        "EDGE_FACE" => {
            vk = vec![true; nv];
            if ek.iter().all(|k| *k) && fk.iter().all(|k| *k) {
                return Ok(None);
            }
        }
        "ONLY_FACE" => {
            vk = vec![true; nv];
            ek = vec![true; ne];
            if fk.iter().all(|k| *k) {
                return Ok(None);
            }
        }
        other => return Err(format!("unsupported: Delete Geometry mode {other}")),
    }
    let (vmap, emap) = (rank(&vk), rank(&ek));
    let (vi, ei, fi) = (indices(&vk), indices(&ek), indices(&fk));
    let positions = vi.iter().map(|v| m.positions[*v]).collect();
    let edges = ei.iter().map(|e| m.edges[*e].map(|v| vmap[v])).collect();
    let (mut face_sizes, mut corner_verts, mut corner_edges, mut corners) = (vec![], vec![], vec![], vec![]);
    for f in &fi {
        face_sizes.push(m.face_sizes[*f]);
        for c in faces(*f) {
            corner_verts.push(vmap[m.corner_verts[c]]);
            corner_edges.push(emap[m.corner_edges[c]]);
            corners.push(c);
        }
    }
    let attributes = m
        .attributes
        .iter()
        .map(|a| {
            let rows = match a.domain.as_str() {
                "POINT" => &vi,
                "EDGE" => &ei,
                "FACE" => &fi,
                _ => &corners,
            };
            Attribute { values: gather_values(&a.values, a.width, rows), ..a.clone() }
        })
        .collect();
    // The selection layers are attributes in Blender, kept like the rest
    let select = [(&m.select[0], &vi), (&m.select[1], &ei), (&m.select[2], &fi)].map(|(s, rows)| {
        if s.is_empty() {
            vec![]
        } else {
            rows.iter().map(|r| s[*r]).collect()
        }
    });
    Ok(Some(IndexedMesh { positions, edges, face_sizes, corner_verts, corner_edges, select, attributes }))
}

// ---- Store Named Attribute ----------------------------------------------------------------------

/// The positions a field on `domain` of `m` is evaluated at: the vertices, the mean of an edge's or a
/// face's vertices.
pub fn domain_points(m: &IndexedMesh, domain: &str) -> R<Vec<V>> {
    let p: Vec<V> = m.positions.iter().map(|p| to_f32(*p)).collect();
    match domain {
        "POINT" => Ok(p),
        "EDGE" => Ok(m.edges.iter().map(|[a, b]| [0, 1, 2].map(|k| (p[*a][k] + p[*b][k]) * 0.5)).collect()),
        "FACE" => {
            let mut at = 0;
            Ok(m.face_sizes
                .iter()
                .map(|n| {
                    let sum = m.corner_verts[at..at + n]
                        .iter()
                        .fold([0.0f32; 3], |s, v| [s[0] + p[*v][0], s[1] + p[*v][1], s[2] + p[*v][2]]);
                    at += n;
                    sum.map(|x| x / *n as f32)
                })
                .collect())
        }
        other => unsupported(format!("a field on the {other} domain")),
    }
}

/// The corner angle weighted vertex normals, or the face normals, of `m` in Blender's order (`face_normal_calc`, `normals_calc_verts`).
pub fn normals(m: &IndexedMesh, domain: &str) -> R<field::F> {
    let p: Vec<V> = m.positions.iter().map(|p| to_f32(*p)).collect();
    let unit = |v: V| {
        let l = length(v);
        if l > 1e-35 {
            [v[0] / l, v[1] / l, v[2] / l]
        } else {
            [0.0; 3]
        }
    };
    let cross = |a: V, b: V| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let mut faces: Vec<&[usize]> = vec![];
    let mut at = 0;
    for n in &m.face_sizes {
        faces.push(&m.corner_verts[at..at + n]);
        at += n;
    }
    let face_normals: Vec<V> = faces
        .iter()
        .map(|f| match f.len() {
            3 => unit(cross(sub(p[f[0]], p[f[1]]), sub(p[f[1]], p[f[2]]))),
            4 => unit(cross(sub(p[f[0]], p[f[2]]), sub(p[f[1]], p[f[3]]))),
            _ => {
                let mut n = [0.0f32; 3];
                let mut previous = p[f[f.len() - 1]];
                for v in f.iter() {
                    let q = p[*v];
                    n[0] += (previous[1] - q[1]) * (previous[2] + q[2]);
                    n[1] += (previous[2] - q[2]) * (previous[0] + q[0]);
                    n[2] += (previous[0] - q[0]) * (previous[1] + q[1]);
                    previous = q;
                }
                unit(n)
            }
        })
        .collect();
    let (d, n) = match domain {
        "FACE" => (face_normals.concat(), face_normals.len()),
        "POINT" => {
            let mut sum = vec![[0.0f32; 3]; p.len()];
            for (f, normal) in faces.iter().zip(&face_normals) {
                for (c, v) in f.iter().enumerate() {
                    let (before, after) = (p[f[(c + f.len() - 1) % f.len()]], p[f[(c + 1) % f.len()]]);
                    let (a, b) = (unit(sub(before, p[*v])), unit(sub(after, p[*v])));
                    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                    let angle = if dot < 0.0 {
                        std::f32::consts::PI
                            - 2.0 * (length([a[0] + b[0], a[1] + b[1], a[2] + b[2]]) / 2.0).clamp(-1.0, 1.0).asin()
                    } else {
                        2.0 * (length(sub(a, b)) / 2.0).clamp(-1.0, 1.0).asin()
                    };
                    (0..3).for_each(|k| sum[*v][k] += normal[k] * angle);
                }
            }
            let out: Vec<V> =
                sum.iter().zip(&p).map(|(s, q)| if length(*s) > 1e-35 { unit(*s) } else { unit(*q) }).collect();
            (out.concat(), out.len())
        }
        other => return unsupported(format!("GeometryNodeInputNormal on the {other} domain")),
    };
    Ok(field::F { dim: 3, n, d })
}

/// Blender's `adapt_domain` between the point, edge, face and corner domains of a mesh: values are averaged over the elements
/// a target element touches (integers rounded, booleans all of them going to a face or edge and any of them going to a point).
/// The selection field of `node` on `domain` of `mesh` (everything when absent), one flag per element.
fn selected(eval: &Eval, node: &Node, mesh: &Mesh, domain: &str) -> R<Vec<bool>> {
    let n = domain_size(&mesh.mesh, domain);
    match node.input("Selection", 0) {
        None => Ok(vec![true; n]),
        Some(v) => {
            domain_points(&mesh.mesh, domain)?;
            Ok(field::evaluate_on_mesh(eval, v, &mesh.mesh, domain)?
                .component(0)
                .iter()
                .cycle()
                .take(n)
                .map(|x| field::as_bool(*x))
                .collect())
        }
    }
}

/// `mesh` without the elements of `domain` flagged in `remove`, as Delete Geometry leaves it.
fn kept_without(mesh: &Rc<Mesh>, remove: &[bool], domain: &str, mode: &str) -> R<In> {
    let out = match delete(&mesh.mesh, remove, domain, mode).map_err(failed)? {
        None => mesh.clone(),
        Some(kept) => Rc::new(Mesh { mesh: kept, matrix: mesh.matrix, materials: mesh.materials.clone() }),
    };
    Ok(In::Value(Const::Geometry(Geometry::Mesh(out))))
}

pub fn adapt_domain(m: &IndexedMesh, from: &str, to: &str, f: &field::F, data_type: &str) -> R<field::F> {
    let from_n = domain_size(m, from);
    let f = if f.n == 1 && from_n != 1 {
        field::F { dim: f.dim, n: from_n, d: f.d.iter().cycle().take(f.dim * from_n).copied().collect() }
    } else {
        f.clone()
    };
    let dim = f.dim;
    let mut starts = vec![0];
    for n in &m.face_sizes {
        starts.push(starts.last().unwrap() + n);
    }
    let corners = |face: usize| starts[face]..starts[face + 1];
    let corner_face: Vec<usize> = (0..m.face_sizes.len()).flat_map(|i| corners(i).map(move |_| i)).collect();
    // for each target element the source elements it averages
    let sources: Vec<Vec<usize>> = match (from, to) {
        ("POINT", "EDGE") => m.edges.iter().map(|e| vec![e[0], e[1]]).collect(),
        ("POINT", "FACE") => (0..m.face_sizes.len()).map(|i| corners(i).map(|c| m.corner_verts[c]).collect()).collect(),
        ("POINT", "CORNER") => m.corner_verts.iter().map(|v| vec![*v]).collect(),
        ("EDGE", "POINT") => {
            let mut s = vec![vec![]; m.positions.len()];
            for (i, e) in m.edges.iter().enumerate() {
                s[e[0]].push(i);
                s[e[1]].push(i);
            }
            s
        }
        ("EDGE", "FACE") => (0..m.face_sizes.len()).map(|i| corners(i).map(|c| m.corner_edges[c]).collect()).collect(),
        ("EDGE", "CORNER") => m.corner_edges.iter().map(|e| vec![*e]).collect(),
        ("FACE", "POINT") => {
            let mut s = vec![vec![]; m.positions.len()];
            for (c, v) in m.corner_verts.iter().enumerate() {
                s[*v].push(corner_face[c]);
            }
            s
        }
        ("FACE", "EDGE") => {
            let mut s = vec![vec![]; m.edges.len()];
            for (c, e) in m.corner_edges.iter().enumerate() {
                s[*e].push(corner_face[c]);
            }
            s
        }
        ("FACE", "CORNER") => corner_face.iter().map(|i| vec![*i]).collect(),
        _ => return unsupported(format!("adapting a field from the {from} domain to the {to} domain")),
    };
    let all = matches!((from, to), ("POINT", "EDGE" | "FACE") | ("EDGE", "FACE"));
    let mut d = Vec::with_capacity(sources.len() * dim);
    for s in &sources {
        for k in 0..dim {
            let values = s.iter().map(|i| f.at(*i, k));
            d.push(match data_type {
                "BOOLEAN" if all => (!s.is_empty() && values.clone().all(|x| x > 0.0)) as u8 as f32,
                "BOOLEAN" => values.clone().any(|x| x > 0.0) as u8 as f32,
                _ if s.is_empty() => 0.0,
                "INT" => (values.sum::<f32>() / s.len() as f32 + 0.5).floor(),
                _ => values.sum::<f32>() / s.len() as f32,
            });
        }
    }
    Ok(field::F { dim, n: sources.len(), d })
}

pub fn domain_size(m: &IndexedMesh, domain: &str) -> usize {
    match domain {
        "POINT" => m.positions.len(),
        "EDGE" => m.edges.len(),
        "FACE" => m.face_sizes.len(),
        _ => m.corner_verts.len(),
    }
}

fn store(eval: &Eval, node: &Node) -> R<Outputs> {
    let mut mesh = (*eval.mesh(node, "Geometry")?).clone();
    let name = node
        .input("Name", 0)
        .and_then(super::as_text)
        .ok_or_else(|| Error::Type("a stored attribute is named by text".into()))?;
    let domain = node.attr_text("domain").unwrap_or_else(|| "POINT".into()).to_uppercase();
    let at = domain_points(&mesh.mesh, &domain)?;
    let value = node.required("Value")?;
    let f = field::evaluate_on_mesh(eval, value, &mesh.mesh, &domain)?;
    let data_type = match node.attr_text("data_type") {
        Some(t) => t.to_uppercase(),
        // procfunc resolves the type from the Value input: a constant by its Python type, a field by its width (an integer or boolean field reads as FLOAT)
        None => match value {
            In::Value(Const::Bool(_)) => "BOOLEAN".into(),
            In::Value(Const::Int(_)) => "INT".into(),
            _ if f.dim == 3 => "FLOAT_VECTOR".into(),
            _ => "FLOAT".into(),
        },
    };
    let width = match data_type.as_str() {
        "FLOAT" | "INT" | "BOOLEAN" => 1,
        "FLOAT_VECTOR" => 3,
        other => return unsupported(format!("StoreNamedAttribute of {other}")),
    };
    let f = field::convert(&f, &data_type)?;
    let n = at.len();
    let selection: Vec<bool> = match node.input("Selection", 0) {
        None => vec![true; n],
        Some(v) => field::evaluate_on_mesh(eval, v, &mesh.mesh, &domain)?
            .component(0)
            .iter()
            .cycle()
            .take(n)
            .map(|x| field::as_bool(*x))
            .collect(),
    };
    let old = mesh.mesh.attributes.iter().position(|a| a.name == name);
    let before = |i: usize, k: usize| -> f32 {
        match old.map(|o| &mesh.mesh.attributes[o]) {
            Some(a) if a.domain == domain && a.width == width => match &a.values {
                Values::Float(v) => v[i * width + k],
                Values::Int(v) => v[i * width + k] as f32,
                Values::Bool(v) => v[i * width + k] as u8 as f32,
            },
            _ => 0.0,
        }
    };
    let value_at = |i: usize, k: usize| {
        if selection[i] {
            f.component(k)[if f.component(k).len() == 1 { 0 } else { i }]
        } else {
            before(i, k)
        }
    };
    let flat: Vec<f32> = (0..n).flat_map(|i| (0..width).map(move |k| (i, k))).map(|(i, k)| value_at(i, k)).collect();
    let values = match data_type.as_str() {
        "INT" => Values::Int(flat.iter().map(|x| *x as i32).collect()),
        "BOOLEAN" => Values::Bool(flat.iter().map(|x| field::as_bool(*x)).collect()),
        _ => Values::Float(flat),
    };
    let made = Attribute { name, domain, data_type, width, values };
    match old {
        Some(o) => mesh.mesh.attributes[o] = made,
        None => mesh.mesh.attributes.push(made),
    }
    Ok(vec![("geometry".into(), mesh_out(mesh))])
}

// ---- Proximity and Sample Nearest Surface -------------------------------------------------------

fn length(a: V) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn first_min(candidates: impl Iterator<Item = V>, at: V) -> Option<V> {
    let mut best: Option<(f32, V)> = None;
    for c in candidates {
        let d = length(sub(at, c));
        if best.map_or(true, |(b, _)| d < b) {
            best = Some((d, c));
        }
    }
    best.map(|(_, c)| c)
}

/// The nearest point of the elements of `target` to each of `at`, and its distance.
pub fn nearest(target: &IndexedMesh, element: &str, at: &[V]) -> R<Vec<(V, f32)>> {
    let positions: Vec<V> = target.positions.iter().map(|p| to_f32(*p)).collect();
    let found: Vec<V> = match element {
        "POINTS" => at.iter().map(|q| first_min(positions.iter().copied(), *q)).collect::<Option<_>>(),
        "EDGES" => at
            .iter()
            .map(|q| {
                first_min(
                    target.edges.iter().map(|[a, b]| {
                        let (l1, l2) = (positions[*a], positions[*b]);
                        let u = sub(l2, l1);
                        let h = sub(*q, l1);
                        let lambda =
                            (u[0] * h[0] + u[1] * h[1] + u[2] * h[2]) / (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                        if lambda <= 0.0 {
                            l1
                        } else if lambda >= 1.0 {
                            l2
                        } else {
                            [0, 1, 2].map(|k| l1[k] + u[k] * lambda)
                        }
                    }),
                    *q,
                )
            })
            .collect::<Option<_>>(),
        "FACES" => {
            let q: Vec<[f64; 3]> = at.iter().map(|p| p.map(|x| x as f64)).collect();
            let hit = crate::indexed::sample::nearest_surface(
                &target.positions,
                &target.face_sizes,
                &target.corner_verts,
                &q,
            )
            .map_err(Error::Unsupported)?;
            Some(hit.positions.iter().map(|p| to_f32(*p)).collect())
        }
        other => return unsupported(format!("Proximity target {other}")),
    }
    .ok_or_else(|| Error::Value("Proximity needs a target with elements".into()))?;
    Ok(found.iter().zip(at).map(|(p, q)| (*p, length(sub(*q, *p)))).collect())
}

/// `Sample Nearest Surface` of a vertex field `values` (`width` floats a vertex).
pub fn sample_surface(target: &IndexedMesh, values: &[f32], width: usize, at: &[V]) -> R<Vec<f32>> {
    let q: Vec<[f64; 3]> = at.iter().map(|p| p.map(|x| x as f64)).collect();
    let hit = crate::indexed::sample::nearest_surface(&target.positions, &target.face_sizes, &target.corner_verts, &q)
        .map_err(Error::Unsupported)?;
    let mut out = Vec::with_capacity(at.len() * width);
    for (w, c) in hit.weights.iter().zip(&hit.corners) {
        for k in 0..width {
            let v = |i: usize| values[target.corner_verts[c[i]] * width + k];
            out.push((v(0) * w[0] + v(1) * w[1]) + v(2) * w[2]);
        }
    }
    Ok(out)
}

// ---- the nodes ----------------------------------------------------------------------------------

fn failed(m: String) -> Error {
    Error::Unsupported(format!("geometry nodes: {m}"))
}

pub fn run(eval: &Eval, node: &Rc<Node>) -> R<Outputs> {
    let number = |name: &str, default: f64| eval.number(node, name, default);
    let vector = |name: &str, default: [f32; 3]| eval.vector(node, name, default);
    match node.kind.as_str() {
        "GeometryNodeSubdivideMesh" => {
            let mut mesh = (*eval.mesh(node, "Mesh")?).clone();
            let level = number("Level", 1.0)? as i64;
            if level > 1 {
                return unsupported("Subdivide Mesh above level 1");
            }
            if level == 1 {
                mesh.mesh = subdivide_once(&mesh.mesh).map_err(failed)?;
            }
            Ok(vec![("mesh".into(), mesh_out(mesh))])
        }
        "GeometryNodeMeshLine" => {
            let start = vector("Start Location", [0.0; 3])?;
            let offset = vector("Offset", [0.0, 0.0, 1.0])?;
            let mesh = match node.menu("Mode", "mode").as_str() {
                "" | "offset" => line(start, offset, number("Count", 10.0)? as usize),
                "end_points" => {
                    let total = sub(offset, start);
                    match node.menu("Count Mode", "count_mode").as_str() {
                        "" | "total" => {
                            let count = number("Count", 10.0)? as i64;
                            if count == 1 {
                                line(start, [0.0; 3], 1)
                            } else {
                                line(start, total.map(|x| x / (count - 1) as f32), count.max(0) as usize)
                            }
                        }
                        "resolution" => {
                            let resolution = (number("Resolution", 1.0)? as f32).max(0.0001);
                            let len = length(total);
                            let unit = if len > 0.0 { total.map(|x| x / len) } else { [0.0; 3] };
                            line(start, unit.map(|x| x * resolution), (len / resolution + 1.0) as usize)
                        }
                        other => return unsupported(format!("GeometryNodeMeshLine count mode {other}")),
                    }
                }
                other => return unsupported(format!("GeometryNodeMeshLine mode {other}")),
            };
            Ok(vec![("mesh".into(), mesh_out(Mesh::primitive(mesh)))])
        }
        "GeometryNodeMeshGrid" => {
            let (vx, vy) = (number("Vertices X", 3.0)? as i64, number("Vertices Y", 3.0)? as i64);
            if vx < 1 || vy < 1 {
                return unsupported("GeometryNodeMeshGrid with fewer than one vertex a side");
            }
            let size = [number("Size X", 1.0)? as f32, number("Size Y", 1.0)? as f32];
            let mut mesh = grid(vx as usize, vy as usize, size);
            mesh.attributes.push(grid_uv(&mesh, size));
            Ok(vec![
                ("mesh".into(), mesh_out(Mesh::primitive(mesh))),
                ("uv_map".into(), super::points::named_attribute(GRID_UV)),
            ])
        }
        "GeometryNodeInstanceOnPoints" => instance_on_points(eval, node),
        "GeometryNodeDeleteGeometry" => {
            let mesh = eval.mesh(node, "Geometry")?;
            let domain = node.attr_text("domain").unwrap_or_else(|| "POINT".into()).to_uppercase();
            let mode = node.attr_text("mode").unwrap_or_else(|| "ALL".into()).to_uppercase();
            let chosen = selected(eval, node, &mesh, &domain)?;
            Ok(vec![("geometry".into(), kept_without(&mesh, &chosen, &domain, &mode)?)])
        }
        "GeometryNodeSeparateGeometry" => {
            let mesh = eval.mesh(node, "Geometry")?;
            let domain = node.attr_text("domain").unwrap_or_else(|| "POINT".into()).to_uppercase();
            let chosen = selected(eval, node, &mesh, &domain)?;
            let not_chosen: Vec<bool> = chosen.iter().map(|c| !c).collect();
            Ok(vec![
                ("selection".into(), kept_without(&mesh, &not_chosen, &domain, "ALL")?),
                ("inverted".into(), kept_without(&mesh, &chosen, &domain, "ALL")?),
            ])
        }
        "GeometryNodeMergeByDistance" => {
            if !matches!(node.menu("Mode", "mode").as_str(), "" | "all") {
                return unsupported("GeometryNodeMergeByDistance connected mode");
            }
            let mesh = eval.mesh(node, "Geometry")?;
            let at: Vec<V> = mesh.mesh.positions.iter().map(|p| to_f32(*p)).collect();
            let mask: Option<Vec<bool>> = match node.input("Selection", 0) {
                None => None,
                Some(v) => Some(
                    field::evaluate_on_mesh(eval, v, &mesh.mesh, "POINT")?
                        .component(0)
                        .iter()
                        .cycle()
                        .take(at.len())
                        .map(|x| field::as_bool(*x))
                        .collect(),
                ),
            };
            if mask.as_ref().is_some_and(|m| !m.iter().any(|k| *k)) {
                return Ok(vec![("geometry".into(), In::Value(Const::Geometry(Geometry::Mesh(mesh))))]);
            }
            let distance = number("Distance", 0.001)?;
            let mut merged = Object::new(mesh.mesh.clone());
            merged
                .modify(|m| crate::indexed::merge::weld(m, f64::from(distance as f32), mask.as_deref(), true))
                .map_err(failed)?;
            Ok(vec![(
                "geometry".into(),
                mesh_out(Mesh { mesh: merged.mesh, matrix: mesh.matrix, materials: mesh.materials.clone() }),
            )])
        }
        "GeometryNodeStoreNamedAttribute" => store(eval, node),
        _ => super::grid::run(eval, node),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_reads_its_uv_map_on_the_points_as_blender_does() {
        let mesh = grid(5, 4, [1.3, 0.7]);
        let Values::Float(uv) = grid_uv(&mesh, [1.3, 0.7]).values else { panic!("float uvs") };
        let third = [0.0f32, 0.333_333_313_465_118_4, 0.666_666_686_534_881_6, 1.0];
        let want: Vec<f32> =
            [0.0f32, 0.25, 0.5, 0.75, 1.0].iter().flat_map(|&u| third.iter().flat_map(move |&v| [u, v, 0.0])).collect();
        assert_eq!(uv, want);
    }
}
