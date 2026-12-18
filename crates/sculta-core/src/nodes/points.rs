//! Geometry nodes on points and curve samples: `UV Sphere`, `Distribute Points on Faces`, `Mesh to Points`, `Capture Attribute`,
//! `Attribute Statistic`, `Curve Length`, `Set Material`, `Set Shade Smooth`, and the fields `Sample Curve` (by length) and `Random Value`.
//!
//! `Distribute Points on Faces` (random mode) follows `node_geo_distribute_points_on_faces.cc`: corner triangles of triangles and quads,
//! a `RandomNumberGenerator` per triangle seeded by `noise::hash(triangle, seed * 5383843)`, `id`, `normal` and `radius` per point; polygons
//! of five or more corners (Blender's `BLI_polyfill` ear clipping) and Poisson disk are `Unsupported`.

use super::curves::{self as gn_curves, Curves};
use super::{field, truthy, type_error, unsupported, Const, Eval, Geometry, In, Mesh, Node, Outputs, R};
use crate::indexed::{Attribute, IndexedMesh, Values};
use std::rc::Rc;

type V = [f32; 3];

pub fn holds(kind: &str) -> bool {
    matches!(
        kind,
        "GeometryNodeMeshUVSphere"
            | "GeometryNodeMeshToPoints"
            | "GeometryNodePointsToVertices"
            | "GeometryNodeCaptureAttribute"
            | "GeometryNodeAttributeStatistic"
            | "GeometryNodeCurveLength"
            | "GeometryNodeSetMaterial"
            | "GeometryNodeSetShadeSmooth"
            | "GeometryNodeDistributePointsOnFaces"
            | "GeometryNodeRotateInstances"
            | "GeometryNodeScaleInstances"
            | "GeometryNodeTranslateInstances"
    )
}

/// `geometry::create_uv_sphere_mesh`: vertices, edges and corners in Blender's order, in f32 (the first ring vertex sits one segment from +x).
fn uv_sphere(segments: usize, rings: usize, radius: f32) -> IndexedMesh {
    let (delta_theta, delta_phi) =
        ((std::f64::consts::PI / rings as f64) as f32, (2.0 * std::f64::consts::PI / segments as f64) as f32);
    let mut positions = vec![[0.0, 0.0, radius as f64]];
    for ring in 1..rings {
        let theta = ring as f32 * delta_theta;
        let (sin_theta, z) = (theta.sin(), theta.cos());
        for segment in 1..=segments {
            let phi = segment as f32 * delta_phi;
            positions.push([
                (sin_theta * phi.cos() * radius) as f64,
                (sin_theta * phi.sin() * radius) as f64,
                (z * radius) as f64,
            ]);
        }
    }
    positions.push([0.0, 0.0, -radius as f64]);
    let last = positions.len() - 1;
    let next = |s: usize| if s == segments - 1 { 0 } else { s + 1 };
    let mut edges: Vec<[usize; 2]> = (0..segments).map(|s| [0, 1 + s]).collect();
    for ring in 0..rings - 1 {
        let start = 1 + ring * segments;
        edges.extend((0..segments).map(|s| [start + s, start + (s + 1) % segments]));
        if ring < rings - 2 {
            edges.extend((0..segments).map(|s| [start + s, start + segments + s]));
        }
    }
    edges.extend((0..segments).map(|s| [last, last - segments + s]));
    let (mut face_sizes, mut corner_verts, mut corner_edges) = (vec![3; segments], vec![], vec![]);
    for s in 0..segments {
        corner_verts.extend([0, 1 + s, 1 + next(s)]);
        corner_edges.extend([s, segments + s, next(s)]);
    }
    for ring in 1..rings - 1 {
        let (vert, edge) = (1 + (ring - 1) * segments, segments + (ring - 1) * segments * 2);
        let (next_vert, next_edge, vertical) = (vert + segments, edge + segments * 2, edge + segments);
        face_sizes.extend(vec![4; segments]);
        for s in 0..segments {
            corner_verts.extend([vert + s, next_vert + s, next_vert + next(s), vert + next(s)]);
            corner_edges.extend([vertical + s, next_edge + s, vertical + next(s), edge + s]);
        }
    }
    let (ring_edge, fan) = (segments * (rings - 2) * 2 + segments, segments * (rings - 2) * 2 + 2 * segments);
    face_sizes.extend(vec![3; segments]);
    for s in 0..segments {
        corner_verts.extend([last, last - segments + next(s), last - segments + s]);
        corner_edges.extend([fan + next(s), ring_edge + s, fan + s]);
    }
    let faces = face_sizes.len();
    let sharp = Attribute {
        name: "sharp_face".into(),
        domain: "FACE".into(),
        data_type: "BOOLEAN".into(),
        width: 1,
        values: Values::Bool(vec![true; faces]),
    };
    IndexedMesh {
        positions,
        edges,
        face_sizes,
        corner_verts,
        corner_edges,
        attributes: vec![sharp],
        ..Default::default()
    }
}

/// `blender::RandomNumberGenerator` (`BLI_rand.hh`): the 48-bit drand48 sequence.
struct Rng(u64);

impl Rng {
    fn new(seed: u32) -> Rng {
        Rng(u64::from(seed) << 16 | 0x330E)
    }

    fn int32(&mut self) -> i32 {
        self.0 = self.0.wrapping_mul(0x5DEE_CE66D).wrapping_add(0xB) & 0xFFFF_FFFF_FFFF;
        (self.0 >> 17) as i32
    }

    fn float(&mut self) -> f32 {
        self.int32() as f32 / 2_147_483_648.0
    }

    fn round_probabilistic(&mut self, x: f32) -> usize {
        let up = x - x.floor() > self.float();
        x as usize + usize::from(up)
    }

    fn barycentric(&mut self) -> V {
        let (mut a, mut b) = (self.float(), self.float());
        if a + b > 1.0 {
            (a, b) = (1.0 - a, 1.0 - b);
        }
        [a, b, 1.0 - a - b]
    }
}

fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `normalize_v3`: scaled by the reciprocal of the length, zero for a vector too short to have a direction.
fn normalized(a: V) -> V {
    let d = dot(a, a);
    if d > 1.0e-35 {
        a.map(|x| x * (1.0 / d.sqrt()))
    } else {
        [0.0; 3]
    }
}

/// `mesh_calc_tessellation_for_face` of triangles and quads: corner triples per face, the quad split on its shorter diagonal as Blender flips it.
fn corner_tris(mesh: &IndexedMesh, p: &[V]) -> R<Vec<([usize; 3], usize)>> {
    let (mut tris, mut start) = (vec![], 0);
    for (face, &n) in mesh.face_sizes.iter().enumerate() {
        let c = |k: usize| start + k;
        let at = |k: usize| p[mesh.corner_verts[c(k)]];
        match n {
            3 => tris.push(([c(0), c(1), c(2)], face)),
            4 => {
                let (d12, d13, d14) = (sub(at(1), at(0)), sub(at(2), at(0)), sub(at(3), at(0)));
                if dot(cross(d12, d13), cross(d14, d13)) > 0.0 {
                    tris.push(([c(0), c(1), c(3)], face));
                    tris.push(([c(1), c(2), c(3)], face));
                } else {
                    tris.push(([c(0), c(1), c(2)], face));
                    tris.push(([c(0), c(2), c(3)], face));
                }
            }
            _ => {
                return unsupported(
                    "GeometryNodeDistributePointsOnFaces on a polygon of five or more corners (BLI_polyfill)",
                )
            }
        }
        start += n;
    }
    Ok(tris)
}

/// The normal of each face (`normal_poly_v3`, Newell's sum).
fn face_normals(mesh: &IndexedMesh, p: &[V]) -> Vec<V> {
    let mut start = 0;
    mesh.face_sizes
        .iter()
        .map(|&n| {
            let corners = &mesh.corner_verts[start..start + n];
            start += n;
            let mut sum = [0.0f32; 3];
            let mut prev = p[corners[n - 1]];
            for &v in corners {
                let cur = p[v];
                sum[0] += (prev[1] - cur[1]) * (prev[2] + cur[2]);
                sum[1] += (prev[2] - cur[2]) * (prev[0] + cur[0]);
                sum[2] += (prev[0] - cur[0]) * (prev[1] + cur[1]);
                prev = cur;
            }
            normalized(sum)
        })
        .collect()
}

/// `angle_normalized_v3v3`.
fn angle(a: V, b: V) -> f32 {
    if dot(a, b) < 0.0 {
        let s = sub(a, b.map(|x| -x));
        std::f32::consts::PI - 2.0 * (dot(s, s).sqrt() / 2.0).asin()
    } else {
        let s = sub(a, b);
        2.0 * (dot(s, s).sqrt() / 2.0).asin()
    }
}

/// The vertex normals of a smooth mesh: face normals weighted by the corner angle.
fn vertex_normals(mesh: &IndexedMesh, p: &[V], faces: &[V]) -> Vec<V> {
    let (mut sum, mut start) = (vec![[0.0f32; 3]; p.len()], 0);
    for (face, &n) in mesh.face_sizes.iter().enumerate() {
        let corners = &mesh.corner_verts[start..start + n];
        start += n;
        for k in 0..n {
            let (prev, cur, next) = (p[corners[(k + n - 1) % n]], p[corners[k]], p[corners[(k + 1) % n]]);
            let w = angle(normalized(sub(prev, cur)), normalized(sub(next, cur)));
            for i in 0..3 {
                sum[corners[k]][i] += faces[face][i] * w;
            }
        }
    }
    sum.iter().zip(p).map(|(s, q)| if dot(*s, *s) == 0.0 { normalized(*q) } else { normalized(*s) }).collect()
}

fn attribute(name: &str, domain: &str, width: usize, data: Vec<f32>) -> Attribute {
    Attribute {
        name: name.into(),
        domain: domain.into(),
        data_type: if width == 3 { "FLOAT_VECTOR" } else { "FLOAT" }.into(),
        width,
        values: Values::Float(data),
    }
}

fn mesh_out(m: Mesh) -> In {
    In::Value(Const::Geometry(Geometry::Mesh(Rc::new(m))))
}

/// A field reading the named point attribute: what a node hands out for the attributes it wrote.
pub fn named_attribute(name: &str) -> In {
    In::Output(
        Node::new("GeometryNodeInputNamedAttribute", vec![("Name", In::Value(Const::Text(name.into())))], vec![]),
        "attribute".into(),
    )
}

fn selected_everywhere(node: &Node) -> R<()> {
    match node.input("Selection", 0) {
        None | Some(In::Value(Const::Bool(true))) => Ok(()),
        Some(_) => unsupported(format!("{} with a selection", node.kind)),
    }
}

pub fn run(eval: &Eval, node: &Rc<Node>) -> R<Outputs> {
    let number = |name: &str, default: f64| eval.number(node, name, default);
    let mode =
        |socket: &str, attr: &str| node.input(socket, 0).and_then(super::as_text).or_else(|| node.attr_text(attr));
    match node.kind.as_str() {
        "GeometryNodeMeshUVSphere" => {
            let (segments, rings) = (number("Segments", 32.0)? as usize, number("Rings", 16.0)? as usize);
            if segments < 3 || rings < 2 {
                return unsupported("GeometryNodeMeshUVSphere with fewer than 3 segments or 2 rings");
            }
            Ok(vec![
                ("mesh".into(), mesh_out(Mesh::primitive(uv_sphere(segments, rings, number("Radius", 1.0)? as f32)))),
                ("uv_map".into(), In::Value(Const::None)),
            ])
        }
        "GeometryNodeMeshToPoints" => {
            selected_everywhere(node)?;
            if mode("Mode", "mode").is_some_and(|m| m.to_uppercase() != "VERTICES") {
                return unsupported("GeometryNodeMeshToPoints mode other than VERTICES");
            }
            let source = eval.mesh(node, "Mesh")?;
            let attributes = source.mesh.attributes.iter().filter(|a| a.domain == "POINT").cloned().collect();
            Ok(vec![(
                "points".into(),
                mesh_out(Mesh::new(IndexedMesh {
                    positions: source.mesh.positions.clone(),
                    attributes,
                    ..Default::default()
                })),
            )])
        }
        "GeometryNodePointsToVertices" => {
            selected_everywhere(node)?;
            Ok(vec![("mesh".into(), mesh_out((*eval.mesh(node, "Points")?).clone()))])
        }
        "GeometryNodeCaptureAttribute" => {
            let mut mesh = (*eval.mesh(node, "Geometry")?).clone();
            if node.attr_text("domain").is_some_and(|d| d != "POINT") {
                return unsupported("GeometryNodeCaptureAttribute in a domain other than POINT");
            }
            let at = super::mesh::domain_points(&mesh.mesh, "POINT")?;
            let mut captured = vec![];
            for (name, _, value) in node.inputs.iter().filter(|(n, _, _)| n != "Geometry") {
                let f = field::evaluate_on_mesh(eval, value, &mesh.mesh, "POINT")?;
                let width = if f.dim == 3 { 3 } else { 1 };
                let stored = format!("__captured_{name}_{}", mesh.mesh.attributes.len());
                let data = (0..at.len())
                    .flat_map(|i| (0..width).map(|k| f.component(k)[if f.n == 1 { 0 } else { i }]).collect::<Vec<_>>())
                    .collect();
                mesh.mesh.attributes.push(attribute(&stored, "POINT", width, data));
                captured.push((name.to_string(), named_attribute(&stored)));
            }
            let mut items = vec![("geometry".to_string(), mesh_out(mesh))];
            items.extend(captured);
            Ok(items)
        }
        "GeometryNodeAttributeStatistic" => {
            selected_everywhere(node)?;
            let source = eval.mesh(node, "Geometry")?;
            let domain = node.attr_text("domain").unwrap_or_else(|| "POINT".into()).to_uppercase();
            let f = field::evaluate_on_mesh(eval, node.required("Attribute")?, &source.mesh, &domain)?;
            let stats: Vec<[(&str, f64); 8]> =
                (0..f.dim).map(|k| statistics(&f.component(k).iter().map(|x| *x as f64).collect::<Vec<_>>())).collect();
            Ok((0..8)
                .map(|i| {
                    let name = stats[0][i].0.to_string();
                    let value = if f.dim == 1 {
                        Const::Float(stats[0][i].1 as f32 as f64)
                    } else {
                        Const::Vector(stats.iter().map(|s| s[i].1 as f32 as f64).collect())
                    };
                    (name, In::Value(value))
                })
                .collect())
        }
        "GeometryNodeCurveLength" => {
            let c = eval.curves(node, "Curve")?.evaluated();
            let total: f32 = (0..c.count())
                .map(|i| curve_lengths(&c.pos[c.range(i)], c.cyclic[i]).last().copied().unwrap_or(0.0))
                .sum();
            Ok(vec![("length".into(), In::Value(Const::Float(total as f64)))])
        }
        "GeometryNodeSetMaterial" => {
            selected_everywhere(node)?;
            let mut out = (*eval.mesh(node, "Geometry")?).clone();
            let In::Value(Const::Material(id)) = node.required("Material")? else {
                return type_error("GeometryNodeSetMaterial: Material is not a material");
            };
            out.materials = vec![*id];
            out.mesh.attributes.retain(|a| a.name != "material_index");
            Ok(vec![("geometry".into(), mesh_out(out))])
        }
        "GeometryNodeSetShadeSmooth" => {
            selected_everywhere(node)?;
            if node.attr_text("domain").is_some_and(|d| d != "FACE") {
                return unsupported("GeometryNodeSetShadeSmooth in the EDGE domain");
            }
            let smooth = truthy(node.input("Shade Smooth", 0), true)?;
            let name = if node.input("Mesh", 0).is_some() { "Mesh" } else { "Geometry" };
            let mut mesh = (*eval.mesh(node, name)?).clone();
            let faces = mesh.mesh.face_sizes.len();
            mesh.mesh.attributes.retain(|a| a.name != "sharp_face");
            mesh.mesh.attributes.push(Attribute {
                name: "sharp_face".into(),
                domain: "FACE".into(),
                data_type: "BOOLEAN".into(),
                width: 1,
                values: Values::Bool(vec![!smooth; faces]),
            });
            Ok(vec![("geometry".into(), mesh_out(mesh))])
        }
        "GeometryNodeDistributePointsOnFaces" => distribute(eval, node),
        // these edit only the instance component: a realized mesh has none and passes through
        "GeometryNodeRotateInstances" | "GeometryNodeScaleInstances" | "GeometryNodeTranslateInstances" => {
            match eval.geometry(node, "Instances")? {
                g @ Geometry::Mesh(_) => Ok(vec![("instances".into(), In::Value(Const::Geometry(g)))]),
                _ => unsupported(format!("{} of instances", node.kind)),
            }
        }
        _ => super::mesh::run(eval, node),
    }
}

/// Blender's `Attribute Statistic` of one component: the middle of an even number of sorted values is the mean of the two between.
fn statistics(values: &[f64]) -> [(&'static str, f64); 8] {
    let n = values.len() as f64;
    let (sum, min, max) = (
        values.iter().sum::<f64>(),
        values.iter().copied().fold(f64::INFINITY, f64::min),
        values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    let mean = if n > 0.0 { sum / n } else { 0.0 };
    let variance = if n > 0.0 { values.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n } else { 0.0 };
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let middle = sorted.len() / 2;
    let median = match sorted.len() {
        0 => 0.0,
        len if len % 2 == 1 => sorted[middle],
        _ => (sorted[middle - 1] + sorted[middle]) / 2.0,
    };
    let (min, max) = if n > 0.0 { (min, max) } else { (0.0, 0.0) };
    [
        ("max", max),
        ("mean", mean),
        ("median", median),
        ("min", min),
        ("range", max - min),
        ("standard_deviation", variance.sqrt()),
        ("sum", sum),
        ("variance", variance),
    ]
}

fn distribute(eval: &Eval, node: &Node) -> R<Outputs> {
    selected_everywhere(node)?;
    let method =
        node.input("Distribute Method", 0).and_then(super::as_text).or_else(|| node.attr_text("distribute_method"));
    if method.is_some_and(|m| m.to_uppercase() != "RANDOM") {
        return unsupported("GeometryNodeDistributePointsOnFaces with Poisson disk");
    }
    let source = eval.mesh(node, "Mesh")?;
    let density = (eval.number(node, "Density", 10.0)? as f32).max(0.0);
    let seed = (eval.number(node, "Seed", 0.0)? as i32).wrapping_mul(5_383_843) as u32;
    let p: Vec<V> = source.mesh.positions.iter().map(|q| q.map(|x| x as f32)).collect();
    let tris = corner_tris(&source.mesh, &p)?;
    let smooth = |name: &str, domain: &str| {
        source.mesh.attributes.iter().find(|a| a.name == name && a.domain == domain).map(|a| match &a.values {
            Values::Bool(v) => v.clone(),
            _ => vec![],
        })
    };
    let sharp_faces = smooth("sharp_face", "FACE");
    let all_sharp = sharp_faces.as_ref().is_some_and(|v| v.iter().all(|x| *x));
    let all_smooth = sharp_faces.as_ref().is_none_or(|v| v.iter().all(|x| !*x));
    if !all_sharp && !(all_smooth && smooth("sharp_edge", "EDGE").is_none_or(|v| v.iter().all(|x| !*x))) {
        return unsupported("GeometryNodeDistributePointsOnFaces on a mesh with corner normals");
    }
    let faces = face_normals(&source.mesh, &p);
    let verts = if all_sharp { vec![] } else { vertex_normals(&source.mesh, &p, &faces) };
    let corner = |c: usize| source.mesh.corner_verts[c];
    let (mut points, mut normals, mut ids) = (vec![], vec![], vec![]);
    for (t, &(tri, face)) in tris.iter().enumerate() {
        let [a, b, c] = tri.map(|k| p[corner(k)]);
        let n = cross(sub(a, b), sub(b, c));
        let area = dot(n, n).sqrt() * 0.5;
        let mut rng = Rng::new(super::noise::hash(&[t as u32, seed]));
        let count = rng.round_probabilistic(area * density);
        for _ in 0..count {
            let w = rng.barycentric();
            points.push([0, 1, 2].map(|i| (w[0] * a[i] + w[1] * b[i] + w[2] * c[i]) as f64));
            let n = if all_sharp {
                faces[face]
            } else {
                let [n0, n1, n2] = tri.map(|k| verts[corner(k)]);
                normalized([0, 1, 2].map(|i| w[0] * n0[i] + w[1] * n1[i] + w[2] * n2[i]))
            };
            normals.extend(n);
            ids.push(super::noise::hash(&[super::noise::hash_float(&w), t as u32]) as i32);
        }
    }
    let radius = vec![0.05; points.len()];
    let mesh = IndexedMesh {
        positions: points,
        attributes: vec![
            Attribute {
                name: "radius".into(),
                domain: "POINT".into(),
                data_type: "FLOAT".into(),
                width: 1,
                values: Values::Float(radius),
            },
            Attribute {
                name: "id".into(),
                domain: "POINT".into(),
                data_type: "INT".into(),
                width: 1,
                values: Values::Int(ids),
            },
            attribute("normal", "POINT", 3, normals),
        ],
        ..Default::default()
    };
    Ok(vec![
        ("points".into(), mesh_out(Mesh::new(mesh))),
        ("normal".into(), named_attribute("normal")),
        ("rotation".into(), In::Value(Const::None)),
    ])
}

/// The cumulative length at each point of an evaluated spline (a cyclic one ends back at its first point).
fn curve_lengths(points: &[V], cyclic: bool) -> Vec<f32> {
    let n = points.len();
    let mut lengths = vec![0.0f32];
    for i in 0..if cyclic { n } else { n.saturating_sub(1) } {
        let (a, b) = (points[i], points[(i + 1) % n]);
        lengths.push(lengths[i] + ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt());
    }
    lengths
}

/// One sample of a curve: position, tangent and normal, and the two evaluated points (global indices) and the weight its value interpolates.
#[derive(Clone)]
pub struct Sampled {
    pub frame: [V; 3],
    pub between: Option<(usize, usize, f32)>,
}

/// `Sample Curve` (`node_geo_curve_sample.cc`): position, tangent and normal at each sample of one curve, or of all curves laid end to end
/// (`all_curves`); `by_factor` reads the samples as fractions of the length. A curve index out of range samples zeros, a sample past the
/// end clamps to it, and tangent and normal are interpolated between the evaluated points and renormalized.
pub fn sample_curve(
    curves: &Curves,
    samples: &[f32],
    indices: &[i32],
    by_factor: bool,
    all_curves: bool,
) -> R<Vec<Sampled>> {
    let ev: gn_curves::Evaluated = curves.evaluated();
    let mix = |a: V, b: V, t: f32| [0, 1, 2].map(|k| a[k] * (1.0 - t) + b[k] * t);
    let frames: Vec<(Vec<V>, Vec<V>, Vec<V>, Vec<f32>)> = (0..ev.count())
        .map(|c| {
            let points = ev.pos[ev.range(c)].to_vec();
            let tangents = gn_curves::poly_tangents(&points, ev.cyclic[c]);
            let normals = if ev.z_up {
                gn_curves::poly_normals_z_up(&tangents)
            } else {
                gn_curves::poly_normals_minimum(&tangents, ev.cyclic[c])
            };
            let lengths = gn_curves::accumulated_lengths(&points, ev.cyclic[c]);
            (points, tangents, normals, lengths)
        })
        .collect();
    // one `SampleSegmentHint` per curve and one over the curves laid end to end, each kept across the samples in order
    let hints: Vec<std::cell::RefCell<gn_curves::Hint>> = (0..frames.len()).map(|_| Default::default()).collect();
    let end_to_end = std::cell::RefCell::new(gn_curves::Hint::default());
    let on_curve = |c: usize, sample: f32, by_factor: bool| -> Sampled {
        let (points, tangents, normals, lengths) = &frames[c];
        if points.len() == 1 {
            return Sampled {
                frame: [points[0], tangents[0], normals[0]],
                between: Some((ev.offsets[c], ev.offsets[c], 0.0)),
            };
        }
        if lengths.is_empty() {
            return Sampled { frame: [[0.0; 3]; 3], between: None };
        }
        let total = lengths[lengths.len() - 1];
        let at = if by_factor { sample * total } else { sample };
        let (segment, t) = gn_curves::sample_at_length(lengths, at.clamp(0.0, total), &mut hints[c].borrow_mut());
        let next = if segment == points.len() - 1 { 0 } else { segment + 1 };
        let frame = [
            mix(points[segment], points[next], t),
            gn_curves::normalize(mix(tangents[segment], tangents[next], t)),
            gn_curves::normalize(mix(normals[segment], normals[next], t)),
        ];
        Sampled { frame, between: Some((ev.offsets[c] + segment, ev.offsets[c] + next, t)) }
    };
    if frames.is_empty() {
        return Ok(vec![Sampled { frame: [[0.0; 3]; 3], between: None }; samples.len()]);
    }
    let curve_totals: Vec<f32> = frames
        .iter()
        .scan(0.0f32, |sum, f| {
            *sum += f.3.last().copied().unwrap_or(0.0);
            Some(*sum)
        })
        .collect();
    Ok(samples
        .iter()
        .enumerate()
        .map(|(i, &sample)| {
            if frames.len() == 1 {
                on_curve(0, sample, by_factor)
            } else if all_curves {
                let total = curve_totals[curve_totals.len() - 1];
                let at = if by_factor { sample * total } else { sample };
                let (curve, t) =
                    gn_curves::sample_at_length(&curve_totals, at.clamp(0.0, total), &mut end_to_end.borrow_mut());
                let start = if curve == 0 { 0.0 } else { curve_totals[curve - 1] };
                on_curve(curve, t * (curve_totals[curve] - start), false)
            } else {
                match usize::try_from(indices[if indices.len() == 1 { 0 } else { i }])
                    .ok()
                    .filter(|c| *c < frames.len())
                {
                    Some(c) => on_curve(c, sample, by_factor),
                    None => Sampled { frame: [[0.0; 3]; 3], between: None },
                }
            }
        })
        .collect())
}

/// The hidden point attributes of a curve's POLY points that `Spline Parameter` (factor, length by arc length, index in the spline) and
/// `Input Normal` (the evaluated normals) read.
pub fn curve_context(curves: &Curves) -> Vec<Attribute> {
    let (mut factor, mut length, mut index, mut normal, mut tangent) = (vec![], vec![], vec![], vec![], vec![]);
    for s in 0..curves.count() {
        let (a, b) = (curves.offsets[s], curves.offsets[s + 1]);
        let points = &curves.pos[a..b];
        let along = curve_lengths(points, curves.cyclic[s]);
        let total = *along.last().expect("a length per point");
        let tangents = gn_curves::poly_tangents(points, curves.cyclic[s]);
        let normals = if curves.z_up {
            gn_curves::poly_normals_z_up(&tangents)
        } else {
            gn_curves::poly_normals_minimum(&tangents, curves.cyclic[s])
        };
        for i in 0..points.len() {
            factor.push(if total > 0.0 { along[i] / total } else { 0.0 });
            length.push(along[i]);
            index.push(i as f32);
            normal.extend(normals[i]);
            tangent.extend(tangents[i]);
        }
    }
    let mut context = vec![
        attribute("__spline_factor", "POINT", 1, factor),
        attribute("__spline_length", "POINT", 1, length),
        attribute("__spline_index", "POINT", 1, index),
        attribute("__normal", "POINT", 3, normal),
        attribute("__tangent", "POINT", 3, tangent),
    ];
    if !curves.radius.is_empty() {
        context.push(attribute("radius", "POINT", 1, curves.radius.clone()));
    }
    context
}

/// `Set Position` on POLY splines.
pub fn set_curve_position(eval: &Eval, node: &Node, source: &Curves) -> R<Curves> {
    let mut curves = source.clone();
    if curves.nurbs.iter().any(|n| *n) {
        return unsupported("GeometryNodeSetPosition on a NURBS spline");
    }
    let attrs = curve_context(&curves);
    let chosen: Vec<bool> = match node.input("Selection", 0) {
        Some(s) => field::evaluate_on(eval, s, &curves.pos, &attrs, "POINT")?
            .component(0)
            .iter()
            .map(|x| field::as_bool(*x))
            .collect(),
        None => vec![true; curves.pos.len()],
    };
    let position =
        node.input("Position", 0).map(|v| field::evaluate_on(eval, v, &curves.pos, &attrs, "POINT")).transpose()?;
    let offset =
        node.input("Offset", 0).map(|v| field::evaluate_on(eval, v, &curves.pos, &attrs, "POINT")).transpose()?;
    let before = curves.pos.clone();
    for (i, p) in curves.pos.iter_mut().enumerate() {
        if !chosen[i.min(chosen.len() - 1)] {
            continue;
        }
        for k in 0..3 {
            let mut x = position.as_ref().map_or(before[i][k], |f| f.component(k)[if f.n == 1 { 0 } else { i }]);
            if let Some(o) = &offset {
                x += o.component(k)[if o.n == 1 { 0 } else { i }];
            }
            p[k] = x;
        }
    }
    Ok(curves)
}

type M3 = [[f32; 3]; 3];

/// `eul_to_mat3`: Blender's column-major matrix (`m[column][row]`) of an XYZ euler, its products taken in double.
fn euler_matrix(e: V) -> M3 {
    let (ci, cj, ch) = (f64::from(e[0]).cos(), f64::from(e[1]).cos(), f64::from(e[2]).cos());
    let (si, sj, sh) = (f64::from(e[0]).sin(), f64::from(e[1]).sin(), f64::from(e[2]).sin());
    let (cc, cs, sc, ss) = (ci * ch, ci * sh, si * ch, si * sh);
    [
        [(cj * ch) as f32, (cj * sh) as f32, (-sj) as f32],
        [(sj * sc - cs) as f32, (sj * ss + cc) as f32, (cj * si) as f32],
        [(sj * cc + ss) as f32, (sj * cs - sc) as f32, (cj * ci) as f32],
    ]
}

/// `mul_v3_m3v3`.
fn mat_vec(m: &M3, a: V) -> V {
    [0, 1, 2].map(|j| m[0][j] * a[0] + m[1][j] * a[1] + m[2][j] * a[2])
}

/// `mul_m3_m3m3`: `a` applied after `b`.
fn mat_mat(a: &M3, b: &M3) -> M3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| b[i][0] * a[0][j] + b[i][1] * a[1][j] + b[i][2] * a[2][j]))
}

/// `mat3_to_eul`: the XYZ euler of a rotation matrix after normalizing its columns, the one of its two solutions with the smaller sum of
/// absolute angles.
fn matrix_euler(m: M3) -> V {
    let m: M3 = m.map(normalized);
    let cy = m[0][0].hypot(m[0][1]);
    if cy > 0.0000375 {
        let a = [m[1][2].atan2(m[2][2]), (-m[0][2]).atan2(cy), m[0][1].atan2(m[0][0])];
        let b = [(-m[1][2]).atan2(-m[2][2]), (-m[0][2]).atan2(-cy), (-m[0][1]).atan2(-m[0][0])];
        if a[0].abs() + a[1].abs() + a[2].abs() > b[0].abs() + b[1].abs() + b[2].abs() {
            b
        } else {
            a
        }
    } else {
        [(-m[2][1]).atan2(m[1][1]), (-m[0][2]).atan2(cy), 0.0]
    }
}

fn cross_high_precision(a: V, b: V) -> V {
    let (a, b) = (a.map(f64::from), b.map(f64::from));
    [(a[1] * b[2] - a[2] * b[1]) as f32, (a[2] * b[0] - a[0] * b[2]) as f32, (a[0] * b[1] - a[1] * b[0]) as f32]
}

fn is_zero(a: V) -> bool {
    a == [0.0; 3]
}

fn distance(a: V, b: V) -> f32 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

/// `angle_normalized_v3v3`.
fn angle_between_unit(a: V, b: V) -> f32 {
    let safe_asin = |x: f32| x.clamp(-1.0, 1.0).asin();
    if dot(a, b) >= 0.0 {
        2.0 * safe_asin(distance(a, b) / 2.0)
    } else {
        std::f32::consts::PI - 2.0 * safe_asin(distance(a, b.map(|x| -x)) / 2.0)
    }
}

/// `axis_angle_to_mat3`.
fn axis_angle_matrix(axis: V, angle: f32) -> M3 {
    let axis = normalized(axis);
    if is_zero(axis) {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (s, c) = (angle.sin(), angle.cos());
    let ico = 1.0 - c;
    let nsi = axis.map(|x| x * s);
    let (n00, n01, n11, n02, n12, n22) = (
        axis[0] * axis[0] * ico,
        axis[0] * axis[1] * ico,
        axis[1] * axis[1] * ico,
        axis[0] * axis[2] * ico,
        axis[1] * axis[2] * ico,
        axis[2] * axis[2] * ico,
    );
    [
        [n00 + c, n01 + nsi[2], n02 - nsi[1]],
        [n01 - nsi[2], n11 + c, n12 + nsi[0]],
        [n02 + nsi[1], n12 - nsi[0], n22 + c],
    ]
}

/// `angle_signed_on_axis_v3v3_v3`.
fn angle_signed_on_axis(v1: V, v2: V, axis: V) -> f32 {
    let project = |p: V| {
        let m = dot(p, axis);
        [0, 1, 2].map(|k| p[k] + axis[k] * -m)
    };
    let (p1, p2) = (project(v1), project(v2));
    let angle = angle_between_unit(normalized(p1), normalized(p2));
    if dot(cross(p2, p1), axis) < 0.0 {
        (std::f64::consts::PI * 2.0) as f32 - angle
    } else {
        angle
    }
}

/// `Align Euler to Vector` (`node_fn_align_euler_to_vector.cc`): the rotation turned by `factor` of the shortest turn that takes its `axis`
/// (0, 1, 2 for X, Y, Z) to `vector`, about their cross product (`pivot` None) or about the rotation's own `pivot` axis; a zero vector leaves it.
pub fn align_euler_to_vector(rotation: V, factor: f32, vector: V, axis: usize, pivot: Option<usize>) -> V {
    if is_zero(vector) || pivot == Some(axis) {
        return rotation;
    }
    let old = euler_matrix(rotation);
    let unit = |k: usize| std::array::from_fn(|i| f32::from(u8::from(i == k)));
    let old_axis = mat_vec(&old, unit(axis));
    let (turn_axis, full) = match pivot {
        None => {
            let target = normalized(vector);
            let mut turn = cross_high_precision(old_axis, target);
            if is_zero(turn) {
                turn = cross_high_precision(old_axis, [1.0, 0.0, 0.0]);
                if is_zero(turn) {
                    turn = cross_high_precision(old_axis, [0.0, 1.0, 0.0]);
                }
            }
            (turn, angle_between_unit(old_axis, target))
        }
        Some(p) => {
            let pivot_axis = mat_vec(&old, unit(p));
            let mut full = angle_signed_on_axis(vector, old_axis, pivot_axis);
            if f64::from(full) > std::f64::consts::PI {
                full -= (2.0 * std::f64::consts::PI) as f32;
            }
            (pivot_axis, full)
        }
    };
    matrix_euler(mat_mat(&axis_angle_matrix(turn_axis, factor * full), &old))
}
