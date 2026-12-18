//! Fields: a field node (math, vector math, clamp, map range, combine and separate, rotation, named attributes, position,
//! index, normal, the textures, random values, float curves, samples of other geometry) evaluated on the elements of one
//! domain of a geometry, in float32 as Blender's field evaluator computes it. A field is a float or a vector per element,
//! or one value everywhere.

use super::{as_text, noise, type_error, unsupported, voronoi, Const, Error, Eval, In, Node, R};
use crate::indexed::{Attribute, IndexedMesh, Values};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// A float or a vector at each of `n` elements (`n == 1`: one value everywhere), in float32.
#[derive(Clone)]
pub struct F {
    pub dim: usize,
    pub n: usize,
    pub d: Vec<f32>,
}

impl F {
    pub fn scalar(x: f32) -> F {
        F { dim: 1, n: 1, d: vec![x] }
    }

    pub fn splat(x: f32) -> F {
        F::vector([x; 3])
    }

    pub fn vector(x: [f32; 3]) -> F {
        F { dim: 3, n: 1, d: x.to_vec() }
    }

    pub fn at(&self, i: usize, c: usize) -> f32 {
        self.d[(if self.n == 1 { 0 } else { i }) * self.dim + c]
    }

    /// Component `c` at every element (one value if the field is constant).
    pub fn component(&self, c: usize) -> Vec<f32> {
        (0..self.n).map(|i| self.at(i, c.min(self.dim - 1))).collect()
    }

    /// The field as vectors: itself when it is one, else each value taken for all three components.
    pub fn as_vector(&self) -> Cow<'_, F> {
        if self.dim == 3 {
            return Cow::Borrowed(self);
        }
        Cow::Owned(F { dim: 3, n: self.n, d: self.d.iter().flat_map(|x| [*x; 3]).collect() })
    }

    fn vec3(&self, i: usize) -> [f32; 3] {
        let k = if self.n == 1 { 0 } else { 3 * i };
        [self.d[k], self.d[k + 1], self.d[k + 2]]
    }
}

/// Where a field is evaluated: the elements' positions, the attributes of their geometry and their domain.
pub struct Ctx<'a> {
    pub eval: &'a Eval,
    pub points: &'a [[f32; 3]],
    pub attrs: &'a [Attribute],
    pub domain: &'a str,
    /// The mesh the elements belong to, for the fields of its topology (the normal).
    pub mesh: Option<&'a IndexedMesh>,
    memo: RefCell<HashMap<usize, Vec<(String, F)>>>,
}

impl<'a> Ctx<'a> {
    pub fn new(eval: &'a Eval, points: &'a [[f32; 3]], attrs: &'a [Attribute], domain: &'a str) -> Self {
        Ctx { eval, points, attrs, domain, mesh: None, memo: RefCell::new(HashMap::new()) }
    }

    pub fn on_mesh(mut self, mesh: &'a IndexedMesh) -> Self {
        self.mesh = Some(mesh);
        self
    }

    /// The field or constant `v` here.
    pub fn eval(&self, v: &In) -> R<F> {
        match self.eval.resolve(v)? {
            In::Node(n) => self.first(&n),
            In::Output(n, socket) => {
                let outputs = self.outputs(&n)?;
                outputs
                    .into_iter()
                    .find(|(s, _)| *s == socket)
                    .map(|(_, f)| f)
                    .ok_or_else(|| Error::Value(format!("{} has no output {socket}", n.kind)))
            }
            other => constant(&other),
        }
    }

    fn first(&self, n: &Rc<Node>) -> R<F> {
        Ok(self.outputs(n)?.remove(0).1)
    }

    fn len(&self) -> usize {
        self.points.len()
    }

    fn position(&self) -> F {
        F { dim: 3, n: self.len(), d: self.points.iter().flatten().copied().collect() }
    }

    /// Input `name` of `node` here, `default` when absent.
    fn get(&self, node: &Node, name: &str, default: F) -> R<F> {
        node.input(name, 0).map_or(Ok(default), |v| self.eval(v))
    }

    fn operands(&self, node: &Node, name: &str, count: usize) -> R<Vec<F>> {
        (0..count).map(|i| node.input(name, i).map_or(Ok(F::scalar(0.0)), |v| self.eval(v))).collect()
    }

    /// A texture's Vector input: the given field, or the position.
    fn texture_vector(&self, node: &Node) -> R<F> {
        Ok(match node.input("Vector", 0) {
            Some(v) => self.eval(v)?.as_vector().into_owned(),
            None => self.position(),
        })
    }

    fn outputs(&self, node: &Rc<Node>) -> R<Vec<(String, F)>> {
        let key = Rc::as_ptr(node) as usize;
        if let Some(done) = self.memo.borrow().get(&key) {
            return Ok(done.clone());
        }
        let result = self.compute(node)?;
        self.memo.borrow_mut().insert(key, result.clone());
        Ok(result)
    }

    fn compute(&self, node: &Node) -> R<Vec<(String, F)>> {
        let one = |f: F| Ok(vec![(String::new(), f)]);
        let scalar = |name: &str, d: f32| self.get(node, name, F::scalar(d));
        match node.kind.as_str() {
            "ContextualMath" | "ShaderNodeMath" => one(math(
                &node.attr_text("operation").unwrap_or_else(|| "ADD".into()),
                &self.operands(node, "Value", 3)?,
            )?),
            "ShaderNodeVectorMath" => {
                let op = node.attr_text("operation").unwrap_or_else(|| "ADD".into());
                let mut x = self.operands(node, "Vector", 3)?;
                if op == "SCALE" {
                    x[1] = scalar("Scale", 1.0)?;
                }
                one(vector_math(&op, &x)?)
            }
            "ShaderNodeClamp" => {
                let (value, low, high) = (scalar("Value", 0.0)?, scalar("Min", 0.0)?, scalar("Max", 1.0)?);
                let range = node.attr_text("clamp_type").as_deref() == Some("RANGE");
                one(zip3(
                    &value,
                    &low,
                    &high,
                    |v, lo, hi| if range { v.clamp(lo.min(hi), lo.max(hi)) } else { v.max(lo).min(hi) },
                ))
            }
            "ContextualCombineXYZ" | "ShaderNodeCombineXYZ" => {
                let parts: Vec<F> = ["X", "Y", "Z"].iter().map(|n| scalar(n, 0.0)).collect::<R<_>>()?;
                let n = parts.iter().map(|p| p.n).max().unwrap_or(1);
                let mut d = Vec::with_capacity(3 * n);
                for i in 0..n {
                    d.extend(parts.iter().map(|p| p.at(i, 0)));
                }
                one(F { dim: 3, n, d })
            }
            "ShaderNodeSeparateXYZ" => {
                let v = scalar("Vector", 0.0)?.as_vector().into_owned();
                Ok(["x", "y", "z"]
                    .iter()
                    .enumerate()
                    .map(|(k, n)| (n.to_string(), F { dim: 1, n: v.n, d: (0..v.n).map(|i| v.at(i, k)).collect() }))
                    .collect())
            }
            "ContextualMapRange" | "ShaderNodeMapRange" => one(self.map_range(node)?),
            "ShaderNodeVectorRotate" => {
                if node.attr_text("rotation_type").as_deref() != Some("EULER_XYZ") {
                    return unsupported("ShaderNodeVectorRotate rotation_type");
                }
                let get = |n: &str| self.get(node, n, F::vector([0.0; 3]));
                one(vector_rotate_euler(
                    &get("Vector")?,
                    &get("Center")?,
                    &get("Rotation")?,
                    node.flag("invert", false),
                ))
            }
            "GeometryNodeInputNamedAttribute" => {
                let name = node
                    .input("Name", 0)
                    .and_then(as_text)
                    .ok_or_else(|| Error::Type("a named attribute is named by text".into()))?;
                match self.attrs.iter().find(|a| a.name == name) {
                    None => Ok(vec![("attribute".to_string(), F::scalar(0.0)), ("exists".to_string(), F::scalar(0.0))]),
                    Some(a) if a.domain != self.domain && (self.mesh.is_none() || !(a.width == 1 || a.width == 3)) => {
                        unsupported(format!(
                            "GeometryNodeInputNamedAttribute of a {} attribute in the {} domain",
                            a.domain, self.domain
                        ))
                    }
                    Some(a) if a.width == 1 || a.width == 3 => {
                        let d: Vec<f32> = match &a.values {
                            Values::Float(v) => v.clone(),
                            Values::Int(v) => v.iter().map(|x| *x as f32).collect(),
                            Values::Bool(v) => v.iter().map(|x| *x as u8 as f32).collect(),
                        };
                        let mut read = F { dim: a.width, n: d.len() / a.width, d };
                        if let (Some(m), true) = (self.mesh, a.domain != self.domain) {
                            read = super::mesh::adapt_domain(m, &a.domain, self.domain, &read, &a.data_type)?;
                        }
                        let read = match node.attr_text("data_type") {
                            Some(t) => convert(&read, &t.to_uppercase())?,
                            None => read,
                        };
                        Ok(vec![("attribute".to_string(), read), ("exists".to_string(), F::scalar(1.0))])
                    }
                    Some(_) => unsupported("GeometryNodeInputNamedAttribute of this attribute"),
                }
            }
            "ShaderNodeTexNoise" | "ShaderNodeTexWhiteNoise" => self.noise(node),
            "ShaderNodeTexGradient" => self.gradient(node),
            "ShaderNodeTexVoronoi" => self.voronoi(node),
            "ContextualMixRGB" | "ShaderNodeMix" => {
                let blend = node.attr_text("blend_type").unwrap_or_else(|| "MIX".into());
                let data_type = node.attr_text("data_type").unwrap_or_else(|| "RGBA".into());
                if blend != "MIX" || !matches!(data_type.as_str(), "FLOAT" | "VECTOR" | "RGBA") {
                    return unsupported(format!("{} {blend} {data_type}", node.kind));
                }
                let (shape, colour) = if data_type == "FLOAT" {
                    (F::scalar as fn(f32) -> F, 0.0)
                } else {
                    (F::splat as fn(f32) -> F, if data_type == "RGBA" { 0.5 } else { 0.0 })
                };
                let get = |n: &str, d: f32| self.get(node, n, shape(d));
                let (factor, a, b) = (self.get(node, "Factor", F::scalar(0.5))?, get("A", colour)?, get("B", colour)?);
                let (clamp_factor, clamp_result) = (node.flag("clamp_factor", true), node.flag("clamp_result", false));
                let mixed = zip3(&factor, &a, &b, |f, a, b| {
                    let f = if clamp_factor { f.clamp(0.0, 1.0) } else { f };
                    let r = a * (1.0 - f) + b * f;
                    if clamp_result {
                        r.clamp(0.0, 1.0)
                    } else {
                        r
                    }
                });
                Ok(vec![("result".to_string(), mixed.clone()), (String::new(), mixed)])
            }
            "FunctionNodeRandomValue" => one(self.random(node)?),
            "FunctionNodeAlignEulerToVector" => {
                let axis = match node.attr_text("axis").as_deref() {
                    Some("X") | None => 0,
                    Some("Y") => 1,
                    Some("Z") => 2,
                    Some(other) => return unsupported(format!("FunctionNodeAlignEulerToVector axis {other}")),
                };
                let pivot = match node.attr_text("pivot_axis").as_deref() {
                    Some("X") => Some(0),
                    Some("Y") => Some(1),
                    Some("Z") => Some(2),
                    Some("AUTO") | None => None,
                    Some(other) => return unsupported(format!("FunctionNodeAlignEulerToVector pivot {other}")),
                };
                let rotation = self.get(node, "Rotation", F::vector([0.0; 3]))?.as_vector().into_owned();
                let factor = scalar("Factor", 1.0)?;
                let vector = self.get(node, "Vector", F::vector([0.0; 3]))?.as_vector().into_owned();
                let n = rotation.n.max(factor.n).max(vector.n);
                let d = (0..n)
                    .flat_map(|i| {
                        super::points::align_euler_to_vector(
                            [0, 1, 2].map(|k| rotation.at(i, k)),
                            factor.at(i, 0),
                            [0, 1, 2].map(|k| vector.at(i, k)),
                            axis,
                            pivot,
                        )
                    })
                    .collect();
                Ok(vec![("rotation".to_string(), F { dim: 3, n, d })])
            }
            "GeometryNodeSampleCurve" => self.sample_curve(node),
            "ContextualValue" => match node.attr("value") {
                Some(v) => one(self.eval(v)?),
                None => type_error("a constant node without its value"),
            },
            "ShaderNodeFloatCurve" => {
                let table = super::float_curve::Table::new(&super::float_curve::mapping(node)?)?;
                let (factor, value) = (scalar("Factor", 1.0)?, scalar("Value", 0.0)?);
                let n = factor.n.max(value.n);
                let d = (0..n)
                    .map(|i| {
                        let (fac, x) = (factor.at(i, 0), value.at(i, 0));
                        let y = table.eval(x);
                        if fac != 1.0 {
                            (1.0 - fac) * x + fac * y
                        } else {
                            y
                        }
                    })
                    .collect();
                one(F { dim: 1, n, d })
            }
            "GeometryNodeSplineParameter" | "GeometryNodeInputNormal" | "GeometryNodeInputTangent" => {
                let read = |name: &str, width: usize| -> R<F> {
                    match self.attrs.iter().find(|a| a.name == name).map(|a| (&a.values, a.width)) {
                        Some((Values::Float(v), w)) if w == width => {
                            Ok(F { dim: width, n: v.len() / width, d: v.clone() })
                        }
                        _ => unsupported(format!("{} outside a curve", node.kind)),
                    }
                };
                if node.kind == "GeometryNodeInputTangent" {
                    Ok(vec![("tangent".to_string(), read("__tangent", 3)?)])
                } else if node.kind == "GeometryNodeInputNormal" {
                    match self.mesh {
                        Some(m) => Ok(vec![("normal".to_string(), super::mesh::normals(m, self.domain)?)]),
                        None => Ok(vec![("normal".to_string(), read("__normal", 3)?)]),
                    }
                } else {
                    Ok(vec![
                        ("factor".to_string(), read("__spline_factor", 1)?),
                        ("length".to_string(), read("__spline_length", 1)?),
                        ("index".to_string(), read("__spline_index", 1)?),
                    ])
                }
            }
            "GeometryNodeInputIndex" => {
                one(F { dim: 1, n: self.len(), d: (0..self.len()).map(|i| i as f32).collect() })
            }
            "GeometryNodeFieldOnDomain" => {
                let (Some(m), Some(value)) = (self.mesh, node.input("Value", 0)) else {
                    return unsupported("GeometryNodeFieldOnDomain outside a mesh");
                };
                let source = node.attr_text("domain").unwrap_or_else(|| "POINT".into()).to_uppercase();
                let data_type = node.attr_text("data_type").unwrap_or_else(|| "FLOAT".into()).to_uppercase();
                let on = evaluate_on_mesh(self.eval, value, m, &source)?;
                let on = convert(&on, &data_type)?;
                one(if source == self.domain {
                    on
                } else {
                    super::mesh::adapt_domain(m, &source, self.domain, &on, &data_type)?
                })
            }
            "GeometryNodeInputMeshEdgeVertices" => {
                let Some(m) = self.mesh else { return unsupported("GeometryNodeInputMeshEdgeVertices outside a mesh") };
                let at = |side: usize| -> Vec<usize> { m.edges.iter().map(|e| e[side]).collect() };
                let index =
                    |side: usize| F { dim: 1, n: m.edges.len(), d: at(side).iter().map(|v| *v as f32).collect() };
                let position = |side: usize| F {
                    dim: 3,
                    n: m.edges.len(),
                    d: at(side).iter().flat_map(|v| m.positions[*v].map(|x| x as f32)).collect(),
                };
                let edge = |f: F| {
                    if self.domain == "EDGE" {
                        Ok(f)
                    } else {
                        super::mesh::adapt_domain(m, "EDGE", self.domain, &f, "FLOAT")
                    }
                };
                Ok(vec![
                    ("vertex_index_1".to_string(), edge(index(0))?),
                    ("vertex_index_2".to_string(), edge(index(1))?),
                    ("position_1".to_string(), edge(position(0))?),
                    ("position_2".to_string(), edge(position(1))?),
                ])
            }
            "GeometryNodeSampleIndex" => {
                let source = self.eval.mesh(node, "Geometry")?;
                let domain = node.attr_text("domain").unwrap_or_else(|| "POINT".into()).to_uppercase();
                let data_type = node.attr_text("data_type").unwrap_or_else(|| "FLOAT".into()).to_uppercase();
                let value = match node.input("Value", 0) {
                    Some(v) => convert(&evaluate_on_mesh(self.eval, v, &source.mesh, &domain)?, &data_type)?,
                    None => F::scalar(0.0),
                };
                let index = scalar("Index", 0.0)?;
                let size = super::mesh::domain_size(&source.mesh, &domain) as i64;
                let clamp = node.flag("clamp", false);
                let n = index.n.max(self.len());
                let mut d = Vec::with_capacity(n * value.dim);
                for i in 0..n {
                    let at = index.at(i, 0) as i64;
                    let at = if clamp { at.clamp(0, (size - 1).max(0)) } else { at };
                    let valid = (0..size).contains(&at);
                    d.extend((0..value.dim).map(|k| if valid { value.at(at as usize, k) } else { 0.0 }));
                }
                Ok(vec![("value".to_string(), F { dim: value.dim, n, d })])
            }
            "GeometryNodeSampleNearest" => {
                let source = self.eval.mesh(node, "Geometry")?;
                let m = &source.mesh;
                let domain = node.attr_text("domain").unwrap_or_else(|| "POINT".into()).to_uppercase();
                let at = self.get(node, "Sample Position", self.position())?;
                let at = at.as_vector();
                let n = self.len().max(at.n);
                let samples: Vec<[f32; 3]> = (0..n).map(|i| [at.at(i, 0), at.at(i, 1), at.at(i, 2)]).collect();
                let positions: Vec<[f32; 3]> = m.positions.iter().map(|p| p.map(|x| x as f32)).collect();
                let nearest = |distances: &mut dyn Iterator<Item = f32>| {
                    let mut best = (f32::INFINITY, 0usize);
                    for (j, d) in distances.enumerate() {
                        if d < best.0 {
                            best = (d, j);
                        }
                    }
                    best.1 as f32
                };
                let squared = |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| (a[k] - b[k]) * (a[k] - b[k])).sum::<f32>();
                let d: Vec<f32> = match domain.as_str() {
                    "POINT" => {
                        samples.iter().map(|p| nearest(&mut positions.iter().map(|v| squared(*v, *p)))).collect()
                    }
                    "EDGE" => samples
                        .iter()
                        .map(|p| {
                            nearest(&mut m.edges.iter().map(|[a, b]| {
                                let (l1, l2) = (positions[*a], positions[*b]);
                                let u = [0, 1, 2].map(|k| l2[k] - l1[k]);
                                let h = [0, 1, 2].map(|k| p[k] - l1[k]);
                                let lambda = (u[0] * h[0] + u[1] * h[1] + u[2] * h[2])
                                    / (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                                let on = if lambda <= 0.0 {
                                    l1
                                } else if lambda >= 1.0 {
                                    l2
                                } else {
                                    [0, 1, 2].map(|k| l1[k] + u[k] * lambda)
                                };
                                squared(on, *p)
                            }))
                        })
                        .collect(),
                    "FACE" => {
                        let q: Vec<[f64; 3]> = samples.iter().map(|p| p.map(f64::from)).collect();
                        let hit =
                            crate::indexed::sample::nearest_surface(&m.positions, &m.face_sizes, &m.corner_verts, &q)
                                .map_err(Error::Unsupported)?;
                        hit.faces.iter().map(|f| *f as f32).collect()
                    }
                    other => return unsupported(format!("GeometryNodeSampleNearest on the {other} domain")),
                };
                Ok(vec![("index".to_string(), F { dim: 1, n: d.len(), d })])
            }
            "GeometryNodeInputShortestEdgePaths" => {
                let Some(m) = self.mesh else {
                    return unsupported("GeometryNodeInputShortestEdgePaths outside a mesh");
                };
                if self.domain != "POINT" {
                    return unsupported("GeometryNodeInputShortestEdgePaths outside the point domain");
                }
                let n = m.positions.len();
                let ends = match node.input("End Vertex", 0) {
                    Some(v) => evaluate_on_mesh(self.eval, v, m, "POINT")?.component(0),
                    None => vec![0.0; n],
                };
                let cost = match node.input("Edge Cost", 0) {
                    Some(v) => evaluate_on_mesh(self.eval, v, m, "EDGE")?.component(0),
                    None => vec![1.0; m.edges.len()],
                };
                let mut around = vec![vec![]; n];
                for (i, [a, b]) in m.edges.iter().enumerate() {
                    around[*a].push((*b, i));
                    around[*b].push((*a, i));
                }
                let (mut next, mut total) = (vec![-1i64; n], vec![f32::INFINITY; n]);
                let mut queue = std::collections::BinaryHeap::new();
                let ordered = |c: f32, v: usize| std::cmp::Reverse((c.to_bits(), v));
                for v in 0..n {
                    if as_bool(ends[v]) {
                        total[v] = 0.0;
                        queue.push(ordered(0.0, v));
                    }
                }
                while let Some(std::cmp::Reverse((bits, v))) = queue.pop() {
                    let here = f32::from_bits(bits);
                    if here > total[v] {
                        continue;
                    }
                    for (w, e) in &around[v] {
                        let via = here + cost[*e];
                        if via < total[*w] {
                            total[*w] = via;
                            next[*w] = v as i64;
                            queue.push(ordered(via, *w));
                        }
                    }
                }
                let total: Vec<f32> = total.iter().map(|c| if c.is_finite() { *c } else { 0.0 }).collect();
                Ok(vec![
                    ("next_vertex_index".to_string(), F { dim: 1, n, d: next.iter().map(|i| *i as f32).collect() }),
                    ("total_cost".to_string(), F { dim: 1, n, d: total }),
                ])
            }
            "GeometryNodeProximity" => {
                let target = self.eval.mesh(node, "Geometry")?;
                let element = node.attr_text("target_element").unwrap_or_else(|| "FACES".into());
                let at = self.get(node, "Sample Position", self.position())?;
                let at = at.as_vector();
                let samples: Vec<[f32; 3]> = (0..self.len()).map(|i| [at.at(i, 0), at.at(i, 1), at.at(i, 2)]).collect();
                let hits = super::mesh::nearest(&target.mesh, &element, &samples)?;
                Ok(vec![
                    ("position".to_string(), F { dim: 3, n: hits.len(), d: hits.iter().flat_map(|h| h.0).collect() }),
                    ("distance".to_string(), F { dim: 1, n: hits.len(), d: hits.iter().map(|h| h.1).collect() }),
                    ("is_valid".to_string(), F::scalar(1.0)),
                ])
            }
            "GeometryNodeSampleNearestSurface" => {
                let target = self.eval.mesh(node, "Mesh")?;
                let at = self.get(node, "Sample Position", self.position())?;
                let at = at.as_vector();
                let samples: Vec<[f32; 3]> = (0..self.len()).map(|i| [at.at(i, 0), at.at(i, 1), at.at(i, 2)]).collect();
                let on_target: Vec<[f32; 3]> = target.mesh.positions.iter().map(|p| p.map(|x| x as f32)).collect();
                let value = match node.input("Value", 0) {
                    Some(v) => evaluate_on_mesh(self.eval, v, &target.mesh, "POINT")?,
                    None => F::scalar(0.0),
                };
                let dim = value.dim;
                let flat: Vec<f32> = (0..on_target.len())
                    .flat_map(|i| (0..dim).map(move |k| (i, k)))
                    .map(|(i, k)| value.at(i, k))
                    .collect();
                let mut sampled = super::mesh::sample_surface(&target.mesh, &flat, dim, &samples)?;
                if node.attr_text("data_type").as_deref() == Some("INT") {
                    sampled.iter_mut().for_each(|x| *x = (*x + 0.5).floor());
                }
                Ok(vec![
                    ("value".to_string(), F { dim, n: samples.len(), d: sampled }),
                    ("is_valid".to_string(), F::scalar(1.0)),
                ])
            }
            "GeometryNodeSwitch" => {
                let (s, f, t) = (scalar("Switch", 0.0)?, scalar("False", 0.0)?, scalar("True", 0.0)?);
                let (dim, n) = (f.dim.max(t.dim), [s.n, f.n, t.n].into_iter().max().unwrap_or(1));
                let (f, t) = if dim == 3 { (f.as_vector().into_owned(), t.as_vector().into_owned()) } else { (f, t) };
                let mut d = Vec::with_capacity(n * dim);
                for i in 0..n {
                    d.extend((0..dim).map(|k| if as_bool(s.at(i, 0)) { t.at(i, k) } else { f.at(i, k) }));
                }
                one(F { dim, n, d })
            }
            "GeometryNodeInputPosition" => one(self.position()),
            "GeometryNodeImageTexture" => {
                if node.attr_text("extension").as_deref() != Some("CLIP")
                    || node.attr_text("interpolation").as_deref().is_some_and(|i| i != "Linear")
                {
                    return unsupported("GeometryNodeImageTexture beyond linear interpolation with the CLIP extension");
                }
                let (Some(image), Some(vector)) = (node.input("Image", 0), node.input("Vector", 0)) else {
                    return unsupported("GeometryNodeImageTexture without an image and a vector");
                };
                let In::Value(Const::Image(image)) = image else {
                    return type_error("GeometryNodeImageTexture: Image is not an image");
                };
                let uv = self.eval(vector)?.as_vector().into_owned();
                let alpha = alpha_clipped(image, &(0..uv.n).map(|i| [uv.at(i, 0), uv.at(i, 1)]).collect::<Vec<_>>());
                Ok(vec![("alpha".to_string(), F { dim: 1, n: uv.n, d: alpha })])
            }
            "operator" => {
                let op = node.attr_text("op").unwrap_or_default();
                let (a, b) = (scalar("a", 0.0)?, scalar("b", 0.0)?);
                one(match op.as_str() {
                    "Add" => zip(&a, &b, |x, y| x + y),
                    "Sub" => zip(&a, &b, |x, y| x - y),
                    "Mul" => zip(&a, &b, |x, y| x * y),
                    "Div" => zip(&a, &b, safe_div),
                    "Pow" => zip(&a, &b, safe_pow),
                    "Mod" => zip(&a, &b, |x, y| if y == 0.0 { 0.0 } else { x % y }),
                    "Lt" => zip(&a, &b, |x, y| (x < y) as i32 as f32),
                    "Le" => zip(&a, &b, |x, y| (x <= y) as i32 as f32),
                    "Gt" => zip(&a, &b, |x, y| (x > y) as i32 as f32),
                    "Ge" => zip(&a, &b, |x, y| (x >= y) as i32 as f32),
                    other => return unsupported(format!("field operator {other}")),
                })
            }
            "astype" => {
                let x = scalar("value", 0.0)?;
                match node.attr_text("dtype").as_deref() {
                    Some("float") | Some("vector") | Some("color") | None => one(x),
                    Some("bool") => one(map1(&x, |v| as_bool(v) as i32 as f32)),
                    Some("int") => one(map1(&x, f32::trunc)),
                    Some("color") => one(x.as_vector().into_owned()),
                    Some(other) => unsupported(format!("field astype {other}")),
                }
            }
            other => unsupported(other.to_string()),
        }
    }

    fn map_range(&self, node: &Node) -> R<F> {
        let get = |n: &str, d: f32| self.get(node, n, F::scalar(d));
        let (value, from_min, from_max, to_min, to_max, steps) = (
            get("Value", 0.0)?,
            get("From Min", 0.0)?,
            get("From Max", 1.0)?,
            get("To Min", 0.0)?,
            get("To Max", 1.0)?,
            get("Steps", 4.0)?,
        );
        let kind = node.attr_text("interpolation_type").unwrap_or_else(|| "LINEAR".into());
        let clamp = node.flag("clamp", true);
        let all = [&value, &from_min, &from_max, &to_min, &to_max, &steps];
        let dim = if all.iter().any(|f| f.dim == 3) { 3 } else { 1 };
        let n = all.iter().map(|f| f.n).max().unwrap_or(1);
        let lift = |f: &F| if dim == 3 { f.as_vector().into_owned() } else { f.clone() };
        let (value, from_min, from_max, to_min, to_max, steps) =
            (lift(&value), lift(&from_min), lift(&from_max), lift(&to_min), lift(&to_max), lift(&steps));
        let mut d = Vec::with_capacity(n * dim);
        for i in 0..n {
            for k in 0..dim {
                let (v, fl, fh, tl, th, st) = (
                    value.at(i, k),
                    from_min.at(i, k),
                    from_max.at(i, k),
                    to_min.at(i, k),
                    to_max.at(i, k),
                    steps.at(i, k),
                );
                let factor = safe_div(v - fl, fh - fl);
                let clamp_range = |r: f32| if tl > th { r.clamp(th, tl) } else { r.clamp(tl, th) };
                d.push(match kind.as_str() {
                    "LINEAR" => {
                        let r = tl + factor * (th - tl);
                        if clamp {
                            clamp_range(r)
                        } else {
                            r
                        }
                    }
                    "STEPPED" => {
                        let f = safe_div((factor * (st + 1.0)).floor(), st);
                        let r = tl + f * (th - tl);
                        if clamp {
                            clamp_range(r)
                        } else {
                            r
                        }
                    }
                    "SMOOTHSTEP" => {
                        let f = factor.clamp(0.0, 1.0);
                        tl + (3.0 - 2.0 * f) * (f * f) * (th - tl)
                    }
                    "SMOOTHERSTEP" => {
                        let f = factor.clamp(0.0, 1.0);
                        tl + f * f * f * (f * (f * 6.0 - 15.0) + 10.0) * (th - tl)
                    }
                    other => return unsupported(format!("ShaderNodeMapRange interpolation_type {other}")),
                });
            }
        }
        Ok(F { dim, n, d })
    }

    fn noise(&self, node: &Node) -> R<Vec<(String, F)>> {
        let dim = node
            .attr_text("noise_dimensions")
            .unwrap_or_else(|| "3D".into())
            .trim_end_matches('D')
            .parse::<usize>()
            .map_err(|_| Error::Value("noise_dimensions".into()))?;
        let get = |n: &str, d: f32| self.get(node, n, F::scalar(d));
        let vector = self.texture_vector(node)?;
        let w = get("W", 0.0)?;
        let (scale, detail, roughness, lacunarity, offset, gain, distortion) = (
            get("Scale", 5.0)?,
            get("Detail", 2.0)?,
            get("Roughness", 0.5)?,
            get("Lacunarity", 2.0)?,
            get("Offset", 0.0)?,
            get("Gain", 1.0)?,
            get("Distortion", 0.0)?,
        );
        let white = node.kind == "ShaderNodeTexWhiteNoise";
        let n = [vector.n, w.n, scale.n, detail.n, roughness.n, lacunarity.n, offset.n, gain.n, distortion.n]
            .into_iter()
            .max()
            .unwrap_or(1);
        let kind = node.attr_text("noise_type").unwrap_or_else(|| "FBM".into());
        let normalize = node.flag("normalize", true);
        let (mut fac, mut color) = (Vec::with_capacity(n), Vec::with_capacity(3 * n));
        for i in 0..n {
            let p = match dim {
                1 => [w.at(i, 0), 0.0, 0.0, 0.0],
                4 => [vector.at(i, 0), vector.at(i, 1), vector.at(i, 2), w.at(i, 0)],
                _ => [vector.at(i, 0), vector.at(i, 1), vector.at(i, 2), 0.0],
            };
            let (f, col) = if white {
                noise::white_noise(dim, p)
            } else {
                let noise = noise::Noise {
                    dim,
                    kind: kind.clone(),
                    normalize,
                    scale: scale.at(i, 0),
                    detail: detail.at(i, 0),
                    roughness: roughness.at(i, 0),
                    lacunarity: lacunarity.at(i, 0),
                    offset: offset.at(i, 0),
                    gain: gain.at(i, 0),
                    distortion: distortion.at(i, 0),
                };
                noise.eval(p).map_err(|m| Error::Unsupported(format!("ShaderNodeTexNoise {m}")))?
            };
            fac.push(f);
            color.extend(col);
        }
        let names = if white { ["value", "color"] } else { ["fac", "color"] };
        Ok(vec![
            (names[0].to_string(), F { dim: 1, n, d: fac.clone() }),
            (names[1].to_string(), F { dim: 3, n, d: color }),
            ("Factor".to_string(), F { dim: 1, n, d: fac }),
        ])
    }

    fn voronoi(&self, node: &Node) -> R<Vec<(String, F)>> {
        let dim = node
            .attr_text("voronoi_dimensions")
            .unwrap_or_else(|| "3D".into())
            .trim_end_matches('D')
            .parse::<usize>()
            .map_err(|_| Error::Value("voronoi_dimensions".into()))?;
        let get = |n: &str, d: f32| self.get(node, n, F::scalar(d));
        let vector = self.texture_vector(node)?;
        let w = get("W", 0.0)?;
        let (scale, detail, roughness, lacunarity, randomness, exponent, smoothness) = (
            get("Scale", 5.0)?,
            get("Detail", 0.0)?,
            get("Roughness", 0.5)?,
            get("Lacunarity", 2.0)?,
            get("Randomness", 1.0)?,
            get("Exponent", 0.5)?,
            get("Smoothness", 1.0)?,
        );
        let n = [vector.n, w.n, scale.n, detail.n, roughness.n, lacunarity.n, randomness.n, exponent.n, smoothness.n]
            .into_iter()
            .max()
            .unwrap_or(1);
        let feature = node.attr_text("feature").unwrap_or_else(|| "F1".into());
        let metric = node.attr_text("distance").unwrap_or_else(|| "EUCLIDEAN".into());
        let normalize = node.flag("normalize", false);
        let (mut distance, mut color, mut position, mut w_out) =
            (Vec::with_capacity(n), Vec::with_capacity(3 * n), Vec::with_capacity(3 * n), Vec::with_capacity(n));
        for i in 0..n {
            let cell = voronoi::Voronoi {
                dim,
                feature: feature.clone(),
                metric: metric.clone(),
                normalize,
                scale: scale.at(i, 0),
                detail: detail.at(i, 0),
                roughness: roughness.at(i, 0),
                lacunarity: lacunarity.at(i, 0),
                randomness: randomness.at(i, 0).clamp(0.0, 1.0),
                exponent: exponent.at(i, 0),
                smoothness: smoothness.at(i, 0),
            };
            let s = cell
                .eval([vector.at(i, 0), vector.at(i, 1), vector.at(i, 2)], w.at(i, 0))
                .map_err(|m| Error::Unsupported(format!("ShaderNodeTexVoronoi {m}")))?;
            distance.push(s.distance);
            color.extend(s.color);
            position.extend(if dim == 1 { [0.0; 3] } else { [s.position[0], s.position[1], s.position[2]] });
            w_out.push(if dim == 1 { s.position[0] } else { s.position[3] });
        }
        let outputs = vec![
            ("distance".to_string(), F { dim: 1, n, d: distance.clone() }),
            ("color".to_string(), F { dim: 3, n, d: color }),
            ("position".to_string(), F { dim: 3, n, d: position }),
            ("w".to_string(), F { dim: 1, n, d: w_out }),
            ("radius".to_string(), F { dim: 1, n, d: distance }),
        ];
        // A radius feature answers its radius first
        Ok(if feature == "N_SPHERE_RADIUS" { outputs.into_iter().rev().collect() } else { outputs })
    }

    fn gradient(&self, node: &Node) -> R<Vec<(String, F)>> {
        let vector = self.texture_vector(node)?;
        let kind = node.attr_text("gradient_type").unwrap_or_else(|| "LINEAR".into());
        if !["LINEAR", "QUADRATIC", "EASING", "DIAGONAL", "RADIAL", "SPHERICAL", "QUADRATIC_SPHERE"]
            .contains(&kind.as_str())
        {
            return unsupported(format!("ShaderNodeTexGradient {kind}"));
        }
        let fac: Vec<f32> = (0..vector.n)
            .map(|i| {
                let (x, y, z) = (vector.at(i, 0), vector.at(i, 1), vector.at(i, 2));
                let r = match kind.as_str() {
                    "QUADRATIC" => x.max(0.0) * x.max(0.0),
                    "EASING" => {
                        let t = x.clamp(0.0, 1.0);
                        3.0 * t * t - 2.0 * t * t * t
                    }
                    "DIAGONAL" => (x + y) / 2.0,
                    "RADIAL" => y.atan2(x) / std::f32::consts::TAU + 0.5,
                    "SPHERICAL" => (1.0 - (x * x + y * y + z * z).sqrt()).max(0.0),
                    "QUADRATIC_SPHERE" => (1.0 - (x * x + y * y + z * z).sqrt()).max(0.0).powi(2),
                    _ => x,
                };
                r.clamp(0.0, 1.0)
            })
            .collect();
        let color = fac.iter().flat_map(|f| [*f; 3]).collect();
        Ok(vec![
            ("fac".to_string(), F { dim: 1, n: vector.n, d: fac.clone() }),
            ("color".to_string(), F { dim: 3, n: vector.n, d: color }),
            ("Factor".to_string(), F { dim: 1, n: vector.n, d: fac }),
        ])
    }

    fn random(&self, node: &Node) -> R<F> {
        let kind = node.attr_text("data_type").unwrap_or_default();
        let get = |n: &str, d: f32| self.get(node, n, F::scalar(d));
        let (min, max, seed, probability) =
            (get("Min", 0.0)?, get("Max", 1.0)?, get("Seed", 0.0)?, get("Probability", 0.5)?);
        let n = self.len();
        // an unlinked ID reads the `id` attribute when the elements carry one, else the element index, as Blender's implicit field does
        let ids: Vec<u32> = match node.input("ID", 0) {
            Some(v @ (In::Node(_) | In::Output(..))) => {
                let f = self.eval(v)?;
                (0..n).map(|i| f.at(i, 0) as i32 as u32).collect()
            }
            _ => match self.attrs.iter().find(|a| a.name == "id" && a.domain == self.domain) {
                Some(Attribute { values: Values::Int(v), .. }) => v.iter().map(|x| *x as u32).collect(),
                _ => (0..n as u32).collect(),
            },
        };
        let hash = |i: usize, extra: &[u32]| noise::hash(&[&[seed.at(i, 0) as i32 as u32, ids[i]], extra].concat());
        let unit = |i: usize, extra: &[u32]| noise::uint_to_float_01(hash(i, extra));
        if kind.contains("BOOLEAN") {
            let d = (0..n)
                .map(|i| {
                    f32::from(u8::from(
                        noise::uint_to_float_01(noise::hash(&[ids[i], seed.at(i, 0) as i32 as u32]))
                            <= probability.at(i, 0),
                    ))
                })
                .collect();
            return Ok(F { dim: 1, n, d });
        }
        if kind.contains("INT") {
            let d = (0..n)
                .map(|i| {
                    let (a, b) = (min.at(i, 0) as i32, max.at(i, 0) as i32);
                    let (lo, hi) = (a.min(b), a.max(b));
                    let h = noise::hash(&[ids[i], seed.at(i, 0) as i32 as u32]);
                    let range = (hi as u32).wrapping_sub(lo as u32).wrapping_add(1);
                    (lo as u32).wrapping_add(if range == 0 { h } else { h % range }) as i32 as f32
                })
                .collect();
            return Ok(F { dim: 1, n, d });
        }
        let (dim, (min, max)) = if min.dim == 3 || max.dim == 3 || kind.contains("VECTOR") {
            (3, (min.as_vector().into_owned(), max.as_vector().into_owned()))
        } else {
            (1, (min, max))
        };
        let d = (0..n)
            .flat_map(|i| (0..dim).map(move |k| (i, k)))
            .map(|(i, k)| {
                let value = if dim == 3 { unit(i, &[k as u32]) } else { unit(i, &[]) };
                value * (max.at(i, k) - min.at(i, k)) + min.at(i, k)
            })
            .collect();
        Ok(F { dim, n, d })
    }

    fn sample_curve(&self, node: &Node) -> R<Vec<(String, F)>> {
        let curves = self.eval.curves(node, "Curves")?;
        let by_factor = node.attr_text("mode").is_none_or(|m| m == "FACTOR");
        let all_curves = node.flag("use_all_curves", false);
        let get = |name: &str| self.get(node, name, F::scalar(0.0));
        let (lengths, indices) = (get(if by_factor { "Factor" } else { "Length" })?, get("Curve Index")?);
        let n = self.len().max(lengths.n).max(indices.n);
        let samples: Vec<f32> = (0..n).map(|i| lengths.at(i, 0)).collect();
        let curve_indices: Vec<i32> = (0..n).map(|i| indices.at(i, 0) as i32).collect();
        let sampled = super::points::sample_curve(&curves, &samples, &curve_indices, by_factor, all_curves)?;
        let part = |k: usize| F { dim: 3, n, d: sampled.iter().flat_map(|s| s.frame[k]).collect() };
        let value = match node.input("Value", 0) {
            None => F::scalar(0.0),
            Some(_) if curves.nurbs.iter().any(|x| *x) => {
                return unsupported("GeometryNodeSampleCurve Value on a NURBS spline")
            }
            Some(v) => {
                let context = super::points::curve_context(&curves);
                let at = curves.evaluated();
                let field = evaluate_on(self.eval, v, &at.pos, &context, "POINT")?;
                let d = sampled
                    .iter()
                    .flat_map(|s| {
                        let (a, b, t) = s.between.unwrap_or((0, 0, 0.0));
                        (0..field.dim).map(move |k| (a, b, t, k))
                    })
                    .map(|(a, b, t, k)| field.at(a, k) * (1.0 - t) + field.at(b, k) * t)
                    .collect();
                F { dim: field.dim, n, d }
            }
        };
        Ok(vec![
            ("position".to_string(), part(0)),
            ("tangent".to_string(), part(1)),
            ("normal".to_string(), part(2)),
            ("value".to_string(), value),
        ])
    }
}

/// A plain value as a field: a number, or a vector of three (or four) components.
pub fn constant(v: &In) -> R<F> {
    match v {
        In::Value(c) => match c {
            Const::Bool(b) => Ok(F::scalar(*b as i32 as f32)),
            Const::Int(i) => Ok(F::scalar(*i as f32)),
            Const::Float(x) => Ok(F::scalar(*x as f32)),
            Const::Vector(items) if (3..=4).contains(&items.len()) => {
                Ok(F::vector([items[0] as f32, items[1] as f32, items[2] as f32]))
            }
            Const::Vector(items) => type_error(format!("a vector input has three components, not {}", items.len())),
            Const::None => type_error("a field input is a number or a vector, not NoneType"),
            _ => type_error("a field input is a number or a vector"),
        },
        _ => type_error("a field input is a number or a vector"),
    }
}

/// A number read by a boolean socket: Blender's implicit conversion, `> 0` for a float or an integer
/// (`blenkernel/intern/type_conversions.cc`, `float_to_bool`, `int_to_bool`).
pub fn as_bool(x: f32) -> bool {
    x > 0.0
}

/// Blender's implicit conversion of a field to the type of an attribute: a vector is a float by the mean of its components,
/// an integer by that mean truncated, a boolean by being not all zero; a float is a boolean by being positive.
pub fn convert(f: &F, data_type: &str) -> R<F> {
    let mean = |i: usize| (f.at(i, 0) + f.at(i, 1) + f.at(i, 2)) / 3.0;
    let scalar = |g: &dyn Fn(usize) -> f32| F { dim: 1, n: f.n, d: (0..f.n).map(g).collect() };
    Ok(match (data_type, f.dim) {
        ("FLOAT", 1) | ("FLOAT_VECTOR", 3) => f.clone(),
        ("FLOAT", _) => scalar(&mean),
        ("INT", 1) => scalar(&|i| f.at(i, 0).trunc()),
        ("INT", _) => scalar(&|i| mean(i).trunc()),
        ("BOOLEAN", 1) => scalar(&|i| as_bool(f.at(i, 0)) as u8 as f32),
        ("BOOLEAN", _) => scalar(&|i| (0..3).any(|k| f.at(i, k) != 0.0) as u8 as f32),
        ("FLOAT_VECTOR", _) => f.as_vector().into_owned(),
        (other, _) => return unsupported(format!("a field of {other}")),
    })
}

/// The selection field `v` (all when absent) as `n` flags.
pub fn selection(v: Option<&In>, c: &Ctx, n: usize) -> R<Vec<bool>> {
    match v {
        None => Ok(vec![true; n]),
        Some(v) => Ok(c.eval(v)?.component(0).iter().cycle().take(n).map(|x| as_bool(*x)).collect()),
    }
}

/// The field `v` at `points` of a geometry carrying no attributes.
pub fn evaluate_at(eval: &Eval, v: &In, points: &[[f32; 3]]) -> R<F> {
    evaluate_on(eval, v, points, &[], "POINT")
}

/// The field `v` on `domain` of `mesh`, one value per element.
pub fn evaluate_on_mesh(eval: &Eval, v: &In, mesh: &IndexedMesh, domain: &str) -> R<F> {
    let points = super::mesh::domain_points(mesh, domain)?;
    let f = Ctx::new(eval, &points, &mesh.attributes, domain).on_mesh(mesh).eval(v)?;
    Ok(if f.n == 1 && !points.is_empty() {
        F { n: points.len(), d: f.d.iter().cycle().take(f.dim * points.len()).copied().collect(), dim: f.dim }
    } else {
        f
    })
}

/// The field `v` at `points`, the elements of `domain` of a geometry carrying `attrs`, one value per element.
pub fn evaluate_on(eval: &Eval, v: &In, points: &[[f32; 3]], attrs: &[Attribute], domain: &str) -> R<F> {
    let f = Ctx::new(eval, points, attrs, domain).eval(v)?;
    Ok(if f.n == 1 && !points.is_empty() {
        F { n: points.len(), d: f.d.iter().cycle().take(f.dim * points.len()).copied().collect(), dim: f.dim }
    } else {
        f
    })
}

/// Blender's image texture with linear interpolation and the CLIP extension: the alpha at each `uv`.
fn alpha_clipped(image: &super::Image, uv: &[[f32; 2]]) -> Vec<f32> {
    let (w, h) = (image.width, image.height);
    let at = |i: i64, j: i64| {
        if i < 0 || j < 0 || i >= w as i64 || j >= h as i64 {
            0.0
        } else {
            image.pixels[(j as usize * w + i as usize) * 4 + 3]
        }
    };
    uv.iter()
        .map(|&[u, v]| {
            let (s, t) = (u * w as f32 - 0.5, v * h as f32 - 0.5);
            let (i, j) = (s.floor(), t.floor());
            let (fs, ft) = (s - i, t - j);
            let (i, j) = (i as i64, j as i64);
            at(i, j) * (1.0 - fs) * (1.0 - ft)
                + at(i + 1, j) * fs * (1.0 - ft)
                + at(i, j + 1) * (1.0 - fs) * ft
                + at(i + 1, j + 1) * fs * ft
        })
        .collect()
}

fn map1(x: &F, g: impl Fn(f32) -> f32) -> F {
    F { dim: x.dim, n: x.n, d: x.d.iter().map(|v| g(*v)).collect() }
}

fn zip(a: &F, b: &F, g: impl Fn(f32, f32) -> f32) -> F {
    let (dim, n) = (a.dim.max(b.dim), a.n.max(b.n));
    let (a, b) = if dim == 3 { (a.as_vector(), b.as_vector()) } else { (Cow::Borrowed(a), Cow::Borrowed(b)) };
    if a.n == n && b.n == n {
        return F { dim, n, d: a.d.iter().zip(&b.d).map(|(&x, &y)| g(x, y)).collect() };
    }
    let mut d = Vec::with_capacity(n * dim);
    for i in 0..n {
        for k in 0..dim {
            d.push(g(a.at(i, k), b.at(i, k)));
        }
    }
    F { dim, n, d }
}

fn zip3(a: &F, b: &F, c: &F, g: impl Fn(f32, f32, f32) -> f32) -> F {
    let (dim, n) = (a.dim.max(b.dim).max(c.dim), a.n.max(b.n).max(c.n));
    let (a, b, c) = if dim == 3 {
        (a.as_vector(), b.as_vector(), c.as_vector())
    } else {
        (Cow::Borrowed(a), Cow::Borrowed(b), Cow::Borrowed(c))
    };
    let mut d = Vec::with_capacity(n * dim);
    for i in 0..n {
        for k in 0..dim {
            d.push(g(a.at(i, k), b.at(i, k), c.at(i, k)));
        }
    }
    F { dim, n, d }
}

fn safe_div(a: f32, b: f32) -> f32 {
    if b != 0.0 {
        a / b
    } else {
        0.0
    }
}

fn safe_pow(a: f32, b: f32) -> f32 {
    if a < 0.0 && b != b.trunc() {
        0.0
    } else {
        a.powf(b)
    }
}

fn smooth_min(a: f32, b: f32, c: f32) -> f32 {
    if c != 0.0 {
        let h = (c - (a - b).abs()).max(0.0) / c;
        a.min(b) - h * h * h * c * (1.0 / 6.0)
    } else {
        a.min(b)
    }
}

fn fract(x: f32) -> f32 {
    x - x.floor()
}

/// One `ShaderNodeMath` operation, Blender's definition (`BLI_math_base_safe.h`).
fn math(op: &str, x: &[F]) -> R<F> {
    let one = |g: fn(f32) -> f32| Ok(map1(&x[0], g));
    let two = |g: fn(f32, f32) -> f32| Ok(zip(&x[0], &x[1], g));
    match op {
        "ADD" => two(|a, b| a + b),
        "SUBTRACT" => two(|a, b| a - b),
        "MULTIPLY" => two(|a, b| a * b),
        "DIVIDE" => two(safe_div),
        "MULTIPLY_ADD" => Ok(zip3(&x[0], &x[1], &x[2], |a, b, c| a * b + c)),
        "POWER" => two(safe_pow),
        "LOGARITHM" => two(|a, b| if a > 0.0 && b > 0.0 { safe_div(a.ln(), b.ln()) } else { 0.0 }),
        "SQRT" => one(|a| if a > 0.0 { a.sqrt() } else { 0.0 }),
        "INVERSE_SQRT" => one(|a| if a > 0.0 { 1.0 / a.sqrt() } else { 0.0 }),
        "ABSOLUTE" => one(f32::abs),
        "EXPONENT" => one(f32::exp),
        "MINIMUM" => two(f32::min),
        "MAXIMUM" => two(f32::max),
        "LESS_THAN" => two(|a, b| (a < b) as i32 as f32),
        "GREATER_THAN" => two(|a, b| (a > b) as i32 as f32),
        "SIGN" => one(|a| {
            if a > 0.0 {
                1.0
            } else if a < 0.0 {
                -1.0
            } else {
                0.0
            }
        }),
        "COMPARE" => Ok(zip3(&x[0], &x[1], &x[2], |a, b, e| ((a - b).abs() <= e.max(1e-5)) as i32 as f32)),
        "SMOOTH_MIN" => Ok(zip3(&x[0], &x[1], &x[2], smooth_min)),
        "SMOOTH_MAX" => Ok(zip3(&x[0], &x[1], &x[2], |a, b, c| -smooth_min(-a, -b, c))),
        "ROUND" => one(|a| (a + 0.5).floor()),
        "FLOOR" => one(f32::floor),
        "CEIL" => one(f32::ceil),
        "TRUNC" => one(f32::trunc),
        "FRACT" => one(fract),
        "MODULO" => two(|a, b| if b == 0.0 { 0.0 } else { a % b }),
        "FLOORED_MODULO" => two(|a, b| if b == 0.0 { 0.0 } else { a - (a / b).floor() * b }),
        "WRAP" => Ok(zip3(&x[0], &x[1], &x[2], |v, max, min| {
            let range = max - min;
            if range == 0.0 {
                min
            } else {
                v - range * ((v - min) / range).floor()
            }
        })),
        "SNAP" => two(|a, b| if b == 0.0 { 0.0 } else { (a / b).floor() * b }),
        "PINGPONG" => two(|a, b| if b == 0.0 { 0.0 } else { (fract((a - b) / (b * 2.0)) * b * 2.0 - b).abs() }),
        "SINE" => one(f32::sin),
        "COSINE" => one(f32::cos),
        "TANGENT" => one(f32::tan),
        "ARCSINE" => one(|a| a.clamp(-1.0, 1.0).asin()),
        "ARCCOSINE" => one(|a| a.clamp(-1.0, 1.0).acos()),
        "ARCTANGENT" => one(f32::atan),
        "ARCTAN2" => two(f32::atan2),
        "SINH" => one(f32::sinh),
        "COSH" => one(f32::cosh),
        "TANH" => one(f32::tanh),
        "RADIANS" => one(|a| a / 180.0 * std::f32::consts::PI),
        "DEGREES" => one(|a| (a as f64 * (180.0 / std::f64::consts::PI)) as f32),
        other => unsupported(format!("ShaderNodeMath {other}")),
    }
}

fn dot(a: &F, b: &F) -> F {
    let (a, b) = (a.as_vector(), b.as_vector());
    let n = a.n.max(b.n);
    F {
        dim: 1,
        n,
        d: (0..n)
            .map(|i| {
                let (p, q) = (a.vec3(i), b.vec3(i));
                p[0] * q[0] + p[1] * q[1] + p[2] * q[2]
            })
            .collect(),
    }
}

fn each_vec(a: &F, g: impl Fn([f32; 3]) -> [f32; 3]) -> F {
    let a = a.as_vector();
    let mut d = Vec::with_capacity(3 * a.n);
    for i in 0..a.n {
        d.extend_from_slice(&g(a.vec3(i)));
    }
    F { dim: 3, n: a.n, d }
}

fn each_pair(a: &F, b: &F, g: impl Fn([f32; 3], [f32; 3]) -> [f32; 3]) -> F {
    let (a, b) = (a.as_vector(), b.as_vector());
    let n = a.n.max(b.n);
    let mut d = Vec::with_capacity(3 * n);
    for i in 0..n {
        d.extend_from_slice(&g(a.vec3(i), b.vec3(i)));
    }
    F { dim: 3, n, d }
}

/// One `ShaderNodeVectorMath` operation on the operands (the scale of `SCALE` second).
fn vector_math(op: &str, x: &[F]) -> R<F> {
    fn componentwise(x: &[F], g: impl Fn(f32, f32) -> f32) -> R<F> {
        Ok(each_pair(&x[0], &x[1], |a, b| [g(a[0], b[0]), g(a[1], b[1]), g(a[2], b[2])]))
    }
    match op {
        "ADD" => componentwise(x, |a, b| a + b),
        "SUBTRACT" => componentwise(x, |a, b| a - b),
        "MULTIPLY" => componentwise(x, |a, b| a * b),
        "DIVIDE" => componentwise(x, safe_div),
        "MINIMUM" => componentwise(x, f32::min),
        "MAXIMUM" => componentwise(x, f32::max),
        "MODULO" => componentwise(x, |a, b| if b == 0.0 { 0.0 } else { a % b }),
        "SNAP" => componentwise(x, |a, b| if b == 0.0 { 0.0 } else { (a / b).floor() * b }),
        "MULTIPLY_ADD" => Ok(zip3(&x[0].as_vector(), &x[1].as_vector(), &x[2].as_vector(), |a, b, c| a * b + c)),
        "DOT_PRODUCT" => Ok(dot(&x[0], &x[1])),
        "LENGTH" => Ok(map1(&dot(&x[0], &x[0]), f32::sqrt)),
        "DISTANCE" => {
            let d = each_pair(&x[0], &x[1], |a, b| [a[0] - b[0], a[1] - b[1], a[2] - b[2]]);
            Ok(map1(&dot(&d, &d), f32::sqrt))
        }
        "SCALE" => {
            let s = &x[1];
            let v = x[0].as_vector();
            let n = v.n.max(s.n);
            let mut d = Vec::with_capacity(3 * n);
            for i in 0..n {
                d.extend((0..3).map(|c| v.at(i, c) * s.at(i, 0)));
            }
            Ok(F { dim: 3, n, d })
        }
        "NORMALIZE" => Ok(each_vec(&x[0], |v| {
            let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if d > 1e-35 {
                v.map(|c| c / d)
            } else {
                [0.0; 3]
            }
        })),
        "CROSS_PRODUCT" => Ok(each_pair(&x[0], &x[1], |a, b| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        })),
        "ABSOLUTE" => Ok(each_vec(&x[0], |v| v.map(f32::abs))),
        "FLOOR" => Ok(each_vec(&x[0], |v| v.map(f32::floor))),
        "CEIL" => Ok(each_vec(&x[0], |v| v.map(f32::ceil))),
        "FRACTION" => Ok(each_vec(&x[0], |v| v.map(fract))),
        "SINE" => Ok(each_vec(&x[0], |v| v.map(f32::sin))),
        "COSINE" => Ok(each_vec(&x[0], |v| v.map(f32::cos))),
        "TANGENT" => Ok(each_vec(&x[0], |v| v.map(f32::tan))),
        other => unsupported(format!("ShaderNodeVectorMath {other}")),
    }
}

/// Blender's `eul_to_mat3` (XYZ euler, rows of the column-major matrix as `m[col][row]`).
fn euler_matrix(e: [f32; 3]) -> [[f32; 3]; 3] {
    let (ci, cj, ch) = (e[0].cos(), e[1].cos(), e[2].cos());
    let (si, sj, sh) = (e[0].sin(), e[1].sin(), e[2].sin());
    let (cc, cs, sc, ss) = (ci * ch, ci * sh, si * ch, si * sh);
    [[cj * ch, cj * sh, -sj], [sj * sc - cs, sj * ss + cc, cj * si], [sj * cc + ss, sj * cs - sc, cj * ci]]
}

fn vector_rotate_euler(vector: &F, center: &F, rotation: &F, invert: bool) -> F {
    let n = vector.n.max(center.n).max(rotation.n);
    let (v, c, r) = (vector.as_vector(), center.as_vector(), rotation.as_vector());
    let mut d = Vec::with_capacity(n * 3);
    for i in 0..n {
        let m = euler_matrix([r.at(i, 0), r.at(i, 1), r.at(i, 2)]);
        let p = [v.at(i, 0) - c.at(i, 0), v.at(i, 1) - c.at(i, 1), v.at(i, 2) - c.at(i, 2)];
        for k in 0..3 {
            let row = if invert { [m[k][0], m[k][1], m[k][2]] } else { [m[0][k], m[1][k], m[2][k]] };
            d.push(row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + c.at(i, k));
        }
    }
    F { dim: 3, n, d }
}
