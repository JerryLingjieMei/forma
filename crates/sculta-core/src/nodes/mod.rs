//! Blender's Geometry Nodes on forma's geometry, ported node by node from Blender 5.2 and compared with its output
//! (`forma_cities/crates/expr/tests/gn_nodes.rs`, `compute/forma_parity`). A graph is procfunc's: a [`Node`] is a
//! `bl_idname` (or one of procfunc's own node kinds: `ContextualMath`, `operator`, `astype`, ...), its inputs by socket
//! name (and index, where a name repeats) and its properties. An input is a constant, a node (its first output) or one
//! named output of a node. Cities hands its graphs here from both of its routes: the interpreter its node records,
//! Python the graphs of `realize_batch` through the C ABI.
//!
//! A geometry node ([`Eval::run`]) runs on concrete geometry; a field node stays a graph until a geometry node evaluates
//! it on its elements, in float32 as Blender's field evaluator does ([`field`]). A node or option not held here is
//! refused by name ([`Error::Unsupported`]), never approximated.

pub mod curves;
pub mod field;
pub mod float_curve;
mod geometry;
pub mod grid;
pub mod mesh;
pub mod noise;
pub mod points;
pub mod volume;
pub mod voronoi;
pub mod wire;

use crate::indexed::ops::Matrix;
use crate::indexed::IndexedMesh;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

pub use curves::{Curves, Kind};
pub use grid::Grid;
pub use mesh::{Instances, Mat};

/// Why a node did not run: a capability this module does not hold, or a graph that is wrong.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    Unsupported(String),
    Type(String),
    Value(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::Type(m) => write!(f, "TypeError: {m}"),
            Error::Value(m) => write!(f, "ValueError: {m}"),
        }
    }
}

pub type R<T> = Result<T, Error>;

pub fn unsupported<T>(what: impl Into<String>) -> R<T> {
    Err(Error::Unsupported(what.into()))
}

pub fn type_error<T>(what: impl Into<String>) -> R<T> {
    Err(Error::Type(what.into()))
}

/// A mesh object's geometry: its mesh, world matrix and material slots (the host's material ids), which a node that
/// edits the mesh carries. The custom properties of the mesh data are not part of it: Blender's geometry set holds none.
#[derive(Clone)]
pub struct Mesh {
    pub mesh: IndexedMesh,
    pub matrix: Matrix,
    pub materials: Vec<i64>,
}

impl Default for Mesh {
    fn default() -> Self {
        Mesh::new(IndexedMesh::default())
    }
}

impl Mesh {
    pub fn new(mesh: IndexedMesh) -> Self {
        Mesh { mesh, matrix: crate::indexed::ops::IDENTITY, materials: vec![] }
    }

    /// A mesh primitive node's mesh: one empty material slot (`-1`), as Blender's primitives ensure one.
    pub fn primitive(mesh: IndexedMesh) -> Self {
        Mesh { materials: vec![-1], ..Mesh::new(mesh) }
    }
}

/// An image a node samples: `width` x `height` RGBA pixels, rows from the bottom.
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<f32>,
}

#[derive(Clone)]
pub enum Geometry {
    Mesh(Rc<Mesh>),
    Curves(Rc<Curves>),
    Instances(Rc<Instances>),
    Grid(Rc<Grid>),
}

#[derive(Clone)]
pub enum Const {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// A vector, colour or other tuple of numbers.
    Vector(Vec<f64>),
    Text(String),
    Geometry(Geometry),
    /// A material, as the host's id.
    Material(i64),
    Image(Rc<Image>),
    List(Vec<Const>),
}

#[derive(Clone)]
pub enum In {
    Value(Const),
    /// A node's first output.
    Node(Rc<Node>),
    /// The output `socket` of a node.
    Output(Rc<Node>, String),
    /// The links of a multi-input socket, in order.
    List(Vec<In>),
}

pub struct Node {
    pub kind: String,
    pub inputs: Vec<(String, usize, In)>,
    pub attrs: Vec<(String, In)>,
}

/// A node's outputs by socket name, in order (the first is the node's value).
pub type Outputs = Vec<(String, In)>;

fn as_text(v: &In) -> Option<String> {
    match v {
        In::Value(Const::Text(s)) => Some(s.clone()),
        _ => None,
    }
}

impl Node {
    pub fn new(kind: &str, inputs: Vec<(&str, In)>, attrs: Vec<(&str, In)>) -> Rc<Node> {
        Rc::new(Node {
            kind: kind.into(),
            inputs: inputs.into_iter().map(|(k, v)| (k.to_string(), 0, v)).collect(),
            attrs: attrs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        })
    }

    /// The input `name` (its `index`-th socket of that name), absent when not given or given as `None`.
    pub fn input(&self, name: &str, index: usize) -> Option<&In> {
        self.inputs
            .iter()
            .find(|(n, i, _)| n == name && *i == index)
            .map(|(_, _, v)| v)
            .filter(|v| !matches!(v, In::Value(Const::None)))
    }

    pub fn attr(&self, name: &str) -> Option<&In> {
        self.attrs.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }

    pub fn attr_text(&self, name: &str) -> Option<String> {
        self.attr(name).and_then(as_text)
    }

    pub fn flag(&self, name: &str, default: bool) -> bool {
        match self.attr(name) {
            Some(In::Value(Const::Bool(b))) => *b,
            Some(In::Value(Const::Int(i))) => *i != 0,
            Some(In::Value(Const::Float(x))) => *x != 0.0,
            _ => default,
        }
    }

    /// A menu of a node: its `socket` input (Blender 5.2) or its `attr` property, lower case with spaces as underscores.
    pub fn menu(&self, socket: &str, attr: &str) -> String {
        self.input(socket, 0)
            .and_then(as_text)
            .or_else(|| self.attr_text(attr))
            .unwrap_or_default()
            .to_lowercase()
            .replace(' ', "_")
    }

    fn required(&self, name: &str) -> R<&In> {
        self.input(name, 0).ok_or_else(|| Error::Type(format!("{} without {name}", self.kind)))
    }
}

/// Whether a value is a constant truth: a socket given a boolean, a number or nothing (`default`).
pub fn truthy(v: Option<&In>, default: bool) -> R<bool> {
    match v {
        None => Ok(default),
        Some(In::Value(Const::Bool(b))) => Ok(*b),
        Some(In::Value(Const::Int(i))) => Ok(*i != 0),
        Some(In::Value(Const::Float(x))) => Ok(*x != 0.0),
        Some(other) => Ok(field::as_bool(field::constant(other)?.at(0, 0))),
    }
}

/// One evaluation of a graph: each geometry node runs once, however many nodes read it.
#[derive(Default)]
pub struct Eval {
    done: RefCell<HashMap<usize, Rc<Outputs>>>,
}

/// Geometry nodes that make geometry from their settings alone, with no geometry input.
pub fn produces(kind: &str) -> bool {
    matches!(
        kind,
        "GeometryNodeCurvePrimitiveCircle"
            | "GeometryNodeCurvePrimitiveLine"
            | "GeometryNodeCurvePrimitiveQuadrilateral"
            | "GeometryNodeCurveStar"
            | "GeometryNodeCurveQuadraticBezier"
            | "GeometryNodeMeshUVSphere"
            | "GeometryNodeMeshLine"
            | "GeometryNodeMeshGrid"
    )
}

/// The geometry nodes [`Eval::run`] holds (a node of another kind is a field node).
pub fn is_geometry_node(kind: &str) -> bool {
    matches!(
        kind,
        "GeometryNodeObjectInfo"
            | "GeometryNodeRealizeInstances"
            | "GeometryNodeJoinGeometry"
            | "GeometryNodeSetPosition"
            | "GeometryNodeTransform"
    ) || geometry::holds(kind)
        || points::holds(kind)
        || mesh::holds(kind)
        || grid::holds(kind)
        || (kind == "GeometryNodeSwitch")
}

impl Eval {
    /// The outputs of geometry node `node`, run once per evaluation.
    pub fn run(&self, node: &Rc<Node>) -> R<Rc<Outputs>> {
        let key = Rc::as_ptr(node) as usize;
        if let Some(done) = self.done.borrow().get(&key) {
            return Ok(done.clone());
        }
        let outputs = Rc::new(self.dispatch(node).map_err(|e| match e {
            Error::Unsupported(m) if !m.starts_with(&node.kind) => Error::Unsupported(format!("{}: {m}", node.kind)),
            other => other,
        })?);
        self.done.borrow_mut().insert(key, outputs.clone());
        Ok(outputs)
    }

    /// The value `v` stands for once its geometry nodes have run: a constant, or a field (a field node or a geometry node's
    /// field output).
    pub fn resolve(&self, v: &In) -> R<In> {
        match v {
            In::Node(n)
                if is_geometry_node(&n.kind) && !(n.kind == "GeometryNodeSwitch" && !self.switches_geometry(n)?) =>
            {
                Ok(self.run(n)?[0].1.clone())
            }
            In::Output(n, socket) if is_geometry_node(&n.kind) => {
                let outputs = self.run(n)?;
                outputs
                    .iter()
                    .find(|(s, _)| s == socket)
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| Error::Value(format!("{} has no output {socket}", n.kind)))
            }
            other => Ok(other.clone()),
        }
    }

    fn switches_geometry(&self, n: &Node) -> R<bool> {
        for side in ["False", "True"] {
            if let Some(v) = n.input(side, 0) {
                if matches!(self.resolve(v)?, In::Value(Const::Geometry(_))) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The geometry input `name` of `node`.
    pub fn geometry(&self, node: &Node, name: &str) -> R<Geometry> {
        match self.resolve(node.required(name)?)? {
            In::Value(Const::Geometry(g)) => Ok(g),
            _ => type_error(format!("{}: {name} is not geometry", node.kind)),
        }
    }

    /// Every geometry of the (multi-input) socket `name`, in order.
    pub fn geometries(&self, node: &Node, name: &str) -> R<Vec<Geometry>> {
        let items = match node.required(name)? {
            In::List(items) => items.clone(),
            one => vec![one.clone()],
        };
        items
            .iter()
            .map(|v| match self.resolve(v)? {
                In::Value(Const::Geometry(g)) => Ok(g),
                _ => type_error(format!("{}: {name} holds something not geometry", node.kind)),
            })
            .collect()
    }

    pub fn mesh(&self, node: &Node, name: &str) -> R<Rc<Mesh>> {
        match self.geometry(node, name)? {
            Geometry::Mesh(m) => Ok(m),
            _ => type_error(format!("{}: {name} is not a mesh", node.kind)),
        }
    }

    pub fn curves(&self, node: &Node, name: &str) -> R<Rc<Curves>> {
        match self.geometry(node, name)? {
            Geometry::Curves(c) => Ok(c),
            _ => type_error(format!("{}: {name} is not a curve", node.kind)),
        }
    }

    /// A constant input: a number (or a field of constants, evaluated once), or `default` when absent.
    pub fn number(&self, node: &Node, name: &str, default: f64) -> R<f64> {
        match node.input(name, 0) {
            None => Ok(default),
            Some(v) => Ok(field::evaluate_at(self, v, &[[0.0; 3]])?.component(0)[0] as f64),
        }
    }

    /// A constant vector input, or `default` when absent.
    pub fn vector(&self, node: &Node, name: &str, default: [f32; 3]) -> R<[f32; 3]> {
        match node.input(name, 0) {
            None => Ok(default),
            Some(v) => self.constant_vector(v),
        }
    }

    pub fn constant_vector(&self, v: &In) -> R<[f32; 3]> {
        let f = field::evaluate_at(self, v, &[[0.0; 3]])?;
        Ok([f.component(0)[0], f.component(1)[0], f.component(2)[0]])
    }

    fn dispatch(&self, node: &Rc<Node>) -> R<Outputs> {
        let one = |g: Geometry| Ok(vec![("geometry".to_string(), In::Value(Const::Geometry(g)))]);
        match node.kind.as_str() {
            "GeometryNodeObjectInfo" => {
                // Original space: the object's own coordinates; Relative: carried by its matrix (the modifier's object stands at the origin)
                let object = match self.resolve(node.required("Object")?)? {
                    In::Value(Const::Geometry(Geometry::Mesh(m))) if m.matrix != crate::indexed::ops::IDENTITY => {
                        let relative = node.attr_text("transform_space").as_deref() == Some("RELATIVE");
                        let mesh = if relative { mesh::baked(&m) } else { m.mesh.clone() };
                        In::Value(Const::Geometry(Geometry::Mesh(Rc::new(Mesh {
                            mesh,
                            matrix: crate::indexed::ops::IDENTITY,
                            materials: m.materials.clone(),
                        }))))
                    }
                    other => other,
                };
                let vector = |x: f64| In::Value(Const::Vector(vec![x; 3]));
                Ok(vec![
                    ("geometry".into(), object),
                    ("transform".into(), In::Value(Const::None)),
                    ("location".into(), vector(0.0)),
                    ("rotation".into(), vector(0.0)),
                    ("scale".into(), vector(1.0)),
                ])
            }
            "GeometryNodeRealizeInstances" => one(mesh::realize_geometry(&self.geometry(node, "Geometry")?)?),
            "GeometryNodeSwitch" => {
                let chosen =
                    field::as_bool(field::evaluate_at(self, node.required("Switch")?, &[[0.0; 3]])?.component(0)[0]);
                Ok(vec![("output".into(), self.resolve(node.required(if chosen { "True" } else { "False" })?)?)])
            }
            "GeometryNodeJoinGeometry" => {
                let parts: Vec<Rc<Mesh>> = self
                    .geometries(node, "Geometry")?
                    .into_iter()
                    .map(|g| match g {
                        Geometry::Mesh(m) => Ok(m),
                        _ => unsupported("GeometryNodeJoinGeometry of geometry other than meshes"),
                    })
                    .collect::<R<_>>()?;
                one(Geometry::Mesh(Rc::new(mesh::joined(&parts)?)))
            }
            "GeometryNodeSetPosition" => match self.geometry(node, "Geometry")? {
                Geometry::Mesh(source) => {
                    let mut out = (*source).clone();
                    let points: Vec<[f32; 3]> = out.mesh.positions.iter().map(|p| p.map(|x| x as f32)).collect();
                    let c = field::Ctx::new(self, &points, &out.mesh.attributes, "POINT").on_mesh(&out.mesh);
                    let chosen = field::selection(node.input("Selection", 0), &c, points.len())?;
                    let position =
                        node.input("Position", 0).map(|v| c.eval(v)).transpose()?.map(|f| f.as_vector().into_owned());
                    let offset =
                        node.input("Offset", 0).map(|v| c.eval(v)).transpose()?.map(|f| f.as_vector().into_owned());
                    drop(c);
                    for (i, p) in out.mesh.positions.iter_mut().enumerate() {
                        if !chosen[i] {
                            continue;
                        }
                        for k in 0..3 {
                            let mut x = position.as_ref().map_or(points[i][k], |f| f.at(i, k));
                            if let Some(o) = &offset {
                                x += o.at(i, k);
                            }
                            p[k] = x as f64;
                        }
                    }
                    one(Geometry::Mesh(Rc::new(out)))
                }
                Geometry::Curves(c) => one(Geometry::Curves(Rc::new(points::set_curve_position(self, node, &c)?))),
                _ => unsupported("GeometryNodeSetPosition of instances or a grid"),
            },
            "GeometryNodeTransform" => {
                if node.input("Mode", 0).and_then(as_text).is_some_and(|m| m != "Components") {
                    return unsupported("GeometryNodeTransform mode");
                }
                let m = mesh::loc_rot_scale(
                    self.vector(node, "Translation", [0.0; 3])?,
                    self.vector(node, "Rotation", [0.0; 3])?,
                    self.vector(node, "Scale", [1.0; 3])?,
                );
                match self.geometry(node, "Geometry")? {
                    Geometry::Curves(source) => {
                        let mut moved = (*source).clone();
                        moved.pos.iter_mut().for_each(|p| *p = mesh::transform_point(&m, *p));
                        one(Geometry::Curves(Rc::new(moved)))
                    }
                    Geometry::Mesh(source) => {
                        let mut moved = (*source).clone();
                        mesh::transform_mesh(&mut moved.mesh, &m);
                        one(Geometry::Mesh(Rc::new(moved)))
                    }
                    _ => unsupported("GeometryNodeTransform of instances or a grid"),
                }
            }
            _ => geometry::run(self, node),
        }
    }
}

/// The field or constant `v` as a constant: what a socket given a plain value holds.
pub fn constant_of(v: &In) -> Option<&Const> {
    match v {
        In::Value(c) => Some(c),
        _ => None,
    }
}
