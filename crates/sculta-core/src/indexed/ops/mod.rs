//! Blender's geometry operators under procfunc's names: `ops::mesh::inset` is `pf.ops.mesh.inset`, with its
//! argument names, order and defaults. A caller names an operator by its path (`"mesh.inset"`, [`find`]) and gives its
//! arguments by name; every binding (Python, the interpreter, the C ABI) goes through [`TABLE`], so an operator is
//! written once, here. An option the native operator does not have is refused by name, never approximated.
//!
//! To add one: a kernel on `IndexedMesh` in the parent module, and one `operators!` entry that selects and runs it.

pub mod attr;
pub mod bmesh;
pub mod geo;
pub mod mesh;
pub mod modifier;
pub mod object;
pub mod uv;

use super::{subset, IndexedMesh, Sourced, Unpacked};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

/// The rows of an object's 3x4 world matrix.
pub type Matrix = [[f64; 4]; 3];

pub const IDENTITY: Matrix = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// A mask argument: the chosen elements, or `None` for every element.
pub type Mask = Option<Vec<bool>>;

/// What an operator edits: a mesh object's mesh, its world matrix, the vertex/edge/face select mode and the active
/// face (-1 when there is none).
#[derive(Clone)]
pub struct Object {
    pub mesh: IndexedMesh,
    pub matrix: Matrix,
    pub mode: [bool; 3],
    pub active: i64,
}

/// What an operator answers beside the edited object.
pub enum Returned {
    Nothing,
    /// A face mask.
    Faces(Vec<bool>),
    /// New objects, in order.
    Parts(Vec<IndexedMesh>),
}

/// The elements an edit-mode operator runs on.
pub struct Selected {
    pub domain: &'static str,
    pub mask: Vec<bool>,
    /// Whether the operator runs: a given mask with nothing in it skips it.
    pub any: bool,
}

const DOMAINS: [&str; 3] = ["VERT", "EDGE", "FACE"];

impl Object {
    pub fn new(mesh: IndexedMesh) -> Self {
        Self { mesh, matrix: IDENTITY, mode: [true, false, false], active: -1 }
    }

    /// `kernel` as a modifier or node: its result becomes the mesh, selection and attributes carried.
    pub fn modify(&mut self, kernel: impl FnOnce(&IndexedMesh) -> Result<Sourced, String>) -> Result<(), String> {
        self.mesh = self.carried(kernel)?.mesh;
        Ok(())
    }

    /// `kernel` as an edit-mode operator: [`Object::modify`], then BMesh's write-back.
    pub fn edit(&mut self, kernel: impl FnOnce(&IndexedMesh) -> Result<Sourced, String>) -> Result<(), String> {
        let mut out = self.carried(kernel)?;
        out.new_faces_flat()?;
        out.mesh.edit_mode_written()?;
        self.mesh = out.mesh;
        Ok(())
    }

    fn carried(&self, kernel: impl FnOnce(&IndexedMesh) -> Result<Sourced, String>) -> Result<Sourced, String> {
        let mut out = kernel(&self.mesh)?;
        out.settle_select(&self.mesh);
        out.carry_attributes(&self.mesh)?;
        Ok(out)
    }

    /// procfunc's edit-mode entry: select the one mask given, flushed, or every element, and answer it; `default` is the
    /// domain read when there is no mask. A given mask's domain becomes the select mode.
    pub fn select(&mut self, vertex: Mask, edge: Mask, face: Mask, default: &'static str) -> Result<Selected, String> {
        let masks = [vertex, edge, face];
        let mut given = (0..3).filter(|&d| masks[d].is_some());
        let domain = given.next();
        if given.next().is_some() {
            return Err("Only one of vertex_mask, edge_mask, or face_mask can be provided".into());
        }
        if let Some(d) = domain {
            self.mode = [d == 0, d == 1, d == 2];
        }
        let [vertex, edge, face] = masks.clone();
        self.edit(|mesh| subset::select(mesh, vertex, edge, face))?;
        let chosen = masks.into_iter().flatten().next();
        let any = chosen.as_ref().is_none_or(|mask| mask.contains(&true));
        let domain = domain.map_or(default, |d| DOMAINS[d]);
        Ok(Selected { domain, mask: chosen.unwrap_or_else(|| self.selected(domain)), any })
    }

    /// The selected elements of `domain` (`VERT`, `EDGE` or `FACE`); an absent table selects none.
    pub fn selected(&self, domain: &str) -> Vec<bool> {
        let d = DOMAINS.iter().position(|x| *x == domain).expect("a selection domain");
        let mut table = self.mesh.select[d].clone();
        table.resize([self.mesh.positions.len(), self.mesh.edges.len(), self.mesh.face_sizes.len()][d], false);
        table
    }

    /// Flush the selection up by the select mode, as an operator that calls `EDBM_selectmode_flush` leaves it.
    pub fn flush_selection(&mut self) {
        let [verts, mut edges, mut faces] = DOMAINS.map(|domain| self.selected(domain));
        if self.mode[0] && !edges.is_empty() {
            edges = self.mesh.edges.iter().map(|e| verts[e[0]] && verts[e[1]]).collect();
        }
        if self.mode[0] || self.mode[1] {
            faces = self.mesh.faces().into_iter().map(|range| self.mesh.corner_edges[range].iter().all(|&e| edges[e])).collect();
        }
        self.mesh.select = [verts, edges, faces];
    }

    /// The global vector `value` in the object's own coordinates, as edit mode applies it.
    pub fn local(&self, value: [f64; 3]) -> [f64; 3] {
        let det = |m: &Matrix| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let whole = det(&self.matrix);
        [0, 1, 2].map(|k| {
            let mut column = self.matrix;
            column.iter_mut().zip(value).for_each(|(row, v)| row[k] = v);
            det(&column) / whole
        })
    }

    pub fn has_custom_normals(&self) -> bool {
        self.mesh.attributes.iter().any(|a| a.name == "custom_normal")
    }
}

/// An operator's arguments by name, and the other object it takes.
pub struct Arguments<'a> {
    values: Map<String, Value>,
    packed: &'a Unpacked<'a>,
    other: Option<Object>,
    refused: Vec<&'static str>,
}

impl<'a> Arguments<'a> {
    pub fn new(values: Map<String, Value>, packed: &'a Unpacked<'a>, other: Option<Object>) -> Self {
        Self { values, packed, other, refused: Vec::new() }
    }

    /// Argument `name`, or its default.
    pub fn take<T: DeserializeOwned>(&mut self, name: &'static str, default: impl FnOnce() -> T) -> Result<T, String> {
        self.values.remove(plain(name)).map_or_else(|| Ok(default()), |value| self.packed.take(plain(name), &value))
    }

    /// Argument `name`, which only its default is supported of.
    pub fn only<T: DeserializeOwned + PartialEq>(&mut self, name: &'static str, default: T) -> Result<T, String> {
        let value = self.values.remove(plain(name)).map(|value| self.packed.take::<T>(plain(name), &value));
        if value.is_some_and(|value| value.as_ref() != Ok(&default)) {
            self.refused.push(plain(name));
        }
        Ok(default)
    }

    pub fn other(&mut self) -> Result<Object, String> {
        self.other.take().ok_or_else(|| "the operator takes another object".into())
    }

    /// Refuse what is left: an option no operator of this name has, or one given a value it does not support.
    pub fn finish(self, operator: &str) -> Result<(), String> {
        let unknown = self.values.keys().map(String::as_str);
        let refused: Vec<&str> = self.refused.iter().copied().chain(unknown).collect();
        refuse(operator, &refused.iter().map(|name| (*name, true)).collect::<Vec<_>>())
    }
}

/// An argument name without Rust's raw-identifier prefix (`r#type`).
fn plain(name: &'static str) -> &'static str {
    name.trim_start_matches("r#")
}

/// Refuse the call for every reason that holds.
pub fn refuse(operator: &str, reasons: &[(&str, bool)]) -> Result<(), String> {
    let held: Vec<&str> = reasons.iter().filter(|(_, held)| *held).map(|(name, _)| *name).collect();
    if held.is_empty() {
        Ok(())
    } else {
        Err(format!("unsupported: {operator}: {}", held.join(", ")))
    }
}

/// One operator of a [`Table`].
pub struct Operator {
    pub name: &'static str,
    /// The name of the other object it takes, its first argument.
    pub other: Option<&'static str>,
    /// Its arguments after the object (and the other object) with their defaults, in procfunc's order.
    pub arguments: fn() -> Vec<(&'static str, Value)>,
    pub body: fn(&mut Object, Arguments) -> Result<Returned, String>,
}

impl Operator {
    pub fn name(&self) -> &'static str {
        plain(self.name)
    }

    /// Run on `object`; every position it leaves is single precision, as Blender stores it.
    pub fn run(&self, object: &mut Object, arguments: Arguments) -> Result<Returned, String> {
        let single = |mesh: &mut IndexedMesh| mesh.positions.iter_mut().flatten().for_each(|x| *x = f64::from(*x as f32));
        let mut returned = (self.body)(object, arguments)?;
        single(&mut object.mesh);
        if let Returned::Parts(parts) = &mut returned {
            parts.iter_mut().for_each(single);
        }
        Ok(returned)
    }
}

/// Operators by procfunc's module names.
pub type Table = &'static [(&'static str, &'static [Operator])];

pub const TABLE: Table = &[
    ("attr", attr::OPERATORS),
    ("bmesh", bmesh::OPERATORS),
    ("geo", geo::OPERATORS),
    ("mesh", mesh::OPERATORS),
    ("modifier", modifier::OPERATORS),
    ("object", object::OPERATORS),
    ("uv", uv::OPERATORS),
];

/// The operator at `path` (`"mesh.inset"`) in `table`.
pub fn find(table: Table, path: &str) -> Option<&'static Operator> {
    let (module, name) = path.split_once('.')?;
    table.iter().find(|(m, _)| *m == module)?.1.iter().find(|operator| operator.name() == name)
}

/// Declares operators as procfunc's signatures. `name: type = default` is an argument, `name: type => default` one that
/// only its default is supported of, `&name` the other object. The body runs once every argument is read and supported.
#[macro_export]
macro_rules! operators {
    (@other) => { None };
    (@other $name:ident) => { Some(stringify!($name)) };
    ($($(#[$doc:meta])* fn $name:ident($object:ident $(, &$other:ident)? $(, $argument:ident: $type:ty $(= $default:expr)? $(=> $only:expr)?)* $(,)?) $body:block)*) => {
        $(
            $(#[$doc])*
            #[allow(unused_mut, unused_variables)]
            pub fn $name($object: &mut $crate::indexed::ops::Object, mut arguments: $crate::indexed::ops::Arguments) -> Result<$crate::indexed::ops::Returned, String> {
                $(let mut $other = arguments.other()?;)?
                $(let $argument: $type = arguments$(.take(stringify!($argument), || $default))?$(.only(stringify!($argument), $only))??;)*
                arguments.finish(stringify!($name))?;
                $body
            }
        )*
        pub const OPERATORS: &[$crate::indexed::ops::Operator] = &[$($crate::indexed::ops::Operator {
            name: stringify!($name),
            other: $crate::operators!(@other $($other)?),
            arguments: || vec![$((stringify!($argument).trim_start_matches("r#"), {
                let default: $type = $($default)?$($only)?;
                serde_json::json!(default)
            })),*],
            body: $name,
        }),*];
    };
}
