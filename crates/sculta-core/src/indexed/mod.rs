//! Mesh operations on Blender-layout indexed meshes (explicit edge and corner tables): compact
//! double-precision kernels with the meaning of Blender's operators and their own element order. Every
//! result element carries weighted sources in the input (`Sourced`): one with weight 1 for a copy,
//! several for an interpolated element, none for one made from nothing. `apply` carries every
//! mesh attribute through them, so each result is a whole mesh.

use crate::math::Vec3;
use serde::{de, de::DeserializeOwned, Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::ops::Range;

pub mod bevel;
pub mod bmesh;
pub mod chain;
pub mod components;
pub mod cube_uv;
pub mod cut;
pub mod decimate;
pub mod heap;
pub mod hull;
pub mod merge;
pub mod normals;
pub mod offset;
pub mod poke;
pub mod quads;
pub mod sample;
pub mod smooth;
pub mod spin;
pub mod subset;
pub mod transform;

/// The weighted input elements one result element comes from.
pub type Row = smallvec::SmallVec<[(usize, f64); 4]>;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexedMesh {
    pub positions: Vec<[f64; 3]>,
    pub edges: Vec<[usize; 2]>,
    pub face_sizes: Vec<usize>,
    pub corner_verts: Vec<usize>,
    pub corner_edges: Vec<usize>,
    /// The selected vertices, edges and faces (Blender's `.select_vert`, `.select_edge`,
    /// `.select_poly`); an empty table selects none.
    #[serde(default)]
    pub select: [Vec<bool>; 3],
    /// Every other Blender attribute, carried through each operation by its result's sources.
    #[serde(default)]
    pub attributes: Vec<Attribute>,
}

/// A Blender mesh attribute: its name, domain (`POINT`, `EDGE`, `FACE` or `CORNER`), Blender data
/// type (kept for the caller, which writes it back) and `width` values per element.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Attribute {
    pub name: String,
    pub domain: String,
    pub data_type: String,
    pub width: usize,
    pub values: Values,
}

/// An attribute's values, element-major: floats interpolate in single precision, integers round
/// half to even after a double-precision sum, booleans are true when any weighted source is.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Values {
    Float(Vec<f32>),
    Int(Vec<i32>),
    Bool(Vec<bool>),
}

impl Attribute {
    /// This attribute's name, domain, type and width with no values.
    fn clone_meta(&self) -> Attribute {
        Attribute { name: self.name.clone(), domain: self.domain.clone(), data_type: self.data_type.clone(), width: self.width, values: Values::Bool(Vec::new()) }
    }

    /// A new attribute of zeros over `count` elements.
    fn zeros(name: String, domain: String, data_type: String, width: usize, count: usize) -> Attribute {
        let n = count * width;
        let values = match data_type.as_str() {
            "BOOLEAN" => Values::Bool(vec![false; n]),
            "INT" | "INT8" | "INT16_2D" | "INT32_2D" => Values::Int(vec![0; n]),
            _ => Values::Float(vec![0.0; n]),
        };
        Attribute { name, domain, data_type, width, values }
    }
}

impl Values {
    fn len(&self) -> usize {
        match self {
            Values::Float(v) => v.len(),
            Values::Int(v) => v.len(),
            Values::Bool(v) => v.len(),
        }
    }

    fn any_set(&self) -> bool {
        match self {
            Values::Float(v) => v.iter().any(|&x| x != 0.0),
            Values::Int(v) => v.iter().any(|&x| x != 0),
            Values::Bool(v) => v.iter().any(|&x| x),
        }
    }
}

/// The layers BMesh writes back after an edit-mode operator only when an element needs them.
const EDIT_MODE_OPTIONAL: [&str; 7] = ["material_index", "sharp_face", "sharp_edge", "uv_seam", ".hide_vert", ".hide_edge", ".hide_poly"];

/// Compressed rows of `(source, weight)`: row `i` is `sources[offsets[i]..offsets[i + 1]]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Weights {
    pub offsets: Vec<usize>,
    pub sources: Vec<usize>,
    pub weights: Vec<f64>,
}

impl Default for Weights {
    fn default() -> Self {
        Self { offsets: vec![0], sources: Vec::new(), weights: Vec::new() }
    }
}

impl Weights {
    /// Append `other`'s row `i` as this one's next row.
    fn push_row_of(&mut self, other: &Weights, i: usize) {
        let range = other.offsets[i]..other.offsets[i + 1];
        self.sources.extend_from_slice(&other.sources[range.clone()]);
        self.weights.extend_from_slice(&other.weights[range]);
        self.offsets.push(self.sources.len());
    }

    fn push(&mut self, row: &[(usize, f64)]) {
        for &(source, weight) in row {
            self.sources.push(source);
            self.weights.push(weight);
        }
        self.offsets.push(self.sources.len());
    }

    /// `attribute` (one row of values per source element) through these rows; a row without
    /// sources takes zeros.
    fn gather(&self, attribute: &Attribute) -> Attribute {
        let width = attribute.width;
        let rows = self.offsets.len() - 1;
        let values = match &attribute.values {
            Values::Float(v) => Values::Float(
                (0..rows)
                    .flat_map(|i| (0..width).map(move |k| self.entries(i).map(|(s, w)| v[s * width + k] * w as f32).reduce(|a, b| a + b).unwrap_or(0.0)))
                    .collect(),
            ),
            Values::Int(v) => Values::Int(
                (0..rows)
                    .flat_map(|i| (0..width).map(move |k| self.entries(i).map(|(s, w)| v[s * width + k] as f64 * (w as f32) as f64).sum::<f64>().round_ties_even() as i32))
                    .collect(),
            ),
            Values::Bool(v) => Values::Bool((0..rows).flat_map(|i| (0..width).map(move |k| self.entries(i).any(|(s, w)| v[s * width + k] && w as f32 > 0.0))).collect()),
        };
        Attribute { values, ..attribute.clone_meta() }
    }

    fn row(&self, i: usize) -> Row {
        self.entries(i).collect()
    }

    pub fn entries(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.offsets[i]..self.offsets[i + 1];
        self.sources[range.clone()].iter().copied().zip(self.weights[range].iter().copied())
    }

    /// These rows restated over `inner`'s sources: each source becomes its own row scaled by its
    /// weight, repeated sources summed.
    fn over(&self, inner: &Weights) -> Weights {
        let mut out = Weights::default();
        let mut row: Vec<(usize, f64)> = Vec::new();
        for i in 0..self.offsets.len() - 1 {
            let (start, end) = (self.offsets[i], self.offsets[i + 1]);
            if end - start == 1 {
                let (s, w) = (self.sources[start], self.weights[start]);
                if inner.offsets[s + 1] - inner.offsets[s] == 1 {
                    let at = inner.offsets[s];
                    out.sources.push(inner.sources[at]);
                    out.weights.push(w * inner.weights[at]);
                    out.offsets.push(out.sources.len());
                    continue;
                }
            }
            row.clear();
            row.extend(self.entries(i).flat_map(|(s, w)| inner.entries(s).map(move |(t, u)| (t, w * u))));
            row.sort_unstable_by_key(|r| r.0);
            row.dedup_by(|later, kept| later.0 == kept.0 && {
                kept.1 += later.1;
                true
            });
            out.push(&row);
        }
        out
    }
}

/// A result mesh with the sources of every element; edges are unique per vertex pair.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Sourced {
    pub mesh: IndexedMesh,
    pub vertex: Weights,
    pub edge: Weights,
    pub face: Weights,
    pub corner: Weights,
    /// Per vertex, the `(other vertex, edge)` pairs of its edges to higher vertices.
    #[serde(skip)]
    edge_ids: Vec<smallvec::SmallVec<[(usize, usize); 4]>>,
    /// The vertices, edges and faces the operation leaves selected where its Blender operator
    /// chooses them; `apply` carries the input's selection through the rows of a domain left `None`.
    #[serde(skip)]
    pub select: [Option<Vec<bool>>; 3],
    /// Boolean edge attributes (name, result edge) the operation forces to false where `apply` carries
    /// them in.
    #[serde(skip)]
    pub cleared: Vec<(&'static str, usize)>,
    /// Attributes (name, values over the result) the operation computes itself, replacing what
    /// `apply` would carry in.
    #[serde(skip)]
    pub replaced: Vec<(String, Values)>,
}

impl Sourced {
    /// `mesh` with every element its own source.
    pub fn identity(mesh: &IndexedMesh) -> Self {
        let rows = |n: usize| Weights { offsets: (0..=n).collect(), sources: (0..n).collect(), weights: vec![1.0; n] };
        let ((vertex, edge), (face, corner)) = rayon::join(
            || rayon::join(|| rows(mesh.positions.len()), || rows(mesh.edges.len())),
            || rayon::join(|| rows(mesh.face_sizes.len()), || rows(mesh.corner_verts.len())),
        );
        let (edge_ids, copy) = rayon::join(
            || edge_index(mesh),
            || IndexedMesh {
                positions: mesh.positions.clone(),
                edges: mesh.edges.clone(),
                face_sizes: mesh.face_sizes.clone(),
                corner_verts: mesh.corner_verts.clone(),
                corner_edges: mesh.corner_edges.clone(),
                select: mesh.select.clone(),
                attributes: Vec::new(),
            },
        );
        Sourced { vertex, edge, face, corner, edge_ids, mesh: copy, select: Default::default(), cleared: Vec::new(), replaced: Vec::new() }
    }

    /// This result of an operation on `inner.mesh`, its sources restated as `inner`'s sources.
    pub fn over(self, inner: &Sourced) -> Sourced {
        let (vertex, edge, face, corner) = if self.corner.offsets.len() < PARALLEL_ROWS {
            (self.vertex.over(&inner.vertex), self.edge.over(&inner.edge), self.face.over(&inner.face), self.corner.over(&inner.corner))
        } else {
            std::thread::scope(|scope| {
                let vertex = scope.spawn(|| self.vertex.over(&inner.vertex));
                let edge = scope.spawn(|| self.edge.over(&inner.edge));
                let face = scope.spawn(|| self.face.over(&inner.face));
                let corner = self.corner.over(&inner.corner);
                (vertex.join().unwrap(), edge.join().unwrap(), face.join().unwrap(), corner)
            })
        };
        Sourced { vertex, edge, face, corner, ..self }
    }

    /// The input's `flags` of `domain` (0 vertices, 1 edges, 2 faces) carried to this result: an
    /// element is selected when any of its weighted sources is.
    pub fn carried(&self, domain: usize, flags: &[bool]) -> Vec<bool> {
        let rows = [&self.vertex, &self.edge, &self.face][domain];
        (0..rows.offsets.len() - 1).map(|i| rows.entries(i).any(|(s, w)| w > 0.0 && flags.get(s) == Some(&true))).collect()
    }

    /// Select `faces` with their vertices and edges, and nothing else (`BM_face_select_set` after
    /// deselecting all).
    pub fn select_faces(&mut self, faces: Vec<bool>) {
        let mut verts = vec![false; self.mesh.positions.len()];
        let mut edges = vec![false; self.mesh.edges.len()];
        for range in self.mesh.faces().into_iter().enumerate().filter(|&(f, _)| faces[f]).map(|(_, r)| r) {
            for c in range {
                verts[self.mesh.corner_verts[c]] = true;
                edges[self.mesh.corner_edges[c]] = true;
            }
        }
        self.select = [Some(verts), Some(edges), Some(faces)];
    }

    /// Carry `input`'s selection, then also select `faces` with their vertices and edges
    /// (`EDBM_op_call_and_selectf` extending the selection).
    pub fn carry_and_select_faces(&mut self, input: &IndexedMesh, faces: &[bool]) {
        let mut select = [0, 1, 2].map(|domain| self.carried(domain, &input.select[domain]));
        for range in self.mesh.faces().into_iter().enumerate().filter(|&(f, _)| faces[f]).map(|(_, r)| r) {
            for c in range {
                select[0][self.mesh.corner_verts[c]] = true;
                select[1][self.mesh.corner_edges[c]] = true;
            }
        }
        for (f, &chosen) in faces.iter().enumerate() {
            select[2][f] |= chosen;
        }
        self.select = select.map(Some);
    }

    /// Every attribute of `input` carried to this result through the rows of its domain.
    fn carry_attributes(&mut self, input: &IndexedMesh) -> Result<(), String> {
        use rayon::prelude::*;
        self.mesh.attributes = input
            .attributes
            .par_iter()
            .map(|a| match a.domain.as_str() {
                "POINT" => Ok(self.vertex.gather(a)),
                "EDGE" => Ok(self.edge.gather(a)),
                "FACE" => Ok(self.face.gather(a)),
                "CORNER" => Ok(self.corner.gather(a)),
                other => Err(format!("attribute {} has domain {other}", a.name)),
            })
            .collect::<Result<_, _>>()?;
        for (name, values) in std::mem::take(&mut self.replaced) {
            if let Some(a) = self.mesh.attributes.iter_mut().find(|a| a.name == name) {
                a.values = values;
            }
        }
        for &(name, e) in &self.cleared {
            if let Some(Attribute { values: Values::Bool(v), domain, .. }) = self.mesh.attributes.iter_mut().find(|a| a.name == name) {
                if domain == "EDGE" {
                    v[e] = false;
                }
            }
        }
        Ok(())
    }

    /// BMesh's flat default for edit-mode operators: a face made from no source face is written
    /// with `sharp_face`, the layer added when the input had none.
    pub fn new_faces_flat(&mut self) -> Result<(), String> {
        let rows = &self.face;
        let fresh: Vec<bool> = (0..rows.offsets.len() - 1).map(|f| rows.offsets[f] == rows.offsets[f + 1]).collect();
        if fresh.iter().any(|&b| b) {
            let a = self.mesh.attribute("sharp_face".into(), "FACE".into(), "BOOLEAN".into(), 1)?;
            if let Values::Bool(v) = &mut a.values {
                v.iter_mut().zip(&fresh).filter(|(_, &f)| f).for_each(|(x, _)| *x = true);
            }
        }
        Ok(())
    }

    /// Settle `mesh.select`: what the operation chose, else `input`'s selection carried.
    fn settle_select(&mut self, input: &IndexedMesh) {
        for domain in 0..3 {
            let chosen = self.select[domain].take();
            self.mesh.select[domain] = chosen.unwrap_or_else(|| self.carried(domain, &input.select[domain]));
        }
    }

    /// Every vertex and edge of `mesh`, copied in order, and no face.
    pub fn start(mesh: &IndexedMesh) -> Self {
        let mut out = Self::default();
        for v in 0..mesh.positions.len() {
            out.vertex(mesh.p(v), &[(v, 1.0)]);
        }
        for (e, &[a, b]) in mesh.edges.iter().enumerate() {
            out.edge(a, b, &[(e, 1.0)]);
        }
        out
    }

    pub fn vertex(&mut self, p: Vec3, row: &[(usize, f64)]) -> usize {
        self.mesh.positions.push(p.to_array());
        self.vertex.push(row);
        self.mesh.positions.len() - 1
    }

    /// The edge between `a` and `b`, created with sources `row` when it does not exist yet.
    pub fn edge(&mut self, a: usize, b: usize, row: &[(usize, f64)]) -> usize {
        let (low, high) = (a.min(b), a.max(b));
        if self.edge_ids.len() <= low {
            self.edge_ids.resize(low + 1, Default::default());
        }
        if let Some(&(_, e)) = self.edge_ids[low].iter().find(|&&(v, _)| v == high) {
            return e;
        }
        self.edge_ids[low].push((high, self.mesh.edges.len()));
        self.mesh.edges.push([a, b]);
        self.edge.push(row);
        self.mesh.edges.len() - 1
    }

    /// A face from sources `face` over `(vertex, corner sources)`; the edges between consecutive
    /// corners are found or created without sources.
    pub fn face(&mut self, face: &[(usize, f64)], corners: &[(usize, Row)]) {
        self.mesh.face_sizes.push(corners.len());
        self.face.push(face);
        for (k, (v, row)) in corners.iter().enumerate() {
            let e = self.edge(*v, corners[(k + 1) % corners.len()].0, &[]);
            self.mesh.corner_verts.push(*v);
            self.mesh.corner_edges.push(e);
            self.corner.push(row);
        }
    }

    /// Face `f` of `mesh`, its corners copied onto the result vertices `map` gives.
    pub fn copy_face(&mut self, mesh: &IndexedMesh, f: usize, range: Range<usize>, map: impl Fn(usize) -> usize) {
        let corners: Vec<(usize, Row)> = range.map(|c| (map(mesh.corner_verts[c]), smallvec::smallvec![(c, 1.0)])).collect();
        self.face(&[(f, 1.0)], &corners);
    }

    /// The flagged elements, compacted in order: an edge also needs both vertices, a face every
    /// corner's vertex and edge.
    pub fn retain(&self, verts: &[bool], edges: &[bool], faces: &[bool]) -> Sourced {
        let mut out = Sourced::default();
        let mut vertex = vec![usize::MAX; verts.len()];
        for v in (0..verts.len()).filter(|&v| verts[v]) {
            vertex[v] = out.mesh.positions.len();
            out.mesh.positions.push(self.mesh.positions[v]);
            out.vertex.push_row_of(&self.vertex, v);
        }
        let mut edge = vec![usize::MAX; edges.len()];
        for (e, &[a, b]) in self.mesh.edges.iter().enumerate().filter(|&(e, &[a, b])| edges[e] && verts[a] && verts[b]) {
            edge[e] = out.mesh.edges.len();
            out.mesh.edges.push([vertex[a], vertex[b]]);
            out.edge.push_row_of(&self.edge, e);
        }
        for (f, range) in self.mesh.faces().into_iter().enumerate() {
            if faces[f] && range.clone().all(|c| edge[self.mesh.corner_edges[c]] != usize::MAX) {
                out.mesh.face_sizes.push(range.len());
                out.face.push_row_of(&self.face, f);
                for c in range {
                    out.mesh.corner_verts.push(vertex[self.mesh.corner_verts[c]]);
                    out.mesh.corner_edges.push(edge[self.mesh.corner_edges[c]]);
                    out.corner.push_row_of(&self.corner, c);
                }
            }
        }
        out.edge_ids = edge_index(&out.mesh);
        out
    }
}

/// Above this many corners a result's four source tables compose on threads.
const PARALLEL_ROWS: usize = 50_000;

/// Per vertex, the `(higher vertex, edge)` pairs of `mesh`'s edges, first edge of a pair kept.
fn edge_index(mesh: &IndexedMesh) -> Vec<smallvec::SmallVec<[(usize, usize); 4]>> {
    let mut ids: Vec<smallvec::SmallVec<[(usize, usize); 4]>> = vec![Default::default(); mesh.positions.len()];
    for (e, &[a, b]) in mesh.edges.iter().enumerate() {
        let slot = &mut ids[a.min(b)];
        if !slot.iter().any(|&(v, _)| v == a.max(b)) {
            slot.push((a.max(b), e));
        }
    }
    ids
}

impl IndexedMesh {
    /// Each face's corner range.
    pub fn faces(&self) -> Vec<Range<usize>> {
        let mut start = 0;
        self.face_sizes
            .iter()
            .map(|&size| {
                start += size;
                start - size..start
            })
            .collect()
    }

    pub fn p(&self, v: usize) -> Vec3 {
        Vec3::from_array(self.positions[v])
    }

    /// The unit Newell normal of the corners in `range`; zero for a degenerate face.
    pub fn normal(&self, range: Range<usize>) -> Vec3 {
        let mut n = Vec3::ZERO;
        for c in range.clone() {
            let next = if c + 1 == range.end { range.start } else { c + 1 };
            n += self.p(self.corner_verts[c]).cross(self.p(self.corner_verts[next]));
        }
        n.normalized()
    }

    /// The corners using each edge.
    pub fn edge_corners(&self) -> Vec<smallvec::SmallVec<[usize; 2]>> {
        let mut users = vec![smallvec::SmallVec::new(); self.edges.len()];
        for (c, &e) in self.corner_edges.iter().enumerate() {
            users[e].push(c);
        }
        users
    }

    /// `self` then `other`, as Join Geometry joins two meshes: elements and selection in that order,
    /// an attribute one side lacks filled with zeros there. An attribute both carry with a different
    /// domain, type or width is refused.
    pub fn joined(&self, other: &IndexedMesh) -> Result<IndexedMesh, String> {
        let (nv, ne) = (self.positions.len(), self.edges.len());
        let count = |mesh: &IndexedMesh, domain: &str| match domain {
            "POINT" => Ok(mesh.positions.len()),
            "EDGE" => Ok(mesh.edges.len()),
            "FACE" => Ok(mesh.face_sizes.len()),
            "CORNER" => Ok(mesh.corner_verts.len()),
            _ => Err(format!("unsupported: join attribute domain {domain}")),
        };
        let zeros = |like: &Values, n: usize| match like {
            Values::Float(_) => Values::Float(vec![0.0; n]),
            Values::Int(_) => Values::Int(vec![0; n]),
            Values::Bool(_) => Values::Bool(vec![false; n]),
        };
        let mut attributes = Vec::new();
        let names: Vec<&str> = self.attributes.iter().chain(&other.attributes).map(|a| a.name.as_str()).collect();
        for (k, name) in names.iter().enumerate() {
            if names[..k].contains(name) {
                continue;
            }
            let (a, b) = (self.attributes.iter().find(|x| x.name == *name), other.attributes.iter().find(|x| x.name == *name));
            let like = a.or(b).unwrap();
            if let (Some(a), Some(b)) = (a, b) {
                if (a.domain.as_str(), a.data_type.as_str(), a.width) != (b.domain.as_str(), b.data_type.as_str(), b.width) {
                    return Err(format!("unsupported: join attribute {name} differs in domain or type"));
                }
            }
            let side = |at: Option<&Attribute>, mesh: &IndexedMesh| -> Result<Values, String> {
                Ok(match at {
                    Some(at) => at.values.clone(),
                    None => zeros(&like.values, count(mesh, &like.domain)? * like.width),
                })
            };
            let values = match (side(a, self)?, side(b, other)?) {
                (Values::Float(mut x), Values::Float(y)) => { x.extend(y); Values::Float(x) }
                (Values::Int(mut x), Values::Int(y)) => { x.extend(y); Values::Int(x) }
                (Values::Bool(mut x), Values::Bool(y)) => { x.extend(y); Values::Bool(x) }
                _ => return Err(format!("unsupported: join attribute {name} differs in type")),
            };
            attributes.push(Attribute { values, ..like.clone() });
        }
        let select = std::array::from_fn(|d| {
            let (x, y) = (&self.select[d], &other.select[d]);
            if x.is_empty() && y.is_empty() {
                return Vec::new();
            }
            let n = [nv, ne, self.face_sizes.len()][d];
            let m = [other.positions.len(), other.edges.len(), other.face_sizes.len()][d];
            let pad = |t: &Vec<bool>, n: usize| if t.is_empty() { vec![false; n] } else { t.clone() };
            [pad(x, n), pad(y, m)].concat()
        });
        let joined = IndexedMesh {
            positions: [self.positions.clone(), other.positions.clone()].concat(),
            edges: self.edges.iter().copied().chain(other.edges.iter().map(|&[a, b]| [a + nv, b + nv])).collect(),
            face_sizes: [self.face_sizes.clone(), other.face_sizes.clone()].concat(),
            corner_verts: self.corner_verts.iter().copied().chain(other.corner_verts.iter().map(|&v| v + nv)).collect(),
            corner_edges: self.corner_edges.iter().copied().chain(other.corner_edges.iter().map(|&e| e + ne)).collect(),
            select,
            attributes,
        };
        joined.validate()?;
        Ok(joined)
    }

    pub fn validate(&self) -> Result<(), String> {
        let corners: usize = self.face_sizes.iter().sum();
        if corners != self.corner_verts.len() || corners != self.corner_edges.len() {
            return Err(format!("face sizes cover {corners} corners, tables hold {} and {}", self.corner_verts.len(), self.corner_edges.len()));
        }
        if let Some(v) = self.corner_verts.iter().chain(self.edges.iter().flatten()).find(|&&v| v >= self.positions.len()) {
            return Err(format!("vertex index {v} exceeds {} vertices", self.positions.len()));
        }
        if let Some(e) = self.corner_edges.iter().find(|&&e| e >= self.edges.len()) {
            return Err(format!("edge index {e} exceeds {} edges", self.edges.len()));
        }
        for (select, count) in self.select.iter().zip([self.positions.len(), self.edges.len(), self.face_sizes.len()]) {
            if !select.is_empty() && select.len() != count {
                return Err(format!("a selection has {} flags for {count} elements", select.len()));
            }
        }
        for a in &self.attributes {
            let count = self.count(&a.domain).ok_or_else(|| format!("attribute {} has domain {}", a.name, a.domain))?;
            if a.values.len() != count * a.width {
                return Err(format!("attribute {} has {} values for {count} elements of width {}", a.name, a.values.len(), a.width));
            }
        }
        Ok(())
    }

    /// The number of elements of attribute domain `domain`.
    fn count(&self, domain: &str) -> Option<usize> {
        match domain {
            "POINT" => Some(self.positions.len()),
            "EDGE" => Some(self.edges.len()),
            "FACE" => Some(self.face_sizes.len()),
            "CORNER" => Some(self.corner_verts.len()),
            _ => None,
        }
    }

    /// Attribute edits, keeping the topology: `attribute_add` (name, domain, data type, width) adds
    /// zeros unless the attribute exists; `attribute_remove` (name) removes it; `attribute_fill`
    /// (name, domain, data type, width, mask or null for every element, value) sets the masked
    /// elements to `value`, adding the attribute as zeros at the end first when it is missing;
    /// `attribute_uv_cube_project` (UV layer name, face mask) writes cube projection UVs (`cube_uv`).
    pub(crate) fn edit_attribute(&mut self, op: &str, args: Vec<Value>) -> Result<(), String> {
        match op {
            "attribute_add" => {
                let (name, domain, data_type, width): (String, String, String, usize) = take(op, args)?;
                self.attribute(name, domain, data_type, width)?;
            }
            "attribute_uv_cube_project" => {
                let (name, faces): (String, Vec<bool>) = take(op, args)?;
                cube_uv::cube_project(self, &name, &faces)?;
            }
            "attribute_remove" => {
                let (name,): (String,) = take(op, args)?;
                self.attributes.retain(|a| a.name != name);
            }
            "attribute_fill" => {
                let (name, domain, data_type, width, mask, value): (String, String, String, usize, Option<Vec<bool>>, f64) = take(op, args)?;
                let a = self.attribute(name, domain, data_type, width)?;
                let count = a.values.len() / a.width;
                if let Some(mask) = &mask {
                    check(mask, count, "attribute_fill")?;
                }
                let chosen = |i: usize| mask.as_ref().is_none_or(|m| m[i / width]);
                match &mut a.values {
                    Values::Float(v) => v.iter_mut().enumerate().filter(|(i, _)| chosen(*i)).for_each(|(_, x)| *x = value as f32),
                    Values::Int(v) => v.iter_mut().enumerate().filter(|(i, _)| chosen(*i)).for_each(|(_, x)| *x = value as i32),
                    Values::Bool(v) => v.iter_mut().enumerate().filter(|(i, _)| chosen(*i)).for_each(|(_, x)| *x = value != 0.0),
                }
            }
            _ => return Err(format!("unknown Forma mesh operation {op}")),
        }
        Ok(())
    }

    /// Attribute `name`, added as zeros at the end when it does not exist.
    pub(crate) fn attribute(&mut self, name: String, domain: String, data_type: String, width: usize) -> Result<&mut Attribute, String> {
        let at = match self.attributes.iter().position(|a| a.name == name) {
            Some(at) => at,
            None => {
                let count = self.count(&domain).ok_or_else(|| format!("attribute {name}: domain {domain}"))?;
                self.attributes.push(Attribute::zeros(name, domain, data_type, width, count));
                self.attributes.len() - 1
            }
        };
        Ok(&mut self.attributes[at])
    }

    /// BMesh's write-back after an edit-mode operator: an optional layer no element needs, and a
    /// selection table with nothing selected, is dropped, and a mesh with a UV map gets the UV selection layers (zeros when they were absent).
    pub fn edit_mode_written(&mut self) -> Result<(), String> {
        self.attributes.retain(|a| !EDIT_MODE_OPTIONAL.contains(&a.name.as_str()) || a.values.any_set());
        self.select.iter_mut().filter(|table| !table.contains(&true)).for_each(Vec::clear);
        if self.attributes.iter().any(|a| a.data_type == "FLOAT2" && a.domain == "CORNER" && !a.name.starts_with('.')) {
            for (name, domain) in [(".uv_select_vert", "CORNER"), (".uv_select_edge", "CORNER"), (".uv_select_face", "FACE")] {
                self.attribute(name.into(), domain.into(), "BOOLEAN".into(), 1)?;
            }
        }
        Ok(())
    }
}

/// The unit Newell normal of a ring; zero when degenerate.
pub fn newell(ring: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for (k, &a) in ring.iter().enumerate() {
        n += a.cross(ring[(k + 1) % ring.len()]);
    }
    n.normalized()
}

/// Mean value weights of `p` over the planar ring with unit `normal`; on a vertex or an edge, that
/// vertex or the edge's linear mix.
pub fn mean_value_weights(ring: &[Vec3], normal: Vec3, p: Vec3) -> smallvec::SmallVec<[f64; 8]> {
    type Small<T> = smallvec::SmallVec<[T; 8]>;
    let n = ring.len();
    let d: Small<Vec3> = ring.iter().map(|&q| q - p).collect();
    let r: Small<f64> = d.iter().map(|v| v.len()).collect();
    let eps = 1e-12 * r.iter().fold(0.0, |m: f64, &x| m.max(x));
    let mut w: Small<f64> = smallvec::smallvec![0.0; n];
    if let Some(k) = r.iter().position(|&x| x <= eps) {
        w[k] = 1.0;
        return w;
    }
    let mut tan_half: Small<f64> = smallvec::smallvec![0.0; n];
    for k in 0..n {
        let j = (k + 1) % n;
        let (sin, cos) = (d[k].cross(d[j]).dot(normal), d[k].dot(d[j]));
        if sin.abs() <= 1e-12 * r[k] * r[j] && cos < 0.0 {
            w[k] = r[j] / (r[k] + r[j]);
            w[j] = r[k] / (r[k] + r[j]);
            return w;
        }
        tan_half[k] = if sin == 0.0 { 0.0 } else { (r[k] * r[j] - cos) / sin };
    }
    for k in 0..n {
        w[k] = (tan_half[(k + n - 1) % n] + tan_half[k]) / r[k];
    }
    let total: f64 = w.iter().sum();
    w.iter().map(|x| x / total).collect()
}

fn check(mask: &[bool], count: usize, what: &str) -> Result<(), String> {
    if mask.len() == count {
        Ok(())
    } else {
        Err(format!("{what} mask has {} values for {count} elements", mask.len()))
    }
}

/// Deserialize `op`'s argument tuple, run `kernel` on it and serialize its result as JSON.
pub fn call<A: DeserializeOwned, R: Serialize>(op: &str, input: &Unpacked, kernel: impl FnOnce(A) -> Result<R, String>) -> Result<Vec<u8>, String> {
    serde_json::to_vec(&kernel(input.take(op, &input.args)?)?).map_err(|e| format!("{op} result: {e}"))
}

/// The binary transport, both ways: `FMB1`, a little-endian u32 header length, a JSON header and
/// then the arrays, each 8-byte aligned. The header holds the fields and `arrays`, naming each array
/// by its `/`-separated path with `[dtype, byte offset, length, width]`. Results put a `Sourced` at
/// its path; arguments (`args` in the header) give a mesh as `{"packed": prefix}` over its tables.
#[derive(Default)]
pub struct Packed {
    arrays: serde_json::Map<String, serde_json::Value>,
    data: Vec<u8>,
}

impl Packed {
    pub fn put(&mut self, name: String, dtype: &str, width: usize, bytes: Vec<u8>, size: usize) {
        self.data.resize(self.data.len().next_multiple_of(8), 0);
        self.arrays.insert(name, serde_json::json!([dtype, self.data.len(), bytes.len() / size, width]));
        self.data.extend(bytes);
    }

    pub fn indices(&mut self, name: String, width: usize, values: impl Iterator<Item = usize>) {
        self.put(name, "<u4", width, values.flat_map(|x| (x as u32).to_le_bytes()).collect(), 4);
    }

    /// `mesh`'s tables under `{prefix}mesh/` and each attribute's values at
    /// `{prefix}attributes/{k}/values`; returns the attributes' names, domains and types for the
    /// header, in the same order.
    pub fn mesh(&mut self, prefix: &str, mesh: &IndexedMesh) -> Value {
        self.put(format!("{prefix}mesh/positions"), "<f8", 3, mesh.positions.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), 8);
        self.indices(format!("{prefix}mesh/edges"), 2, mesh.edges.iter().flatten().copied());
        self.indices(format!("{prefix}mesh/face_sizes"), 1, mesh.face_sizes.iter().copied());
        self.indices(format!("{prefix}mesh/corner_verts"), 1, mesh.corner_verts.iter().copied());
        self.indices(format!("{prefix}mesh/corner_edges"), 1, mesh.corner_edges.iter().copied());
        for (table, select) in SELECT_TABLES.into_iter().zip(&mesh.select) {
            self.put(format!("{prefix}mesh/{table}"), "|b1", 1, select.iter().map(|&b| b as u8).collect(), 1);
        }
        for (k, a) in mesh.attributes.iter().enumerate() {
            let name = format!("{prefix}attributes/{k}/values");
            match &a.values {
                Values::Float(v) => self.put(name, "<f4", a.width, v.iter().flat_map(|x| x.to_le_bytes()).collect(), 4),
                Values::Int(v) => self.put(name, "<i4", a.width, v.iter().flat_map(|x| x.to_le_bytes()).collect(), 4),
                Values::Bool(v) => self.put(name, "|b1", a.width, v.iter().map(|&b| b as u8).collect(), 1),
            }
        }
        Value::from(mesh.attributes.iter().map(|a| serde_json::json!({"name": a.name, "domain": a.domain, "data_type": a.data_type})).collect::<Vec<_>>())
    }

    /// The bytes, with `fields` beside `arrays` in the header.
    pub fn finish(self, mut fields: serde_json::Map<String, serde_json::Value>) -> Vec<u8> {
        fields.insert("arrays".into(), serde_json::Value::Object(self.arrays));
        let header = serde_json::to_vec(&fields).expect("a JSON map serializes");
        let start = (8 + header.len()).next_multiple_of(8);
        let mut out = Vec::with_capacity(start + self.data.len());
        out.extend(b"FMB1");
        out.extend((header.len() as u32).to_le_bytes());
        out.extend(header);
        out.resize(start, 0);
        out.extend(self.data);
        out
    }
}

/// The element type of a packed array, by its numpy `dtype.str`.
#[derive(Clone, Copy)]
enum Dtype {
    Bool,
    I4,
    U4,
    I8,
    U8,
    F4,
    F8,
}

impl Dtype {
    fn parse(dtype: &str) -> Option<Self> {
        Some(match dtype {
            "|b1" => Self::Bool,
            "<i4" => Self::I4,
            "<u4" => Self::U4,
            "<i8" => Self::I8,
            "<u8" => Self::U8,
            "<f4" => Self::F4,
            "<f8" => Self::F8,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::Bool => 1,
            Self::I4 | Self::U4 | Self::F4 => 4,
            Self::I8 | Self::U8 | Self::F8 => 8,
        }
    }
}

/// One array of an argument tuple: its bytes in place, `width` values per row.
#[derive(Clone, Copy)]
struct Array<'a> {
    dtype: Dtype,
    data: &'a [u8],
    width: usize,
}

impl Array<'_> {
    fn bytes<const N: usize>(&self, i: usize) -> [u8; N] {
        self.data[i * N..(i + 1) * N].try_into().expect("an in-range element")
    }

}

/// An array argument as a sequence read straight from its bytes: of scalars, or, from `rows`, of
/// `width`-long rows.
struct Elements<'a> {
    array: Array<'a>,
    at: usize,
    end: usize,
    rows: bool,
}

impl<'de> de::SeqAccess<'de> for Elements<'_> {
    type Error = serde_json::Error;

    fn next_element_seed<T: de::DeserializeSeed<'de>>(&mut self, seed: T) -> Result<Option<T::Value>, Self::Error> {
        if self.at >= self.end {
            return Ok(None);
        }
        let at = self.at;
        if self.rows {
            self.at += self.array.width;
            let row = Elements { array: self.array, at, end: self.at, rows: false };
            seed.deserialize(de::value::SeqAccessDeserializer::new(row)).map(Some)
        } else {
            self.at += 1;
            seed.deserialize(Element { array: self.array, at }).map(Some)
        }
    }

    fn size_hint(&self) -> Option<usize> {
        Some((self.end - self.at) / if self.rows { self.array.width } else { 1 })
    }
}

/// One element of an array, offered to the visitor as the number or bool it is.
struct Element<'a> {
    array: Array<'a>,
    at: usize,
}

impl<'de> Deserializer<'de> for Element<'_> {
    type Error = serde_json::Error;

    fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let Self { array, at } = self;
        match array.dtype {
            Dtype::Bool => visitor.visit_bool(array.data[at] != 0),
            Dtype::I4 => visitor.visit_i32(i32::from_le_bytes(array.bytes(at))),
            Dtype::U4 => visitor.visit_u32(u32::from_le_bytes(array.bytes(at))),
            Dtype::I8 => visitor.visit_i64(i64::from_le_bytes(array.bytes(at))),
            Dtype::U8 => visitor.visit_u64(u64::from_le_bytes(array.bytes(at))),
            Dtype::F4 => visitor.visit_f64(f32::from_le_bytes(array.bytes(at)) as f64),
            Dtype::F8 => visitor.visit_f64(f64::from_le_bytes(array.bytes(at))),
        }
    }

    serde::forward_to_deserialize_any! { bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any }
}

/// An argument of the header: JSON, except that each `{"array": name}` is that array's elements,
/// read in place.
struct Argument<'a, 'de> {
    value: &'de Value,
    input: &'de Unpacked<'a>,
}

impl<'de> Deserializer<'de> for Argument<'_, 'de> {
    type Error = serde_json::Error;

    fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let Self { value, input } = self;
        match value {
            Value::Object(map) if map.len() == 1 && map.contains_key("array") => {
                let name = map["array"].as_str().ok_or_else(|| de::Error::custom("packed array argument without a name"))?;
                let array = input.array(name).map_err(de::Error::custom)?;
                let (rows, end) = (array.width > 1, array.data.len() / array.dtype.size());
                visitor.visit_seq(Elements { array, at: 0, end, rows })
            }
            Value::Object(map) => visitor.visit_map(de::value::MapDeserializer::new(map.iter().map(|(k, v)| (k.as_str(), Argument { value: v, input })))),
            Value::Array(items) => visitor.visit_seq(de::value::SeqDeserializer::new(items.iter().map(|value| Argument { value, input }))),
            other => other.deserialize_any(visitor),
        }
    }

    fn deserialize_option<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            Value::Null => visitor.visit_none(),
            _ => visitor.visit_some(self),
        }
    }

    serde::forward_to_deserialize_any! { bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any }
}

impl<'a, 'de> de::IntoDeserializer<'de, serde_json::Error> for Argument<'a, 'de> {
    type Deserializer = Self;

    fn into_deserializer(self) -> Self {
        self
    }
}

/// An argument tuple, JSON or `Packed`: its `args` and its arrays' bytes by path, which kernels
/// read in place (`take`) instead of through JSON values.
#[derive(Default)]
pub struct Unpacked<'a> {
    pub args: Value,
    arrays: HashMap<String, Array<'a>>,
}

impl<'a> Unpacked<'a> {
    /// A JSON argument tuple.
    pub fn json(bytes: &[u8]) -> Result<Self, String> {
        Ok(Self { args: serde_json::from_slice(bytes).map_err(|e| format!("invalid arguments: {e}"))?, arrays: HashMap::new() })
    }

    pub fn read(bytes: &'a [u8]) -> Result<Self, String> {
        let size = bytes.get(4..8).map_or(0, |b| u32::from_le_bytes(b.try_into().expect("a whole element")) as usize);
        let mut header: Value = serde_json::from_slice(bytes.get(8..8 + size).unwrap_or_default()).map_err(|e| format!("packed header: {e}"))?;
        let base = (8 + size).next_multiple_of(8);
        let specs: HashMap<String, (String, usize, usize, usize)> = serde_json::from_value(header["arrays"].take()).map_err(|e| format!("packed arrays: {e}"))?;
        let mut arrays = HashMap::new();
        for (name, (dtype, offset, count, width)) in specs {
            let dtype = Dtype::parse(&dtype).ok_or_else(|| format!("packed array {name} has dtype {dtype}"))?;
            let data = bytes.get(base + offset..base + offset + count * dtype.size()).ok_or_else(|| format!("packed array {name} runs past the input"))?;
            arrays.insert(name, Array { dtype, data, width });
        }
        Ok(Self { args: header["args"].take(), arrays })
    }

    /// `args` as an `A`, its `{"array": name}` arguments read in place (rows of `width` when 2-D).
    pub fn take<A: DeserializeOwned>(&self, op: &str, args: &Value) -> Result<A, String> {
        A::deserialize(Argument { value: args, input: self }).map_err(|e| format!("invalid {op} arguments: {e}"))
    }

    fn array(&self, name: &str) -> Result<Array<'a>, String> {
        self.arrays.get(name).copied().ok_or_else(|| format!("packed input has no array {name}"))
    }

    pub fn indices(&self, name: &str) -> Result<Vec<usize>, String> {
        match self.array(name)? {
            Array { dtype: Dtype::I4 | Dtype::U4, data, .. } => Ok(data.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().expect("a whole element")) as usize).collect()),
            _ => Err(format!("packed {name} is not 32-bit indices")),
        }
    }

    /// The mesh a `{"packed": prefix, "attributes": [{name, domain, data_type}]}` argument names
    /// (attribute `k`'s values at `{prefix}attributes/{k}`).
    pub fn mesh(&self, arg: &Value) -> Option<Result<IndexedMesh, String>> {
        let prefix = arg.get("packed")?.as_str()?;
        Some((|| {
            let Array { dtype: Dtype::F8, data: positions, .. } = self.array(&format!("{prefix}positions"))? else {
                return Err("packed positions are not <f8".into());
            };
            let floats: Vec<f64> = positions.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("a whole element"))).collect();
            let edges = self.indices(&format!("{prefix}edges"))?;
            let mut select: [Vec<bool>; 3] = Default::default();
            for (table, select) in SELECT_TABLES.into_iter().zip(&mut select) {
                if let Ok(flags) = self.array(&format!("{prefix}{table}")) {
                    *select = flags.data.iter().map(|&b| b != 0).collect();
                }
            }
            let metas: Vec<Value> = arg.get("attributes").and_then(Value::as_array).cloned().unwrap_or_default();
            let mut attributes = Vec::with_capacity(metas.len());
            for (k, meta) in metas.iter().enumerate() {
                let Array { dtype, data, width } = self.array(&format!("{prefix}attributes/{k}"))?;
                let values = match dtype {
                    Dtype::F4 => Values::Float(data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("a whole element"))).collect()),
                    Dtype::I4 => Values::Int(data.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().expect("a whole element"))).collect()),
                    Dtype::Bool => Values::Bool(data.iter().map(|&b| b != 0).collect()),
                    _ => return Err(format!("packed attribute {k} is not <f4, <i4 or |b1")),
                };
                let text = |key: &str| meta[key].as_str().map(str::to_owned).ok_or_else(|| format!("packed attribute {k} has no {key}"));
                attributes.push(Attribute { name: text("name")?, domain: text("domain")?, data_type: text("data_type")?, width, values });
            }
            Ok(IndexedMesh {
                positions: floats.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(),
                edges: edges.chunks_exact(2).map(|e| [e[0], e[1]]).collect(),
                face_sizes: self.indices(&format!("{prefix}face_sizes"))?,
                corner_verts: self.indices(&format!("{prefix}corner_verts"))?,
                corner_edges: self.indices(&format!("{prefix}corner_edges"))?,
                select,
                attributes,
            })
        })())
    }
}

/// A triangle mesh as packed `positions` (`<f8`, 3 wide) and `faces` (`<u4`, 3 wide).
pub fn packed_shell(shell: (Vec<[f64; 3]>, Vec<[usize; 3]>)) -> Vec<u8> {
    let mut out = Packed::default();
    put_shell(&mut out, "", shell);
    out.finish(serde_json::Map::new())
}

/// `shell`'s `{prefix}positions` and `{prefix}faces` in `out`.
pub fn put_shell(out: &mut Packed, prefix: &str, (positions, faces): (Vec<[f64; 3]>, Vec<[usize; 3]>)) {
    out.put(format!("{prefix}positions"), "<f8", 3, positions.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), 8);
    out.indices(format!("{prefix}faces"), 3, faces.into_iter().flatten());
}

/// Rows of three coordinates.
pub type Rows3 = Vec<[f64; 3]>;

/// Plane geometry as `wkb` (`|u1`) and the `sources` indices beside it.
pub fn packed_geometry(wkb: Vec<u8>, sources: impl Iterator<Item = usize>) -> Vec<u8> {
    let mut out = Packed::default();
    out.put("wkb".into(), "|u1", 1, wkb, 1);
    out.indices("sources".into(), 1, sources);
    out.finish(serde_json::Map::new())
}

/// The worker threads native kernels split independent work over: the machine's parallelism.
pub fn threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// The packed tables of `IndexedMesh::select`, by domain; each is optional on input.
const SELECT_TABLES: [&str; 3] = ["select_vert", "select_edge", "select_face"];

/// The mesh argument `arg`: packed tables in `input`, or JSON tables.
pub fn mesh_arg(arg: Value, input: &Unpacked) -> Result<IndexedMesh, String> {
    match input.mesh(&arg) {
        Some(packed) => packed,
        None => serde_json::from_value(arg).map_err(|e| format!("invalid mesh: {e}")),
    }
}

/// Run mesh-to-mesh operation `op` on `mesh` with its remaining JSON arguments: the one dispatch the
/// C ABI and chain steps share. The result carries the selection and every attribute; the
/// `attribute_*` ops keep the topology and edit attributes (`IndexedMesh::edit_attribute`).
pub fn apply(op: &str, mesh: &IndexedMesh, args: Vec<Value>, input: &Unpacked) -> Result<Sourced, String> {
    apply_with(op, mesh, args, input, &no_ops)
}

/// A mesh operation the caller provides, by name: `None` when it has none of that name.
pub type Ops<'o> = dyn Fn(&str, &IndexedMesh, &[Value], &Unpacked) -> Option<Result<Sourced, String>> + 'o;

fn no_ops(_: &str, _: &IndexedMesh, _: &[Value], _: &Unpacked) -> Option<Result<Sourced, String>> {
    None
}

/// [`apply`] where `ops` answers first: a caller's own operations get the same selection settling
/// and attribute carrying as the built-in ones.
pub fn apply_with(op: &str, mesh: &IndexedMesh, args: Vec<Value>, input: &Unpacked, ops: &Ops) -> Result<Sourced, String> {
    let (mut out, edit) = if op.starts_with("attribute_") {
        (Sourced::identity(mesh), Some(args))
    } else {
        let built = match ops(op, mesh, &args, input) {
            Some(result) => result?,
            None => dispatch(op, mesh, args, input)?,
        };
        (built, None)
    };
    out.settle_select(mesh);
    out.carry_attributes(mesh)?;
    if let Some(args) = edit {
        out.mesh.edit_attribute(op, args)?;
    }
    Ok(out)
}

fn take<A: DeserializeOwned>(op: &str, args: Vec<Value>) -> Result<A, String> {
    serde_json::from_value(Value::Array(args)).map_err(|e| format!("invalid {op} arguments: {e}"))
}

fn dispatch(op: &str, mesh: &IndexedMesh, args: Vec<Value>, input: &Unpacked) -> Result<Sourced, String> {
    let v3 = Vec3::from_array;
    match op {
        "solidify" => input.take(op, &Value::Array(args)).and_then(|p: (f64, f64, bool, bool, f64, bool, Option<f64>)| offset::solidify(mesh, p.0, p.1, p.2, p.3, p.4, p.5, p.6)),
        "inset" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, offset::Inset)| offset::inset(mesh, &p.0, p.1)),
        "extrude_region" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, [f64; 3])| offset::extrude_region(mesh, &p.0, |_| v3(p.1))),
        "extrude_shrink_fatten" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, f64, bool)| offset::extrude_shrink_fatten(mesh, &p.0, p.1, p.2)),
        "extrude_edges" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, [f64; 3])| offset::extrude_edges(mesh, &p.0, v3(p.1))),
        "spin_duplicate" => input.take(op, &Value::Array(args)).and_then(|p: (usize, f64, [f64; 3])| spin::spin_duplicate(mesh, p.0, p.1, p.2)),
        "bevel_edges" => input.take(op, &Value::Array(args)).and_then(|p: (String, usize, f64)| bevel::bevel_edges(mesh, &p.0, p.1, p.2 as f32)),
        "decimate_collapse" => input.take(op, &Value::Array(args)).and_then(|p: (f64,)| decimate::decimate_collapse(mesh, p.0)),
        "tris_to_quads" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, f64, f64)| quads::tris_convert_to_quads(mesh, &p.0, p.1, p.2)),
        "poke" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, String)| poke::poke(mesh, &p.0, &p.1)),
        "edge_split" => input.take(op, &Value::Array(args)).and_then(|p: (bool, f64, bool)| bmesh::edge_split(mesh, p.0, p.1, p.2)),
        "select_nth" => input.take(op, &Value::Array(args)).and_then(|p: (i64, i64, i64, i64)| bmesh::select_nth_faces(mesh, p.0, p.1, p.2, p.3)),
        "rotate" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, usize, f64)| transform::rotate(mesh, &p.0, p.1, p.2)),
        "translate" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, [f64; 3])| transform::translate(mesh, &p.0, p.1)),
        "recalc_normals" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, bool)| normals::recalc_normals(mesh, &p.0, p.1)),
        "vertices_smooth" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, f64, usize, [bool; 3])| smooth::vertices_smooth(mesh, &p.0, p.1, p.2, p.3)),
        "smooth_modifier" => input.take(op, &Value::Array(args)).and_then(|p: (usize, f64)| smooth::smooth_modifier(mesh, p.0, p.1)),
        "displace" => input.take(op, &Value::Array(args)).and_then(|p: (usize, f64, f64)| smooth::displace(mesh, p.0, p.1, p.2)),
        "shrinkwrap" => {
            let [target, weights]: [Value; 2] = args.try_into().map_err(|_| "shrinkwrap takes a target mesh and weights".to_string())?;
            let weights: Option<Vec<f32>> = input.take(op, &weights)?;
            smooth::shrinkwrap(mesh, &mesh_arg(target, input)?, weights)
        }
        "flip_faces" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>,)| transform::flip_faces(mesh, &p.0)),
        "affine" => input.take(op, &Value::Array(args)).and_then(|p: ([[f64; 4]; 3],)| transform::affine(mesh, p.0)),
        "select" => input.take(op, &Value::Array(args)).and_then(|p: (Option<Vec<bool>>, Option<Vec<bool>>, Option<Vec<bool>>)| subset::select(mesh, p.0, p.1, p.2)),
        "mirror" => input.take(op, &Value::Array(args)).and_then(|p: ([bool; 3],)| transform::mirror(mesh, p.0)),
        "array" => input.take(op, &Value::Array(args)).and_then(|p: (usize, [f64; 3])| transform::array(mesh, p.0, v3(p.1))),
        "delete" => input.take(op, &Value::Array(args)).and_then(|p: (String, String, Vec<bool>)| subset::delete(mesh, &p.0, &p.1, &p.2)),
        "duplicate" => input.take(op, &Value::Array(args)).and_then(|p: (String, Vec<bool>)| subset::duplicate(mesh, &p.0, &p.1)),
        "triangulate" => input.take(op, &Value::Array(args)).and_then(|p: (String, bool, usize, Option<Vec<bool>>)| cut::triangulate(mesh, &p.0, p.1, p.2, p.3.as_deref())),
        "bisect" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, bool, [f64; 3], [f64; 3], [f64; 3], bool, bool, bool, f64)| {
            let local = [0, 1, 2].map(|k| (p.2[k] as f32 - p.3[k] as f32) as f64);
            cut::bisect(mesh, &p.0, p.1, v3(local), v3(p.4), p.5, p.6, p.7, p.8)
        }),
        "subdivide" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>, usize)| cut::subdivide(mesh, &p.0, p.1)),
        "dissolve_limited" => input.take(op, &Value::Array(args)).and_then(|p: (Option<Vec<bool>>, f64)| merge::dissolve_limited(mesh, p.0.as_deref(), p.1)),
        "dissolve_verts" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>,)| merge::dissolve_verts(mesh, &p.0)),
        "weld" => input.take(op, &Value::Array(args)).and_then(|p: (f64, Option<Vec<bool>>, bool)| merge::weld(mesh, p.0, p.1.as_deref(), p.2)),
        "edge_face_add" => input.take(op, &Value::Array(args)).and_then(|p: (Vec<bool>,)| merge::edge_face_add(mesh, &p.0)),
        "convex_hull" => input.take(op, &Value::Array(args)).and_then(|p: (Option<(f64, f64)>,)| hull::convex_hull(mesh, p.0)),
        _ => Err(format!("unknown Forma mesh operation {op}")),
    }
}

/// Run mesh operation `op` on its argument tuple, JSON or `Packed`: the one entry the C ABI
/// (`sculta_mesh_op`) and every transport call. Mesh operations and chains return `Packed` bytes,
/// the rest JSON. An unknown operation is an error.
pub fn run(op: &str, input: &[u8]) -> Result<Vec<u8>, String> {
    let packed = &if input.starts_with(b"FMB1") { Unpacked::read(input)? } else { Unpacked::json(input)? };
    let args = &packed.args;
    match op {
        "transform_apply" => call(op, packed, |p: (transform::Placement, bool, bool, bool)| transform::transform_apply(p.0, p.1, p.2, p.3)),
        "nearest_surface" => {
            let p: (Vec<[f64; 3]>, Vec<usize>, Vec<usize>, Vec<[f64; 3]>) = packed.take(op, args)?;
            let nearest = sample::nearest_surface(&p.0, &p.1, &p.2, &p.3)?;
            let mut out = Packed::default();
            out.put("positions".into(), "<f8", 3, nearest.positions.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), 8);
            out.indices("faces".into(), 1, nearest.faces.into_iter());
            out.put("weights".into(), "<f4", 3, nearest.weights.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), 4);
            out.put("normals".into(), "<f4", 3, nearest.normals.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), 4);
            Ok(out.finish(serde_json::Map::new()))
        }
        "component_labels" => {
            let p: (Vec<[usize; 2]>, usize) = packed.take(op, args)?;
            let mut out = Packed::default();
            out.indices("labels".into(), 1, components::component_labels(&p.0, p.1)?.into_iter());
            Ok(out.finish(serde_json::Map::new()))
        }
        "separate_loose" => {
            let p: (Value,) = packed.take(op, args)?;
            let mut out = Packed::default();
            let mut parts = Vec::new();
            for (k, part) in bmesh::separate_loose(&mesh_arg(p.0, packed)?)?.into_iter().enumerate() {
                let mut mesh = part.mesh;
                mesh.edit_mode_written()?;
                parts.push(serde_json::json!({"attributes": out.mesh(&format!("parts/{k}/"), &mesh)}));
            }
            Ok(out.finish(serde_json::Map::from_iter([("parts".to_owned(), Value::from(parts))])))
        }
        "chain" => {
            let (mesh, steps): (Value, Vec<chain::Step>) = serde_json::from_value(args.clone()).map_err(|e| format!("invalid chain: {e}"))?;
            let mut out = Packed::default();
            let attributes = out.mesh("", &chain::run(mesh_arg(mesh, packed)?, steps, packed)?);
            Ok(out.finish(serde_json::Map::from_iter([("attributes".to_owned(), attributes)])))
        }
        _ => {
            let mut p: Vec<Value> = packed.take(op, args)?;
            let mesh = mesh_arg(if p.is_empty() { Value::Null } else { p.remove(0) }, packed)?;
            let mut out = Packed::default();
            let attributes = out.mesh("", &apply(op, &mesh, p, packed)?.mesh);
            Ok(out.finish(serde_json::Map::from_iter([("attributes".to_owned(), attributes)])))
        }
    }
}
