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
pub mod bridge;
pub mod bullet;
pub mod bmesh;
pub mod components;
pub mod compose;
pub mod connect;
pub mod csg;
pub mod cube_uv;
pub mod cut;
pub mod dag;
pub mod decimate;
pub mod heap;
pub mod hull;
pub mod merge;
pub mod metrics;
pub mod normals;
pub mod offset;
pub mod ops;
pub mod poke;
pub mod quads;
pub mod ray;
pub mod scanfill;
pub mod skin;
pub mod sample;
pub mod smooth;
pub mod spin;
pub mod subset;
pub mod subsurf;
pub mod transform;
pub mod vault;
pub mod wirefill;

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

    /// A boolean layer, one value per element of `domain`.
    fn flags(name: &str, domain: &str, values: Vec<bool>) -> Attribute {
        Attribute { name: name.into(), domain: domain.into(), data_type: "BOOLEAN".into(), width: 1, values: Values::Bool(values) }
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
    /// Attributes over the result the operation computes itself: each replaces what `apply` would
    /// carry in under its name, or is added.
    #[serde(skip)]
    pub replaced: Vec<Attribute>,
}

impl Sourced {
    /// `mesh` with every element its own source.
    pub fn identity(mesh: &IndexedMesh) -> Self {
        let rows = |n: usize| Weights { offsets: (0..=n).collect(), sources: (0..n).collect(), weights: vec![1.0; n] };
        let copy_mesh = || IndexedMesh {
            positions: mesh.positions.clone(),
            edges: mesh.edges.clone(),
            face_sizes: mesh.face_sizes.clone(),
            corner_verts: mesh.corner_verts.clone(),
            corner_edges: mesh.corner_edges.clone(),
            select: mesh.select.clone(),
            attributes: Vec::new(),
        };
        let ((vertex, edge, face, corner), (edge_ids, copy)) = if mesh.corner_verts.len() < PARALLEL_ROWS {
            ((rows(mesh.positions.len()), rows(mesh.edges.len()), rows(mesh.face_sizes.len()), rows(mesh.corner_verts.len())), (edge_index(mesh), copy_mesh()))
        } else {
            let ((vertex, edge), (face, corner)) = rayon::join(
                || rayon::join(|| rows(mesh.positions.len()), || rows(mesh.edges.len())),
                || rayon::join(|| rows(mesh.face_sizes.len()), || rows(mesh.corner_verts.len())),
            );
            let pair = rayon::join(|| edge_index(mesh), copy_mesh);
            ((vertex, edge, face, corner), pair)
        };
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
        let gather = |a: &Attribute| match a.domain.as_str() {
            "POINT" => Ok(self.vertex.gather(a)),
            "EDGE" => Ok(self.edge.gather(a)),
            "FACE" => Ok(self.face.gather(a)),
            "CORNER" => Ok(self.corner.gather(a)),
            other => Err(format!("attribute {} has domain {other}", a.name)),
        };
        self.mesh.attributes = if input.attributes.len() <= 1 || self.corner.offsets.len() < PARALLEL_ROWS {
            input.attributes.iter().map(gather).collect::<Result<_, _>>()?
        } else {
            input.attributes.par_iter().map(gather).collect::<Result<_, _>>()?
        };
        for computed in std::mem::take(&mut self.replaced) {
            match self.mesh.attributes.iter_mut().find(|a| a.name == computed.name) {
                Some(carried) => *carried = computed,
                None => self.mesh.attributes.push(computed),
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

/// Blender's `mesh_calc_edges` hashes edges into this many maps (by low vertex) once a mesh has `EDGE_MAPS_FACES` faces.
const EDGE_MAPS: usize = 8;
const EDGE_MAPS_FACES: usize = 1000;

impl IndexedMesh {
    /// Blender's `from_pydata` mesh: positions in single precision; the wire `edges` given first as given, then the edges the
    /// faces imply, each once as `(low, high)` in the order `mesh_calc_edges` makes them (its edge maps are keyed by the low
    /// vertex: one for fewer than `EDGE_MAPS_FACES` faces, else `EDGE_MAPS`, each keeping its first-seen order); shading is flat
    /// and every element is selected.
    pub fn from_pydata(positions: &[[f64; 3]], edges: Vec<[usize; 2]>, faces: &[Vec<usize>]) -> Result<IndexedMesh, String> {
        let face_sizes: Vec<usize> = faces.iter().map(Vec::len).collect();
        let mut face_corners = Vec::with_capacity(face_sizes.iter().sum());
        for face in faces {
            face_corners.extend_from_slice(face);
        }
        Self::from_topology(positions, edges, &face_corners, &face_sizes)
    }

    /// Flat-array form of [`IndexedMesh::from_pydata`]: `face_corners` holds every face's vertex indices end to end,
    /// with lengths `face_sizes`. Produces the exact same mesh without per-face allocations.
    pub fn from_topology(positions: &[[f64; 3]], mut edges: Vec<[usize; 2]>, face_corners: &[usize], face_sizes: &[usize]) -> Result<IndexedMesh, String> {
        if face_sizes.iter().sum::<usize>() != face_corners.len() {
            return Err("from_pydata: face_sizes sum differs from face_corners length".into());
        }
        let positions: Vec<[f64; 3]> = positions.iter().map(|p| p.map(|x| x as f32 as f64)).collect();
        let nv = positions.len();
        if face_corners.iter().chain(edges.iter().flatten()).any(|&i| i >= nv) {
            return Err("from_pydata: an index past the vertices".into());
        }
        let cap = ((edges.len() + face_corners.len()).max(4) * 2).next_power_of_two();
        let mask = cap - 1;
        let mut table: Vec<(usize, usize, usize)> = vec![(usize::MAX, 0, 0); cap];
        let hash = |lo: usize, hi: usize| -> usize {
            ((lo as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (hi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)) as usize & mask
        };
        for (i, &[a, b]) in edges.iter().enumerate() {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            let mut slot = hash(lo, hi);
            loop {
                let entry = &mut table[slot];
                if entry.0 == usize::MAX {
                    *entry = (lo, hi, i);
                    break;
                }
                if entry.0 == lo && entry.1 == hi {
                    entry.2 = i;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        let maps = if face_sizes.len() < EDGE_MAPS_FACES { 1 } else { EDGE_MAPS };
        let mut made: Vec<Vec<[usize; 2]>> = vec![vec![]; maps];
        let mut start = 0;
        for &size in face_sizes {
            if size > 0 {
                let ring = &face_corners[start..start + size];
                let mut u = ring[size - 1];
                for &v in ring {
                    let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
                    let mut slot = hash(lo, hi);
                    loop {
                        let entry = &mut table[slot];
                        if entry.0 == usize::MAX {
                            *entry = (lo, hi, usize::MAX);
                            made[lo % maps].push([lo, hi]);
                            break;
                        }
                        if entry.0 == lo && entry.1 == hi {
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                    u = v;
                }
            }
            start += size;
        }
        let added: usize = made.iter().map(Vec::len).sum();
        edges.reserve(added);
        for bucket in made {
            for [lo, hi] in bucket {
                let id = edges.len();
                edges.push([lo, hi]);
                let mut slot = hash(lo, hi);
                loop {
                    let entry = &mut table[slot];
                    if entry.0 == lo && entry.1 == hi {
                        entry.2 = id;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
        let corner_verts = face_corners.to_vec();
        let mut corner_edges = Vec::with_capacity(face_corners.len());
        start = 0;
        for &size in face_sizes {
            if size > 0 {
                let ring = &face_corners[start..start + size];
                for k in 0..size {
                    let u = ring[k];
                    let v = ring[if k + 1 == size { 0 } else { k + 1 }];
                    let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
                    let mut slot = hash(lo, hi);
                    loop {
                        let entry = table[slot];
                        if entry.0 == lo && entry.1 == hi {
                            corner_edges.push(entry.2);
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
            }
            start += size;
        }
        let attributes = if face_sizes.is_empty() {
            vec![]
        } else {
            vec![Attribute { name: "sharp_face".into(), domain: "FACE".into(), data_type: "BOOLEAN".into(), width: 1, values: Values::Bool(vec![true; face_sizes.len()]) }]
        };
        let select = [positions.len(), edges.len(), face_sizes.len()].map(|n| vec![true; n]);
        Ok(IndexedMesh { positions, edges, face_sizes: face_sizes.to_vec(), corner_verts, corner_edges, select, attributes })
    }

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

    /// `self` then `other`, as Join Geometry joins two meshes (see [`IndexedMesh::joined_all`]).
    pub fn joined(&self, other: &IndexedMesh) -> Result<IndexedMesh, String> {
        Self::joined_all(&[self, other])
    }

    /// `parts` in order, as Join Geometry joins them, in one pass: elements and selection in that order, an
    /// attribute some part lacks filled with zeros there. An attribute carried with a different domain, type or
    /// width is refused.
    pub fn joined_all(parts: &[&IndexedMesh]) -> Result<IndexedMesh, String> {
        let count = |mesh: &IndexedMesh, domain: &str| mesh.count(domain).ok_or_else(|| format!("unsupported: join attribute domain {domain}"));
        let mut names: Vec<&str> = Vec::new();
        for a in parts.iter().flat_map(|p| &p.attributes) {
            if !names.contains(&a.name.as_str()) {
                names.push(&a.name);
            }
        }
        let mut attributes = Vec::new();
        for name in names {
            let carriers: Vec<Option<&Attribute>> = parts.iter().map(|p| p.attributes.iter().find(|a| a.name == name)).collect();
            let like = carriers.iter().flatten().next().expect("a named attribute has a carrier");
            let mut values = match like.values {
                Values::Float(_) => Values::Float(Vec::new()),
                Values::Int(_) => Values::Int(Vec::new()),
                Values::Bool(_) => Values::Bool(Vec::new()),
            };
            for (part, at) in parts.iter().zip(&carriers) {
                let n = count(part, &like.domain)? * like.width;
                match (at, &mut values) {
                    (Some(a), _) if (a.domain.as_str(), a.data_type.as_str(), a.width) != (like.domain.as_str(), like.data_type.as_str(), like.width) => {
                        return Err(format!("unsupported: join attribute {name} differs in domain or type"));
                    }
                    (Some(a), Values::Float(x)) => match &a.values { Values::Float(y) => x.extend(y), _ => return Err(format!("unsupported: join attribute {name} differs in type")) },
                    (Some(a), Values::Int(x)) => match &a.values { Values::Int(y) => x.extend(y), _ => return Err(format!("unsupported: join attribute {name} differs in type")) },
                    (Some(a), Values::Bool(x)) => match &a.values { Values::Bool(y) => x.extend(y), _ => return Err(format!("unsupported: join attribute {name} differs in type")) },
                    (None, Values::Float(x)) => x.resize(x.len() + n, 0.0),
                    (None, Values::Int(x)) => x.resize(x.len() + n, 0),
                    (None, Values::Bool(x)) => x.resize(x.len() + n, false),
                }
            }
            attributes.push(Attribute { values, ..(*like).clone() });
        }
        let select = std::array::from_fn(|d| {
            if parts.iter().all(|p| p.select[d].is_empty()) {
                return Vec::new();
            }
            parts.iter().flat_map(|p| if p.select[d].is_empty() { vec![false; [p.positions.len(), p.edges.len(), p.face_sizes.len()][d]] } else { p.select[d].clone() }).collect::<Vec<bool>>()
        });
        let mut joined = IndexedMesh { select, attributes, ..Default::default() };
        for p in parts {
            let (nv, ne) = (joined.positions.len(), joined.edges.len());
            joined.positions.extend_from_slice(&p.positions);
            joined.edges.extend(p.edges.iter().map(|&[a, b]| [a + nv, b + nv]));
            joined.face_sizes.extend_from_slice(&p.face_sizes);
            joined.corner_verts.extend(p.corner_verts.iter().map(|&v| v + nv));
            joined.corner_edges.extend(p.corner_edges.iter().map(|&e| e + ne));
        }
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

    /// Set the masked elements (every one without a mask) of attribute `name` to `value`.
    pub fn fill_attribute(&mut self, name: String, domain: String, data_type: String, width: usize, mask: Option<&[bool]>, value: f64) -> Result<(), String> {
        let a = self.attribute(name, domain, data_type, width)?;
        if let Some(mask) = mask {
            check(mask, a.values.len() / a.width, "attribute_fill")?;
        }
        let chosen = |i: usize| mask.is_none_or(|m| m[i / width]);
        match &mut a.values {
            Values::Float(v) => v.iter_mut().enumerate().filter(|(i, _)| chosen(*i)).for_each(|(_, x)| *x = value as f32),
            Values::Int(v) => v.iter_mut().enumerate().filter(|(i, _)| chosen(*i)).for_each(|(_, x)| *x = value as i32),
            Values::Bool(v) => v.iter_mut().enumerate().filter(|(i, _)| chosen(*i)).for_each(|(_, x)| *x = value != 0.0),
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
    U1,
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
            "|u1" => Self::U1,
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
            Self::Bool | Self::U1 => 1,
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
            Dtype::U1 => visitor.visit_u32(array.data[at] as u32),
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

/// Run operation `op` on its argument tuple, JSON or `Packed`: the one entry the C ABI
/// (`sculta_mesh_op`) and every transport call. An unknown operation is an error. Mesh operators are
/// not here: an application runs them from their table ([`ops`]) on the object it holds.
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
        "ray_cast" => {
            let p: (Vec<[f64; 3]>, Vec<usize>, Vec<usize>, Vec<[f64; 3]>, Vec<[f64; 3]>, f64) = packed.take(op, args)?;
            let hits = ray::ray_cast(&p.0, &p.1, &p.2, &p.3, &p.4, p.5)?;
            let mut out = Packed::default();
            out.put("distances".into(), "<f4", 1, hits.iter().flat_map(|h| h.unwrap_or(f32::NAN).to_le_bytes()).collect(), 4);
            Ok(out.finish(serde_json::Map::new()))
        }
        "ray_first_hits" => {
            let p: (Vec<[f64; 3]>, Vec<usize>, Vec<usize>, Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<f64>) = packed.take(op, args)?;
            let hits = ray::first_hits(&p.0, &p.1, &p.2, &p.3, &p.4, &p.5)?;
            let mut out = Packed::default();
            let f32s = |value: &dyn Fn(&ray::Hit) -> Vec<f32>, width: usize| -> Vec<u8> { hits.iter().flat_map(|h| h.as_ref().map_or(vec![f32::NAN; width], value)).flat_map(|x| x.to_le_bytes()).collect() };
            out.put("distances".into(), "<f4", 1, f32s(&|h| vec![h.distance], 1), 4);
            out.put("locations".into(), "<f4", 3, f32s(&|h| h.location.to_vec(), 3), 4);
            out.put("normals".into(), "<f4", 3, f32s(&|h| h.normal.to_vec(), 3), 4);
            out.indices("faces".into(), 1, hits.iter().map(|h| h.as_ref().map_or(usize::MAX, |h| h.face)));
            Ok(out.finish(serde_json::Map::new()))
        }
        "component_labels" => {
            let p: (Vec<[usize; 2]>, usize) = packed.take(op, args)?;
            let mut out = Packed::default();
            out.indices("labels".into(), 1, components::component_labels(&p.0, p.1)?.into_iter());
            Ok(out.finish(serde_json::Map::new()))
        }
        "dag_eval" => dag::run(args, packed),
        "vault_put" | "vault_get" | "vault_drop" => vault::run(op, args, packed),
        _ => Err(format!("unknown Forma operation {op}")),
    }
}
