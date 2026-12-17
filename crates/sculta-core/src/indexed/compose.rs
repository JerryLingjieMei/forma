//! Direct table-level [`IndexedMesh`] composition primitives:
//!
//! - [`assemble`]: unified multi-source join and multi-transform instancing (with material-slot
//!   remapping, attribute union, and automatic mirrored-winding reversal)
//! - [`transform_mesh`]: Blender `object.transform_apply` or arbitrary 3x4 affine transform
//! - [`edit_attributes`]: batchable attribute write (including `position`), masked fill, and remove
//! - [`filter_elements`]: general `POINT`/`FACE` filtering (by mask or attribute, keep or drop)
//! - [`partition_mesh`]: multi-part splitting by face labels, vertex labels, or connected components
//! - [`reorder_topology`]: face-loop winding reversal and canonical position sorting

use super::components;
use super::ops::Object;
use super::transform::{self, Placement};
use super::{Attribute, IndexedMesh, Values};

/// Row-major 3x4 float32 identity transform.
pub const IDENTITY_F32: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// What an operator reads from a stored mesh: absent selection tables expanded to `false`.
pub fn read_view(mesh: &IndexedMesh) -> IndexedMesh {
    let mut view = mesh.clone();
    ensure_select(&mut view);
    view
}

/// Fill any absent selection tables in place with `false`.
pub fn ensure_select(mesh: &mut IndexedMesh) {
    for (select, count) in mesh.select.iter_mut().zip([mesh.positions.len(), mesh.edges.len(), mesh.face_sizes.len()]) {
        if select.is_empty() {
            *select = vec![false; count];
        }
    }
}

/// Narrow positions to single precision as Blender stores them.
pub fn stored(mut mesh: IndexedMesh) -> IndexedMesh {
    for p in &mut mesh.positions {
        *p = p.map(|x| x as f32 as f64);
    }
    mesh
}

/// Permute flat attribute `values` of given `width` by `order`.
pub fn permute_values(values: &Values, width: usize, order: &[usize]) -> Values {
    fn take<T: Copy>(src: &[T], width: usize, order: &[usize]) -> Vec<T> {
        let mut out = Vec::with_capacity(order.len() * width);
        for &o in order {
            out.extend_from_slice(&src[o * width..(o + 1) * width]);
        }
        out
    }
    match values {
        Values::Float(v) => Values::Float(take(v, width, order)),
        Values::Int(v) => Values::Int(take(v, width, order)),
        Values::Bool(v) => Values::Bool(take(v, width, order)),
    }
}

/// Gather attributes along per-domain index orders `(point, edge, face, corner)`.
pub fn gather_attributes(attrs: &[Attribute], orders: [&[usize]; 4], skip_select: bool) -> Vec<Attribute> {
    let mut out = Vec::with_capacity(attrs.len());
    for a in attrs {
        if skip_select && (a.name.starts_with(".select_") || a.name.starts_with(".uv_select_")) {
            continue;
        }
        let ord = match a.domain.as_str() {
            "POINT" => orders[0],
            "EDGE" => orders[1],
            "FACE" => orders[2],
            "CORNER" => orders[3],
            _ => continue,
        };
        out.push(Attribute {
            name: a.name.clone(),
            domain: a.domain.clone(),
            data_type: a.data_type.clone(),
            width: a.width,
            values: permute_values(&a.values, a.width, ord),
        });
    }
    out
}

/// One prototype mesh placed across zero or more 3x4 row-major float32 transforms for [`assemble`].
pub struct AssemblySource<'a> {
    pub mesh: &'a IndexedMesh,
    pub transforms: &'a [[f32; 12]],
    /// Optional material-slot remap table (when any source provides one, `material_index` is remapped).
    pub material_map: &'a [i32],
}

/// Controls how [`assemble`] handles internal dot-prefixed attributes, selections, and mirrored transforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssemblyOptions {
    /// Keep selection tables and dot-prefixed internal attributes (`.uv_select_*`, etc.).
    pub preserve_internal_attrs: bool,
    /// Reverse face loop winding and corner attributes on transforms with negative determinant.
    pub flip_mirrored_winding: bool,
}

impl Default for AssemblyOptions {
    fn default() -> Self {
        Self { preserve_internal_attrs: true, flip_mirrored_winding: true }
    }
}

/// Build the per-face reversed corner & corner-edge index maps for flipping every face's loop winding.
fn reverse_loop_maps(face_sizes: &[usize], nc: usize) -> (Vec<usize>, Vec<usize>) {
    let mut backward = Vec::with_capacity(nc);
    let mut edge_back = Vec::with_capacity(nc);
    let mut start = 0usize;
    for &size in face_sizes {
        let end = start + size;
        for b in (start..end).rev() {
            backward.push(b);
            edge_back.push(if b > start { b - 1 } else { end - 1 });
        }
        start = end;
    }
    (backward, edge_back)
}

#[inline]
fn is_mirrored_f32(m: &[f32; 12]) -> bool {
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8]);
    det < 0.0
}

/// Convert a 3x4 `[[f64; 4]; 3]` transform into row-major float32 `[f32; 12]`.
#[inline]
pub fn matrix_to_f32(m: [[f64; 4]; 3]) -> [f32; 12] {
    [
        m[0][0] as f32, m[0][1] as f32, m[0][2] as f32, m[0][3] as f32,
        m[1][0] as f32, m[1][1] as f32, m[1][2] as f32, m[1][3] as f32,
        m[2][0] as f32, m[2][1] as f32, m[2][2] as f32, m[2][3] as f32,
    ]
}

/// Assemble `sources` across all their transforms into one [`IndexedMesh`] in a single pre-allocated pass.
///
/// Subsumes multi-object join (`M` sources x 1 transform each + material maps), single-mesh instancing
/// (`1` source x `K` transforms), and heterogeneous batched scene realization (`M` prototypes x `K_i`
/// transforms each).
pub fn assemble(sources: &[AssemblySource<'_>], options: AssemblyOptions) -> Result<IndexedMesh, String> {
    if sources.is_empty() {
        return Err("assemble takes at least one source".into());
    }
    let remap_materials = sources.iter().any(|s| !s.material_map.is_empty());
    let total_v: usize = sources.iter().map(|s| s.mesh.positions.len() * s.transforms.len()).sum();
    let total_e: usize = sources.iter().map(|s| s.mesh.edges.len() * s.transforms.len()).sum();
    let total_f: usize = sources.iter().map(|s| s.mesh.face_sizes.len() * s.transforms.len()).sum();
    let total_c: usize = sources.iter().map(|s| s.mesh.corner_verts.len() * s.transforms.len()).sum();

    let mut positions = Vec::with_capacity(total_v);
    let mut edges = Vec::with_capacity(total_e);
    let mut face_sizes = Vec::with_capacity(total_f);
    let mut corner_verts = Vec::with_capacity(total_c);
    let mut corner_edges = Vec::with_capacity(total_c);
    let mut material = if remap_materials { Vec::with_capacity(total_f) } else { Vec::new() };

    let mut names: Vec<&str> = Vec::new();
    for src in sources {
        for a in &src.mesh.attributes {
            if remap_materials && a.name == "material_index" {
                continue;
            }
            if !options.preserve_internal_attrs && a.name.starts_with('.') {
                continue;
            }
            if !names.contains(&a.name.as_str()) {
                names.push(&a.name);
            }
        }
    }

    // Track per-source mirrored flags and lazy reverse corner maps so corner attributes follow winding flips.
    let mut mirrored_per_source: Vec<Vec<bool>> = Vec::with_capacity(sources.len());
    let mut backward_per_source: Vec<Option<Vec<usize>>> = Vec::with_capacity(sources.len());

    for src in sources {
        let m = src.mesh;
        let mir_flags: Vec<bool> = src
            .transforms
            .iter()
            .map(|mat| options.flip_mirrored_winding && is_mirrored_f32(mat))
            .collect();
        let any_mir = mir_flags.iter().any(|&b| b);
        let rev = if any_mir { Some(reverse_loop_maps(&m.face_sizes, m.corner_verts.len())) } else { None };
        let nf = m.face_sizes.len();
        let src_mat_values = if remap_materials && nf > 0 {
            match m.attributes.iter().find(|a| a.name == "material_index") {
                Some(a) => match &a.values {
                    Values::Int(v) => Some(v.as_slice()),
                    _ => return Err("unsupported: material_index is not an integer layer".into()),
                },
                None => None,
            }
        } else {
            None
        };
        let last_slot = src.material_map.len() as i32 - 1;
        let default_slot = src.material_map.first().copied().unwrap_or(0);

        for (mat, &is_mir) in src.transforms.iter().zip(&mir_flags) {
            let nv = positions.len();
            let ne = edges.len();
            if *mat == IDENTITY_F32 {
                positions.extend(m.positions.iter().map(|p| p.map(|x| x as f32 as f64)));
            } else {
                positions.extend(m.positions.iter().map(|p| {
                    let (x, y, z) = (p[0] as f32, p[1] as f32, p[2] as f32);
                    [
                        ((x * mat[0] + y * mat[1]) + z * mat[2] + mat[3]) as f64,
                        ((x * mat[4] + y * mat[5]) + z * mat[6] + mat[7]) as f64,
                        ((x * mat[8] + y * mat[9]) + z * mat[10] + mat[11]) as f64,
                    ]
                }));
            }
            edges.extend(m.edges.iter().map(|&[a, b]| [a + nv, b + nv]));
            face_sizes.extend_from_slice(&m.face_sizes);
            if is_mir {
                let (backward, edge_back) = rev.as_ref().expect("reverse maps built for mirrored transform");
                corner_verts.extend(backward.iter().map(|&c| m.corner_verts[c] + nv));
                corner_edges.extend(edge_back.iter().map(|&c| m.corner_edges[c] + ne));
            } else {
                corner_verts.extend(m.corner_verts.iter().map(|&v| v + nv));
                corner_edges.extend(m.corner_edges.iter().map(|&e| e + ne));
            }
            if remap_materials && nf > 0 {
                match src_mat_values {
                    Some(v) => material.extend(v.iter().map(|&i| if i >= 0 && i <= last_slot { src.material_map[i as usize] } else { 0 })),
                    None => material.extend(std::iter::repeat_n(default_slot, nf)),
                }
            }
        }
        mirrored_per_source.push(mir_flags);
        backward_per_source.push(rev.map(|(b, _)| b));
    }

    let select = if !options.preserve_internal_attrs {
        [Vec::new(), Vec::new(), Vec::new()]
    } else {
        std::array::from_fn(|d| {
            if sources.iter().all(|s| s.mesh.select[d].is_empty() || s.transforms.is_empty()) {
                return Vec::new();
            }
            let cap = [total_v, total_e, total_f][d];
            let mut out = Vec::with_capacity(cap);
            for src in sources {
                let p = src.mesh;
                let dom_len = [p.positions.len(), p.edges.len(), p.face_sizes.len()][d];
                for _ in src.transforms {
                    if p.select[d].is_empty() {
                        out.resize(out.len() + dom_len, false);
                    } else {
                        out.extend_from_slice(&p.select[d]);
                    }
                }
            }
            out
        })
    };

    let mut attributes = Vec::with_capacity(names.len() + usize::from(remap_materials));
    if remap_materials && material.iter().any(|&m| m != 0) {
        attributes.push(Attribute {
            name: "material_index".into(),
            domain: "FACE".into(),
            data_type: "INT".into(),
            width: 1,
            values: Values::Int(material),
        });
    }

    fn extend_copies<T: Copy>(dst: &mut Vec<T>, src: &[T], w: usize, mir_flags: &[bool], backward: Option<&[usize]>, corner: bool) {
        for &mir in mir_flags {
            if corner && mir {
                let back = backward.expect("backward map present for mirrored copy");
                for &c in back {
                    dst.extend_from_slice(&src[c * w..(c + 1) * w]);
                }
            } else {
                dst.extend_from_slice(src);
            }
        }
    }

    for name in names {
        let like = sources.iter().find_map(|s| s.mesh.attributes.iter().find(|a| a.name == name)).expect("carrier exists");
        let total_dom = match like.domain.as_str() {
            "POINT" => total_v,
            "EDGE" => total_e,
            "FACE" => total_f,
            "CORNER" => total_c,
            other => return Err(format!("unsupported: assemble attribute domain {other}")),
        };
        let mut values = match like.values {
            Values::Float(_) => Values::Float(Vec::with_capacity(total_dom * like.width)),
            Values::Int(_) => Values::Int(Vec::with_capacity(total_dom * like.width)),
            Values::Bool(_) => Values::Bool(Vec::with_capacity(total_dom * like.width)),
        };
        let is_corner = like.domain == "CORNER";
        for (src_idx, src) in sources.iter().enumerate() {
            if src.transforms.is_empty() {
                continue;
            }
            let p = src.mesh;
            let dom_n = match like.domain.as_str() {
                "POINT" => p.positions.len(),
                "EDGE" => p.edges.len(),
                "FACE" => p.face_sizes.len(),
                "CORNER" => p.corner_verts.len(),
                other => return Err(format!("unsupported: assemble attribute domain {other}")),
            } * like.width;
            let mir_flags = &mirrored_per_source[src_idx];
            let backward = backward_per_source[src_idx].as_deref();
            match (p.attributes.iter().find(|a| a.name == name), &mut values) {
                (Some(a), _) if (a.domain.as_str(), a.data_type.as_str(), a.width) != (like.domain.as_str(), like.data_type.as_str(), like.width) => {
                    return Err(format!("unsupported: assemble attribute {name} differs in domain or type"));
                }
                (Some(a), Values::Float(x)) => match &a.values {
                    Values::Float(y) => extend_copies(x, y, like.width, mir_flags, backward, is_corner),
                    _ => return Err(format!("unsupported: assemble attribute {name} differs in type")),
                },
                (Some(a), Values::Int(x)) => match &a.values {
                    Values::Int(y) => extend_copies(x, y, like.width, mir_flags, backward, is_corner),
                    _ => return Err(format!("unsupported: assemble attribute {name} differs in type")),
                },
                (Some(a), Values::Bool(x)) => match &a.values {
                    Values::Bool(y) => extend_copies(x, y, like.width, mir_flags, backward, is_corner),
                    _ => return Err(format!("unsupported: assemble attribute {name} differs in type")),
                },
                (None, Values::Float(x)) => x.resize(x.len() + dom_n * mir_flags.len(), 0.0),
                (None, Values::Int(x)) => x.resize(x.len() + dom_n * mir_flags.len(), 0),
                (None, Values::Bool(x)) => x.resize(x.len() + dom_n * mir_flags.len(), false),
            }
        }
        attributes.push(Attribute { values, ..(*like).clone() });
    }

    let result = IndexedMesh { positions, edges, face_sizes, corner_verts, corner_edges, select, attributes };
    result.validate()?;
    Ok(result)
}

/// Spatial transform applied by [`transform_mesh`] and [`super::dag::DagStep::Transform`].
#[derive(Debug, Clone)]
pub enum SpatialTransform {
    /// Blender `object.transform_apply` with explicit location/rotation/scale channels.
    Placement {
        placement: Placement,
        location: bool,
        rotation: bool,
        scale: bool,
    },
    /// Arbitrary 3x4 row-major affine matrix; flips face winding when `flip_mirrored_winding`
    /// is true and `det(linear) < 0`.
    Affine {
        matrix: [[f64; 4]; 3],
        flip_mirrored_winding: bool,
    },
}

#[inline]
fn is_mirrored_f64(m: &[[f64; 4]; 3]) -> bool {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    det < 0.0
}

/// Apply a [`SpatialTransform`] (Blender `Placement` or arbitrary 3x4 `Affine`) to `mesh` in place.
pub fn transform_mesh(mesh: &mut IndexedMesh, xform: &SpatialTransform) -> Result<(), String> {
    let (rows, mirrored) = match xform {
        SpatialTransform::Placement { placement, location, rotation, scale } => {
            transform::transform_apply(*placement, *location, *rotation, *scale)?
        }
        SpatialTransform::Affine { matrix, flip_mirrored_winding } => {
            (*matrix, *flip_mirrored_winding && is_mirrored_f64(matrix))
        }
    };
    if mirrored {
        let mut obj = Object::new(read_view(mesh));
        obj.modify(|m| transform::affine(m, rows))?;
        *mesh = obj.mesh;
    } else {
        let mat = rows.map(|row| row.map(|x| x as f32));
        for p in &mut mesh.positions {
            let q = p.map(|x| x as f32);
            *p = mat.map(|row| ((q[0] * row[0] + q[1] * row[1]) + q[2] * row[2] + row[3]) as f64);
        }
    }
    Ok(())
}

/// One attribute table edit applied by [`edit_attributes`].
#[derive(Debug, Clone)]
pub enum AttrEdit {
    /// Overwrite `position` or any named attribute layer on `domain`.
    Write {
        name: String,
        domain: String,
        data_type: String,
        values: Values,
    },
    /// Fill masked (or all) elements of `name` with scalar `value` (creating the layer if absent).
    Fill {
        name: String,
        domain: String,
        data_type: String,
        width: usize,
        mask: Option<Vec<bool>>,
        value: f64,
    },
    /// Remove every attribute whose name is in `names`.
    Remove {
        names: Vec<String>,
    },
}

/// Apply one or more [`AttrEdit`]s to `mesh` in order.
pub fn edit_attributes(mesh: &mut IndexedMesh, edits: &[AttrEdit]) -> Result<(), String> {
    for edit in edits {
        match edit {
            AttrEdit::Write { name, domain, data_type, values } => {
                if name == "position" && domain == "POINT" && data_type == "FLOAT_VECTOR" {
                    let Values::Float(coords) = values else {
                        return Err("edit_attributes position requires float values".into());
                    };
                    if coords.len() != mesh.positions.len() * 3 {
                        return Err(format!("edit_attributes position: {} values for {} vertices", coords.len(), mesh.positions.len()));
                    }
                    for (p, chunk) in mesh.positions.iter_mut().zip(coords.chunks_exact(3)) {
                        *p = [chunk[0] as f64, chunk[1] as f64, chunk[2] as f64];
                    }
                    continue;
                }
                let rows = match domain.as_str() {
                    "POINT" => mesh.positions.len(),
                    "EDGE" => mesh.edges.len(),
                    "FACE" => mesh.face_sizes.len(),
                    "CORNER" => mesh.corner_verts.len(),
                    other => return Err(format!("unsupported: edit_attributes domain {other}")),
                };
                let n_vals = match values {
                    Values::Float(v) => v.len(),
                    Values::Int(v) => v.len(),
                    Values::Bool(v) => v.len(),
                };
                let width = n_vals.checked_div(rows).unwrap_or(1).max(1);
                if n_vals != rows * width {
                    return Err(format!("edit_attributes {name}: {n_vals} values for {rows} elements"));
                }
                match mesh.attributes.iter_mut().find(|a| a.name == *name) {
                    Some(a) => {
                        if (a.domain.as_str(), a.data_type.as_str(), a.width) != (domain.as_str(), data_type.as_str(), width) {
                            return Err(format!("unsupported: edit_attributes {name} differs in domain or type"));
                        }
                        a.values = values.clone();
                    }
                    None => {
                        mesh.attributes.push(Attribute {
                            name: name.clone(),
                            domain: domain.clone(),
                            data_type: data_type.clone(),
                            width,
                            values: values.clone(),
                        });
                    }
                }
            }
            AttrEdit::Fill { name, domain, data_type, width, mask, value } => {
                mesh.fill_attribute(name.clone(), domain.clone(), data_type.clone(), *width, mask.as_deref(), *value)?;
            }
            AttrEdit::Remove { names } => {
                mesh.attributes.retain(|a| !names.contains(&a.name));
            }
        }
    }
    Ok(())
}

/// Topology reordering mode for [`reorder_topology`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyOrder {
    /// Reverse every face's corner winding (and corner attributes) in place.
    ReverseLoops,
    /// Deterministic canonical sort of vertices, edges, faces and corners by rounded `(x, y, z)`.
    SortByPosition,
}

/// Reorder or flip mesh topology (and all carried attributes) in place.
pub fn reorder_topology(mesh: &mut IndexedMesh, order: TopologyOrder) {
    match order {
        TopologyOrder::ReverseLoops => {
            let nc = mesh.corner_verts.len();
            if nc == 0 {
                return;
            }
            let (backward, edge_map) = reverse_loop_maps(&mesh.face_sizes, nc);
            mesh.corner_verts = backward.iter().map(|&c| mesh.corner_verts[c]).collect();
            mesh.corner_edges = edge_map.iter().map(|&c| mesh.corner_edges[c]).collect();
            for attr in &mut mesh.attributes {
                if attr.domain == "CORNER" {
                    attr.values = permute_values(&attr.values, attr.width, &backward);
                }
            }
        }
        TopologyOrder::SortByPosition => {
            let nv = mesh.positions.len();
            if nv == 0 {
                return;
            }
            let rounded: Vec<[f64; 3]> = mesh.positions.iter().map(|p| p.map(|x| (x * 1e6).round_ties_even() + 0.0)).collect();
            let mut v_order: Vec<usize> = (0..nv).collect();
            v_order.sort_by(|&a, &b| {
                rounded[a][0]
                    .total_cmp(&rounded[b][0])
                    .then_with(|| rounded[a][1].total_cmp(&rounded[b][1]))
                    .then_with(|| rounded[a][2].total_cmp(&rounded[b][2]))
            });
            let mut v_rank = vec![0usize; nv];
            for (new_i, &old_i) in v_order.iter().enumerate() {
                v_rank[old_i] = new_i;
            }
            let ne = mesh.edges.len();
            let mut e_order: Vec<usize> = (0..ne).collect();
            e_order.sort_by_key(|&e| {
                let [a, b] = mesh.edges[e];
                let (ra, rb) = (v_rank[a], v_rank[b]);
                (ra.min(rb), ra.max(rb))
            });
            let mut e_rank = vec![0usize; ne];
            for (new_i, &old_i) in e_order.iter().enumerate() {
                e_rank[old_i] = new_i;
            }
            let nf = mesh.face_sizes.len();
            let mut f_starts = Vec::with_capacity(nf);
            let mut at = 0usize;
            let mut f_keys: Vec<Vec<usize>> = Vec::with_capacity(nf);
            for &size in &mesh.face_sizes {
                f_starts.push(at);
                let mut key: Vec<usize> = mesh.corner_verts[at..at + size].iter().map(|&v| v_rank[v]).collect();
                key.sort_unstable();
                f_keys.push(key);
                at += size;
            }
            let mut f_order: Vec<usize> = (0..nf).collect();
            f_order.sort_by(|&a, &b| f_keys[a].cmp(&f_keys[b]));

            let new_positions: Vec<[f64; 3]> = v_order.iter().map(|&i| mesh.positions[i]).collect();
            let new_edges: Vec<[usize; 2]> = e_order
                .iter()
                .map(|&i| {
                    let [a, b] = mesh.edges[i];
                    [v_rank[a], v_rank[b]]
                })
                .collect();
            let new_face_sizes: Vec<usize> = f_order.iter().map(|&i| mesh.face_sizes[i]).collect();
            let nc = mesh.corner_verts.len();
            let mut c_order = Vec::with_capacity(nc);
            let mut new_corner_verts = Vec::with_capacity(nc);
            let mut new_corner_edges = Vec::with_capacity(nc);
            for &old_f in &f_order {
                let s = f_starts[old_f];
                let e = s + mesh.face_sizes[old_f];
                for c in s..e {
                    c_order.push(c);
                    new_corner_verts.push(v_rank[mesh.corner_verts[c]]);
                    new_corner_edges.push(e_rank[mesh.corner_edges[c]]);
                }
            }
            for (sel, ord) in mesh.select.iter_mut().zip([&v_order, &e_order, &f_order]) {
                if !sel.is_empty() {
                    *sel = ord.iter().map(|&i| sel[i]).collect();
                }
            }
            for attr in &mut mesh.attributes {
                let ord = match attr.domain.as_str() {
                    "POINT" => &v_order,
                    "EDGE" => &e_order,
                    "FACE" => &f_order,
                    "CORNER" => &c_order,
                    _ => continue,
                };
                attr.values = permute_values(&attr.values, attr.width, ord);
            }
            mesh.positions = new_positions;
            mesh.edges = new_edges;
            mesh.face_sizes = new_face_sizes;
            mesh.corner_verts = new_corner_verts;
            mesh.corner_edges = new_corner_edges;
        }
    }
}

/// Element domain targeted by [`filter_elements`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterDomain {
    Point,
    Face,
}

/// Mask source for [`filter_elements`]: an explicit boolean slice or a named INT/BOOLEAN attribute.
#[derive(Debug, Clone, Copy)]
pub enum FilterSource<'a> {
    Mask(&'a [bool]),
    Attr(&'a str),
}

/// Parameters for [`filter_elements`].
#[derive(Debug, Clone, Copy)]
pub struct ElementFilter<'a> {
    pub domain: FilterDomain,
    pub source: FilterSource<'a>,
    /// When `false`, elements where mask is true are kept; when `true`, they are deleted.
    pub invert: bool,
    /// When `true`, selection tables and `.select_*` / `.uv_select_*` attributes are dropped.
    pub skip_select: bool,
}

fn resolve_filter_mask(src: &IndexedMesh, domain: FilterDomain, source: FilterSource<'_>, invert: bool) -> Result<Vec<bool>, String> {
    let (dom_name, expected) = match domain {
        FilterDomain::Point => ("POINT", src.positions.len()),
        FilterDomain::Face => ("FACE", src.face_sizes.len()),
    };
    let keep: Vec<bool> = match source {
        FilterSource::Mask(mask) => {
            if mask.len() != expected {
                return Err(format!("filter_elements {dom_name}: {} flags for {expected} elements", mask.len()));
            }
            mask.iter().map(|&b| b ^ invert).collect()
        }
        FilterSource::Attr(name) => match src.attributes.iter().find(|a| a.name == name) {
            Some(a) if a.domain == dom_name => match &a.values {
                Values::Int(v) => v.iter().map(|&x| (x != 0) ^ invert).collect(),
                Values::Bool(v) => v.iter().map(|&x| x ^ invert).collect(),
                _ => return Err(format!("unsupported: filter_elements {name} is not INT/BOOLEAN")),
            },
            _ => return Err(format!("unsupported: filter_elements has no {dom_name} attribute {name}")),
        },
    };
    Ok(keep)
}

/// Extract a submesh keeping (or deleting when `invert = true`) `POINT` or `FACE` elements matching
/// an explicit mask or named INT/BOOLEAN attribute.
pub fn filter_elements(src: &IndexedMesh, filter: &ElementFilter<'_>) -> Result<IndexedMesh, String> {
    let keep = resolve_filter_mask(src, filter.domain, filter.source, filter.invert)?;
    let nv = src.positions.len();
    let ne = src.edges.len();
    match filter.domain {
        FilterDomain::Point => {
            let mut v_map = vec![usize::MAX; nv];
            let mut v_order = Vec::new();
            let mut positions = Vec::new();
            for (v, &k) in keep.iter().enumerate() {
                if k {
                    v_map[v] = positions.len();
                    v_order.push(v);
                    positions.push(src.positions[v]);
                }
            }
            let mut e_map = vec![usize::MAX; ne];
            let mut e_order = Vec::new();
            let mut edges = Vec::new();
            for (e, &[a, b]) in src.edges.iter().enumerate() {
                let (na, nb) = (v_map[a], v_map[b]);
                if na != usize::MAX && nb != usize::MAX {
                    e_map[e] = edges.len();
                    e_order.push(e);
                    edges.push([na, nb]);
                }
            }
            let mut f_order = Vec::new();
            let mut face_sizes = Vec::new();
            let mut c_order = Vec::new();
            let mut corner_verts = Vec::new();
            let mut corner_edges = Vec::new();
            let mut at = 0usize;
            for (f, &sz) in src.face_sizes.iter().enumerate() {
                let end = at + sz;
                if src.corner_verts[at..end].iter().all(|&v| v_map[v] != usize::MAX)
                    && src.corner_edges[at..end].iter().all(|&e| e_map[e] != usize::MAX)
                {
                    f_order.push(f);
                    face_sizes.push(sz);
                    for c in at..end {
                        c_order.push(c);
                        corner_verts.push(v_map[src.corner_verts[c]]);
                        corner_edges.push(e_map[src.corner_edges[c]]);
                    }
                }
                at = end;
            }
            let select = if filter.skip_select {
                [Vec::new(), Vec::new(), Vec::new()]
            } else {
                [
                    if src.select[0].is_empty() { Vec::new() } else { v_order.iter().map(|&i| src.select[0][i]).collect() },
                    if src.select[1].is_empty() { Vec::new() } else { e_order.iter().map(|&i| src.select[1][i]).collect() },
                    if src.select[2].is_empty() { Vec::new() } else { f_order.iter().map(|&i| src.select[2][i]).collect() },
                ]
            };
            let attributes = gather_attributes(&src.attributes, [&v_order, &e_order, &f_order, &c_order], filter.skip_select);
            let out = IndexedMesh { positions, edges, face_sizes, corner_verts, corner_edges, select, attributes };
            out.validate()?;
            Ok(out)
        }
        FilterDomain::Face => {
            let mut f_order = Vec::new();
            let mut c_order = Vec::new();
            let mut used_v = vec![false; nv];
            let mut used_e = vec![false; ne];
            let mut at = 0usize;
            for (f, &sz) in src.face_sizes.iter().enumerate() {
                let end = at + sz;
                if keep[f] {
                    f_order.push(f);
                    for c in at..end {
                        c_order.push(c);
                        used_v[src.corner_verts[c]] = true;
                        used_e[src.corner_edges[c]] = true;
                    }
                }
                at = end;
            }
            extract_faces_by_order(src, &f_order, &c_order, &used_v, &used_e, filter.skip_select)
        }
    }
}

fn extract_faces_by_order(
    src: &IndexedMesh,
    f_order: &[usize],
    c_order: &[usize],
    used_v: &[bool],
    used_e: &[bool],
    skip_select: bool,
) -> Result<IndexedMesh, String> {
    let mut v_map = vec![usize::MAX; src.positions.len()];
    let mut v_order = Vec::new();
    let mut positions = Vec::new();
    for (v, &u) in used_v.iter().enumerate() {
        if u {
            v_map[v] = positions.len();
            v_order.push(v);
            positions.push(src.positions[v]);
        }
    }
    let mut e_map = vec![usize::MAX; src.edges.len()];
    let mut e_order = Vec::new();
    let mut edges = Vec::new();
    for (e, &u) in used_e.iter().enumerate() {
        if u {
            let [a, b] = src.edges[e];
            e_map[e] = edges.len();
            e_order.push(e);
            edges.push([v_map[a], v_map[b]]);
        }
    }
    let face_sizes: Vec<usize> = f_order.iter().map(|&f| src.face_sizes[f]).collect();
    let corner_verts: Vec<usize> = c_order.iter().map(|&c| v_map[src.corner_verts[c]]).collect();
    let corner_edges: Vec<usize> = c_order.iter().map(|&c| e_map[src.corner_edges[c]]).collect();
    let select = if skip_select {
        [Vec::new(), Vec::new(), Vec::new()]
    } else {
        [
            if src.select[0].is_empty() { Vec::new() } else { v_order.iter().map(|&i| src.select[0][i]).collect() },
            if src.select[1].is_empty() { Vec::new() } else { e_order.iter().map(|&i| src.select[1][i]).collect() },
            if src.select[2].is_empty() { Vec::new() } else { f_order.iter().map(|&i| src.select[2][i]).collect() },
        ]
    };
    let attributes = gather_attributes(&src.attributes, [&v_order, &e_order, f_order, c_order], skip_select);
    let out = IndexedMesh { positions, edges, face_sizes, corner_verts, corner_edges, select, attributes };
    out.validate()?;
    Ok(out)
}

/// Strategy for splitting one [`IndexedMesh`] into multiple parts via [`partition_mesh`].
#[derive(Debug, Clone, Copy)]
pub enum MeshPartition<'a> {
    /// Split faces (and their incident vertices/edges) by integer `labels`, one output slot per
    /// group in `groups` (`None` when a group has no faces).
    FaceLabels {
        labels: &'a [i32],
        groups: &'a [i32],
        skip_select: bool,
    },
    /// Split vertices, edges, and faces by `0..num_groups` vertex labels (`None` for empty groups).
    /// Edges and faces are assigned to the group of their first vertex.
    VertexLabels {
        labels: &'a [usize],
        num_groups: usize,
        skip_select: bool,
    },
    /// Split into vertex-edge connected components ordered by smallest vertex index.
    ConnectedComponents {
        skip_select: bool,
    },
}

fn partition_by_vertex_labels(
    src: &IndexedMesh,
    labels: &[usize],
    num_groups: usize,
    skip_select: bool,
) -> Result<Vec<Option<IndexedMesh>>, String> {
    let nv = src.positions.len();
    if labels.len() != nv {
        return Err(format!("partition_mesh: {} vertex labels for {nv} vertices", labels.len()));
    }
    if num_groups == 0 {
        return Ok(Vec::new());
    }
    let mut v_orders: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
    let mut v_local = vec![0usize; nv];
    for (v, &g) in labels.iter().enumerate() {
        if g >= num_groups {
            return Err(format!("partition_mesh: vertex label {g} outside {num_groups} groups"));
        }
        v_local[v] = v_orders[g].len();
        v_orders[g].push(v);
    }
    let ne = src.edges.len();
    let mut e_orders: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
    let mut e_local = vec![usize::MAX; ne];
    for (e, &[a, b]) in src.edges.iter().enumerate() {
        let g = labels[a];
        if labels[b] == g {
            e_local[e] = e_orders[g].len();
            e_orders[g].push(e);
        }
    }
    let mut f_orders: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
    let mut c_orders: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
    let mut at = 0usize;
    for (f, &sz) in src.face_sizes.iter().enumerate() {
        if sz > 0 {
            let g = labels[src.corner_verts[at]];
            let all_same = src.corner_verts[at..at + sz].iter().all(|&v| labels[v] == g)
                && src.corner_edges[at..at + sz].iter().all(|&e| e_local[e] != usize::MAX);
            if all_same {
                f_orders[g].push(f);
                c_orders[g].extend(at..at + sz);
            }
        }
        at += sz;
    }
    let mut out = Vec::with_capacity(num_groups);
    for g in 0..num_groups {
        let vo = &v_orders[g];
        if vo.is_empty() {
            out.push(None);
            continue;
        }
        let eo = &e_orders[g];
        let fo = &f_orders[g];
        let co = &c_orders[g];
        let positions: Vec<[f64; 3]> = vo.iter().map(|&v| src.positions[v]).collect();
        let edges: Vec<[usize; 2]> = eo
            .iter()
            .map(|&e| {
                let [a, b] = src.edges[e];
                [v_local[a], v_local[b]]
            })
            .collect();
        let face_sizes: Vec<usize> = fo.iter().map(|&f| src.face_sizes[f]).collect();
        let corner_verts: Vec<usize> = co.iter().map(|&c| v_local[src.corner_verts[c]]).collect();
        let corner_edges: Vec<usize> = co.iter().map(|&c| e_local[src.corner_edges[c]]).collect();
        let select = if skip_select {
            [Vec::new(), Vec::new(), Vec::new()]
        } else {
            [
                if src.select[0].is_empty() { Vec::new() } else { vo.iter().map(|&i| src.select[0][i]).collect() },
                if src.select[1].is_empty() { Vec::new() } else { eo.iter().map(|&i| src.select[1][i]).collect() },
                if src.select[2].is_empty() { Vec::new() } else { fo.iter().map(|&i| src.select[2][i]).collect() },
            ]
        };
        let attributes = gather_attributes(&src.attributes, [vo, eo, fo, co], skip_select);
        let part = IndexedMesh { positions, edges, face_sizes, corner_verts, corner_edges, select, attributes };
        part.validate()?;
        out.push(Some(part));
    }
    Ok(out)
}

/// Partition `src` into submeshes according to `spec` (by face labels, vertex labels, or connected
/// components), preserving source element order inside each part.
pub fn partition_mesh(src: &IndexedMesh, spec: &MeshPartition<'_>) -> Result<Vec<Option<IndexedMesh>>, String> {
    match *spec {
        MeshPartition::FaceLabels { labels, groups, skip_select } => {
            let nf = src.face_sizes.len();
            if labels.len() != nf {
                return Err(format!("partition_mesh: {} labels for {nf} faces", labels.len()));
            }
            let nv = src.positions.len();
            let ne = src.edges.len();
            let mut starts = Vec::with_capacity(nf);
            let mut at = 0usize;
            for &sz in &src.face_sizes {
                starts.push(at);
                at += sz;
            }
            let mut results = Vec::with_capacity(groups.len());
            for &val in groups {
                let mut f_order = Vec::new();
                let mut c_order = Vec::new();
                let mut used_v = vec![false; nv];
                let mut used_e = vec![false; ne];
                for (f, &lbl) in labels.iter().enumerate() {
                    if lbl == val {
                        f_order.push(f);
                        let s = starts[f];
                        let e = s + src.face_sizes[f];
                        for c in s..e {
                            c_order.push(c);
                            used_v[src.corner_verts[c]] = true;
                            used_e[src.corner_edges[c]] = true;
                        }
                    }
                }
                if f_order.is_empty() {
                    results.push(None);
                } else {
                    results.push(Some(extract_faces_by_order(src, &f_order, &c_order, &used_v, &used_e, skip_select)?));
                }
            }
            Ok(results)
        }
        MeshPartition::VertexLabels { labels, num_groups, skip_select } => {
            partition_by_vertex_labels(src, labels, num_groups, skip_select)
        }
        MeshPartition::ConnectedComponents { skip_select } => {
            let nv = src.positions.len();
            if nv == 0 {
                return Ok(Vec::new());
            }
            let labels = components::component_labels(&src.edges, nv)?;
            let num_groups = labels.iter().copied().max().map_or(0, |m| m + 1);
            partition_by_vertex_labels(src, &labels, num_groups, skip_select)
        }
    }
}
