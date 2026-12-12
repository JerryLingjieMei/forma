//! Element subsets: Blender's selection flush, delete contexts, separating a selection and loose parts.
//! Survivors keep their order, edge orientation and corner order.

use super::{check, IndexedMesh, Sourced};

/// The vertices and edges of the flagged faces.
fn face_elements(mesh: &IndexedMesh, faces: &[bool]) -> (Vec<bool>, Vec<bool>) {
    let (mut verts, mut edges) = (vec![false; mesh.positions.len()], vec![false; mesh.edges.len()]);
    for range in mesh.faces().into_iter().enumerate().filter(|&(f, _)| faces[f]).map(|(_, r)| r) {
        for c in range {
            verts[mesh.corner_verts[c]] = true;
            edges[mesh.corner_edges[c]] = true;
        }
    }
    (verts, edges)
}

/// `mesh`'s selected vertices and edges as a BMesh made from it holds them
/// (`BM_mesh_bm_from_me`): a selected edge selects its vertices, a selected face its vertices
/// and edges.
pub(crate) fn flushed_down(mesh: &IndexedMesh) -> (Vec<bool>, Vec<bool>) {
    let faces: Vec<bool> = (0..mesh.face_sizes.len()).map(|f| mesh.select[2].get(f) == Some(&true)).collect();
    let (mut verts, mut edges) = face_elements(mesh, &faces);
    for (e, &[a, b]) in mesh.edges.iter().enumerate().filter(|&(e, _)| mesh.select[1].get(e) == Some(&true)) {
        edges[e] = true;
        verts[a] = true;
        verts[b] = true;
    }
    for (v, picked) in verts.iter_mut().enumerate() {
        *picked |= mesh.select[0].get(v) == Some(&true);
    }
    (verts, edges)
}

/// The vertices, edges and faces a `domain` mask selects once edit mode flushes it: faces select
/// their edges and vertices, edges their vertices and every face whose edges all are, vertices
/// every edge and face whose vertices all are.
pub(crate) fn selection(mesh: &IndexedMesh, domain: &str, mask: &[bool]) -> Result<(Vec<bool>, Vec<bool>, Vec<bool>), String> {
    let ranges = mesh.faces();
    let all_of = |picked: &[bool], table: &[usize]| -> Vec<bool> { ranges.iter().map(|r| table[r.clone()].iter().all(|&x| picked[x])).collect() };
    match domain {
        "VERT" => {
            check(mask, mesh.positions.len(), domain)?;
            let edges = mesh.edges.iter().map(|&[a, b]| mask[a] && mask[b]).collect();
            Ok((mask.to_vec(), edges, all_of(mask, &mesh.corner_verts)))
        }
        "EDGE" => {
            check(mask, mesh.edges.len(), domain)?;
            let mut verts = vec![false; mesh.positions.len()];
            for &[a, b] in mesh.edges.iter().zip(mask).filter(|(_, &m)| m).map(|(e, _)| e) {
                verts[a] = true;
                verts[b] = true;
            }
            Ok((verts, mask.to_vec(), all_of(mask, &mesh.corner_edges)))
        }
        "FACE" => {
            check(mask, mesh.face_sizes.len(), domain)?;
            let (verts, edges) = face_elements(mesh, mask);
            Ok((verts, edges, mask.to_vec()))
        }
        _ => Err(format!("forma selection: unknown domain {domain}")),
    }
}

/// `mesh.delete(type=context)` on the flushed selection of one `domain` mask: `VERT` removes the
/// selected vertices and what uses them, `EDGE` the selected edges, their faces and the vertices
/// left loose, `FACE` the selected faces and their elements no other face or edge keeps,
/// `EDGE_FACE` the selected edges and faces, `ONLY_FACE` the faces alone. `ALL` on `FACE` is the
/// Delete Geometry node (`mesh_copy_selection`): the other faces and only the elements they use stay,
/// selection layers carried as attributes.
pub fn delete(mesh: &IndexedMesh, context: &str, domain: &str, mask: &[bool]) -> Result<Sourced, String> {
    mesh.validate()?;
    if context == "ALL" {
        if domain != "FACE" {
            return Err(format!("unsupported: Delete Geometry on {domain}"));
        }
        check(mask, mesh.face_sizes.len(), domain)?;
        let faces: Vec<bool> = mask.iter().map(|&x| !x).collect();
        let (verts, edges) = face_elements(mesh, &faces);
        return Ok(Sourced::identity(mesh).retain(&verts, &edges, &faces));
    }
    let (sv, se, sf) = selection(mesh, domain, mask)?;
    let not = |m: &[bool]| m.iter().map(|&x| !x).collect::<Vec<bool>>();
    let (nv, ne, nf) = (mesh.positions.len(), mesh.edges.len(), mesh.face_sizes.len());
    let (verts, edges, faces) = match context {
        "VERT" => (not(&sv), vec![true; ne], vec![true; nf]),
        "EDGE" => {
            let mut verts = vec![true; nv];
            let mut used = vec![false; nv];
            for (e, edge) in mesh.edges.iter().enumerate() {
                for &v in edge {
                    if se[e] {
                        verts[v] = false;
                    } else {
                        used[v] = true;
                    }
                }
            }
            (verts.iter().zip(&used).map(|(&k, &u)| k || u).collect(), not(&se), vec![true; nf])
        }
        "FACE" => {
            let (gone_verts, gone_edges) = face_elements(mesh, &sf);
            let (_, kept_face_edges) = face_elements(mesh, &not(&sf));
            let edges: Vec<bool> = (0..ne).map(|e| !gone_edges[e] || kept_face_edges[e]).collect();
            let mut verts = not(&gone_verts);
            for edge in mesh.edges.iter().zip(&edges).filter(|(_, &kept)| kept).map(|(edge, _)| edge) {
                verts[edge[0]] = true;
                verts[edge[1]] = true;
            }
            (verts, edges, not(&sf))
        }
        "EDGE_FACE" => (vec![true; nv], not(&se), not(&sf)),
        "ONLY_FACE" => (vec![true; nv], vec![true; ne], not(&sf)),
        _ => return Err(format!("forma delete: unknown context {context}")),
    };
    Ok(unselected(Sourced::identity(mesh).retain(&verts, &edges, &faces)))
}

/// `result` with nothing selected, as Blender's delete and separate leave it.
fn unselected(mut result: Sourced) -> Sourced {
    result.select_faces(vec![false; result.mesh.face_sizes.len()]);
    result
}

/// What `mesh.separate(type="SELECTED")` moves into the new object: the flushed selection of one
/// `domain` mask.
pub fn duplicate(mesh: &IndexedMesh, domain: &str, mask: &[bool]) -> Result<Sourced, String> {
    mesh.validate()?;
    let (verts, edges, faces) = selection(mesh, domain, mask)?;
    Ok(unselected(Sourced::identity(mesh).retain(&verts, &edges, &faces)))
}

/// `mesh.separate(type="LOOSE")`: one mesh per edge-connected part, ordered by lowest vertex.
pub fn separate_loose(mesh: &IndexedMesh) -> Result<Vec<Sourced>, String> {
    mesh.validate()?;
    let mut root: Vec<usize> = (0..mesh.positions.len()).collect();    for &[a, b] in &mesh.edges {
        super::components::union(&mut root, a, b);
    }
    let part: Vec<usize> = (0..root.len()).map(|v| super::components::find(&mut root, v)).collect();
    let all = Sourced::identity(mesh);
    let ranges = mesh.faces();
    let parts = (0..part.len()).filter(|&v| part[v] == v);
    Ok(parts
        .map(|p| {
            let verts: Vec<bool> = part.iter().map(|&q| q == p).collect();
            let edges: Vec<bool> = mesh.edges.iter().map(|e| verts[e[0]]).collect();
            let faces: Vec<bool> = ranges.iter().map(|r| verts[mesh.corner_verts[r.start]]).collect();
            let mut piece = all.retain(&verts, &edges, &faces);
            piece.settle_select(mesh);
            piece
        })
        .collect())
}

/// Procfunc's edit-mode entry (`edit_selection`): each table is its mask, or every element when
/// no mask is given and none otherwise; a given mask's domain becomes the select mode, flushed
/// down (edges select their vertices, faces their vertices and edges) and then up
/// (`BM_mesh_select_mode_flush_ex`).
pub fn select(mesh: &IndexedMesh, vert: Option<Vec<bool>>, edge: Option<Vec<bool>>, face: Option<Vec<bool>>) -> Result<Sourced, String> {
    mesh.validate()?;
    let mode = [vert.is_some(), edge.is_some(), face.is_some()];
    let none = !mode.iter().any(|&m| m);
    let counts = [mesh.positions.len(), mesh.edges.len(), mesh.face_sizes.len()];
    let [mut verts, mut edges, mut faces] = [vert, edge, face].into_iter().zip(counts).map(|(mask, n)| mask.unwrap_or_else(|| vec![none; n])).collect::<Vec<_>>().try_into().unwrap();
    for (mask, (n, what)) in [&verts, &edges, &faces].into_iter().zip(counts.into_iter().zip(["VERT", "EDGE", "FACE"])) {
        check(mask, n, what)?;
    }
    if mode[1] && !mode[0] {
        for &[a, b] in mesh.edges.iter().zip(&edges).filter(|(_, &m)| m).map(|(e, _)| e) {
            verts[a] = true;
            verts[b] = true;
        }
    }
    if mode[2] && !(mode[0] || mode[1]) {
        let (on_verts, on_edges) = face_elements(mesh, &faces);
        verts.iter_mut().zip(on_verts).for_each(|(v, on)| *v |= on);
        edges.iter_mut().zip(on_edges).for_each(|(e, on)| *e |= on);
    }
    if mode[0] {
        edges = mesh.edges.iter().map(|&[a, b]| verts[a] && verts[b]).collect();
    }
    if mode[0] || mode[1] {
        faces = mesh.faces().into_iter().map(|r| mesh.corner_edges[r].iter().all(|&e| edges[e])).collect();
    }
    let mut out = Sourced::identity(mesh);
    out.select = [Some(verts), Some(edges), Some(faces)];
    Ok(out)
}
