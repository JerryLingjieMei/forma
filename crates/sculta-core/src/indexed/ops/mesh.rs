//! `pf.ops.mesh`: edit-mode operators. Each selects its mask (or everything), runs its kernel on the selection
//! unless a given mask is empty, and leaves the mesh as edit mode writes it back.

use super::{refuse, Mask, Object, Returned, Returned::Nothing, IDENTITY};
use crate::indexed::{bmesh, Values, bridge, connect, cut, hull, merge, normals, offset, poke, quads, smooth, spin, subset, transform};
use crate::math::Vec3;
use crate::operators;

type Vector = [f64; 3];
type Axes = [bool; 3];

const FREE: Axes = [false; 3];

fn custom_normals(operator: &str, object: &Object) -> Result<(), String> {
    refuse(operator, &[("custom normals", object.has_custom_normals())])
}

operators! {
    fn delete_geometry(object, vertex_mask: Mask = None, edge_mask: Mask = None, face_mask: Mask = None, r#type: String = "VERT".into()) {
        let default = match r#type.as_str() { "VERT" => "VERT", "EDGE" => "EDGE", _ => "FACE" };
        let chosen = object.select(vertex_mask, edge_mask, face_mask, default)?;
        if chosen.any {
            object.edit(|mesh| subset::delete(mesh, &r#type, chosen.domain, &chosen.mask))?;
        }
        Ok(Nothing)
    }

    /// The masked elements leave this object for a new one.
    fn separate_mask(object, vertex_mask: Mask = None, edge_mask: Mask = None, face_mask: Mask = None) {
        let given = [&vertex_mask, &edge_mask, &face_mask].into_iter().flatten().next();
        let any = given.map_or(!object.mesh.face_sizes.is_empty(), |mask| mask.contains(&true));
        refuse("separate_mask", &[("an empty mask separates nothing", !any)])?;
        let mut part = object.clone();
        let chosen = part.select(vertex_mask, edge_mask, face_mask, "FACE")?;
        object.mode = part.mode;
        object.mesh = part.mesh.clone();
        part.edit(|mesh| subset::duplicate(mesh, chosen.domain, &chosen.mask))?;
        object.edit(|mesh| subset::delete(mesh, "FACE", chosen.domain, &chosen.mask))?;
        Ok(Returned::Parts(vec![part.mesh]))
    }

    /// This object keeps its first connected part; the others become new ones. Blender's operator cancels on a single part.
    fn separate_loose(object) {
        let parts = bmesh::separate_loose(&object.mesh)?;
        refuse("separate_loose", &[("one part", parts.len() < 2)])?;
        let parts = parts.into_iter().map(|part| {
            let mut mesh = part.mesh;
            mesh.edit_mode_written().map(|()| mesh)
        });
        let mut parts = parts.collect::<Result<Vec<_>, _>>()?.into_iter();
        object.mesh = parts.next().unwrap_or_default();
        Ok(Returned::Parts(parts.collect()))
    }

    fn select_nth(object, domain: String => "FACE".into(), skip: i64 = 1, nth: i64 = 1, offset: i64 = 0) {
        refuse("select_nth", &[("no faces", object.mesh.face_sizes.is_empty())])?;
        object.select(None, None, Some(vec![true; object.mesh.face_sizes.len()]), "FACE")?;
        let active = object.active;
        object.edit(|mesh| bmesh::select_nth_faces(mesh, skip, nth, offset, active))?;
        Ok(Returned::Faces(object.selected("FACE")))
    }

    fn extrude_faces(object, face_mask: Mask = None, use_normal_flip: bool => false, use_dissolve_ortho_edges: bool => false, mirror: bool => false, value: Vector = [0.0; 3], orient_type: String => "GLOBAL".into(), constraint_axis: Axes => FREE) {
        let chosen = object.select(None, None, face_mask, "FACE")?;
        let by = Vec3::from_array(object.local(value));
        if chosen.any {
            object.edit(|mesh| offset::extrude_region(mesh, &chosen.mask, |_| by))?;
        }
        Ok(Nothing)
    }

    fn extrude_edges(object, edge_mask: Mask = None, use_normal_flip: bool => false, mirror: bool => false, value: Vector = [0.0; 3], orient_type: String => "GLOBAL".into(), constraint_axis: Axes => FREE) {
        let chosen = object.select(None, edge_mask, None, "EDGE")?;
        let by = Vec3::from_array(object.local(value));
        if chosen.any {
            object.edit(|mesh| offset::extrude_edges(mesh, &chosen.mask, by))?;
        }
        Ok(Nothing)
    }

    fn extrude_faces_shrink_fatten(object, use_normal_flip: bool => false, use_dissolve_ortho_edges: bool => false, mirror: bool => false, value: f64 = 0.0, use_even_offset: bool = false, snap: bool => false, use_accurate: bool = false, face_mask: Mask = None) {
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any {
            object.edit(|mesh| offset::extrude_shrink_fatten(mesh, &chosen.mask, value, use_even_offset))?;
        }
        Ok(Nothing)
    }

    /// Answers the inset faces: they keep their indices, and the rim follows every face.
    fn inset(object, face_mask: Mask = None, use_boundary: bool = true, use_even_offset: bool = true, use_relative_offset: bool = false, use_edge_rail: bool = false, thickness: f64 = 0.0, depth: f64 = 0.0, use_outset: bool => false, use_select_inset: bool => false, use_individual: bool = false, use_interpolate: bool => true) {
        refuse("inset", &[("use_edge_rail", use_edge_rail && !use_individual)])?;
        let mut inside = face_mask.clone().unwrap_or_else(|| vec![true; object.mesh.face_sizes.len()]);
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any {
            let options = offset::Inset { thickness, depth, individual: use_individual, even: use_even_offset, relative: use_relative_offset, boundary: use_boundary };
            object.edit(|mesh| offset::inset(mesh, &chosen.mask, options))?;
        }
        inside.resize(object.mesh.face_sizes.len(), false);
        Ok(Returned::Faces(inside))
    }

    fn subdivide(object, vertex_mask: Mask => None, edge_mask: Mask => None, face_mask: Mask = None, number_cuts: usize = 1, smoothness: f64 => 0.0, ngon: bool => true, quadcorner: String => "STRAIGHT_CUT".into(), fractal: f64 => 0.0, fractal_along_normal: f64 => 0.0, seed: i64 = 0) {
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any && number_cuts > 0 {
            object.edit(|mesh| cut::subdivide(mesh, &chosen.mask, number_cuts))?;
        }
        Ok(Nothing)
    }

    /// The plane is in world space; the object may be moved but not turned or scaled.
    fn bisect(object, face_mask: Mask = None, plane_co: Vector = [0.0; 3], plane_no: Vector = [1.0, 0.0, 0.0], use_fill: bool = false, clear_inner: bool = false, clear_outer: bool = false, threshold: f64 = 0.0001, flip: bool => false) {
        let at = object.matrix;
        refuse("bisect", &[("object matrix", (0..3).any(|r| at[r][..3] != IDENTITY[r][..3]))])?;
        let whole = face_mask.is_none();
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any {
            let origin = Vec3::from_array([0, 1, 2].map(|k| f64::from(plane_co[k] as f32 - at[k][3] as f32)));
            object.edit(|mesh| cut::bisect(mesh, &chosen.mask, whole, origin, Vec3::from_array(plane_no), use_fill, clear_inner, clear_outer, threshold))?;
            object.flush_selection();
        }
        Ok(Nothing)
    }

    fn quads_convert_to_tris(object, face_mask: Mask = None, quad_method: String = "BEAUTY".into(), ngon_method: String = "BEAUTY".into()) {
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any {
            object.edit(|mesh| cut::triangulate(mesh, &quad_method, ngon_method == "BEAUTY", 4, Some(&chosen.mask)))?;
        }
        Ok(Nothing)
    }

    fn tris_convert_to_quads(object, face_threshold: f64 = 0.698132, shape_threshold: f64 = 0.698132, uvs: bool => false, vcols: bool => false, seam: bool => false, sharp: bool => false, materials: bool => false, face_mask: Mask = None) {
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any {
            object.edit(|mesh| quads::tris_convert_to_quads(mesh, &chosen.mask, face_threshold, shape_threshold))?;
        }
        Ok(Nothing)
    }

    fn poke(object, face_mask: Mask = None, offset: f64 => 0.0, use_relative_offset: bool = false, center_mode: String = "MEDIAN_WEIGHTED".into()) {
        refuse("poke", &[("center_mode BOUNDS", center_mode == "BOUNDS")])?;
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any {
            object.edit(|mesh| poke::poke(mesh, &chosen.mask, &center_mode))?;
        }
        Ok(Nothing)
    }

    fn split_nonplanar_faces(object, face_mask: Mask = None, angle_limit_rad: f64 = 0.0872665) {
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any {
            object.edit(|mesh| connect::connect_verts_nonplanar(mesh, &chosen.mask, angle_limit_rad))?;
        }
        Ok(Nothing)
    }

    fn dissolve_limited(object, angle_limit: f64 = 0.0872665, use_dissolve_boundaries: bool => false, delimit: Vec<String> = vec!["NORMAL".into()], edge_mask: Mask = None) {
        refuse("dissolve_limited", &[("delimit", delimit.iter().any(|d| d != "NORMAL" && d != "SHARP"))])?;
        let mut chosen = object.select(None, edge_mask, None, "EDGE")?;
        // SHARP: an edge marked sharp stays, whatever the angle across it.
        if delimit.iter().any(|d| d == "SHARP") {
            if let Some(Values::Bool(sharp)) =
                object.mesh.attributes.iter().find(|a| a.name == "sharp_edge" && a.domain == "EDGE").map(|a| &a.values)
            {
                chosen.mask.iter_mut().zip(sharp).for_each(|(keep, &sharp)| *keep &= !sharp);
            }
        }
        object.edit(|mesh| merge::dissolve_limited(mesh, Some(&chosen.mask), angle_limit))?;
        Ok(Nothing)
    }

    fn dissolve_verts(object, vertex_mask: Mask = None, edge_mask: Mask => None, face_mask: Mask => None, use_face_split: bool => false, use_boundary_tear: bool => false) {
        let chosen = object.select(vertex_mask, None, None, "VERT")?;
        if chosen.any {
            object.edit(|mesh| merge::dissolve_verts(mesh, &chosen.mask))?;
        }
        Ok(Nothing)
    }

    fn unsubdivide(object, iterations: i64 = 2) {
        let chosen = object.select(None, None, None, "VERT")?;
        if chosen.any {
            object.edit(|mesh| merge::unsubdivide(mesh, &chosen.mask, iterations.max(1) as usize))?;
        }
        Ok(Nothing)
    }

    fn remove_doubles(object, vertex_mask: Mask => None, edge_mask: Mask => None, face_mask: Mask => None, threshold: f64 = 0.0001, use_unselected: bool = false, use_sharp_edge_from_normals: bool => false) {
        object.select(None, None, None, "VERT")?;
        object.edit(|mesh| merge::weld(mesh, threshold, None, false))?;
        Ok(Nothing)
    }

    fn edge_face_add(object, edge_mask: Mask = None) {
        object.select(None, edge_mask, None, "EDGE")?;
        let verts = object.selected("VERT");
        object.edit(|mesh| merge::edge_face_add(mesh, &verts))?;
        Ok(Nothing)
    }

    fn fill_holes(object, sides: usize = 4) {
        object.select(None, None, None, "VERT")?;
        object.edit(|mesh| merge::fill_holes(mesh, sides))?;
        Ok(Nothing)
    }

    fn bridge_edge_loops(object, edge_mask: Mask = None, r#type: String => "SINGLE".into(), use_merge: bool => false, merge_factor: f64 = 0.5, twist_offset: i64 => 0, number_cuts: i64 => 0, interpolation: String = "PATH".into(), smoothness: f64 = 1.0, profile_shape_factor: f64 = 0.0, profile_shape: String = "SMOOTH".into()) {
        let chosen = object.select(None, edge_mask, None, "EDGE")?;
        if chosen.any {
            object.edit(|mesh| bridge::bridge_edge_loops(mesh, &chosen.mask))?;
        }
        Ok(Nothing)
    }

    /// Duplicates about the world axis through the origin.
    fn spin(object, vertex_mask: Mask => None, steps: usize = 12, dupli: bool = false, angle: f64 = 1.5708, use_auto_merge: bool = true, use_normal_flip: bool = false, center: Vector => [0.0; 3], axis: Vector = [0.0, 0.0, 1.0]) {
        let axis = axis.map(|x| x.clamp(-1.0, 1.0));
        refuse("spin", &[("dupli=False", !dupli), ("a moved object", object.matrix != IDENTITY), ("zero axis", axis == [0.0; 3]), ("steps", steps < 1)])?;
        object.select(None, None, None, "VERT")?;
        object.edit(|mesh| spin::spin_duplicate(mesh, steps, angle, axis))?;
        Ok(Nothing)
    }

    fn convex_hull(object, vertex_mask: Mask => None, delete_unused: bool => true, use_existing_faces: bool = true, make_holes: bool => false, join_triangles: bool = true, face_threshold: f64 = 0.698132, shape_threshold: f64 = 0.698132, uvs: bool = false, vcols: bool = false, seam: bool = false, sharp: bool = false, materials: bool = false) {
        object.select(None, None, None, "VERT")?;
        object.edit(|mesh| hull::convex_hull(mesh, join_triangles.then_some((face_threshold, shape_threshold))))?;
        Ok(Nothing)
    }

    fn mark_sharp(object, clear: bool = false, use_verts: bool => false, edge_mask: Mask = None) {
        let chosen = object.select(None, edge_mask, None, "EDGE")?;
        if chosen.any {
            let edges = object.selected("EDGE");
            object.mesh.fill_attribute("sharp_edge".into(), "EDGE".into(), "BOOLEAN".into(), 1, Some(&edges), f64::from(!clear))?;
            object.mesh.edit_mode_written()?;
        }
        Ok(Nothing)
    }

    fn flip_normals(object, face_mask: Mask = None, only_clnors: bool = false) {
        if only_clnors {
            custom_normals("flip_normals", object)?;
        }
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any && !only_clnors {
            object.edit(|mesh| transform::flip_faces(mesh, &chosen.mask))?;
        }
        Ok(Nothing)
    }

    fn normals_make_consistent(object, face_mask: Mask = None, inside: bool = false) {
        custom_normals("normals_make_consistent", object)?;
        let chosen = object.select(None, None, face_mask, "FACE")?;
        if chosen.any {
            object.edit(|mesh| normals::recalc_normals(mesh, &chosen.mask, inside))?;
        }
        Ok(Nothing)
    }

    /// `falloff` moves the vertices within `size` of the selection too, by the named proportional curve.
    fn r#move(object, value: Vector = [0.0; 3], vertex_mask: Mask = None, edge_mask: Mask = None, face_mask: Mask = None, orient_type: String => "GLOBAL".into(), constraint_axis: Axes => FREE, mirror: bool => false, falloff: Option<String> = None, size: f64 = 1.0, connected: bool => false, projected: bool => false) {
        refuse("move", &[("proportional RANDOM", falloff.as_deref() == Some("RANDOM"))])?;
        if object.select(vertex_mask, edge_mask, face_mask, "VERT")?.any {
            let verts = object.selected("VERT");
            object.edit(|mesh| transform::translate(mesh, &verts, value, falloff.as_deref().map(|falloff| (falloff, size))))?;
        }
        Ok(Nothing)
    }

    fn rotate(object, value: f64 = 0.0, vertex_mask: Mask = None, edge_mask: Mask = None, face_mask: Mask = None, orient_axis: String = "Z".into(), orient_type: String => "GLOBAL".into(), constraint_axis: Axes => FREE, mirror: bool => false) {
        let axis = ["X", "Y", "Z"].iter().position(|axis| *axis == orient_axis);
        refuse("rotate", &[("object transform", object.matrix != IDENTITY), ("orient_axis", axis.is_none())])?;
        if object.select(vertex_mask, edge_mask, face_mask, "VERT")?.any {
            let verts = object.selected("VERT");
            object.edit(|mesh| transform::rotate(mesh, &verts, axis.unwrap_or(2), value))?;
        }
        Ok(Nothing)
    }

    fn vertices_smooth(object, vertex_mask: Mask = None, factor: f64 = 0.5, repeat: usize = 1, xaxis: bool = true, yaxis: bool = true, zaxis: bool = true) {
        let chosen = object.select(vertex_mask, None, None, "VERT")?;
        if chosen.any {
            object.edit(|mesh| smooth::vertices_smooth(mesh, &chosen.mask, factor, repeat, [xaxis, yaxis, zaxis]))?;
        }
        Ok(Nothing)
    }

    /// The vertices by a 3x4 `matrix`; one that mirrors flips the faces.
    fn affine(object, matrix: super::Matrix = IDENTITY) {
        object.modify(|mesh| transform::affine(mesh, matrix))?;
        Ok(Nothing)
    }
}
