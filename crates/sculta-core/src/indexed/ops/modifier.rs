//! `pf.ops.modifier`: modifiers applied to a mesh object.

use super::{refuse, Object, Returned::Nothing, IDENTITY};
use crate::indexed::{bevel, bmesh, cut, decimate, merge, offset, skin as skinned, smooth as smoothed, subsurf, transform};
use crate::math::Vec3;
use crate::operators;

type Axes = [bool; 3];

/// A vertex group: the weight of every vertex, `None` for the whole mesh.
type Weights = Option<Vec<f32>>;

const NONE: Axes = [false; 3];

/// The mesh's extent along X, the default spacing of an array.
fn width(object: &Object) -> f64 {
    let (low, high) = object.mesh.positions.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), p| (low.min(p[0]), high.max(p[0])));
    if low <= high { high - low } else { 0.0 }
}

operators! {
    fn array(object, count: usize = 2, constant_offset_displace: Option<[f64; 3]> = None, merge_threshold: f64 => 0.0) {
        let step = constant_offset_displace.unwrap_or_else(|| [width(object), 0.0, 0.0]);
        object.modify(|mesh| transform::array(mesh, count, Vec3::from_array(step)))?;
        Ok(Nothing)
    }

    fn mirror(object, use_axis: Axes = [true, false, false], use_bisect_axis: Axes = NONE, use_bisect_flip_axis: Axes = NONE, merge_threshold: f64 = 0.0) {
        object.modify(|mesh| transform::mirror(mesh, use_axis, use_bisect_axis, use_bisect_flip_axis, (merge_threshold > 0.0).then_some(merge_threshold)))?;
        Ok(Nothing)
    }

    /// `NON_MANIFOLD` is the complex mode, which always evens its thickness.
    fn solidify(object, thickness: f64 = 0.01, offset: f64 = -1.0, solidify_mode: String = "EXTRUDE".into(), use_even_offset: bool = false, use_quality_normals: bool = false, thickness_clamp: f64 = 0.0, use_thickness_angle_clamp: bool = false, use_rim: bool = true, use_rim_only: bool = false, use_flip_normals: bool => false, material_offset: i64 => 0, material_offset_rim: i64 => 0, nonmanifold_thickness_mode: String = "CONSTRAINTS".into(), nonmanifold_boundary_mode: String = "NONE".into(), nonmanifold_merge_threshold: f64 = 0.0001) {
        let simple = solidify_mode == "EXTRUDE";
        let even = nonmanifold_thickness_mode == "CONSTRAINTS";
        refuse("solidify", &[
            ("solidify_mode", !simple && solidify_mode != "NON_MANIFOLD"),
            ("use_even_offset", simple && use_even_offset),
            ("use_quality_normals", simple && use_quality_normals),
            ("nonmanifold_thickness_mode", !simple && !even && nonmanifold_thickness_mode != "FIXED"),
            ("nonmanifold_boundary_mode", !simple && nonmanifold_boundary_mode != "NONE"),
        ])?;
        if !object.mesh.face_sizes.is_empty() {
            object.mesh.attribute("material_index".into(), "FACE".into(), "INT".into(), 1)?;
        }
        let complex = (!simple).then_some((nonmanifold_merge_threshold, even));
        object.modify(|mesh| offset::solidify(mesh, thickness, offset, use_rim, use_rim_only, thickness_clamp, use_thickness_angle_clamp, complex))?;
        Ok(Nothing)
    }

    fn triangulate(object, quad_method: String = "BEAUTY".into(), ngon_method: String = "BEAUTY".into(), min_vertices: usize = 4) {
        object.modify(|mesh| cut::triangulate(mesh, &quad_method, ngon_method == "BEAUTY", min_vertices.max(4), None))?;
        Ok(Nothing)
    }

    fn weld(object, merge_threshold: f64 = 0.001, mode: String => "ALL".into()) {
        object.modify(|mesh| merge::weld(mesh, merge_threshold, None, true))?;
        Ok(Nothing)
    }

    fn edge_split(object, use_edge_angle: bool = true, split_angle: f64 = 0.523599) {
        object.modify(|mesh| bmesh::edge_split(mesh, use_edge_angle, split_angle, true))?;
        Ok(Nothing)
    }

    fn decimate_collapse(object, ratio: f64 = 0.5) {
        object.modify(|mesh| decimate::decimate_collapse(mesh, ratio))?;
        Ok(Nothing)
    }

    /// Skin with each vertex's radii and root flag, which Blender keeps on the mesh.
    fn skin(object, radius: Vec<[f64; 2]> = Vec::new(), root: Vec<bool> = Vec::new(), use_smooth_shade: bool = true) {
        let kernel = |mesh: &crate::indexed::IndexedMesh| skinned::skin(mesh, &radius, &root);
        if use_smooth_shade { object.modify(kernel)? } else { object.edit(kernel)? }
        Ok(Nothing)
    }

    fn subdivide_surface(object, levels: usize = 2, subdivision_type: String => "CATMULL_CLARK".into(), boundary_smooth: String => "ALL".into(), uv_smooth: String => "PRESERVE_BOUNDARIES".into(), use_creases: bool = true, quality: i64 = 3) {
        refuse("subdivide_surface", &[("crease attributes", use_creases && object.mesh.attributes.iter().any(|a| a.name.starts_with("crease_")))])?;
        if levels > 0 {
            object.modify(|mesh| subsurf::subdivision_surface(mesh, levels))?;
        }
        Ok(Nothing)
    }

    fn smooth(object, iterations: usize = 1, factor: f64 = 0.5) {
        object.modify(|mesh| smoothed::smooth_modifier(mesh, iterations, factor))?;
        Ok(Nothing)
    }

    /// Displace every vertex alike: along an axis, or along its own normal.
    fn displacement(object, texture: Option<String> => None, strength: f64 = 1.0, mid_level: f64 = 0.5, direction: String = "NORMAL".into(), space: String = "LOCAL".into(), texture_coords: String = "LOCAL".into(), texture_coords_object: Option<String> => None, uv_layer: String = String::new(), vertex_group: Weights => None, invert_vertex_group: bool = false, texture_coords_bone: String = String::new()) {
        let axis = ["X", "Y", "Z", "NORMAL"].iter().position(|d| *d == direction);
        refuse("displacement", &[("direction", axis.is_none()), ("space", direction != "NORMAL" && space != "LOCAL")])?;
        object.modify(|mesh| smoothed::displace(mesh, axis.unwrap_or(3), strength, mid_level))?;
        Ok(Nothing)
    }

    /// Move each vertex by its weight onto the nearest point of `target`; the options that only the projecting methods
    /// read are ignored, as Blender ignores them.
    fn shrinkwrap(object, &target, wrap_method: String => "NEAREST_SURFACEPOINT".into(), wrap_mode: String = "ON_SURFACE".into(), offset: f64 => 0.0, vertex_group: Weights = None, invert_vertex_group: bool = false, subsurf_levels: usize = 0, project_limit: f64 = 0.0, use_project_x: bool = false, use_project_y: bool = false, use_project_z: bool = false, use_negative_direction: bool = false, use_positive_direction: bool = true, use_invert_cull: bool = false, cull_face: String = "OFF".into(), auxiliary_target: Option<String> => None) {
        refuse("shrinkwrap", &[
            ("wrap_mode", !["ON_SURFACE", "OUTSIDE_SURFACE", "ABOVE_SURFACE"].contains(&wrap_mode.as_str())),
            ("transforms", object.matrix != IDENTITY || target.matrix != IDENTITY),
        ])?;
        let weights = vertex_group.map(|weights| if invert_vertex_group { weights.into_iter().map(|w| 1.0 - w).collect() } else { weights });
        object.modify(|mesh| smoothed::shrinkwrap(mesh, &target.mesh, weights))?;
        Ok(Nothing)
    }

    /// Bevel the edges named by a width attribute.
    fn mesh_bevel(object, width_attribute: String = String::new(), segments: usize = 1, shape: f64 = 0.5) {
        object.modify(|mesh| bevel::bevel_edges(mesh, &width_attribute, segments, shape as f32))?;
        Ok(Nothing)
    }
}
