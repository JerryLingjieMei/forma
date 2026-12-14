//! `bmesh.ops` operators the library calls without edit mode's selection.

use super::{refuse, Returned::Nothing};
use crate::indexed::{cut, merge};
use crate::math::Vec3;
use crate::operators;

operators! {
    /// `bmesh.ops.bisect_plane` over the whole mesh for each local `(origin, normal)` plane, in order.
    fn bisect_planes(object, planes: Vec<([f64; 3], [f64; 3])> = Vec::new(), threshold: f64 = 0.0001) {
        refuse("bisect_planes", &[("custom normals", object.has_custom_normals())])?;
        object.select(None, None, None, "FACE")?;
        for (origin, normal) in planes {
            let faces = object.selected("FACE");
            let origin = origin.map(|x| f64::from(x as f32));
            object.edit(|mesh| cut::bisect(mesh, &faces, true, Vec3::from_array(origin), Vec3::from_array(normal), false, false, false, threshold))?;
        }
        object.flush_selection();
        Ok(Nothing)
    }

    /// `bmesh.ops.holes_fill` over the flagged boundary edges.
    fn holes_fill(object, edge_mask: Vec<bool> = Vec::new(), sides: usize = 0) {
        object.edit(|mesh| merge::holes_fill(mesh, Some(&edge_mask), sides))?;
        Ok(Nothing)
    }

    /// `bmesh.ops.subdivide_edges` with grid fill.
    fn subdivide_edges(object, edge_mask: Vec<bool> = Vec::new(), number_cuts: usize = 1) {
        object.edit(|mesh| cut::subdivide_edges(mesh, &edge_mask, number_cuts))?;
        Ok(Nothing)
    }
}
