//! `pf.ops.uv`.

use super::{refuse, Mask, Returned::Nothing};
use crate::indexed::cube_uv;
use crate::operators;

operators! {
    /// Cube Project over every face with the default cube size: layer `uv_name` made anew.
    fn cube_project(object, vertex_mask: Mask => None, edge_mask: Mask => None, face_mask: Mask => None, uv_name: String = "UVMap".into(), cube_size: f64 => 1.0, correct_aspect: bool = true, clip_to_bounds: bool => false, scale_to_bounds: bool => false) {
        refuse("cube_project", &[("no faces", object.mesh.face_sizes.is_empty())])?;
        object.mesh.attributes.retain(|a| a.name != uv_name);
        let faces = object.select(None, None, None, "FACE")?.mask;
        cube_uv::cube_project(&mut object.mesh, &uv_name, &faces)?;
        object.mesh.edit_mode_written()?;
        Ok(Nothing)
    }
}
