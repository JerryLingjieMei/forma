//! `pf.ops.object`.

use super::{refuse, Returned::Nothing, IDENTITY};
use crate::operators;

operators! {
    /// Shade Smooth: `sharp_face` goes, and `sharp_edge` too unless the sharp edges are kept.
    fn shade_smooth(object, keep_sharp_edges: bool = true) {
        object.mesh.attributes.retain(|a| a.name != "sharp_face" && (keep_sharp_edges || a.name != "sharp_edge"));
        Ok(Nothing)
    }

    /// Shade Flat: `sharp_face` written anew on every face.
    fn shade_flat(object, keep_sharp_edges: bool = true) {
        object.mesh.attributes.retain(|a| a.name != "sharp_face" && (keep_sharp_edges || a.name != "sharp_edge"));
        object.mesh.fill_attribute("sharp_face".into(), "FACE".into(), "BOOLEAN".into(), 1, None, 1.0)?;
        Ok(Nothing)
    }

    /// Join another mesh object's elements after this one's; a layer only one of them has reads zero on the other.
    fn join(object, &other) {
        refuse("join", &[("moved objects", object.matrix != IDENTITY || other.matrix != IDENTITY), ("custom normals", object.has_custom_normals() || other.has_custom_normals())])?;
        object.mesh = object.mesh.joined(&other.mesh)?;
        Ok(Nothing)
    }
}
