//! `pf.nodes.geo`: Geometry Nodes that edit a mesh object in place; a `selection` names a boolean attribute.

use super::{Object, Returned::Nothing};
use crate::indexed::{merge, subset, Values};
use crate::operators;

fn named(object: &Object, selection: &str) -> Result<Vec<bool>, String> {
    match object.mesh.attributes.iter().find(|a| a.name == selection).map(|a| &a.values) {
        Some(Values::Bool(values)) => Ok(values.clone()),
        _ => Err(format!("unsupported: selection {selection} is not a boolean attribute")),
    }
}

operators! {
    /// Delete Geometry on faces: the others and only the elements they use stay.
    fn delete_geometry(object, selection: String = String::new()) {
        let faces = named(object, &selection)?;
        object.modify(|mesh| subset::delete(mesh, "ALL", "FACE", &faces))?;
        Ok(Nothing)
    }

    /// Join Geometry: another mesh's elements after this one's, both as their own objects place them.
    fn join_geometry(object, &other) {
        object.mesh = object.mesh.joined(&other.mesh)?;
        Ok(Nothing)
    }

    /// Merge by Distance in `ALL` mode.
    fn merge_by_distance(object, selection: String = String::new(), distance: f64 = 0.001) {
        let verts = named(object, &selection)?;
        object.modify(|mesh| merge::weld(mesh, distance, Some(&verts), true))?;
        Ok(Nothing)
    }
}
