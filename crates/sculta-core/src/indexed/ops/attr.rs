//! Attribute layers of a mesh.

use super::Returned::Nothing;
use crate::operators;

operators! {
    /// Add layer `name` of zeros unless the mesh has it.
    fn add(object, name: String = String::new(), domain: String = "POINT".into(), data_type: String = "FLOAT".into(), width: usize = 1) {
        object.mesh.attribute(name, domain, data_type, width)?;
        Ok(Nothing)
    }

    fn remove(object, name: String = String::new()) {
        object.mesh.attributes.retain(|a| a.name != name);
        Ok(Nothing)
    }

    /// Set the masked elements of layer `name` to `value`, the layer added as zeros when missing.
    fn fill(object, name: String = String::new(), domain: String = "POINT".into(), data_type: String = "FLOAT".into(), width: usize = 1, mask: super::Mask = None, value: f64 = 0.0) {
        object.mesh.fill_attribute(name, domain, data_type, width, mask.as_deref(), value)?;
        Ok(Nothing)
    }
}
