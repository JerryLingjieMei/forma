//! A function-level run: one input mesh through mesh operations in order, in one call.
//!
//! Each step is a mesh operation (`apply`) on the previous step's whole mesh: topology, selection
//! and every attribute. An `edit` step is an edit-mode operator, written back as BMesh writes it
//! (`IndexedMesh::edit_mode_written`). A `join` step appends another mesh (`IndexedMesh::joined`).

use super::{apply_with, mesh_arg, IndexedMesh, Ops, Unpacked, Values};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
pub struct Step {
    pub op: String,
    #[serde(default)]
    pub args: Vec<Value>,
    #[serde(default)]
    pub edit: bool,
}

/// `mesh` after every step of `steps`, in order. An argument `{"selection": "VERT" | "EDGE" |
/// "FACE"}` is the mesh's own selection of that domain when its step runs, `{"attribute": name}`
/// the values of its boolean attribute `name`; a `join` step's one argument is a mesh (`input`
/// resolves a packed one).
pub fn run(mesh: IndexedMesh, steps: Vec<Step>, input: &Unpacked) -> Result<IndexedMesh, String> {
    run_with(mesh, steps, input, &|_, _, _, _| None)
}

/// [`run`] where `ops` answers a step first (see [`super::apply_with`]).
pub fn run_with(mut mesh: IndexedMesh, steps: Vec<Step>, input: &Unpacked, ops: &Ops) -> Result<IndexedMesh, String> {
    mesh.validate()?;
    for step in steps {
        if step.op == "join" {
            let [other]: [Value; 1] = step.args.try_into().map_err(|_| "join takes one mesh".to_string())?;
            mesh = mesh.joined(&mesh_arg(other, input)?)?;
            continue;
        }
        let args = step.args.iter().map(|arg| selection(arg, &mesh)).collect::<Result<Vec<Value>, String>>()?;
        if step.op.starts_with("attribute_") {
            for (select, count) in mesh.select.iter_mut().zip([mesh.positions.len(), mesh.edges.len(), mesh.face_sizes.len()]) {
                select.resize(count, false);
            }
            mesh.edit_attribute(&step.op, args)?;
            if step.edit {
                mesh.edit_mode_written()?;
            }
            continue;
        }
        let mut result = apply_with(&step.op, &mesh, args, input, ops)?;
        if step.edit {
            result.new_faces_flat()?;
            result.mesh.edit_mode_written()?;
        }
        mesh = result.mesh;
    }
    Ok(mesh)
}

fn selection(arg: &Value, mesh: &IndexedMesh) -> Result<Value, String> {
    if let Some(name) = arg.as_object().filter(|o| o.len() == 1).and_then(|o| o.get("attribute")) {
        return match mesh.attributes.iter().find(|a| Some(a.name.as_str()) == name.as_str()).map(|a| &a.values) {
            Some(Values::Bool(values)) => Ok(Value::from(values.clone())),
            _ => Err(format!("unsupported: chain selection from attribute {name}, not a boolean attribute")),
        };
    }
    let Some(domain) = arg.as_object().filter(|o| o.len() == 1).and_then(|o| o.get("selection")) else {
        return Ok(arg.clone());
    };
    let d = ["VERT", "EDGE", "FACE"].iter().position(|&x| Some(x) == domain.as_str()).ok_or_else(|| format!("chain: selection of {domain}"))?;
    let count = [mesh.positions.len(), mesh.edges.len(), mesh.face_sizes.len()][d];
    let table = &mesh.select[d];
    Ok(Value::from(if table.is_empty() { vec![false; count] } else { table.clone() }))
}
