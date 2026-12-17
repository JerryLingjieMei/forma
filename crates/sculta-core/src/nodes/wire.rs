//! A node graph as JSON, the form a host sends it in: `{"nodes": [node...], "output": value}`, each node
//! `{"kind", "inputs": [{"socket", "index", "value"}], "attrs": {name: value}}` and naming only nodes before it. A value is
//! `null`, a boolean, a number (an integer stays one), a string, an array of numbers (a vector), `{"node": k}`,
//! `{"output": [k, socket]}`, `{"list": [value...]}` (a multi-input's links), `{"values": [value...]}` (a constant
//! list), `{"material": id}`, `{"curves": ...}` (POLY splines, [`curves`]) or `{"mesh": ..., "materials": [id...]}`, a mesh
//! the host resolves with its material slots (`-1` an empty slot).

use super::curves::Curves;
use super::{Const, Error, Geometry, In, Mesh, Node, R};
use serde_json::Value;
use std::rc::Rc;

/// The graph's output value, its meshes read by `mesh`.
pub fn graph(json: &Value, mesh: &mut dyn FnMut(&Value) -> Result<Mesh, String>) -> R<In> {
    let mut nodes: Vec<Rc<Node>> = vec![];
    for n in json["nodes"].as_array().ok_or_else(|| Error::Type("a graph's nodes are a list".into()))? {
        let kind = n["kind"].as_str().ok_or_else(|| Error::Type("a node is named by its kind".into()))?.to_string();
        let mut inputs = vec![];
        for i in n["inputs"].as_array().into_iter().flatten() {
            let (Some(name), Some(index)) = (i["socket"].as_str(), i["index"].as_u64()) else { return Err(Error::Type("an input is {socket, index, value}".into())) };
            inputs.push((name.to_string(), index as usize, value(&i["value"], &nodes, mesh)?));
        }
        let mut attrs = vec![];
        for (name, a) in n["attrs"].as_object().into_iter().flatten() {
            attrs.push((name.clone(), value(a, &nodes, mesh)?));
        }
        nodes.push(Rc::new(Node { kind, inputs, attrs }));
    }
    value(&json["output"], &nodes, mesh)
}

fn value(v: &Value, nodes: &[Rc<Node>], mesh: &mut dyn FnMut(&Value) -> Result<Mesh, String>) -> R<In> {
    let node = |k: &Value| k.as_u64().and_then(|k| nodes.get(k as usize).cloned()).ok_or_else(|| Error::Type(format!("no node {k}")));
    Ok(match v {
        Value::Null => In::Value(Const::None),
        Value::Bool(b) => In::Value(Const::Bool(*b)),
        Value::Number(n) => In::Value(n.as_i64().map_or_else(|| Const::Float(n.as_f64().unwrap_or(0.0)), Const::Int)),
        Value::String(s) => In::Value(Const::Text(s.clone())),
        Value::Array(items) => In::Value(Const::Vector(items.iter().map(|x| x.as_f64().ok_or_else(|| Error::Type("a vector holds numbers".into()))).collect::<R<_>>()?)),
        Value::Object(o) if o.contains_key("mesh") => {
            let mut m = mesh(&o["mesh"]).map_err(Error::Value)?;
            if let Some(slots) = o.get("materials") {
                m.materials = serde_json::from_value(slots.clone()).map_err(|e| Error::Type(format!("a mesh's materials are ids: {e}")))?;
            }
            In::Value(Const::Geometry(Geometry::Mesh(Rc::new(m))))
        }
        Value::Object(o) => match o.iter().next() {
            Some((k, x)) if k == "node" => In::Node(node(x)?),
            Some((k, x)) if k == "output" => In::Output(node(&x[0])?, x[1].as_str().ok_or_else(|| Error::Type("an output is [node, socket]".into()))?.to_string()),
            Some((k, Value::Array(items))) if k == "list" => In::List(items.iter().map(|x| value(x, nodes, mesh)).collect::<R<_>>()?),
            Some((k, Value::Array(items))) if k == "values" => In::Value(Const::List(
                items
                    .iter()
                    .map(|x| match value(x, nodes, mesh)? {
                        In::Value(c) => Ok(c),
                        _ => Err(Error::Type("a constant list holds constants".into())),
                    })
                    .collect::<R<_>>()?,
            )),
            Some((k, x)) if k == "material" => In::Value(Const::Material(x.as_i64().ok_or_else(|| Error::Type("a material is its id".into()))?)),
            Some((k, x)) if k == "curves" => In::Value(Const::Geometry(Geometry::Curves(Rc::new(curves(x)?)))),
            _ => return Err(Error::Type(format!("an unknown graph value {v}"))),
        },
    })
}

/// POLY splines: `{"positions": [[x, y, z]...], "offsets": [0, ..., n], "cyclic": [bool...], "radius": [r...] (empty: none),
/// "z_up": bool}`, a legacy curve object as Blender converts it.
fn curves(v: &Value) -> R<Curves> {
    let read = |name: &str| v[name].clone();
    let bad = |e: serde_json::Error| Error::Type(format!("curves: {e}"));
    let positions: Vec<[f32; 3]> = serde_json::from_value(read("positions")).map_err(bad)?;
    let offsets: Vec<usize> = serde_json::from_value(read("offsets")).map_err(bad)?;
    let cyclic: Vec<bool> = serde_json::from_value(read("cyclic")).map_err(bad)?;
    if offsets.len() != cyclic.len() + 1 || offsets.windows(2).any(|w| w[0] > w[1]) || offsets.last().is_some_and(|&n| n != positions.len()) {
        return Err(Error::Type("curves: offsets do not bound the positions".into()));
    }
    let mut c = Curves::default();
    for (w, closed) in offsets.windows(2).zip(cyclic) {
        c.push_poly(positions[w[0]..w[1]].to_vec(), closed);
    }
    c.radius = serde_json::from_value(read("radius")).map_err(bad)?;
    c.z_up = v["z_up"].as_bool().unwrap_or(false);
    Ok(c)
}
