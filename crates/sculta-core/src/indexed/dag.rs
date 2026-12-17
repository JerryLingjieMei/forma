//! Unified lazy mesh DAG evaluator (`sculta_core::indexed::dag`).
//!
//! Both Rust callers ([`MeshDag`] / [`DagStep`]) and wire callers (`dag_eval`) build a
//! topological DAG of pure Blender / `procfunc` mesh compositions. [`MeshDag::eval`] fetches
//! referenced [`vault`] slots once, evaluates independent level waves in parallel with Rayon,
//! mutates single-use intermediates in place via [`Arc::unwrap_or_clone`], and commits new slots
//! alongside deferred drops atomically on success.
//!
//! Applications with domain-specific steps, operators, or queries plug them in through
//! [`DagExtension`] and [`eval_wire`] without duplicating the DAG evaluator or resident vault.

use super::compose::{
    self, AssemblyOptions, AssemblySource, AttrEdit, ElementFilter, FilterDomain, FilterSource, MeshPartition, SpatialTransform, TopologyOrder,
};
use super::csg::{self, BoolOp, CsgOperand};
use super::ops::{self, Arguments, Matrix, Object, Operator, Returned, IDENTITY};
use super::transform::Placement;
use super::vault::{self, SlotId};
use super::{mesh_arg, metrics, ray, sample, IndexedMesh, Packed, Unpacked, Values};
use crate::nodes;
use rayon::prelude::*;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::Arc;

/// Index of a step inside a [`MeshDag`]; dependencies always point to strictly smaller indices.
pub type DagRef = usize;

/// One source entry of [`DagStep::Assemble`]: a DAG mesh placed across 1+ 3x4 float32 transforms
/// with an optional material-slot remapping table.
pub struct DagAssemblyPart {
    pub input: DagRef,
    pub transforms: Vec<[f32; 12]>,
    pub material_map: Vec<i32>,
}

/// One tool operand of [`DagStep::Boolean`]: a DAG mesh, its 3x4 world transform, and optional
/// material-slot remap table.
pub struct DagBooleanTool {
    pub input: DagRef,
    pub matrix: Matrix,
    pub material_map: Vec<i32>,
}

/// One pure mesh-producing step in a [`MeshDag`].
///
/// The type parameter `E` carries optional application-specific ops via [`DagStep::Extend`];
/// standalone callers use the default `DagStep<()>` (`MeshDag`).
pub enum DagStep<E = ()> {
    /// Load an immutable resident mesh from [`vault`].
    Vault(SlotId),
    /// Inline concrete [`IndexedMesh`] leaf.
    Literal(IndexedMesh),
    /// Construct a mesh from raw `from_pydata` topology tables.
    FromTopology {
        positions: Vec<[f64; 3]>,
        corner_verts: Vec<usize>,
        face_sizes: Vec<usize>,
        edges: Vec<[usize; 2]>,
    },
    /// Apply a spatial transform (Blender `object.transform_apply` or raw 3x4 affine) in place.
    Transform {
        input: DagRef,
        transform: SpatialTransform,
    },
    /// Apply one or more attribute writes, masked fills, or removals in place.
    EditAttrs {
        input: DagRef,
        edits: Vec<AttrEdit>,
    },
    /// Reorder or flip mesh topology in place (`ReverseLoops`, `SortByPosition`).
    Reorder {
        input: DagRef,
        order: TopologyOrder,
    },
    /// Filter `POINT` or `FACE` elements by an explicit mask or named INT/BOOLEAN attribute.
    Filter {
        input: DagRef,
        domain: FilterDomain,
        attr: Option<String>,
        mask: Option<Vec<bool>>,
        invert: bool,
        skip_select: bool,
    },
    /// Assemble 1+ source meshes across 1+ transforms each (subsumes join, tiling, and instancing).
    Assemble {
        parts: Vec<DagAssemblyPart>,
        options: AssemblyOptions,
    },
    /// Solid CSG boolean (`Union`, `Difference`, `Intersect`) on `subject` against 1+ `tools`.
    Boolean {
        subject: DagRef,
        subject_matrix: Matrix,
        subject_material_map: Vec<i32>,
        tools: Vec<DagBooleanTool>,
        op: BoolOp,
        self_intersect: bool,
    },
    /// Application-defined custom DAG step.
    Extend {
        deps: Vec<DagRef>,
        op: E,
    },
}

impl<E> DagStep<E> {
    fn visit_deps(&self, mut f: impl FnMut(DagRef)) {
        match self {
            DagStep::Vault(_) | DagStep::Literal(_) | DagStep::FromTopology { .. } => {}
            DagStep::Transform { input, .. }
            | DagStep::EditAttrs { input, .. }
            | DagStep::Reorder { input, .. }
            | DagStep::Filter { input, .. } => f(*input),
            DagStep::Assemble { parts, .. } => {
                for part in parts {
                    f(part.input);
                }
            }
            DagStep::Boolean { subject, tools, .. } => {
                f(*subject);
                for tool in tools {
                    f(tool.input);
                }
            }
            DagStep::Extend { deps, .. } => {
                for &dep in deps {
                    f(dep);
                }
            }
        }
    }
}

/// Minimum independent steps in a wave before dispatching to Rayon.
const PARALLEL_WAVE_MIN: usize = 64;

/// A topological DAG of pure mesh steps.
pub struct MeshDag<E = ()> {
    steps: Vec<DagStep<E>>,
}

impl<E> Default for MeshDag<E> {
    fn default() -> Self {
        Self { steps: Vec::new() }
    }
}

impl<E> MeshDag<E> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self { steps: Vec::with_capacity(cap) }
    }

    /// Append a step to the DAG and return its [`DagRef`].
    pub fn push(&mut self, step: DagStep<E>) -> DagRef {
        let id = self.steps.len();
        self.steps.push(step);
        id
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

impl MeshDag<()> {
    /// Evaluate every step and return all resulting meshes in index order.
    pub fn eval(self) -> Result<Vec<Arc<IndexedMesh>>, String> {
        self.eval_with(|(), _| Err("unexpected extended DAG step".into()))
    }

    /// Evaluate the DAG, retaining only steps where `keep[i]` is true.
    pub fn eval_kept(self, keep: &[bool]) -> Result<Vec<Option<Arc<IndexedMesh>>>, String> {
        self.eval_kept_with(keep, |(), _| Err("unexpected extended DAG step".into()))
    }
}

impl<E: Send> MeshDag<E> {
    /// Evaluate every step, handling [`DagStep::Extend`] with `eval_ext`.
    pub fn eval_with<F>(self, eval_ext: F) -> Result<Vec<Arc<IndexedMesh>>, String>
    where
        F: Fn(E, Vec<Arc<IndexedMesh>>) -> Result<Arc<IndexedMesh>, String> + Sync,
    {
        let keep = vec![true; self.steps.len()];
        let evaluated = self.eval_kept_with(&keep, eval_ext)?;
        Ok(evaluated.into_iter().map(|m| m.expect("every kept step evaluated")).collect())
    }

    /// Evaluate the DAG, retaining only steps where `keep[i]` is true and releasing dead
    /// intermediates as soon as their last consumer finishes.
    pub fn eval_kept_with<F>(self, keep: &[bool], eval_ext: F) -> Result<Vec<Option<Arc<IndexedMesh>>>, String>
    where
        F: Fn(E, Vec<Arc<IndexedMesh>>) -> Result<Arc<IndexedMesh>, String> + Sync,
    {
        let n = self.steps.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if keep.len() != n {
            return Err(format!("dag keep mask length {} != step count {n}", keep.len()));
        }

        // 1. Validate topological order, compute dependency levels, consumer counts, and vault ids.
        let mut levels = vec![0usize; n];
        let mut uses = vec![0usize; n];
        let mut slot_ids = Vec::new();
        for (i, step) in self.steps.iter().enumerate() {
            if let DagStep::Vault(id) = step {
                slot_ids.push(*id);
            }
            let mut max_dep_level: Option<usize> = None;
            let mut bad_dep: Option<usize> = None;
            step.visit_deps(|dep| {
                if dep >= i {
                    bad_dep = Some(dep);
                } else {
                    uses[dep] += 1;
                    max_dep_level = Some(max_dep_level.map_or(levels[dep], |cur| cur.max(levels[dep])));
                }
            });
            if let Some(dep) = bad_dep {
                return Err(format!("dag step {i} references non-earlier step {dep}"));
            }
            if let Some(d) = max_dep_level {
                levels[i] = d + 1;
            }
        }

        // 2. Load every referenced vault slot under one lock.
        let slot_map = vault::get_many(&slot_ids)?;

        // 3. Bucket steps by level while preserving index order.
        let max_level = levels.iter().copied().max().unwrap_or(0);
        let mut waves: Vec<Vec<DagRef>> = vec![Vec::new(); max_level + 1];
        for (i, &lvl) in levels.iter().enumerate() {
            waves[lvl].push(i);
        }

        let mut steps_opt: Vec<Option<DagStep<E>>> = self.steps.into_iter().map(Some).collect();
        let mut values: Vec<Option<Arc<IndexedMesh>>> = vec![None; n];

        for wave in waves {
            let mut tasks: Vec<(DagRef, DagStep<E>, Vec<Arc<IndexedMesh>>)> = Vec::with_capacity(wave.len());
            for id in wave {
                let step = steps_opt[id].take().expect("step visited once");
                let mut inputs = Vec::new();
                step.visit_deps(|dep| {
                    uses[dep] -= 1;
                    let arc = if uses[dep] == 0 && !keep[dep] {
                        values[dep].take().expect("dep evaluated")
                    } else {
                        Arc::clone(values[dep].as_ref().expect("dep evaluated"))
                    };
                    inputs.push(arc);
                });
                tasks.push((id, step, inputs));
            }
            let produced: Vec<(DagRef, Arc<IndexedMesh>)> = if tasks.len() >= PARALLEL_WAVE_MIN {
                tasks
                    .into_par_iter()
                    .map(|(id, step, inputs)| eval_step(step, inputs, &slot_map, &eval_ext).map(|mesh| (id, mesh)))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                tasks
                    .into_iter()
                    .map(|(id, step, inputs)| eval_step(step, inputs, &slot_map, &eval_ext).map(|mesh| (id, mesh)))
                    .collect::<Result<Vec<_>, _>>()?
            };
            for (id, arc) in produced {
                if uses[id] > 0 || keep[id] {
                    values[id] = Some(arc);
                }
            }
        }
        Ok(values)
    }
}

fn eval_step<E, F>(step: DagStep<E>, mut inputs: Vec<Arc<IndexedMesh>>, slot_map: &HashMap<SlotId, Arc<IndexedMesh>>, eval_ext: &F) -> Result<Arc<IndexedMesh>, String>
where
    F: Fn(E, Vec<Arc<IndexedMesh>>) -> Result<Arc<IndexedMesh>, String>,
{
    match step {
        DagStep::Vault(id) => slot_map.get(&id).cloned().ok_or_else(|| format!("no resident mesh {id}")),
        DagStep::Literal(mesh) => {
            mesh.validate()?;
            Ok(Arc::new(mesh))
        }
        DagStep::FromTopology { positions, corner_verts, face_sizes, edges } => Ok(Arc::new(IndexedMesh::from_topology(&positions, edges, &corner_verts, &face_sizes)?)),
        DagStep::Transform { transform, .. } => {
            let mut mesh = Arc::unwrap_or_clone(inputs.pop().expect("transform input"));
            compose::transform_mesh(&mut mesh, &transform)?;
            Ok(Arc::new(mesh))
        }
        DagStep::EditAttrs { edits, .. } => {
            let mut mesh = Arc::unwrap_or_clone(inputs.pop().expect("edit_attrs input"));
            compose::edit_attributes(&mut mesh, &edits)?;
            Ok(Arc::new(mesh))
        }
        DagStep::Reorder { order, .. } => {
            let mut mesh = Arc::unwrap_or_clone(inputs.pop().expect("reorder input"));
            compose::reorder_topology(&mut mesh, order);
            Ok(Arc::new(mesh))
        }
        DagStep::Filter { domain, attr, mask, invert, skip_select, .. } => {
            let src = inputs.pop().expect("filter input");
            let source = match (mask.as_deref(), attr.as_deref()) {
                (Some(m), None) => FilterSource::Mask(m),
                (None, Some(a)) => FilterSource::Attr(a),
                _ => return Err("filter requires exactly one of mask or attr".into()),
            };
            Ok(Arc::new(compose::filter_elements(&src, &ElementFilter { domain, source, invert, skip_select })?))
        }
        DagStep::Assemble { parts, options } => {
            let sources: Vec<AssemblySource<'_>> = parts
                .iter()
                .zip(&inputs)
                .map(|(part, arc)| AssemblySource { mesh: arc, transforms: &part.transforms, material_map: &part.material_map })
                .collect();
            Ok(Arc::new(compose::assemble(&sources, options)?))
        }
        DagStep::Boolean { subject_matrix, subject_material_map, tools, op, self_intersect, .. } => {
            let subj_op = CsgOperand { mesh: &inputs[0], matrix: subject_matrix, material_map: &subject_material_map };
            let tool_ops: Vec<CsgOperand<'_>> = tools
                .iter()
                .zip(&inputs[1..])
                .map(|(tool, arc)| CsgOperand { mesh: arc, matrix: tool.matrix, material_map: &tool.material_map })
                .collect();
            Ok(Arc::new(csg::boolean_meshes(&subj_op, &tool_ops, op, self_intersect)?))
        }
        DagStep::Extend { op, .. } => eval_ext(op, inputs),
    }
}

enum StagedSlot {
    Single(&'static str, usize),
    List(&'static str, Vec<usize>),
    OptList(&'static str, Vec<Option<usize>>),
    Annotated(&'static str, Vec<(usize, Vec<(&'static str, Value)>)>),
}

/// Mutable state passed to [`DagExtension::query`] while running a `dag_eval` query.
pub struct DagQueryContext<'a> {
    pub qop: &'a str,
    pub query: &'a Value,
    pub values: &'a [Option<Arc<IndexedMesh>>],
    pub packed: &'a Unpacked<'a>,
    pub out: &'a mut Packed,
    pub fields: &'a mut Map<String, Value>,
    pub has_binary: &'a mut bool,
    staged: &'a mut Vec<Arc<IndexedMesh>>,
    staged_slots: &'a mut Vec<StagedSlot>,
}

impl<'a> DagQueryContext<'a> {
    /// Fetch evaluated DAG step referenced by integer field `key` in `self.query`.
    pub fn node(&self, key: &str) -> Result<&'a Arc<IndexedMesh>, String> {
        let id = self.query.get(key).and_then(Value::as_u64).ok_or_else(|| format!("query {} missing {key}", self.qop))? as usize;
        self.values.get(id).and_then(|v| v.as_ref()).ok_or_else(|| format!("query {}: node {id} not retained", self.qop))
    }

    /// Stage a new mesh for transactional insertion into [`vault`] on success.
    pub fn stage(&mut self, mesh: IndexedMesh) -> usize {
        let pos = self.staged.len();
        self.staged.push(Arc::new(mesh));
        pos
    }

    /// Emit `fields[field] = {handle, counts, attributes}` for staged slot `pos`.
    pub fn put_slot(&mut self, field: &'static str, pos: usize) {
        self.staged_slots.push(StagedSlot::Single(field, pos));
    }

    /// Emit `fields[field] = [{handle, counts, attributes}, ...]` for staged `positions`.
    pub fn put_slots(&mut self, field: &'static str, positions: Vec<usize>) {
        self.staged_slots.push(StagedSlot::List(field, positions));
    }

    /// Emit `fields[field] = [{...} | null, ...]` for optional staged `positions`.
    pub fn put_opt_slots(&mut self, field: &'static str, positions: Vec<Option<usize>>) {
        self.staged_slots.push(StagedSlot::OptList(field, positions));
    }

    /// Emit `fields[field] = [{handle, counts, attributes, ...extra}, ...]`.
    pub fn put_slot_objects(&mut self, field: &'static str, entries: Vec<(usize, Vec<(&'static str, Value)>)>) {
        self.staged_slots.push(StagedSlot::Annotated(field, entries));
    }
}

/// Application-specific steps, operators, and queries plugged into [`eval_wire`].
pub trait DagExtension: Sync {
    type Op: Send;

    /// Resolve operator `path` (defaults to `sculta_core::indexed::ops::TABLE`).
    fn operator(&self, path: &str) -> Option<&'static Operator> {
        ops::find(ops::TABLE, path)
    }

    /// Parse a non-core wire op into [`DagStep::Extend`].
    fn parse_step(&self, op: &str, _spec: &Value, _packed: &Unpacked) -> Result<DagStep<Self::Op>, String> {
        Err(format!("unknown dag step op {op}"))
    }

    /// Evaluate a [`DagStep::Extend`] op on its resolved dependency meshes.
    fn eval_op(&self, _op: Self::Op, _inputs: Vec<Arc<IndexedMesh>>) -> Result<Arc<IndexedMesh>, String> {
        Err("no extended DAG op".into())
    }

    /// Run a non-core `dag_eval` query.
    fn query(&self, qop: &str, _ctx: &mut DagQueryContext<'_>) -> Result<(), String> {
        Err(format!("unknown dag_eval query {qop}"))
    }
}

/// Core `bpy` / `procfunc` DAG engine with no application extensions.
pub struct CoreDag;

impl DagExtension for CoreDag {
    type Op = ();
}

fn parse_attr_edit(spec: &Value, packed: &Unpacked) -> Result<AttrEdit, String> {
    let kind = spec.get("kind").and_then(Value::as_str).ok_or("edit_attrs entry missing kind")?;
    match kind {
        "write" => {
            let name = spec.get("name").and_then(Value::as_str).ok_or("write attr missing name")?.to_owned();
            let domain = spec.get("domain").and_then(Value::as_str).ok_or("write attr missing domain")?.to_owned();
            let data_type = spec.get("data_type").and_then(Value::as_str).ok_or("write attr missing data_type")?.to_owned();
            let vals_arg = spec.get("values").ok_or("write attr missing values")?;
            let values = match data_type.as_str() {
                "INT" => Values::Int(packed.take("edit_attrs", vals_arg)?),
                "BOOLEAN" => Values::Bool(packed.take("edit_attrs", vals_arg)?),
                _ => Values::Float(packed.take("edit_attrs", vals_arg)?),
            };
            Ok(AttrEdit::Write { name, domain, data_type, values })
        }
        "fill" => {
            let name = spec.get("name").and_then(Value::as_str).ok_or("fill attr missing name")?.to_owned();
            let domain = spec.get("domain").and_then(Value::as_str).ok_or("fill attr missing domain")?.to_owned();
            let data_type = spec.get("data_type").and_then(Value::as_str).ok_or("fill attr missing data_type")?.to_owned();
            let width = spec.get("width").and_then(Value::as_u64).unwrap_or(1) as usize;
            let mask: Option<Vec<bool>> = match spec.get("mask") {
                Some(v) if !v.is_null() => Some(packed.take("edit_attrs", v)?),
                _ => None,
            };
            let value = spec.get("value").and_then(Value::as_f64).ok_or("fill attr missing value")?;
            Ok(AttrEdit::Fill { name, domain, data_type, width, mask, value })
        }
        "remove" => {
            let names: Vec<String> = packed.take("edit_attrs", spec.get("names").ok_or("remove attr missing names")?)?;
            Ok(AttrEdit::Remove { names })
        }
        other => Err(format!("unknown attr edit {other}")),
    }
}

fn parse_step<E: DagExtension>(spec: &Value, packed: &Unpacked, ext: &E) -> Result<DagStep<E::Op>, String> {
    let op = spec.get("op").and_then(Value::as_str).ok_or("dag step missing \"op\"")?;
    let idx = |key: &str| -> Result<DagRef, String> {
        spec.get(key)
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .ok_or_else(|| format!("dag step {op} missing \"{key}\""))
    };
    match op {
        "vault" => {
            let handle = spec.get("handle").and_then(Value::as_u64).ok_or("vault step missing handle")?;
            Ok(DagStep::Vault(handle))
        }
        "literal" => {
            let mesh = mesh_arg(spec.get("mesh").ok_or("literal step missing mesh")?.clone(), packed)?;
            Ok(DagStep::Literal(mesh))
        }
        "topology" => {
            let positions: Vec<[f64; 3]> = packed.take(op, spec.get("positions").ok_or("topology missing positions")?)?;
            let corner_verts: Vec<usize> = packed.take(op, spec.get("corner_verts").ok_or("topology missing corner_verts")?)?;
            let face_sizes: Vec<usize> = packed.take(op, spec.get("face_sizes").ok_or("topology missing face_sizes")?)?;
            let edges: Vec<[usize; 2]> = match spec.get("edges") {
                Some(v) if !v.is_null() => packed.take(op, v)?,
                _ => Vec::new(),
            };
            Ok(DagStep::FromTopology { positions, corner_verts, face_sizes, edges })
        }
        "transform" => {
            let input = idx("input")?;
            let transform = if let Some(matrix_val) = spec.get("matrix") {
                let matrix: [[f64; 4]; 3] = packed.take(op, matrix_val)?;
                let flip_mirrored_winding = spec.get("flip_mirrored_winding").and_then(Value::as_bool).unwrap_or(true);
                SpatialTransform::Affine { matrix, flip_mirrored_winding }
            } else {
                let placement: Placement = packed.take(op, spec.get("placement").ok_or("transform missing placement or matrix")?)?;
                let location = spec.get("location").and_then(Value::as_bool).unwrap_or(true);
                let rotation = spec.get("rotation").and_then(Value::as_bool).unwrap_or(true);
                let scale = spec.get("scale").and_then(Value::as_bool).unwrap_or(true);
                SpatialTransform::Placement { placement, location, rotation, scale }
            };
            Ok(DagStep::Transform { input, transform })
        }
        "edit_attrs" => {
            let input = idx("input")?;
            let raw = spec.get("edits").and_then(Value::as_array).ok_or("edit_attrs missing edits")?;
            let edits = raw.iter().map(|e| parse_attr_edit(e, packed)).collect::<Result<Vec<_>, _>>()?;
            Ok(DagStep::EditAttrs { input, edits })
        }
        "reorder" => {
            let input = idx("input")?;
            let order = match spec.get("order").and_then(Value::as_str).ok_or("reorder missing order")? {
                "reverse_loops" => TopologyOrder::ReverseLoops,
                "sort_by_position" => TopologyOrder::SortByPosition,
                other => return Err(format!("unknown reorder mode {other}")),
            };
            Ok(DagStep::Reorder { input, order })
        }
        "filter" => {
            let input = idx("input")?;
            let domain = match spec.get("domain").and_then(Value::as_str).unwrap_or("POINT") {
                "POINT" => FilterDomain::Point,
                "FACE" => FilterDomain::Face,
                other => return Err(format!("unsupported: filter domain {other}")),
            };
            let attr = spec.get("attr").and_then(Value::as_str).map(str::to_owned);
            let mask: Option<Vec<bool>> = match spec.get("mask") {
                Some(v) if !v.is_null() => Some(packed.take(op, v)?),
                _ => None,
            };
            let invert = spec.get("invert").and_then(Value::as_bool).unwrap_or(false);
            let skip_select = spec.get("skip_select").and_then(Value::as_bool).unwrap_or(false);
            Ok(DagStep::Filter { input, domain, attr, mask, invert, skip_select })
        }
        "assemble" => {
            let raw_parts = spec.get("parts").and_then(Value::as_array).ok_or("assemble missing parts")?;
            let mut parts = Vec::with_capacity(raw_parts.len());
            for item in raw_parts {
                let input = item.get("input").and_then(Value::as_u64).ok_or("assemble part missing input")? as usize;
                let transforms: Vec<[f32; 12]> = if let Some(t) = item.get("transforms") {
                    packed.take(op, t)?
                } else if let Some(m) = item.get("matrix") {
                    let mat: [[f64; 4]; 3] = packed.take(op, m)?;
                    vec![compose::matrix_to_f32(mat)]
                } else {
                    vec![compose::IDENTITY_F32]
                };
                let material_map: Vec<i32> = match item.get("material_map") {
                    Some(v) if !v.is_null() => packed.take(op, v)?,
                    _ => Vec::new(),
                };
                parts.push(DagAssemblyPart { input, transforms, material_map });
            }
            let options = AssemblyOptions {
                preserve_internal_attrs: spec.get("preserve_internal_attrs").and_then(Value::as_bool).unwrap_or(true),
                flip_mirrored_winding: spec.get("flip_mirrored_winding").and_then(Value::as_bool).unwrap_or(true),
            };
            Ok(DagStep::Assemble { parts, options })
        }
        "boolean" => {
            let subject = idx("subject")?;
            let subject_matrix: Matrix = match spec.get("subject_matrix") {
                Some(v) if !v.is_null() => packed.take(op, v)?,
                _ => IDENTITY,
            };
            let subject_material_map: Vec<i32> = match spec.get("subject_material_map") {
                Some(v) if !v.is_null() => packed.take(op, v)?,
                _ => Vec::new(),
            };
            let raw_tools = spec.get("tools").and_then(Value::as_array).ok_or("boolean missing tools")?;
            let mut tools = Vec::with_capacity(raw_tools.len());
            for item in raw_tools {
                let input = item.get("input").and_then(Value::as_u64).ok_or("boolean tool missing input")? as usize;
                let matrix: Matrix = match item.get("matrix") {
                    Some(v) if !v.is_null() => packed.take(op, v)?,
                    _ => IDENTITY,
                };
                let material_map: Vec<i32> = match item.get("material_map") {
                    Some(v) if !v.is_null() => packed.take(op, v)?,
                    _ => Vec::new(),
                };
                tools.push(DagBooleanTool { input, matrix, material_map });
            }
            let bool_op = match spec.get("operation").and_then(Value::as_str).ok_or("boolean missing operation")? {
                "UNION" => BoolOp::Union,
                "DIFFERENCE" => BoolOp::Difference,
                "INTERSECT" => BoolOp::Intersect,
                other => return Err(format!("unknown boolean operation {other}")),
            };
            let self_intersect = spec.get("self_intersect").and_then(Value::as_bool).unwrap_or(false);
            Ok(DagStep::Boolean { subject, subject_matrix, subject_material_map, tools, op: bool_op, self_intersect })
        }
        other => ext.parse_step(other, spec, packed),
    }
}

/// Mark every DAG step referenced anywhere inside `query` so `eval_kept_with` retains it.
fn mark_query_refs(query: &Value, keep: &mut [bool]) -> Result<(), String> {
    let mut mark = |id: usize| -> Result<(), String> {
        if id >= keep.len() {
            return Err(format!("query references out-of-range node {id}"));
        }
        keep[id] = true;
        Ok(())
    };
    fn scan_graph_nodes(v: &Value, mark: &mut dyn FnMut(usize) -> Result<(), String>) -> Result<(), String> {
        match v {
            Value::Object(map) => {
                if let Some(id) = map.get("graph_node").and_then(Value::as_u64) {
                    mark(id as usize)?;
                }
                for child in map.values() {
                    scan_graph_nodes(child, mark)?;
                }
            }
            Value::Array(items) => {
                for child in items {
                    scan_graph_nodes(child, mark)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    if let Some(id) = query.get("node").and_then(Value::as_u64) {
        mark(id as usize)?;
    }
    scan_graph_nodes(query, &mut mark)
}

/// Resolve an operator/node-graph object `[source, matrix, mode, active]` where `source` may be
/// `{"graph_node": i}`, `{"handle": h}`, or a packed mesh.
fn resolve_object(sent: &Value, values: &[Option<Arc<IndexedMesh>>], packed: &Unpacked) -> Result<Object, String> {
    let (source, matrix, mode, active): (Value, Matrix, [bool; 3], i64) = serde_json::from_value(sent.clone()).map_err(|e| format!("invalid object: {e}"))?;
    let mesh = if let Some(id) = source.get("graph_node").and_then(Value::as_u64) {
        let arc = values
            .get(id as usize)
            .and_then(|v| v.as_ref())
            .ok_or_else(|| format!("dag_eval missing evaluated node {id}"))?;
        compose::read_view(arc)
    } else if let Some(handle) = source.get("handle").and_then(Value::as_u64) {
        let arc = vault::get(handle)?;
        compose::read_view(&arc)
    } else {
        mesh_arg(source, packed)?
    };
    Ok(Object { mesh, matrix, mode, active })
}

/// Evaluate `[nodes, commits, query, drops?]` in one transactional call using [`CoreDag`].
pub fn run(args: &Value, packed: &Unpacked) -> Result<Vec<u8>, String> {
    eval_wire(args, packed, &CoreDag)
}

/// Evaluate `[nodes, commits, query, drops?]` in one transactional call with application extension `ext`.
pub fn eval_wire<E: DagExtension>(args: &Value, packed: &Unpacked, ext: &E) -> Result<Vec<u8>, String> {
    let list = args.as_array().ok_or("dag_eval arguments are a list")?;
    if list.len() < 3 || list.len() > 4 {
        return Err("dag_eval takes [nodes, commits, query] or [nodes, commits, query, drops]".into());
    }
    let raw_nodes = list[0].as_array().ok_or("dag_eval nodes must be a list")?;
    let commits: Vec<usize> = serde_json::from_value(list[1].clone()).map_err(|e| format!("dag_eval commits: {e}"))?;
    let query = &list[2];
    let drops: Vec<SlotId> = match list.get(3) {
        Some(v) if !v.is_null() => serde_json::from_value(v.clone()).map_err(|e| format!("dag_eval drops: {e}"))?,
        _ => Vec::new(),
    };

    let values = if raw_nodes.len() == 1
        && commits.is_empty()
        && raw_nodes[0].get("op").and_then(Value::as_str) == Some("vault")
    {
        let handle = raw_nodes[0].get("handle").and_then(Value::as_u64).ok_or("vault step missing handle")?;
        vec![Some(vault::get(handle)?)]
    } else {
        let mut dag = MeshDag::with_capacity(raw_nodes.len());
        for spec in raw_nodes {
            dag.push(parse_step(spec, packed, ext)?);
        }
        let mut keep = vec![false; dag.len()];
        for &id in &commits {
            if id >= keep.len() {
                return Err(format!("dag_eval commit references out-of-range node {id}"));
            }
            keep[id] = true;
        }
        if !query.is_null() {
            mark_query_refs(query, &mut keep)?;
        }
        dag.eval_kept_with(&keep, |op, inputs| ext.eval_op(op, inputs))?
    };

    // Staging queue for all new vault slots (commits first, then query-produced meshes).
    // Nothing touches `VAULT` until the query finishes without error.
    let mut staged: Vec<Arc<IndexedMesh>> = Vec::with_capacity(commits.len() + 4);
    for &id in &commits {
        staged.push(Arc::clone(values[id].as_ref().expect("committed node retained")));
    }

    let mut out = Packed::default();
    let mut fields = Map::new();
    let mut staged_slots: Vec<StagedSlot> = Vec::new();
    let mut has_binary = false;

    if !query.is_null() {
        let qop = query.get("op").and_then(Value::as_str).ok_or("dag_eval query missing \"op\"")?;
        let mut ctx = DagQueryContext {
            qop,
            query,
            values: &values,
            packed,
            out: &mut out,
            fields: &mut fields,
            has_binary: &mut has_binary,
            staged: &mut staged,
            staged_slots: &mut staged_slots,
        };
        match qop {
            "get" => {
                let m = ctx.node("node")?;
                let attributes = ctx.out.mesh("", m);
                ctx.fields.insert("attributes".into(), attributes);
                *ctx.has_binary = true;
            }
            "counts" => {
                let m = ctx.node("node")?;
                ctx.fields.insert("counts".into(), json!(vault::counts(m)));
            }
            "attributes" => {
                let m = ctx.node("node")?;
                ctx.fields.insert("attributes".into(), vault::header(m));
            }
            "table" => {
                let m = ctx.node("node")?;
                let name = ctx.query.get("name").and_then(Value::as_str).ok_or("table query missing name")?;
                match name {
                    "position" => ctx.out.put("values".into(), "<f8", 3, m.positions.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), 8),
                    ".edge_verts" => ctx.out.indices("values".into(), 2, m.edges.iter().flatten().copied()),
                    ".corner_vert" => ctx.out.indices("values".into(), 1, m.corner_verts.iter().copied()),
                    ".corner_edge" => ctx.out.indices("values".into(), 1, m.corner_edges.iter().copied()),
                    ".select_vert" | ".select_edge" | ".select_poly" => {
                        let view = compose::read_view(m);
                        let d = [".select_vert", ".select_edge", ".select_poly"].iter().position(|n| *n == name).expect("one of three");
                        ctx.out.put("values".into(), "|b1", 1, view.select[d].iter().map(|&b| b as u8).collect(), 1);
                    }
                    "face_sizes" => ctx.out.indices("values".into(), 1, m.face_sizes.iter().copied()),
                    "loop_triangles" => {
                        let tris = sample::loop_triangles(&m.positions, &m.face_sizes, &m.corner_verts);
                        ctx.out.indices("values".into(), 3, tris.into_iter().flatten());
                    }
                    _ => {
                        let a = m.attributes.iter().find(|a| a.name == name).ok_or_else(|| format!("unsupported: resident mesh has no attribute {name}"))?;
                        match &a.values {
                            Values::Float(v) => ctx.out.put("values".into(), "<f4", a.width, v.iter().flat_map(|x| x.to_le_bytes()).collect(), 4),
                            Values::Int(v) => ctx.out.put("values".into(), "<i4", a.width, v.iter().flat_map(|x| x.to_le_bytes()).collect(), 4),
                            Values::Bool(v) => ctx.out.put("values".into(), "|b1", a.width, v.iter().map(|&b| b as u8).collect(), 1),
                        }
                    }
                }
                *ctx.has_binary = true;
            }
            "faces" => {
                let m = ctx.node("node")?;
                let which = ctx.query.get("which").and_then(Value::as_str).ok_or("faces query missing which")?;
                match which {
                    "all" => {
                        let fm = metrics::measure_faces(m);
                        ctx.out.put("normals".into(), "<f4", 3, fm.normals.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), 4);
                        ctx.out.put("centers".into(), "<f4", 3, fm.centers.iter().flatten().flat_map(|x| x.to_le_bytes()).collect(), 4);
                        ctx.out.put("areas".into(), "<f4", 1, fm.areas.iter().flat_map(|x| x.to_le_bytes()).collect(), 4);
                    }
                    "normal" => {
                        let vals: Vec<f32> = metrics::normals(m).into_iter().flatten().collect();
                        ctx.out.put("values".into(), "<f4", 3, vals.iter().flat_map(|x| x.to_le_bytes()).collect(), 4);
                    }
                    "center" => {
                        let vals: Vec<f32> = metrics::centers(m).into_iter().flatten().collect();
                        ctx.out.put("values".into(), "<f4", 3, vals.iter().flat_map(|x| x.to_le_bytes()).collect(), 4);
                    }
                    "area" => {
                        let vals = metrics::areas(m);
                        ctx.out.put("values".into(), "<f4", 1, vals.iter().flat_map(|x| x.to_le_bytes()).collect(), 4);
                    }
                    _ => return Err("faces query reads normal, center, area or all".into()),
                }
                *ctx.has_binary = true;
            }
            "vertex_normals" => {
                let m = ctx.node("node")?;
                let vals: Vec<f32> = metrics::vertex_normals(m).into_iter().flatten().collect();
                ctx.out.put("values".into(), "<f4", 3, vals.iter().flat_map(|x| x.to_le_bytes()).collect(), 4);
                *ctx.has_binary = true;
            }
            "ray_cast" => {
                let m = ctx.node("node")?;
                let origin: [f64; 3] = ctx.packed.take(qop, ctx.query.get("origin").ok_or("ray_cast missing origin")?)?;
                let direction: [f64; 3] = ctx.packed.take(qop, ctx.query.get("direction").ok_or("ray_cast missing direction")?)?;
                let distance: f64 = ctx.query.get("distance").and_then(Value::as_f64).unwrap_or(1.70141e38);
                let hit = if m.face_sizes.is_empty() || direction == [0.0; 3] || distance < 0.0 {
                    None
                } else {
                    ray::first_hits(&m.positions, &m.face_sizes, &m.corner_verts, &[origin], &[direction], &[distance])?.into_iter().next().flatten()
                };
                match hit {
                    Some(h) => {
                        ctx.fields.insert("hit".into(), json!(true));
                        ctx.fields.insert("location".into(), json!(h.location));
                        ctx.fields.insert("normal".into(), json!(h.normal));
                        ctx.fields.insert("face".into(), json!(h.face as i64));
                    }
                    None => {
                        ctx.fields.insert("hit".into(), json!(false));
                        ctx.fields.insert("location".into(), json!([0.0f32, 0.0, 0.0]));
                        ctx.fields.insert("normal".into(), json!([0.0f32, 0.0, 0.0]));
                        ctx.fields.insert("face".into(), json!(-1i64));
                    }
                }
            }
            "partition" => {
                let m = ctx.node("node")?;
                let mode = ctx.query.get("mode").and_then(Value::as_str).unwrap_or("face_labels");
                let skip_select = ctx.query.get("skip_select").and_then(Value::as_bool).unwrap_or(true);
                let groups = match mode {
                    "face_labels" => {
                        let labels: Vec<i32> = ctx.packed.take(qop, ctx.query.get("labels").ok_or("partition missing labels")?)?;
                        let vals: Vec<i32> = ctx.packed.take(qop, ctx.query.get("values").ok_or("partition missing values")?)?;
                        compose::partition_mesh(m, &MeshPartition::FaceLabels { labels: &labels, groups: &vals, skip_select })?
                    }
                    "connected_components" => {
                        compose::partition_mesh(m, &MeshPartition::ConnectedComponents { skip_select })?
                    }
                    other => return Err(format!("unsupported: partition mode {other}")),
                };
                let opts: Vec<Option<usize>> = groups.into_iter().map(|opt| opt.map(|mesh| ctx.stage(mesh))).collect();
                ctx.put_opt_slots("entries", opts);
            }
            "operate" => {
                let sent = ctx.query.get("object").ok_or("operate query missing object")?;
                let steps = ctx.query.get("steps").and_then(Value::as_array).ok_or("operate query missing steps")?;
                let mut object = resolve_object(sent, ctx.values, ctx.packed)?;
                object.mesh.validate()?;
                let mut returned = Returned::Nothing;
                for step in steps {
                    let path = step["operator"].as_str().ok_or("an operator is named by its path")?;
                    let op_def = ext.operator(path).ok_or_else(|| format!("unsupported: no operator {path}"))?;
                    let mut arguments = step["arguments"].as_object().cloned().unwrap_or_default();
                    let other = op_def
                        .other
                        .and_then(|name| arguments.remove(name))
                        .map(|other| resolve_object(&other, ctx.values, ctx.packed))
                        .transpose()?;
                    returned = op_def.run(&mut object, Arguments::new(arguments, ctx.packed, other))?;
                }
                ctx.fields.insert("mode".into(), json!(object.mode));
                match returned {
                    Returned::Nothing => {}
                    Returned::Faces(mask) => {
                        ctx.out.put("faces".into(), "|b1", 1, mask.into_iter().map(u8::from).collect(), 1);
                        *ctx.has_binary = true;
                    }
                    Returned::Parts(parts) => {
                        let positions: Vec<usize> = parts.into_iter().map(|p| ctx.stage(p)).collect();
                        ctx.put_slots("parts", positions);
                    }
                }
                let res_pos = ctx.stage(object.mesh);
                ctx.put_slot("result", res_pos);
            }
            "nodes" => {
                let wire = ctx.query.get("graph").ok_or("nodes query missing graph")?;
                let output = nodes::wire::graph(wire, &mut |sent| {
                    resolve_object(sent, ctx.values, ctx.packed).map(|o| nodes::Mesh { mesh: o.mesh, matrix: o.matrix, ..nodes::Mesh::default() })
                })
                .map_err(|e| e.to_string())?;
                let geometry = match nodes::Eval::default().resolve(&output).map_err(|e| e.to_string())? {
                    nodes::In::Value(nodes::Const::Geometry(g)) => nodes::mesh::finished(&g).map_err(|e| e.to_string())?,
                    _ => return Err("unsupported: a graph whose output is not geometry".into()),
                };
                match geometry {
                    nodes::Geometry::Mesh(m) if !m.mesh.positions.is_empty() => {
                        let mesh = compose::stored(nodes::mesh::baked(&m));
                        mesh.validate()?;
                        let pos = ctx.stage(mesh);
                        ctx.put_slot("result", pos);
                        ctx.fields.insert("empty".into(), json!(false));
                        ctx.fields.insert("materials".into(), json!(m.materials));
                    }
                    _ => {
                        ctx.fields.insert("empty".into(), json!(true));
                    }
                }
            }
            other => ext.query(other, &mut ctx)?,
        }
    }

    // Single transactional commit + drop into `VAULT` now that every step and query succeeded.
    let metas: Vec<Value> = if !staged.is_empty() || !drops.is_empty() {
        let previews: Vec<([usize; 4], Value)> = staged.iter().map(|m| (vault::counts(m), vault::header(m))).collect();
        let handles = vault::commit_and_drop(staged, &drops);
        handles
            .into_iter()
            .zip(previews)
            .map(|(h, (c, a))| json!({"handle": h, "counts": c, "attributes": a}))
            .collect()
    } else {
        Vec::new()
    };

    let committed: Vec<Value> = commits
        .iter()
        .enumerate()
        .map(|(k, &node_id)| {
            let mut obj = metas[k].as_object().expect("meta object").clone();
            obj.insert("node".into(), json!(node_id));
            Value::Object(obj)
        })
        .collect();
    fields.insert("committed".into(), Value::Array(committed));

    for slot in staged_slots {
        match slot {
            StagedSlot::Single(field, pos) => {
                fields.insert(field.into(), metas[pos].clone());
            }
            StagedSlot::List(field, positions) => {
                fields.insert(field.into(), Value::Array(positions.into_iter().map(|p| metas[p].clone()).collect()));
            }
            StagedSlot::OptList(field, positions) => {
                fields.insert(field.into(), Value::Array(positions.into_iter().map(|o| o.map_or(Value::Null, |p| metas[p].clone())).collect()));
            }
            StagedSlot::Annotated(field, entries) => {
                let arr: Vec<Value> = entries
                    .into_iter()
                    .map(|(p, extra)| {
                        let mut obj = metas[p].as_object().expect("meta object").clone();
                        for (k, v) in extra {
                            obj.insert(k.into(), v);
                        }
                        Value::Object(obj)
                    })
                    .collect();
                fields.insert(field.into(), Value::Array(arr));
            }
        }
    }

    if has_binary {
        Ok(out.finish(fields))
    } else {
        serde_json::to_vec(&Value::Object(fields)).map_err(|e| e.to_string())
    }
}
