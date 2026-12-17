//! Immutable resident mesh vault: write-once handles (`SlotId`) to shared `Arc<IndexedMesh>` values.
//!
//! Slots are never mutated in place: [`super::dag`] reads input slots under one lock, evaluates a
//! DAG of pure mesh compositions, and commits new slots alongside deferred drops atomically on
//! success.

use super::{mesh_arg, IndexedMesh, Packed, Unpacked};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// Opaque handle identifying an immutable [`IndexedMesh`] in the resident vault.
pub type SlotId = u64;

#[derive(Default)]
struct VaultState {
    next: SlotId,
    slots: HashMap<SlotId, Arc<IndexedMesh>>,
}

static VAULT: Mutex<Option<VaultState>> = Mutex::new(None);

fn lock() -> MutexGuard<'static, Option<VaultState>> {
    VAULT.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Insert `mesh` as a new immutable slot and return its [`SlotId`].
pub fn open(mesh: IndexedMesh) -> SlotId {
    open_arc(Arc::new(mesh))
}

/// Insert an already shared `mesh` as a new immutable slot and return its [`SlotId`].
pub fn open_arc(mesh: Arc<IndexedMesh>) -> SlotId {
    let mut guard = lock();
    let state = guard.get_or_insert_default();
    state.next += 1;
    state.slots.insert(state.next, mesh);
    state.next
}

/// Insert `meshes` as new immutable slots and remove `drops` in a single lock acquisition.
pub fn commit_and_drop(meshes: Vec<Arc<IndexedMesh>>, drops: &[SlotId]) -> Vec<SlotId> {
    let mut guard = lock();
    let state = guard.get_or_insert_default();
    for id in drops {
        state.slots.remove(id);
    }
    let mut handles = Vec::with_capacity(meshes.len());
    for mesh in meshes {
        state.next += 1;
        state.slots.insert(state.next, mesh);
        handles.push(state.next);
    }
    handles
}

/// Read the shared mesh held by `handle`.
pub fn get(handle: SlotId) -> Result<Arc<IndexedMesh>, String> {
    lock()
        .as_ref()
        .and_then(|s| s.slots.get(&handle).cloned())
        .ok_or_else(|| format!("no resident mesh {handle}"))
}

/// Fetch all `handles` in a single lock acquisition.
pub fn get_many(handles: &[SlotId]) -> Result<HashMap<SlotId, Arc<IndexedMesh>>, String> {
    if handles.is_empty() {
        return Ok(HashMap::new());
    }
    let guard = lock();
    let slots = &guard.as_ref().ok_or("resident vault is empty")?.slots;
    let mut out = HashMap::with_capacity(handles.len());
    for &id in handles {
        if let std::collections::hash_map::Entry::Vacant(entry) = out.entry(id) {
            let mesh = slots.get(&id).cloned().ok_or_else(|| format!("no resident mesh {id}"))?;
            entry.insert(mesh);
        }
    }
    Ok(out)
}

/// Release every handle in `ids` in a single lock acquisition.
pub fn drop_slots(ids: &[SlotId]) {
    if ids.is_empty() {
        return;
    }
    if let Some(state) = lock().as_mut() {
        for id in ids {
            state.slots.remove(id);
        }
    }
}

/// Element counts `[vertices, edges, faces, corners]` of `mesh`.
pub fn counts(mesh: &IndexedMesh) -> [usize; 4] {
    [mesh.positions.len(), mesh.edges.len(), mesh.face_sizes.len(), mesh.corner_verts.len()]
}

/// Attribute header descriptors `[{"name", "domain", "data_type"}, ...]` of `mesh`.
pub fn header(mesh: &IndexedMesh) -> Value {
    mesh.attributes
        .iter()
        .map(|a| json!({"name": a.name, "domain": a.domain, "data_type": a.data_type}))
        .collect()
}

/// Direct vault boundary ops (`vault_put`, `vault_get`, `vault_drop`).
pub fn run(op: &str, args: &Value, packed: &Unpacked) -> Result<Vec<u8>, String> {
    let list = args.as_array().ok_or("vault arguments are a list")?;
    match op {
        "vault_put" => {
            let mesh = mesh_arg(list.first().ok_or("vault_put takes a mesh")?.clone(), packed)?;
            mesh.validate()?;
            let c = counts(&mesh);
            let a = header(&mesh);
            serde_json::to_vec(&json!({"handle": open(mesh), "counts": c, "attributes": a})).map_err(|e| e.to_string())
        }
        "vault_get" => {
            let id = list
                .first()
                .and_then(|h| h.get("handle"))
                .and_then(Value::as_u64)
                .ok_or("a resident mesh is {\"handle\": id}")?;
            let mesh = get(id)?;
            let mut out = Packed::default();
            let attributes = out.mesh("", &mesh);
            Ok(out.finish(Map::from_iter([("attributes".to_owned(), attributes)])))
        }
        "vault_drop" => {
            let ids: Vec<SlotId> = serde_json::from_value(list.first().ok_or("vault_drop takes handles")?.clone())
                .map_err(|e| format!("vault_drop takes handle numbers: {e}"))?;
            drop_slots(&ids);
            Ok(b"null".to_vec())
        }
        _ => Err(format!("unknown vault operation {op}")),
    }
}
