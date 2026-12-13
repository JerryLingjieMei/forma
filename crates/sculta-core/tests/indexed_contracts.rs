fn unit_quad() -> sculta_core::indexed::IndexedMesh {
    sculta_core::indexed::IndexedMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
        face_sizes: vec![4],
        corner_verts: vec![0, 1, 2, 3],
        corner_edges: vec![0, 1, 2, 3],
        ..Default::default()
    }
}

fn bounds(mesh: &sculta_core::indexed::IndexedMesh) -> ([f64; 3], [f64; 3]) {
    mesh.positions.iter().fold(([f64::MAX; 3], [f64::MIN; 3]), |(lo, hi), p| {
        (std::array::from_fn(|i| lo[i].min(p[i])), std::array::from_fn(|i| hi[i].max(p[i])))
    })
}

#[test]
fn solidify_extrude_keeps_bounds_and_sources() {
    let quad = unit_quad();
    let shell = sculta_core::indexed::offset::solidify(&quad, 0.25, -1.0, true, false, 0.0, false, None).unwrap();
    let (lo, hi) = bounds(&shell.mesh);
    assert!((lo[2] + 0.25).abs() < 1e-6 && hi[2].abs() < 1e-6 && (hi[0] - 1.0).abs() < 1e-6);
    assert_eq!((shell.mesh.positions.len(), shell.mesh.face_sizes.len()), (8, 6));
    assert_eq!(shell.face.offsets.len(), 7);
    let rim = sculta_core::indexed::offset::solidify(&quad, 0.25, -1.0, true, true, 0.0, false, None).unwrap();
    assert_eq!(rim.mesh.face_sizes.len(), 5);
    let mut wired = unit_quad();
    wired.edges.push([1, 3]);
    let wired = sculta_core::indexed::offset::solidify(&wired, 0.25, -1.0, true, true, 0.0, false, None).unwrap();
    assert_eq!(wired.mesh.face_sizes.len(), 5);
    assert!(sculta_core::indexed::offset::solidify(&quad, 0.0, -1.0, true, false, 0.0, false, None).is_err());
    let fixed = sculta_core::indexed::offset::solidify(&unit_cube(), 0.2, 0.0, true, false, 1.0, true, Some(1e-4)).unwrap();
    let (lo, hi) = bounds(&fixed.mesh);
    assert!(lo[0] < 0.0 && hi[0] > 1.0 && hi[0] - lo[0] - 1.0 < 0.2 + 1e-6);
    assert_eq!((fixed.mesh.positions.len(), fixed.mesh.face_sizes.len()), (16, 12));
}

#[test]
fn inset_keeps_bounds_and_face_index() {
    use sculta_core::indexed::offset::{inset, Inset};
    let options = |depth: f64, individual: bool| Inset { thickness: 0.1, depth, individual, even: true, relative: false, boundary: true };
    let quad = unit_quad();
    let single = inset(&quad, &[true], options(-0.2, true)).unwrap();
    let (lo, hi) = bounds(&single.mesh);
    assert!((lo[2] + 0.2).abs() < 1e-6 && (hi[0] - 1.0).abs() < 1e-6);
    assert_eq!((single.mesh.positions.len(), single.mesh.face_sizes.len()), (8, 5));
    let total: f64 = single.corner.weights[single.corner.offsets[0]..single.corner.offsets[1]].iter().sum();
    assert!((total - 1.0).abs() < 1e-6);
    assert!(inset(&quad, &[], options(0.0, true)).is_err());
    let cube = unit_cube();
    let top = [false, true, false, false, false, false];
    let region = inset(&cube, &top, options(-0.2, false)).unwrap();
    assert_valid(&region, true);
    assert_eq!((region.mesh.positions.len(), region.mesh.face_sizes.len()), (12, 10));
    let (lo, hi) = bounds(&region.mesh);
    assert!(lo.iter().chain(&hi).zip([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).all(|(a, b)| (a - b).abs() < 1e-9));
    let all = inset(&cube, &[true; 6], options(0.0, false)).unwrap();
    assert_eq!(all.mesh.face_sizes.len(), 6);
}

fn unit_cube() -> sculta_core::indexed::IndexedMesh {
    let positions: Vec<[f64; 3]> = (0..8).map(|i| [(i & 1) as f64, (i >> 1 & 1) as f64, (i >> 2) as f64]).collect();
    let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    let mut edges: Vec<[usize; 2]> = Vec::new();
    let mut corner_edges = Vec::new();
    for face in &faces {
        for k in 0..4 {
            let (a, b) = (face[k], face[(k + 1) % 4]);
            let e = edges.iter().position(|e| *e == [a.min(b), a.max(b)]).unwrap_or_else(|| {
                edges.push([a.min(b), a.max(b)]);
                edges.len() - 1
            });
            corner_edges.push(e);
        }
    }
    sculta_core::indexed::IndexedMesh { positions, edges, face_sizes: vec![4; 6], corner_verts: faces.concat(), corner_edges, ..Default::default() }
}

/// Every corner edge joins its corner to the next one, each edge is unique, and a closed result
/// uses every edge twice in opposite directions.
#[track_caller]
fn assert_valid(out: &sculta_core::indexed::Sourced, closed: bool) {
    let mesh = &out.mesh;
    let mut start = 0;
    let mut directed = std::collections::HashSet::new();
    for &size in &mesh.face_sizes {
        for k in 0..size {
            let (a, b) = (mesh.corner_verts[start + k], mesh.corner_verts[start + (k + 1) % size]);
            let edge = mesh.edges[mesh.corner_edges[start + k]];
            assert!(edge == [a, b] || edge == [b, a]);
            assert!(directed.insert((a, b)), "edge {a}-{b} used twice in one direction");
        }
        start += size;
    }
    let unique: std::collections::HashSet<_> = mesh.edges.iter().map(|&[a, b]| (a.min(b), a.max(b))).collect();
    assert_eq!(unique.len(), mesh.edges.len());
    assert_eq!(out.vertex.offsets.len(), mesh.positions.len() + 1);
    assert_eq!(out.corner.offsets.len(), mesh.corner_verts.len() + 1);
    if closed {
        assert!(directed.iter().all(|&(a, b)| directed.contains(&(b, a))));
        assert_eq!(directed.len(), 2 * mesh.edges.len());
    }
}

#[test]
fn native_mesh_ops_keep_bounds_and_topology() {
    use sculta_core::indexed::{bmesh, cut, hull, merge, offset, subset, transform};
    use sculta_core::math::Vec3;
    let cube = unit_cube();
    let near = |out: &sculta_core::indexed::Sourced, lo: [f64; 3], hi: [f64; 3]| {
        let (l, h) = bounds(&out.mesh);
        assert!((0..3).all(|i| (l[i] - lo[i]).abs() < 1e-9 && (h[i] - hi[i]).abs() < 1e-9), "{l:?} {h:?}");
    };
    let top = [false, true, false, false, false, false];
    let up = offset::extrude_region(&cube, &top, |_| Vec3::Z).unwrap();
    assert_valid(&up, true);
    near(&up, [0.0; 3], [1.0, 1.0, 2.0]);
    assert_eq!((up.mesh.positions.len(), up.mesh.face_sizes.len()), (12, 10));
    let open = subset::delete(&cube, "ONLY_FACE", "FACE", &top).unwrap();
    let fins = offset::extrude_edges(&open.mesh, &open.mesh.edges.iter().map(|&e| e == [4, 5]).collect::<Vec<_>>(), Vec3::Z).unwrap();
    assert_valid(&fins, false);
    near(&fins, [0.0; 3], [1.0, 1.0, 2.0]);
    let tris = cut::triangulate(&cube, "BEAUTY", true, 4, None).unwrap();
    assert_valid(&tris, true);
    assert_eq!(tris.mesh.face_sizes, vec![3; 12]);
    let quads = sculta_core::indexed::quads::tris_convert_to_quads(&tris.mesh, &[true; 12], 4.0, 4.0).unwrap();
    assert_valid(&quads, true);
    assert_eq!(quads.mesh.face_sizes, vec![4; 6]);
    near(&quads, [0.0; 3], [1.0, 1.0, 1.0]);
    let halves = cut::bisect(&cube, &[true, true, true, true, true, true], true, Vec3::new(0.0, 0.0, 0.5), Vec3::Z, false, false, true, 1e-4).unwrap();
    assert_valid(&halves, false);
    near(&halves, [0.0; 3], [1.0, 1.0, 0.5]);
    let capped = cut::bisect(&cube, &[true, true, true, true, true, true], true, Vec3::new(0.0, 0.0, 0.5), Vec3::Z, true, false, true, 1e-4).unwrap();
    assert_valid(&capped, true);
    assert_eq!(capped.mesh.face_sizes.len(), 6);
    let fine = cut::subdivide(&cube, &[true, true, true, true, true, true], 2).unwrap();
    assert_valid(&fine, true);
    assert_eq!((fine.mesh.positions.len(), fine.mesh.face_sizes.len()), (56, 54));
    let flat = merge::dissolve_limited(&fine.mesh, None, 0.1).unwrap();
    assert_valid(&flat, true);
    assert_eq!((flat.mesh.positions.len(), flat.mesh.face_sizes.len()), (8, 6));
    let mut corners = vec![false; fine.mesh.positions.len()];
    corners[32..].fill(true);
    let coarse = merge::dissolve_verts(&fine.mesh, &corners).unwrap();
    assert_valid(&coarse, true);
    assert_eq!((coarse.mesh.positions.len(), coarse.mesh.face_sizes.clone()), (32, vec![12; 6]));
    let tee = sculta_core::indexed::IndexedMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        edges: vec![[0, 1], [0, 2], [0, 3]],
        ..Default::default()
    };
    assert_eq!(merge::dissolve_verts(&tee, &[true, false, false, false]).unwrap().mesh.edges.len(), 3);
    let shell = hull::convex_hull(&fine.mesh, None).unwrap();
    assert_valid(&shell, true);
    near(&shell, [0.0; 3], [1.0; 3]);
    assert_eq!((shell.mesh.positions.len(), shell.mesh.face_sizes.len()), (8, 12));
    let row = transform::array(&cube, 3, Vec3::X).unwrap();
    near(&row, [0.0; 3], [3.0, 1.0, 1.0]);
    let welded = merge::weld(&row.mesh, 1e-6, None, true).unwrap();
    assert_eq!((welded.mesh.positions.len(), welded.mesh.face_sizes.len()), (16, 18));
    assert_eq!(bmesh::separate_loose(&row.mesh).unwrap().len(), 3);
    let flipped = transform::flip_faces(&cube, &[true, true, true, true, true, true]).unwrap();
    assert_valid(&flipped, true);
    let mut rim = vec![false; 8];
    rim[4..].fill(true);
    let capped = merge::edge_face_add(&open.mesh, &rim).unwrap();
    assert_valid(&capped, true);
    let (map, mirrored) = transform::transform_apply(([1.0, 0.0, 0.0], [0.0; 3], 1, [0.0, 0.0, std::f64::consts::FRAC_PI_2], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, -1.0], [1.0; 3]), true, true, true).unwrap();
    let moved: Vec<[f64; 3]> = cube.positions.iter().map(|p| std::array::from_fn(|i| map[i][0] * p[0] + map[i][1] * p[1] + map[i][2] * p[2] + map[i][3])).collect();
    assert!(mirrored && moved.iter().all(|p| p[0] > -1e-6 && p[0] < 1.0 + 1e-6 && p[1] > -1e-6 && p[2] < 1e-6));
}

/// A `Packed` result's header and its arrays by path, every value as f64.
fn unpacked(bytes: &[u8]) -> (serde_json::Value, std::collections::HashMap<String, Vec<f64>>) {
    assert_eq!(&bytes[..4], b"FMB1");
    let size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + size]).unwrap();
    let base = (8 + size).next_multiple_of(8);
    let arrays = header["arrays"].as_object().unwrap().iter().map(|(name, spec)| {
        let (dtype, offset, len) = (spec[0].as_str().unwrap(), spec[1].as_u64().unwrap() as usize, spec[2].as_u64().unwrap() as usize);
        let width: usize = dtype[2..].parse().unwrap();
        let values = (0..len).map(|k| {
            let at = &bytes[base + offset + k * width..base + offset + (k + 1) * width];
            match dtype {
                "<f8" => f64::from_le_bytes(at.try_into().unwrap()),
                "<f4" => f32::from_le_bytes(at.try_into().unwrap()) as f64,
                "<i8" => i64::from_le_bytes(at.try_into().unwrap()) as f64,
                "|b1" => at[0] as f64,
                _ => u32::from_le_bytes(at.try_into().unwrap()) as f64,
            }
        });
        (name.clone(), values.collect())
    });
    (header.clone(), arrays.collect())
}

#[test]
fn chain_runs_steps_in_order_on_the_selection_each_step_reads() {
    use sculta_core::indexed::run;
    use serde_json::json;
    // The top face is selected and subdivided; its pieces stay selected and are lifted.
    let mut cube = unit_cube();
    cube.select = [vec![false; 8], vec![false; 12], vec![false, true, false, false, false, false]];
    let top = json!({"selection": "FACE"});
    let steps = json!([
        {"op": "subdivide", "args": [top, 1]},
        {"op": "extrude_region", "args": [top, [0.0, 0.0, 0.5]]}
    ]);
    let (_, arrays) = unpacked(&run("chain", json!([cube, steps]).to_string().as_bytes()).unwrap());
    let z = arrays["mesh/positions"].chunks(3).map(|p| p[2]).fold(f64::MIN, f64::max);
    assert_eq!((arrays["mesh/face_sizes"].len(), z), (9 + 8, 1.5));
    assert!(run("chain", json!([unit_cube(), [{"op": "lift"}]]).to_string().as_bytes()).is_err());
}

#[test]
fn bisect_fill_caps_each_of_two_crossing_shells() {
    use sculta_core::indexed::cut;
    use sculta_core::math::Vec3;
    let (a, b) = (unit_cube(), unit_cube());
    let shift = |p: &[f64; 3]| [p[0] + 0.5, p[1] - 0.5, p[2]];
    let offset = |i: &usize| i + 8;
    let edges = a.edges.len();
    let both = sculta_core::indexed::IndexedMesh {
        positions: a.positions.iter().copied().chain(b.positions.iter().map(shift)).collect(),
        edges: a.edges.iter().copied().chain(b.edges.iter().map(|e| [e[0] + 8, e[1] + 8])).collect(),
        face_sizes: vec![4; 12],
        corner_verts: a.corner_verts.iter().copied().chain(b.corner_verts.iter().map(offset)).collect(),
        corner_edges: a.corner_edges.iter().copied().chain(b.corner_edges.iter().map(|e| e + edges)).collect(),
        ..Default::default()
    };
    let capped = cut::bisect(&both, &[true; 12], true, Vec3::new(0.0, 0.0, 0.5), Vec3::Z, true, false, true, 1e-4).unwrap();
    assert_valid(&capped, true);
    let (lo, hi) = bounds(&capped.mesh);
    assert!((0..3).all(|i| (lo[i] - [0.0, -0.5, 0.0][i]).abs() < 1e-9 && (hi[i] - [1.5, 1.0, 0.5][i]).abs() < 1e-9), "{lo:?} {hi:?}");
    let filled = capped.select[2].as_ref().unwrap();
    let fills: Vec<usize> = (0..capped.mesh.face_sizes.len()).filter(|&f| filled[f]).collect();
    assert_eq!(fills.len(), 2, "each crossing loop gets its own cap");
    assert!(fills.iter().all(|&f| capped.mesh.face_sizes[f] == 4));
}

#[test]
fn attributes_follow_every_node_and_edit_mode_drops_unneeded_optional_layers() {
    use sculta_core::indexed::{run, Attribute, Values};
    use serde_json::json;
    let mut cube = unit_cube();
    let layer = |name: &str, domain: &str, data_type: &str, width: usize, values: Values| Attribute { name: name.into(), domain: domain.into(), data_type: data_type.into(), width, values };
    cube.attributes = vec![
        layer("height", "POINT", "FLOAT", 1, Values::Float(cube.positions.iter().map(|p| p[2] as f32).collect())),
        layer("uv", "CORNER", "FLOAT2", 2, Values::Float(vec![0.5; 48])),
        layer("material_index", "FACE", "INT", 1, Values::Int(vec![2; 6])),
        layer("sharp_face", "FACE", "BOOLEAN", 1, Values::Bool(vec![false; 6])),
    ];
    let all = json!([true, true, true, true, true, true]);
    let steps = json!([{"op": "subdivide", "args": [all, 2], "edit": true}]);
    let (header, arrays) = unpacked(&run("chain", json!([cube.clone(), steps]).to_string().as_bytes()).unwrap());
    let more = json!([
        {"op": "subdivide", "args": [all, 2], "edit": true},
        {"op": "attribute_add", "args": ["sharp_face", "FACE", "BOOLEAN", 1]},
        {"op": "attribute_add", "args": ["crease", "EDGE", "FLOAT", 1]},
    ]);
    let (header1, arrays1) = unpacked(&run("chain", json!([cube, more]).to_string().as_bytes()).unwrap());
    let names = |h: &serde_json::Value| h["attributes"].as_array().unwrap().iter().map(|a| a["name"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
    let uv_select = [".uv_select_vert", ".uv_select_edge", ".uv_select_face"];
    assert_eq!(names(&header), [&["height", "uv", "material_index"][..], &uv_select].concat());
    assert_eq!(names(&header1), [&["height", "uv", "material_index"][..], &uv_select, &["sharp_face", "crease"]].concat());
    let faces = arrays["mesh/face_sizes"].len();
    let verts = arrays["mesh/positions"].len() / 3;
    let corners = arrays["mesh/corner_verts"].len();
    assert_eq!(arrays["attributes/0/values"].len(), verts);
    assert_eq!(arrays["attributes/1/values"].len(), 2 * corners);
    assert!(arrays["attributes/0/values"].iter().all(|&z| (-1e-6..=1.0 + 1e-6).contains(&z)));
    assert!(arrays["attributes/1/values"].iter().all(|&u| (u - 0.5).abs() < 1e-6));
    assert!(arrays["attributes/2/values"].len() == faces && arrays["attributes/2/values"].iter().all(|&m| m == 2.0));
    assert_eq!(arrays1["attributes/7/values"].len(), arrays1["mesh/edges"].len() / 2);
}
