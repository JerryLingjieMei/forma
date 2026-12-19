use sculta_core::indexed::IndexedMesh;

fn unit_quad() -> IndexedMesh {
    IndexedMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        edges: vec![[0, 1], [1, 2], [2, 3], [3, 0]],
        face_sizes: vec![4],
        corner_verts: vec![0, 1, 2, 3],
        corner_edges: vec![0, 1, 2, 3],
        ..Default::default()
    }
}

fn bounds(mesh: &IndexedMesh) -> ([f64; 3], [f64; 3]) {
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
    let fixed = sculta_core::indexed::offset::solidify(&unit_cube(), 0.2, 0.0, true, false, 1.0, true, Some((1e-4, false))).unwrap();
    let (lo, hi) = bounds(&fixed.mesh);
    assert!(lo[0] < 0.0 && hi[0] > 1.0 && hi[0] - lo[0] - 1.0 < 0.2 + 1e-6);
    assert_eq!((fixed.mesh.positions.len(), fixed.mesh.face_sizes.len()), (16, 12));
}

#[test]
fn solidify_constraints_splits_pinches_and_welds_short_edges() {
    use sculta_core::indexed::{offset::solidify, IndexedMesh};
    let solid = |mesh: &IndexedMesh| solidify(mesh, 0.2, -1.0, true, false, 0.0, false, Some((1e-4, true))).unwrap();
    let bowtie = IndexedMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        edges: vec![[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 0]],
        face_sizes: vec![3, 3],
        corner_verts: vec![0, 1, 2, 0, 3, 4],
        corner_edges: vec![0, 1, 2, 3, 4, 5],
        ..Default::default()
    };
    let shell = solid(&bowtie);
    assert_eq!((shell.mesh.positions.len(), shell.mesh.face_sizes.len()), (12, 10));
    let (lo, hi) = bounds(&shell.mesh);
    assert!((lo[2] + 0.2).abs() < 1e-6 && hi[2] < 1e-4);
    let mut pentagon = unit_quad();
    pentagon.positions.push([1.00005, 0.0, 0.0]);
    pentagon.edges = vec![[0, 1], [1, 4], [4, 2], [2, 3], [3, 0]];
    pentagon.face_sizes = vec![5];
    pentagon.corner_verts = vec![0, 1, 4, 2, 3];
    pentagon.corner_edges = vec![0, 1, 2, 3, 4];
    let shell = solid(&pentagon);
    assert_eq!((shell.mesh.positions.len(), shell.mesh.face_sizes.len()), (8, 6));
    assert!((bounds(&shell.mesh).1[0] - 1.000025).abs() < 1e-6, "the welded corner sits between the two");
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

fn unit_cube() -> IndexedMesh {
    let positions: Vec<[f64; 3]> = (0..8).map(|i| [(i & 1) as f64, (i >> 1 & 1) as f64, (i >> 2) as f64]).collect();
    cube_of(positions, [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]])
}

fn cube_of(positions: Vec<[f64; 3]>, faces: [[usize; 4]; 6]) -> IndexedMesh {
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
    IndexedMesh { positions, edges, face_sizes: vec![4; 6], corner_verts: faces.concat(), corner_edges, ..Default::default() }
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
    let mut wired = cube.clone();
    wired.positions.extend([[0.2, 0.5, 0.5], [0.8, 0.5, 0.5]]);
    wired.edges.push([8, 9]);
    let capped = cut::bisect(&wired, &[true, true, true, true, true, true], true, Vec3::new(0.0, 0.0, 0.5), Vec3::Z, true, false, true, 1e-4).unwrap();
    assert_eq!(capped.mesh.face_sizes.len(), 6);
    let fine = cut::subdivide(&cube, &[true, true, true, true, true, true], 2).unwrap();
    assert_valid(&fine, true);
    assert_eq!((fine.mesh.positions.len(), fine.mesh.face_sizes.len()), (56, 54));
    let flat = merge::dissolve_limited(&fine.mesh, None, 0.1, false).unwrap();
    assert_valid(&flat, true);
    assert_eq!((flat.mesh.positions.len(), flat.mesh.face_sizes.len()), (8, 6));
    let mut creased = fine.mesh.clone();
    let values = sculta_core::indexed::Values::Bool(vec![true; creased.edges.len()]);
    creased.attributes.push(sculta_core::indexed::Attribute { name: "sharp_edge".into(), domain: "EDGE".into(), data_type: "BOOLEAN".into(), width: 1, values });
    let kept = merge::dissolve_limited(&creased, None, 0.1, true).unwrap();
    assert_eq!((kept.mesh.positions.len(), kept.mesh.face_sizes.len()), (56, 54));
    let mut corners = vec![false; fine.mesh.positions.len()];
    corners[32..].fill(true);
    let coarse = merge::dissolve_verts(&fine.mesh, &corners).unwrap();
    assert_valid(&coarse, true);
    assert_eq!((coarse.mesh.positions.len(), coarse.mesh.face_sizes.clone()), (32, vec![12; 6]));
    let tee = IndexedMesh {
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
    assert_eq!((welded.mesh.positions.len(), welded.mesh.face_sizes.len()), (16, 16), "the faces the cubes share are doubles");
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

/// `steps`, each an operator's path and its arguments by name, on an object at the identity.
fn operated(mesh: IndexedMesh, steps: &[(&str, serde_json::Value)]) -> Result<IndexedMesh, String> {
    use sculta_core::indexed::{ops, Unpacked};
    let mut object = ops::Object::new(mesh);
    for (path, arguments) in steps {
        let operator = ops::find(ops::TABLE, path).ok_or_else(|| format!("no operator {path}"))?;
        operator.run(&mut object, ops::Arguments::new(arguments.as_object().cloned().unwrap_or_default(), &Unpacked::default(), None))?;
    }
    Ok(object.mesh)
}

#[test]
fn operators_run_in_order_and_refuse_what_they_do_not_have() {
    use serde_json::json;
    let top = [false, true, false, false, false, false];
    let lifted = operated(unit_cube(), &[("mesh.subdivide", json!({"face_mask": top})), ("mesh.extrude_faces", json!({"face_mask": [true, true, true, true, false, false, false, false, false], "value": [0.0, 0.0, 0.5]}))]);
    assert!(lifted.unwrap().face_sizes.len() > 9);
    let refused = |path: &str, arguments: serde_json::Value| operated(unit_cube(), &[(path, arguments)]).unwrap_err();
    assert_eq!(refused("mesh.inset", json!({"use_outset": true, "thickness": 0.1})), "unsupported: inset: use_outset");
    assert_eq!(refused("mesh.inset", json!({"thicknes": 0.1})), "unsupported: inset: thicknes");
    assert_eq!(refused("mesh.lift", json!({})), "no operator mesh.lift");
    let before = unit_cube();
    assert_eq!(operated(before.clone(), &[("mesh.inset", json!({"use_outset": false, "face_mask": [false, false, false, false, false, false]}))]).unwrap().face_sizes, before.face_sizes);
}

/// A vertex halfway along a bevelled edge has only the edge's two halves: each side of the cut runs
/// in its own face, so the solid keeps its box (Blender's node takes one face for both sides).
#[test]
fn bevel_at_a_vertex_with_two_edges_stays_in_the_solid() {
    use sculta_core::indexed::{Attribute, Values};
    use serde_json::json;
    let cube = unit_cube();
    let split = cube.edges.iter().position(|&e| e == [4, 5]).unwrap();
    let (mut mesh, middle, second) = (cube.clone(), cube.positions.len(), cube.edges.len());
    mesh.positions.push([0.5, 0.0, 1.0]);
    mesh.edges[split] = [4, middle];
    mesh.edges.push([middle, 5]);
    (mesh.face_sizes, mesh.corner_verts, mesh.corner_edges) = Default::default();
    for (verts, edges) in cube.corner_verts.chunks(4).zip(cube.corner_edges.chunks(4)) {
        let mut size = 4;
        for (&v, &e) in verts.iter().zip(edges) {
            mesh.corner_verts.push(v);
            mesh.corner_edges.push(if e != split || v == 4 { e } else { second });
            if e == split {
                mesh.corner_verts.push(middle);
                mesh.corner_edges.push(if v == 4 { second } else { split });
                size = 5;
            }
        }
        mesh.face_sizes.push(size);
    }
    let width = (0..mesh.edges.len()).map(|e| if e == split || e == second { 0.1 } else { 0.0 }).collect();
    mesh.attributes.push(Attribute { name: "width".into(), domain: "EDGE".into(), data_type: "FLOAT".into(), width: 1, values: Values::Float(width) });
    for segments in [1, 2, 3] {
        let cut = operated(mesh.clone(), &[("modifier.mesh_bevel", json!({"width_attribute": "width", "segments": segments}))]).unwrap();
        let (lo, hi) = bounds(&cut);
        assert!((0..3).all(|i| lo[i].abs() < 1e-6 && (hi[i] - 1.0).abs() < 1e-6), "{segments} segments: {lo:?} {hi:?}");
        assert!(cut.face_sizes.len() > 6);
    }
}

#[test]
fn bisect_fill_caps_each_of_two_crossing_shells() {
    use sculta_core::indexed::cut;
    use sculta_core::math::Vec3;
    let (a, b) = (unit_cube(), unit_cube());
    let shift = |p: &[f64; 3]| [p[0] + 0.5, p[1] - 0.5, p[2]];
    let offset = |i: &usize| i + 8;
    let edges = a.edges.len();
    let both = IndexedMesh {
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
fn bisect_fill_over_a_cut_edge_whose_faces_were_cleared() {
    use sculta_core::indexed::cut;
    use sculta_core::math::Vec3;
    // Square rings at x = -1, 0, 1. Three sides of the x >= 0 tube are walled, the fourth wall
    // sits at x <= 0, so clearing x < 0 leaves that side's ring edge on the plane with no face.
    let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let positions: Vec<[f64; 3]> = [-1.0, 0.0, 1.0].iter().flat_map(|&x| square.iter().map(move |&[y, z]| [x, y, z])).collect();
    let ring = |r: usize, k: usize| 4 * r + k % 4;
    let mut faces: Vec<Vec<usize>> = (0..3).map(|k| vec![ring(1, k), ring(2, k), ring(2, k + 1), ring(1, k + 1)]).collect();
    faces.push(vec![ring(0, 3), ring(1, 3), ring(1, 4), ring(0, 4)]);
    faces.push((0..4).rev().map(|k| ring(2, k)).collect());
    let mesh = IndexedMesh::from_pydata(&positions, Vec::new(), &faces).unwrap();
    let capped = cut::bisect(&mesh, &vec![true; faces.len()], true, Vec3::ZERO, -Vec3::X, true, false, true, 1e-4).unwrap();
    let (lo, hi) = bounds(&capped.mesh);
    assert!(lo[0].abs() < 1e-9 && (hi[0] - 1.0).abs() < 1e-9, "{lo:?} {hi:?}");
    let filled = capped.select[2].as_ref().unwrap();
    assert_eq!(filled.iter().filter(|&&f| f).count(), 1, "the closed cut loop gets one cap");
}

#[test]
fn attributes_follow_every_node_and_edit_mode_drops_unneeded_optional_layers() {
    use sculta_core::indexed::{Attribute, Values};
    use serde_json::json;
    let mut cube = unit_cube();
    let layer = |name: &str, domain: &str, data_type: &str, width: usize, values: Values| Attribute { name: name.into(), domain: domain.into(), data_type: data_type.into(), width, values };
    cube.attributes = vec![
        layer("height", "POINT", "FLOAT", 1, Values::Float(cube.positions.iter().map(|p| p[2] as f32).collect())),
        layer("uv", "CORNER", "FLOAT2", 2, Values::Float(vec![0.5; 48])),
        layer("material_index", "FACE", "INT", 1, Values::Int(vec![2; 6])),
        layer("sharp_face", "FACE", "BOOLEAN", 1, Values::Bool(vec![false; 6])),
    ];
    let cut = operated(cube.clone(), &[("mesh.subdivide", json!({"number_cuts": 2}))]).unwrap();
    let more = [
        ("mesh.subdivide", json!({"number_cuts": 2})),
        ("attr.add", json!({"name": "sharp_face", "domain": "FACE", "data_type": "BOOLEAN"})),
        ("attr.add", json!({"name": "crease", "domain": "EDGE", "data_type": "FLOAT"})),
    ];
    let added = operated(cube, &more).unwrap();
    let names = |mesh: &IndexedMesh| mesh.attributes.iter().map(|a| a.name.clone()).collect::<Vec<_>>();
    let uv_select = [".uv_select_vert", ".uv_select_edge", ".uv_select_face"];
    assert_eq!(names(&cut), [&["height", "uv", "material_index"][..], &uv_select].concat());
    assert_eq!(names(&added), [&["height", "uv", "material_index"][..], &uv_select, &["sharp_face", "crease"]].concat());
    let [Values::Float(height), Values::Float(uv), Values::Int(material)] = [0, 1, 2].map(|k| &cut.attributes[k].values) else { panic!("the layers keep their types") };
    assert_eq!((height.len(), uv.len(), material.len()), (cut.positions.len(), 2 * cut.corner_verts.len(), cut.face_sizes.len()));
    assert!(height.iter().all(|z| (-1e-6..=1.0 + 1e-6).contains(z)) && uv.iter().all(|u| (u - 0.5).abs() < 1e-6) && material.iter().all(|&m| m == 2));
    assert!(matches!(&added.attributes[7].values, Values::Float(crease) if crease.len() == added.edges.len()));
}

#[test]
fn bridge_edge_loops_fills_between_rings_of_either_size_and_keeps_one_ring() {
    use sculta_core::indexed::{bridge::bridge_edge_loops, IndexedMesh};
    let ring = |n: usize, z: f64, start: usize| -> (Vec<[f64; 3]>, Vec<[usize; 2]>) {
        let points = (0..n).map(|k| [(k as f64 * std::f64::consts::TAU / n as f64).cos(), (k as f64 * std::f64::consts::TAU / n as f64).sin(), z]).collect();
        (points, (0..n).map(|k| [start + k, start + (k + 1) % n]).collect())
    };
    for (n, faces) in [(4, 4), (6, 10)] {
        let (mut positions, mut edges) = ring(4, 0.0, 0);
        let (more, joined) = ring(n, 1.0, 4);
        positions.extend(more);
        edges.extend(joined);
        let mesh = IndexedMesh { positions, edges: edges.clone(), ..Default::default() };
        let out = bridge_edge_loops(&mesh, &vec![true; edges.len()]).unwrap();
        assert_valid(&out, false);
        assert_eq!((out.mesh.positions.len(), out.mesh.face_sizes.len()), (4 + n, faces));
        let (lo, hi) = bounds(&out.mesh);
        assert!((lo[2]).abs() < 1e-9 && (hi[2] - 1.0).abs() < 1e-9);
        assert_eq!(out.select[2].as_ref().map(|s| s.iter().filter(|&&x| x).count()), Some(faces));
    }
    let (positions, edges) = ring(4, 0.0, 0);
    let single = IndexedMesh { positions, edges: edges.clone(), ..Default::default() };
    let kept = bridge_edge_loops(&single, &vec![true; edges.len()]).unwrap();
    assert_eq!((kept.mesh.positions.len(), kept.mesh.edges.len(), kept.mesh.face_sizes.len()), (4, 4, 0));
}

#[test]
fn first_hits_and_wire_cages_and_edge_subdivision_keep_their_contracts() {
    use sculta_core::indexed::{cut, merge, ray, wirefill};
    let quad = unit_quad();
    let hits = ray::first_hits(&quad.positions, &quad.face_sizes, &quad.corner_verts, &[[0.5, 0.5, 2.0], [3.0, 3.0, 2.0]], &[[0.0, 0.0, -3.0]; 2], &[1.0e30; 2]).unwrap();
    let hit = hits[0].as_ref().unwrap();
    assert!((hit.distance - 2.0).abs() < 1e-6 && hit.face == 0 && hit.normal[2].abs() > 0.99);
    assert!(hits[1].is_none());
    // Two rings of 24 points joined at every second point: four-sided and six-sided side faces and two caps.
    let ring = |z: f64| (0..24).map(move |i| [(i as f64 * std::f64::consts::TAU / 24.0).cos(), (i as f64 * std::f64::consts::TAU / 24.0).sin(), z]);
    let positions: Vec<[f64; 3]> = ring(0.0).chain(ring(1.0)).collect();
    let mut wire: Vec<[usize; 2]> = (0..24).flat_map(|i| [[i, (i + 1) % 24], [24 + i, 24 + (i + 1) % 24]]).collect();
    wire.extend((0..24).step_by(2).map(|i| [i, 24 + i]));
    let faces = wirefill::wire_faces(&positions, &wire, &vec![true; wire.len()], &[]).unwrap();
    assert_eq!(faces.len(), wire.len() - positions.len() + 2);
    assert_eq!(faces.iter().filter(|f| f.len() == 24).count(), 2);
    let mut cage = unit_quad();
    cage.edges = wire.clone();
    cage.positions = positions;
    cage.face_sizes.clear();
    cage.corner_verts.clear();
    cage.corner_edges.clear();
    assert_eq!(merge::holes_fill(&cage, None, 0).unwrap().mesh.face_sizes.len(), faces.len());
    let cut = cut::subdivide_edges(&quad, &[true, false, true, false], 2).unwrap();
    assert_eq!(cut.mesh.positions.len(), 8);
}

#[test]
fn skin_makes_closed_tubes_and_branch_hulls_with_blenders_counts() {
    use sculta_core::indexed::{skin, IndexedMesh};
    let wire = |positions: Vec<[f64; 3]>, edges: Vec<[usize; 2]>| IndexedMesh { positions, edges, ..Default::default() };
    let rod = skin::skin(&wire(vec![[0.0; 3], [0.0, 0.0, 0.5]], vec![[0, 1]]), &[[0.1, 0.1]; 2], &[true, false]).unwrap();
    assert_valid(&rod, true);
    let within = |out: &sculta_core::indexed::Sourced, lo: [f64; 3], hi: [f64; 3]| {
        let (a, b) = bounds(&out.mesh);
        assert!((0..3).all(|i| (a[i] - lo[i]).abs() < 1e-6 && (b[i] - hi[i]).abs() < 1e-6), "{a:?} {b:?}");
    };
    within(&rod, [-0.1, -0.1, 0.0], [0.1, 0.1, 0.5]);
    assert_eq!((rod.mesh.positions.len(), rod.mesh.face_sizes.len()), (16, 14));
    let tee = skin::skin(&wire(vec![[0.0; 3], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1], [0, 2], [0, 3]]), &[[0.1, 0.1]; 4], &[true, false, false, false]).unwrap();
    assert_valid(&tee, true);
    within(&tee, [-1.0, -0.1, -0.1], [1.0, 1.0, 0.1]);
    assert_eq!((tee.mesh.positions.len(), tee.mesh.face_sizes.len()), (68, 66));
    assert!(skin::skin(&wire(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![[0, 1]]), &[[0.1, 0.1]; 2], &[false, false]).is_err());
}

/// The Mirror modifier's bisect and merge, counted as Blender 5.2 counts them (a unit cube across or against the plane).
#[test]
fn mirror_bisects_across_the_plane_and_merges_what_meets_it() {
    use sculta_core::indexed::transform;
    // Blender 5.2's mirror of procfunc's cube moved to x 0.4, its faces in the order that mesh has them.
    let across = {
        let positions = (0..8).map(|i| [if i < 4 { -0.6 } else { 1.4 }, [-1.0, -1.0, 1.0, 1.0][i % 4], [-1.0, 1.0, -1.0, 1.0][i % 4]]).collect();
        let mut cube = cube_of(positions, [[0, 1, 3, 2], [2, 3, 7, 6], [6, 7, 5, 4], [4, 5, 1, 0], [2, 6, 4, 0], [7, 3, 1, 5]]);
        cube.select = [vec![true; 8], vec![true; 12], vec![true; 6]];
        cube
    };
    let x = [true, false, false];
    let counts = |out: &sculta_core::indexed::Sourced| (out.mesh.positions.len(), out.mesh.edges.len(), out.mesh.face_sizes.len());
    let selected = |out: &sculta_core::indexed::Sourced| out.select.clone().map(|t| t.unwrap().into_iter().filter(|&s| s).count());
    let kept = transform::mirror(&across, x, x, [false; 3], None).unwrap();
    assert_valid(&kept, false);
    assert_eq!(counts(&kept), (16, 24, 10));
    assert_eq!(selected(&kept), [8, 16, 6], "what the cut makes stays unselected");
    assert!((bounds(&kept.mesh).1[0] - 1.4).abs() < 1e-6 && (bounds(&kept.mesh).0[0] + 1.4).abs() < 1e-6);
    let merged = transform::mirror(&across, x, x, x, Some(0.001)).unwrap();
    assert_valid(&merged, true);
    assert_eq!(counts(&merged), (12, 20, 10));
    assert_eq!(selected(&merged), [8, 16, 6]);
    assert!((bounds(&merged.mesh).1[0] - 0.6).abs() < 1e-6 && (bounds(&merged.mesh).0[0] + 0.6).abs() < 1e-6);
    let touching = transform::mirror(&unit_cube(), x, [false; 3], [false; 3], Some(0.001)).unwrap();
    assert_eq!(touching.select.clone().map(|t| t.unwrap().len()), [12, 20, 11]);
    assert_eq!(counts(&touching), (12, 20, 11));
}

#[test]
fn weld_splits_pinched_faces_into_simple_cycles() {
    use sculta_core::indexed::{merge, IndexedMesh};
    // Hairpin: vertices 1 and 3 weld across vertex 2, collapsing the 2-edge spike and leaving one triangle.
    let hairpin = IndexedMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.5, 0.0], [1.0, 1e-5, 0.0], [0.0, 1.0, 0.0]],
        edges: vec![[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]],
        face_sizes: vec![5],
        corner_verts: vec![0, 1, 2, 3, 4],
        corner_edges: vec![0, 1, 2, 3, 4],
        ..Default::default()
    };
    let out = merge::weld(&hairpin, 1e-3, None, false).unwrap();
    assert_valid(&out, false);
    assert_eq!((out.mesh.positions.len(), out.mesh.edges.len(), out.mesh.face_sizes.len()), (4, 4, 1));
    // Figure-8: vertices 1 and 4 weld, splitting the hexagon into two triangles.
    let fig8 = IndexedMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1e-5, 0.0], [0.0, 1.0, 0.0]],
        edges: vec![[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]],
        face_sizes: vec![6],
        corner_verts: vec![0, 1, 2, 3, 4, 5],
        corner_edges: vec![0, 1, 2, 3, 4, 5],
        ..Default::default()
    };
    let out = merge::weld(&fig8, 1e-3, None, false).unwrap();
    assert_valid(&out, false);
    assert_eq!((out.mesh.positions.len(), out.mesh.edges.len(), out.mesh.face_sizes.len()), (5, 6, 2));
}

#[test]
fn dag_lazy_composition_parallel_wave_and_transactional_wire() {
    use sculta_core::indexed::compose::{AssemblyOptions, AttrEdit, SpatialTransform, IDENTITY_F32};
    use sculta_core::indexed::dag::{DagAssemblyPart, DagStep, MeshDag};
    use sculta_core::indexed::{metrics, run, vault, IndexedMesh, Values};
    use serde_json::{json, Value};

    // 1. Lazy MeshDag with branching, copy-on-write, Placement + Affine transforms, batched EditAttrs, Assemble, and single-pass FaceMetrics.
    let mut dag = MeshDag::new();
    let base = dag.push(DagStep::FromTopology {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 2.0], [0.0, 0.0, 2.0]],
        corner_verts: vec![0, 1, 2, 3],
        face_sizes: vec![4],
        edges: vec![],
    });
    let placement_a = ([3.0, 0.0, 0.0], [0.0; 3], 1, [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0; 3], [1.0; 3]);
    let branch_a = dag.push(DagStep::Transform {
        input: base,
        transform: SpatialTransform::Placement { placement: placement_a, location: true, rotation: false, scale: false },
    });
    let tagged_a = dag.push(DagStep::EditAttrs {
        input: branch_a,
        edits: vec![
            AttrEdit::Write { name: "tag".into(), domain: "FACE".into(), data_type: "INT".into(), values: Values::Int(vec![7]) },
            AttrEdit::Fill { name: "temp".into(), domain: "FACE".into(), data_type: "INT".into(), width: 1, mask: None, value: 1.0 },
            AttrEdit::Remove { names: vec!["temp".into()] },
        ],
    });
    let branch_b = dag.push(DagStep::Transform {
        input: base,
        transform: SpatialTransform::Affine {
            matrix: [[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            flip_mirrored_winding: true,
        },
    });
    let assembled = dag.push(DagStep::Assemble {
        parts: vec![
            DagAssemblyPart { input: tagged_a, transforms: vec![IDENTITY_F32], material_map: vec![0] },
            DagAssemblyPart { input: branch_b, transforms: vec![IDENTITY_F32], material_map: vec![1] },
        ],
        options: AssemblyOptions::default(),
    });
    let out = dag.eval().unwrap();
    assert_eq!(out[base].positions[0], [0.0, 0.0, 0.0]);
    assert_eq!(out[branch_a].positions[0], [3.0, 0.0, 0.0]);
    assert_eq!(out[branch_b].positions[1], [-1.0, 0.0, 0.0]);
    assert_eq!((out[assembled].positions.len(), out[assembled].face_sizes.len()), (8, 2));
    assert!(out[assembled].attributes.iter().any(|a| a.name == "tag"));
    assert!(!out[assembled].attributes.iter().any(|a| a.name == "temp"));
    let fm = metrics::measure_faces(&out[assembled]);
    assert_eq!(fm.normals, metrics::normals(&out[assembled]));
    assert_eq!(fm.centers, metrics::centers(&out[assembled]));
    assert_eq!(fm.areas, metrics::areas(&out[assembled]));
    assert_eq!(fm.areas, vec![2.0, 2.0]);
    assert!((metrics::normals(&out[base])[0][1] + 1.0).abs() < 1e-6);

    // 2. Parallel wave (>= 64 independent leaves) produces deterministic assembled bounds and counts.
    let mut wide = MeshDag::new();
    let mut parts = Vec::new();
    for i in 0..72 {
        let x0 = i as f64 * 2.0;
        let leaf = wide.push(DagStep::FromTopology {
            positions: vec![[x0, 0.0, 0.0], [x0 + 1.0, 0.0, 0.0], [x0 + 1.0, 1.0, 0.0], [x0, 1.0, 0.0]],
            corner_verts: vec![0, 1, 2, 3],
            face_sizes: vec![4],
            edges: vec![],
        });
        parts.push(DagAssemblyPart { input: leaf, transforms: vec![IDENTITY_F32], material_map: vec![0] });
    }
    let merged = wide.push(DagStep::Assemble { parts, options: AssemblyOptions::default() });
    let wide_out = wide.eval().unwrap();
    assert_eq!((wide_out[merged].positions.len(), wide_out[merged].face_sizes.len()), (72 * 4, 72));
    let (lo, hi) = bounds(&wide_out[merged]);
    assert!((lo[0] - 0.0).abs() < 1e-6 && (hi[0] - 143.0).abs() < 1e-6);

    // 3. Wire `dag_eval` through `indexed::run` is transactional on refusal: drops do not fire on error.
    let id_mat = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let quad = IndexedMesh::from_topology(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], vec![], &[0, 1, 2, 3], &[4]).unwrap();
    let slot = vault::open(quad);
    let bad = json!([
        [{"op": "vault", "handle": slot}],
        [0],
        {"op": "operate", "object": [{"graph_node": 0}, id_mat, [true, false, false], -1], "steps": [{"operator": "mesh.does_not_exist", "arguments": {}}]},
        [slot]
    ]);
    let err = run("dag_eval", bad.to_string().as_bytes()).unwrap_err();
    assert!(err.starts_with("unsupported: "), "{err}");
    assert!(vault::get(slot).is_ok(), "refused dag_eval must not drop vault slots");

    // 4. Wire `dag_eval` commits and drops cleanly on success.
    let ok_req = json!([[{"op": "vault", "handle": slot}], [], {"op": "counts", "node": 0}, [slot]]);
    let ok_ans: Value = serde_json::from_slice(&run("dag_eval", ok_req.to_string().as_bytes()).unwrap()).unwrap();
    assert_eq!(ok_ans["counts"], json!([4, 4, 1, 4]));
    assert!(vault::get(slot).is_err(), "committed drop must remove slot");
}

#[test]
fn compose_assemble_filter_and_partition_contracts() {
    use sculta_core::indexed::compose::{
        self, AssemblyOptions, AssemblySource, AttrEdit, ElementFilter, FilterDomain, FilterSource, MeshPartition,
    };
    use sculta_core::indexed::{metrics, IndexedMesh, Values};

    let quad = IndexedMesh::from_topology(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], vec![], &[0, 1, 2, 3], &[4]).unwrap();
    let transforms = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    ];
    let tiled = compose::assemble(
        &[AssemblySource { mesh: &quad, transforms: &transforms, material_map: &[] }],
        AssemblyOptions { preserve_internal_attrs: false, flip_mirrored_winding: true },
    )
    .unwrap();
    assert_eq!((tiled.positions.len(), tiled.face_sizes.len()), (8, 2));
    // Mirrored copy flips winding so its normal stays +Z rather than inverting to -Z.
    let normals = metrics::normals(&tiled);
    assert!(normals[0][2] > 0.99 && normals[1][2] > 0.99, "{normals:?}");

    // Partition by FaceLabels and by ConnectedComponents.
    let by_label = compose::partition_mesh(&tiled, &MeshPartition::FaceLabels { labels: &[10, 20], groups: &[10, 99, 20], skip_select: true }).unwrap();
    assert!(by_label[0].is_some() && by_label[1].is_none() && by_label[2].is_some());
    assert_eq!(by_label[0].as_ref().unwrap().positions.len(), 4);

    let by_comp = compose::partition_mesh(&tiled, &MeshPartition::ConnectedComponents { skip_select: false }).unwrap();
    assert_eq!(by_comp.len(), 2);
    assert!(by_comp.iter().all(|p| p.as_ref().unwrap().positions.len() == 4));

    // Filter FACE domain directly by explicit mask and POINT domain by inverted attribute.
    let face0 = compose::filter_elements(&tiled, &ElementFilter { domain: FilterDomain::Face, source: FilterSource::Mask(&[true, false]), invert: false, skip_select: true }).unwrap();
    assert_eq!((face0.positions.len(), face0.face_sizes.len()), (4, 1));

    let mut tagged = tiled;
    compose::edit_attributes(
        &mut tagged,
        &[AttrEdit::Write { name: "drop".into(), domain: "POINT".into(), data_type: "BOOLEAN".into(), values: Values::Bool(vec![false, false, false, false, true, true, true, true]) }],
    )
    .unwrap();
    let kept = compose::filter_elements(&tagged, &ElementFilter { domain: FilterDomain::Point, source: FilterSource::Attr("drop"), invert: true, skip_select: false }).unwrap();
    assert_eq!((kept.positions.len(), kept.face_sizes.len()), (4, 1));
}

#[test]
fn csg_boolean_union_difference_intersect_and_multi_shell_contracts() {
    use sculta_core::indexed::csg::{self, BoolOp, CsgOperand};
    use sculta_core::indexed::dag::{DagBooleanTool, DagStep, MeshDag};
    use sculta_core::indexed::ops::IDENTITY;
    use sculta_core::indexed::{compose, Attribute, IndexedMesh, Values};

    let mut a = unit_cube();
    a.attributes.push(Attribute { name: "material_index".into(), domain: "FACE".into(), data_type: "INT".into(), width: 1, values: Values::Int(vec![0; 6]) });
    a.attributes.push(Attribute { name: "UVMap".into(), domain: "CORNER".into(), data_type: "FLOAT2".into(), width: 2, values: Values::Float(vec![0.5; a.corner_verts.len() * 2]) });
    let mut b = unit_cube();
    b.attributes.push(Attribute { name: "material_index".into(), domain: "FACE".into(), data_type: "INT".into(), width: 1, values: Values::Int(vec![0; 6]) });

    let shift_x = |dx: f64| [[1.0, 0.0, 0.0, dx], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

    // Union of [0,1]^3 and [0.5,1.5] x [0,1]^2 has bounds [0,1.5] x [0,1] x [0,1] and both materials.
    let uni = csg::boolean_meshes(
        &CsgOperand { mesh: &a, matrix: IDENTITY, material_map: &[0] },
        &[CsgOperand { mesh: &b, matrix: shift_x(0.5), material_map: &[1] }],
        BoolOp::Union,
        false,
    )
    .unwrap();
    let (lo, hi) = bounds(&uni);
    assert!((lo[0] - 0.0).abs() < 1e-5 && (hi[0] - 1.5).abs() < 1e-5 && (hi[2] - 1.0).abs() < 1e-5, "{lo:?} {hi:?}");
    let Values::Int(mats) = &uni.attributes.iter().find(|x| x.name == "material_index").unwrap().values else { panic!("material_index") };
    assert!(mats.contains(&0) && mats.contains(&1));
    assert!(uni.attributes.iter().any(|x| x.name == "UVMap"));

    // Difference [0,1]^3 \ [0.5,1.5] x [0,1]^2 has bounds [0,0.5] x [0,1] x [0,1].
    let diff = csg::boolean_meshes(
        &CsgOperand { mesh: &a, matrix: IDENTITY, material_map: &[] },
        &[CsgOperand { mesh: &b, matrix: shift_x(0.5), material_map: &[1] }],
        BoolOp::Difference,
        false,
    )
    .unwrap();
    let (lo, hi) = bounds(&diff);
    assert!((lo[0] - 0.0).abs() < 1e-5 && (hi[0] - 0.5).abs() < 1e-5, "{lo:?} {hi:?}");

    // Intersect through MeshDag::Boolean with two shifted cubes -> [0.5, 0.75] in X.
    let mut dag = MeshDag::new();
    let na = dag.push(DagStep::Literal(a.clone()));
    let nb = dag.push(DagStep::Literal(b.clone()));
    let inter = dag.push(DagStep::Boolean {
        subject: na,
        subject_matrix: IDENTITY,
        subject_material_map: vec![0],
        tools: vec![
            DagBooleanTool { input: nb, matrix: shift_x(0.5), material_map: vec![1] },
            DagBooleanTool { input: nb, matrix: shift_x(-0.25), material_map: vec![2] },
        ],
        op: BoolOp::Intersect,
        self_intersect: false,
    });
    let out = dag.eval().unwrap();
    let (lo, hi) = bounds(&out[inter]);
    assert!((lo[0] - 0.5).abs() < 1e-5 && (hi[0] - 0.75).abs() < 1e-5, "{lo:?} {hi:?}");

    // Multi-shell cutter (two disjoint bores in one mesh, like scupper mouths) cuts both bores cleanly.
    let bore = IndexedMesh::from_topology(
        &[
            [0.0, -0.5, 0.25], [0.2, -0.5, 0.25], [0.2, 1.5, 0.25], [0.0, 1.5, 0.25],
            [0.0, -0.5, 0.75], [0.2, -0.5, 0.75], [0.2, 1.5, 0.75], [0.0, 1.5, 0.75],
        ],
        vec![],
        &[0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5],
        &[4; 6],
    )
    .unwrap();
    let multi_bore = compose::assemble(
        &[compose::AssemblySource {
            mesh: &bore,
            transforms: &[
                [1.0, 0.0, 0.0, 0.15, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.65, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ],
            material_map: &[],
        }],
        compose::AssemblyOptions::default(),
    )
    .unwrap();
    let punched = csg::boolean_meshes(
        &CsgOperand { mesh: &a, matrix: IDENTITY, material_map: &[] },
        &[CsgOperand { mesh: &multi_bore, matrix: IDENTITY, material_map: &[] }],
        BoolOp::Difference,
        true,
    )
    .unwrap();
    let (lo, hi) = bounds(&punched);
    assert!((lo[0] - 0.0).abs() < 1e-5 && (hi[0] - 1.0).abs() < 1e-5 && punched.face_sizes.len() > 12);
}

#[test]
fn dag_vertex_normals_ray_cast_and_unsubdivide_selection_contracts() {
    use sculta_core::indexed::{merge, run, vault, Unpacked};
    use serde_json::{json, Value};

    let cube = unit_cube();
    let slot = vault::open(cube.clone());

    let vn_req = serde_json::to_vec(&json!([
        [{"op": "vault", "handle": slot}],
        [],
        {"op": "vertex_normals", "node": 0}
    ]))
    .unwrap();
    let vn_bytes = run("dag_eval", &vn_req).unwrap();
    let vn_out = Unpacked::read(&vn_bytes).unwrap();
    let vn_vals: Vec<[f32; 3]> = vn_out.take("vertex_normals", &json!({"array": "values"})).unwrap();
    assert_eq!(vn_vals.len(), 8);
    for chunk in &vn_vals {
        let len = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5, "{chunk:?}");
    }

    let hit_req = serde_json::to_vec(&json!([
        [{"op": "vault", "handle": slot}],
        [],
        {"op": "ray_cast", "node": 0, "origin": [0.5, 0.5, 5.0], "direction": [0.0, 0.0, -1.0], "distance": 100.0}
    ]))
    .unwrap();
    let hit_val: Value = serde_json::from_slice(&run("dag_eval", &hit_req).unwrap()).unwrap();
    assert_eq!(hit_val["hit"], json!(true));
    assert!((hit_val["location"][2].as_f64().unwrap() - 1.0).abs() < 1e-5, "{hit_val}");
    assert!(hit_val["face"].as_i64().unwrap() >= 0);

    let miss_req = serde_json::to_vec(&json!([
        [{"op": "vault", "handle": slot}],
        [],
        {"op": "ray_cast", "node": 0, "origin": [10.0, 10.0, 5.0], "direction": [0.0, 0.0, -1.0], "distance": 100.0}
    ]))
    .unwrap();
    let miss_val: Value = serde_json::from_slice(&run("dag_eval", &miss_req).unwrap()).unwrap();
    assert_eq!(miss_val["hit"], json!(false));
    assert_eq!(miss_val["face"], json!(-1));

    vault::drop_slots(&[slot]);

    let unsub = merge::unsubdivide(&cube, &vec![true; cube.positions.len()], 1).unwrap();
    assert_valid(&unsub, true);
    assert!(unsub.select[0].as_ref().unwrap().iter().all(|&b| b));
    assert!(unsub.select[1].as_ref().unwrap().iter().all(|&b| b));
    assert!(unsub.select[2].as_ref().unwrap().iter().all(|&b| b));
}

#[test]
fn solidify_complex_splits_an_edge_of_three_faces() {
    // Three fins on the x axis (towards +y, -y and +z): Complex mode gives the shared vertices one copy per
    // wedge between fins and caps each end with a triangle through them (Blender: 18 vertices, 17 faces, closed).
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
    let faces = [[0, 1, 2, 3], [1, 0, 5, 4], [0, 1, 6, 7]];
    let mut edges: Vec<[usize; 2]> = Vec::new();
    let mut corner_edges = Vec::new();
    for face in &faces {
        for k in 0..4 {
            let key = [face[k].min(face[(k + 1) % 4]), face[k].max(face[(k + 1) % 4])];
            let e = edges.iter().position(|e| *e == key).unwrap_or_else(|| {
                edges.push(key);
                edges.len() - 1
            });
            corner_edges.push(e);
        }
    }
    let fins = IndexedMesh { positions, edges, face_sizes: vec![4; 3], corner_verts: faces.concat(), corner_edges, ..Default::default() };
    let shell = sculta_core::indexed::offset::solidify(&fins, 0.2, 0.0, true, false, 0.0, false, Some((1e-4, false))).unwrap();
    assert_valid(&shell, true);
    assert_eq!((shell.mesh.positions.len(), shell.mesh.face_sizes.len()), (18, 17));
    let (lo, hi) = bounds(&shell.mesh);
    assert!((lo[1] + 1.0).abs() < 1e-6 && (hi[1] - 1.0).abs() < 1e-6 && (lo[2] + 0.1).abs() < 1e-6 && (hi[2] - 1.0).abs() < 1e-6);
}
