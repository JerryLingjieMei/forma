//! Geometry nodes on curves: the curve primitives, `Curve to Mesh`, `Resample Curve`, `Fillet Curve` and the curve
//! settings, over the kernels of [`super::curves`].

use super::curves::{self, Curves};
use super::{field, truthy, unsupported, Const, Eval, Geometry, In, Mesh, Node, Outputs, R};
use std::rc::Rc;

pub fn holds(kind: &str) -> bool {
    matches!(
        kind,
        "GeometryNodeCurveToMesh"
            | "GeometryNodeCurveQuadraticBezier"
            | "GeometryNodeSetCurveRadius"
            | "GeometryNodeSetCurveNormal"
            | "GeometryNodeResampleCurve"
            | "GeometryNodeCurvePrimitiveCircle"
            | "GeometryNodeCurvePrimitiveLine"
            | "GeometryNodeCurvePrimitiveQuadrilateral"
            | "GeometryNodeFilletCurve"
            | "GeometryNodeCurveStar"
            | "GeometryNodeMeshToCurve"
            | "GeometryNodeCurveSplineType"
            | "GeometryNodeEdgePathsToCurves"
            | "GeometryNodeSubdivideCurve"
            | "GeometryNodeTrimCurve"
    )
}

fn curve(c: Curves) -> R<Outputs> {
    Ok(vec![("curve".into(), In::Value(Const::Geometry(Geometry::Curves(Rc::new(c)))))])
}

fn mode(node: &Node) -> String {
    node.menu("Mode", "mode")
}

pub fn run(eval: &Eval, node: &Rc<Node>) -> R<Outputs> {
    let number = |name: &str, default: f64| eval.number(node, name, default);
    let vector = |name: &str, default: [f32; 3]| eval.vector(node, name, default);
    match node.kind.as_str() {
        "GeometryNodeCurveToMesh" => {
            let source = eval.curves(node, "Curve")?;
            let main = source.evaluated();
            let profile = match node.input("Profile Curve", 0) {
                None => None,
                Some(_) => Some(eval.curves(node, "Profile Curve")?.evaluated()),
            };
            let scales = match node.input("Scale", 0) {
                Some(v) if profile.is_some() => {
                    let context = if source.curved() { vec![] } else { super::points::curve_context(&source) };
                    field::evaluate_on(eval, v, &main.pos, &context, "POINT")?.component(0)
                }
                _ => vec![],
            };
            let caps = profile.is_some() && truthy(node.input("Fill Caps", 0), false)?;
            let mesh = curves::curve_to_mesh(&main, profile.as_ref(), &scales, caps)
                .map_err(|m| super::Error::Unsupported(format!("geometry nodes: {m}")))?;
            Ok(vec![("mesh".into(), In::Value(Const::Geometry(Geometry::Mesh(Rc::new(Mesh::new(mesh))))))])
        }
        "GeometryNodeMeshToCurve" => {
            let source = eval.mesh(node, "Mesh")?;
            let m = &source.mesh;
            if m.attributes.iter().any(|a| !a.name.starts_with("sharp_") && !a.name.starts_with("__")) {
                return unsupported("GeometryNodeMeshToCurve of a mesh with attributes");
            }
            let chosen = match node.input("Selection", 0) {
                None => vec![true; m.edges.len()],
                Some(v) => field::evaluate_on_mesh(eval, v, m, "EDGE")?
                    .component(0)
                    .iter()
                    .map(|x| field::as_bool(*x))
                    .collect(),
            };
            let edges: Vec<[usize; 2]> = m.edges.iter().zip(&chosen).filter(|(_, c)| **c).map(|(e, _)| *e).collect();
            let mut incident = vec![vec![]; m.positions.len()];
            for (i, [a, b]) in edges.iter().enumerate() {
                incident[*a].push(i);
                if a != b {
                    incident[*b].push(i);
                }
            }
            let mut used = vec![false; edges.len()];
            let other = |edge: usize, v: usize| if edges[edge][0] == v { edges[edge][1] } else { edges[edge][0] };
            let mut paths: Vec<(Vec<usize>, bool)> = vec![];
            // open paths run from a vertex of degree other than two along degree-two vertices to the next such vertex
            let walk = |start: usize, first: usize, used: &mut Vec<bool>| {
                let mut path = vec![start];
                let (mut at, mut edge) = (start, first);
                loop {
                    used[edge] = true;
                    at = other(edge, at);
                    path.push(at);
                    if incident[at].len() != 2 {
                        break;
                    }
                    match incident[at].iter().find(|e| !used[**e]) {
                        Some(next) => edge = *next,
                        None => break,
                    }
                }
                path
            };
            for v in 0..incident.len() {
                if incident[v].len() == 2 {
                    continue;
                }
                for e in incident[v].clone() {
                    if !used[e] {
                        paths.push((walk(v, e, &mut used), false));
                    }
                }
            }
            for v in 0..incident.len() {
                if let Some(first) = incident[v].iter().find(|e| !used[**e]).copied() {
                    let mut path = walk(v, first, &mut used);
                    path.pop();
                    paths.push((path, true));
                }
            }
            let mut c = Curves::default();
            for (path, cyclic) in paths {
                c.push_poly(path.iter().map(|v| source.mesh.positions[*v].map(|x| x as f32)).collect(), cyclic);
            }
            curve(c)
        }
        "GeometryNodeSubdivideCurve" | "GeometryNodeTrimCurve" => {
            let source = eval.curves(node, "Curve")?;
            let source =
                if source.kind.iter().all(|k| *k == curves::Kind::Nurbs) && node.kind == "GeometryNodeTrimCurve" {
                    let ev = source.evaluated();
                    let mut poly = Curves::default();
                    for c in 0..ev.count() {
                        poly.push_poly(ev.pos[ev.range(c)].to_vec(), ev.cyclic[c]);
                    }
                    Rc::new(poly)
                } else if source.curved() {
                    return unsupported(format!("{} of a NURBS spline", node.kind));
                } else {
                    source
                };
            let context = super::points::curve_context(&source);
            let at = |name: &str, default: f32| -> R<Vec<f32>> {
                match node.input(name, 0) {
                    Some(v) => Ok(field::evaluate_on(eval, v, &source.pos, &context, "POINT")?.component(0)),
                    None => Ok(vec![default; source.pos.len()]),
                }
            };
            if node.kind == "GeometryNodeSubdivideCurve" {
                let cuts: Vec<usize> = at("Cuts", 1.0)?.iter().map(|x| x.max(0.0) as usize).collect();
                curve(curves::subdivide(&source, &cuts))
            } else {
                let by_length = match mode(node).as_str() {
                    "" | "factor" => false,
                    "length" => true,
                    other => return unsupported(format!("GeometryNodeTrimCurve mode {other}")),
                };
                let (first, last) = (at("Start", 0.0)?, at("End", if by_length { 10.0 } else { 1.0 })?);
                let (first, last): (Vec<f32>, Vec<f32>) =
                    (0..source.count()).map(|s| (first[source.offsets[s]], last[source.offsets[s]])).unzip();
                curve(curves::trim(&source, &first, &last, by_length))
            }
        }
        "GeometryNodeEdgePathsToCurves" => {
            let source = eval.mesh(node, "Mesh")?;
            let m = &source.mesh;
            let n = m.positions.len();
            let starts = match node.input("Start Vertices", 0) {
                Some(v) => field::evaluate_on_mesh(eval, v, m, "POINT")?.component(0),
                None => vec![1.0; n],
            };
            let next = match node.input("Next Vertex Index", 0) {
                Some(v) => field::evaluate_on_mesh(eval, v, m, "POINT")?.component(0),
                None => vec![-1.0; n],
            };
            let mut c = Curves::default();
            for v in 0..n {
                if !field::as_bool(starts[v]) {
                    continue;
                }
                let mut path = vec![v];
                let mut seen = vec![false; n];
                seen[v] = true;
                let mut at = v;
                loop {
                    let to = next[at] as i64;
                    if to < 0 || to as usize >= n || seen[to as usize] {
                        break;
                    }
                    at = to as usize;
                    seen[at] = true;
                    path.push(at);
                }
                if path.len() > 1 {
                    c.push_poly(path.iter().map(|i| m.positions[*i].map(|x| x as f32)).collect(), false);
                }
            }
            curve(c)
        }
        "GeometryNodeCurveSplineType" => {
            if node.input("Selection", 0).is_some() {
                return unsupported("GeometryNodeCurveSplineType with a selection");
            }
            let to = match node.attr_text("spline_type").unwrap_or_else(|| "POLY".into()).to_uppercase().as_str() {
                "POLY" => curves::Kind::Poly,
                "BEZIER" => curves::Kind::Bezier,
                "NURBS" => curves::Kind::Nurbs,
                "CATMULL_ROM" => curves::Kind::CatmullRom,
                other => return unsupported(format!("GeometryNodeCurveSplineType {other}")),
            };
            let converted = curves::convert(&*eval.curves(node, "Curve")?, to)
                .map_err(|m| super::Error::Unsupported(format!("GeometryNodeCurveSplineType of {m}")))?;
            curve(converted)
        }
        "GeometryNodeCurveQuadraticBezier" => {
            let resolution = (number("Resolution", 16.0)? as usize).max(3);
            let (p1, p2, p3) = (
                vector("Start", [-1.0, 0.0, 0.0])?,
                vector("Middle", [0.0, 2.0, 0.0])?,
                vector("End", [1.0, 0.0, 0.0])?,
            );
            let step = 1.0 / resolution as f32;
            let lerp = |a: [f32; 3], b: [f32; 3], t: f32| [0, 1, 2].map(|k| a[k] * (1.0 - t) + b[k] * t);
            let points = (0..=resolution).map(|i| {
                let t = i as f32 * step;
                lerp(lerp(p1, p2, t), lerp(p2, p3, t), t)
            });
            curve(Curves::poly(points.collect(), false))
        }
        "GeometryNodeSetCurveRadius" => {
            let mut c = (*eval.curves(node, "Curve")?).clone();
            if c.curved() {
                return unsupported("GeometryNodeSetCurveRadius on a NURBS spline");
            }
            let context = super::points::curve_context(&c);
            let at = |name: &str| -> R<Vec<f32>> {
                match node.input(name, 0) {
                    Some(v) => Ok(field::evaluate_on(eval, v, &c.pos, &context, "POINT")?.component(0)),
                    None => Ok(vec![1.0; c.pos.len()]),
                }
            };
            let (wanted, radius) = (at("Selection")?, at("Radius")?);
            let before = if c.radius.is_empty() { vec![1.0; c.pos.len()] } else { c.radius.clone() };
            c.radius =
                (0..c.pos.len()).map(|i| if field::as_bool(wanted[i]) { radius[i] } else { before[i] }).collect();
            curve(c)
        }
        "GeometryNodeSetCurveNormal" => {
            let mut c = (*eval.curves(node, "Curve")?).clone();
            c.z_up = match mode(node).as_str() {
                "" | "minimum_twist" => false,
                "z_up" => true,
                other => return unsupported(format!("GeometryNodeSetCurveNormal mode {other}")),
            };
            curve(c)
        }
        "GeometryNodeResampleCurve" => {
            let ev = eval.curves(node, "Curve")?.evaluated();
            if !ev.radius.is_empty() && mode(node) != "evaluated" {
                return unsupported("GeometryNodeResampleCurve of a curve with radius");
            }
            let counts = match mode(node).as_str() {
                "count" => vec![number("Count", 10.0)? as usize; ev.count()],
                "length" => curves::count_for_length(&ev, number("Length", 1.0)? as f32),
                "evaluated" => {
                    return curve(Curves {
                        pos: ev.pos.clone(),
                        weight: vec![1.0; ev.pos.len()],
                        offsets: ev.offsets.clone(),
                        cyclic: ev.cyclic.clone(),
                        kind: vec![curves::Kind::Poly; ev.count()],
                        resolution: vec![12; ev.count()],
                        z_up: ev.z_up,
                        radius: ev.radius.clone(),
                    })
                }
                other => return unsupported(format!("GeometryNodeResampleCurve mode {other}")),
            };
            curve(curves::resample_count(&ev, &counts))
        }
        "GeometryNodeCurvePrimitiveCircle" => {
            if !matches!(mode(node).as_str(), "" | "radius") {
                return unsupported("GeometryNodeCurvePrimitiveCircle mode");
            }
            let resolution = (number("Resolution", 32.0)? as usize).max(3);
            let radius = number("Radius", 1.0)? as f32;
            let step = (2.0 * std::f32::consts::PI) / resolution as f32;
            let points = (0..resolution).map(|i| {
                let theta = step * i as f32;
                [radius * theta.cos(), radius * theta.sin(), 0.0]
            });
            curve(Curves::poly(points.collect(), true))
        }
        "GeometryNodeCurvePrimitiveLine" => {
            let start = vector("Start", [0.0; 3])?;
            match mode(node).as_str() {
                "" | "points" => curve(Curves::poly(vec![start, vector("End", [0.0, 0.0, 1.0])?], false)),
                "direction" => {
                    let d = curves::normalize(vector("Direction", [0.0, 0.0, 1.0])?);
                    let length = number("Length", 1.0)? as f32;
                    curve(Curves::poly(vec![start, [0, 1, 2].map(|k| d[k] * length + start[k])], false))
                }
                other => unsupported(format!("GeometryNodeCurvePrimitiveLine mode {other}")),
            }
        }
        "GeometryNodeCurvePrimitiveQuadrilateral" => {
            let size = |name: &str, default: f64| number(name, default).map(|x| (x as f32).max(0.0));
            let points = match mode(node).as_str() {
                "" | "rectangle" => {
                    let (w, h) = (size("Width", 2.0)?, size("Height", 2.0)?);
                    [[w / 2.0, h / 2.0], [-w / 2.0, h / 2.0], [-w / 2.0, -h / 2.0], [w / 2.0, -h / 2.0]]
                        .map(|p| [p[0], p[1], 0.0])
                }
                "parallelogram" => {
                    let (w, h, o) = (size("Width", 2.0)?, size("Height", 2.0)?, number("Offset", 1.0)? as f32);
                    [
                        [w / 2.0 + o / 2.0, h / 2.0],
                        [-w / 2.0 + o / 2.0, h / 2.0],
                        [-w / 2.0 - o / 2.0, -h / 2.0],
                        [w / 2.0 - o / 2.0, -h / 2.0],
                    ]
                    .map(|p| [p[0], p[1], 0.0])
                }
                "trapezoid" => {
                    let (bottom, top, o, h) = (
                        size("Bottom Width", 4.0)?,
                        size("Top Width", 2.0)?,
                        number("Offset", 1.0)? as f32,
                        size("Height", 2.0)?,
                    );
                    [
                        [top / 2.0 + o, h / 2.0],
                        [-top / 2.0 + o, h / 2.0],
                        [-bottom / 2.0, -h / 2.0],
                        [bottom / 2.0, -h / 2.0],
                    ]
                    .map(|p| [p[0], p[1], 0.0])
                }
                "kite" => {
                    let (w, bottom, top) =
                        (size("Width", 2.0)?, size("Bottom Height", 3.0)?, number("Top Height", 1.0)? as f32);
                    [[0.0, -bottom], [w / 2.0, 0.0], [0.0, top], [-w / 2.0, 0.0]].map(|p| [p[0], p[1], 0.0])
                }
                "points" => [
                    ("Point 1", [-1.0, -1.0, 0.0]),
                    ("Point 2", [1.0, -1.0, 0.0]),
                    ("Point 3", [1.0, 1.0, 0.0]),
                    ("Point 4", [-1.0, 1.0, 0.0]),
                ]
                .map(|(n, d)| vector(n, d).unwrap_or(d)),
                other => return unsupported(format!("GeometryNodeCurvePrimitiveQuadrilateral mode {other}")),
            };
            curve(Curves::poly(points.to_vec(), true))
        }
        "GeometryNodeFilletCurve" => {
            if !matches!(mode(node).as_str(), "" | "poly") {
                return unsupported("GeometryNodeFilletCurve Bezier mode");
            }
            let c = eval.curves(node, "Curve")?;
            if !c.radius.is_empty() {
                return unsupported("GeometryNodeFilletCurve of a curve with radius");
            }
            let at = |name: &str, default: f64| -> R<Vec<f32>> {
                match node.input(name, 0) {
                    None => Ok(vec![default as f32; c.pos.len()]),
                    Some(v) => field::evaluate_at(eval, v, &c.pos).map(|f| f.component(0)),
                }
            };
            let radius = at("Radius", 0.25)?;
            let counts: Vec<i32> = at("Count", 1.0)?.iter().map(|x| x.round() as i32).collect();
            let limit = truthy(node.input("Limit Radius", 0), false)?;
            curve(
                curves::fillet_poly(&c, &radius, &counts, limit)
                    .map_err(|m| super::Error::Unsupported(format!("geometry nodes: {m}")))?,
            )
        }
        "GeometryNodeCurveStar" => {
            let points = number("Points", 8.0)?.max(3.0) as usize;
            let (inner, outer, twist) = (
                number("Inner Radius", 1.0)? as f32,
                number("Outer Radius", 2.0)? as f32,
                number("Twist", 0.0)? as f32,
            );
            let step = (2.0 * std::f32::consts::PI) / points as f32;
            let mut out = Vec::with_capacity(points * 2);
            for i in 0..points {
                let a = step * i as f32;
                out.push([a.cos() * outer, a.sin() * outer, 0.0]);
                let b = a + step * 0.5 + twist;
                out.push([b.cos() * inner, b.sin() * inner, 0.0]);
            }
            let mut outputs = curve(Curves::poly(out, true))?;
            outputs.push(("outer_points".into(), In::Value(Const::None)));
            Ok(outputs)
        }
        _ => super::points::run(eval, node),
    }
}
