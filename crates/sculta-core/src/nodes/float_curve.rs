//! `ShaderNodeFloatCurve`: `BKE_curvemapping_evaluateF` on the curve mapping of one curve, ported from `colortools.cc` and
//! `BKE_curve_forward_diff_bezier` / `BKE_curve_correct_bezpart` (`curve.cc`) in float32: automatic, auto-clamped and vector handles
//! (`calchandle_curvemap`), the end handles pulled to the neighbouring handle, 32 forward-differenced samples per segment resampled into the
//! 257-entry table of equal x steps, the table read with linear interpolation, and horizontal or linear extension outside it. A wrapping
//! mapping does not occur on a float curve.

use super::{unsupported, Const, In, Node, R};

const RESOLUTION: usize = 32;
const TABLE: usize = 256;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Handle {
    Auto,
    AutoClamped,
    Vector,
}

/// The settings of the node's curve mapping: its control points (sorted by x) with their handle types, the clip rectangle
/// `[xmin, xmax, ymin, ymax]` (applied to the result when `clip`), and whether the curve extrapolates along its end handles.
pub struct Mapping {
    pub points: Vec<[f32; 2]>,
    pub handles: Vec<Handle>,
    pub clip: bool,
    pub clip_rect: [f32; 4],
    pub extrapolate: bool,
}

type P3 = [[f32; 3]; 3];

fn len3(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// `calchandle_curvemap` on one point: its handles from the neighbouring key points.
fn handle_calc(vec: &mut P3, kind: Handle, prev: Option<[f32; 2]>, next: Option<[f32; 2]>) {
    let p2 = [vec[1][0], vec[1][1]];
    let (p1, p3);
    match (prev, next) {
        (None, Some(n)) => {
            p3 = n;
            p1 = [2.0 * p2[0] - p3[0], 2.0 * p2[1] - p3[1]];
        }
        (Some(p), None) => {
            p1 = p;
            p3 = [2.0 * p2[0] - p1[0], 2.0 * p2[1] - p1[1]];
        }
        (Some(p), Some(n)) => {
            p1 = p;
            p3 = n;
        }
        (None, None) => return,
    }
    let (dvec_a, dvec_b) = ([p2[0] - p1[0], p2[1] - p1[1]], [p3[0] - p2[0], p3[1] - p2[1]]);
    let (mut len_a, mut len_b) = (dvec_a[0].hypot(dvec_a[1]), dvec_b[0].hypot(dvec_b[1]));
    if len_a == 0.0 {
        len_a = 1.0;
    }
    if len_b == 0.0 {
        len_b = 1.0;
    }
    if matches!(kind, Handle::Auto | Handle::AutoClamped) {
        let tvec = [dvec_b[0] / len_b + dvec_a[0] / len_a, dvec_b[1] / len_b + dvec_a[1] / len_a];
        let len = tvec[0].hypot(tvec[1]) * 2.5614;
        if len != 0.0 {
            let key_y = vec[1][1];
            len_a /= len;
            vec[0][0] = p2[0] + tvec[0] * -len_a;
            vec[0][1] = p2[1] + tvec[1] * -len_a;
            if let (Handle::AutoClamped, Some(prev), Some(next)) = (kind, prev, next) {
                let (ydiff1, ydiff2) = (prev[1] - key_y, next[1] - key_y);
                if (ydiff1 <= 0.0 && ydiff2 <= 0.0) || (ydiff1 >= 0.0 && ydiff2 >= 0.0) {
                    vec[0][1] = key_y;
                } else if ydiff1 <= 0.0 {
                    vec[0][1] = prev[1].max(vec[0][1]);
                } else {
                    vec[0][1] = prev[1].min(vec[0][1]);
                }
            }
            len_b /= len;
            vec[2][0] = p2[0] + tvec[0] * len_b;
            vec[2][1] = p2[1] + tvec[1] * len_b;
            if let (Handle::AutoClamped, Some(prev), Some(next)) = (kind, prev, next) {
                let (ydiff1, ydiff2) = (prev[1] - key_y, next[1] - key_y);
                if (ydiff1 <= 0.0 && ydiff2 <= 0.0) || (ydiff1 >= 0.0 && ydiff2 >= 0.0) {
                    vec[2][1] = key_y;
                } else if ydiff1 <= 0.0 {
                    vec[2][1] = next[1].min(vec[2][1]);
                } else {
                    vec[2][1] = next[1].max(vec[2][1]);
                }
            }
        }
    }
    if kind == Handle::Vector {
        vec[0][0] = p2[0] + dvec_a[0] * (-1.0 / 3.0);
        vec[0][1] = p2[1] + dvec_a[1] * (-1.0 / 3.0);
        vec[2][0] = p2[0] + dvec_b[0] * (1.0 / 3.0);
        vec[2][1] = p2[1] + dvec_b[1] * (1.0 / 3.0);
    }
}

/// `BKE_curve_correct_bezpart` on the handles `v2` and `v3` of the segment from key `v1` to key `v4`.
fn correct_bezpart(v1: [f32; 3], v2: &mut [f32; 3], v3: &mut [f32; 3], v4: [f32; 3]) {
    let (h1, h2) = ([v1[0] - v2[0], v1[1] - v2[1]], [v4[0] - v3[0], v4[1] - v3[1]]);
    let (len, len1, len2) = (v4[0] - v1[0], h1[0].abs(), h2[0].abs());
    if len1 + len2 == 0.0 {
        return;
    }
    if len1 + len2 > len {
        let fac = len / (len1 + len2);
        v2[0] = v1[0] - fac * h1[0];
        v2[1] = v1[1] - fac * h1[1];
        v3[0] = v4[0] - fac * h2[0];
        v3[1] = v4[1] - fac * h2[1];
    }
}

/// `BKE_curve_forward_diff_bezier`: `it + 1` samples of one coordinate of a cubic Bezier.
fn forward_diff(q0: f32, q1: f32, q2: f32, q3: f32, it: usize) -> Vec<f32> {
    let mut f = it as f32;
    let rt0 = q0;
    let rt1 = 3.0 * (q1 - q0) / f;
    f *= f;
    let rt2 = 3.0 * (q0 - 2.0 * q1 + q2) / f;
    f *= it as f32;
    let rt3 = (q3 - q0 + 3.0 * (q1 - q2)) / f;
    let (mut q0, mut q1, mut q2, q3) = (rt0, rt1 + rt2 + rt3, 2.0 * rt2 + 6.0 * rt3, 6.0 * rt3);
    (0..=it)
        .map(|_| {
            let out = q0;
            q0 += q1;
            q1 += q2;
            q2 += q3;
            out
        })
        .collect()
}

/// The table of `curvemap_make_table`, with what the extension outside it reads.
pub struct Table {
    table: Vec<[f32; 2]>,
    min: f32,
    inverse_range: f32,
    ext_in: [f32; 2],
    ext_out: [f32; 2],
    extrapolate: bool,
    clip: Option<[f32; 2]>,
}

impl Table {
    pub fn new(m: &Mapping) -> R<Table> {
        if m.points.len() < 2 || m.points.len() != m.handles.len() {
            return unsupported("ShaderNodeFloatCurve with fewer than two points");
        }
        if m.clip && m.points.iter().any(|p| p[0] < m.clip_rect[0] || p[0] > m.clip_rect[1] || p[1] < m.clip_rect[2] || p[1] > m.clip_rect[3]) {
            return unsupported("ShaderNodeFloatCurve points outside its clip rectangle (Blender moves the selected ones)");
        }
        let n = m.points.len();
        let (mut min, mut max) = (m.clip_rect[0], m.clip_rect[1]);
        let mut bezt: Vec<P3> = m.points.iter().map(|p| {
            min = min.min(p[0]);
            max = max.max(p[0]);
            [[0.0; 3], [p[0], p[1], 0.0], [0.0; 3]]
        }).collect();
        for a in 0..n {
            let prev = (a > 0).then(|| [bezt[a - 1][1][0], bezt[a - 1][1][1]]);
            let next = (a + 1 < n).then(|| [bezt[a + 1][1][0], bezt[a + 1][1][1]]);
            handle_calc(&mut bezt[a], m.handles[a], prev, next);
        }
        let table_range = max - min;
        if n > 2 {
            if m.handles[0] == Handle::Auto {
                let hlen = len3([bezt[0][1][0] - bezt[0][2][0], bezt[0][1][1] - bezt[0][2][1], 0.0]);
                let mut vec = bezt[1][0];
                vec[0] = vec[0].max(bezt[0][1][0]);
                vec = [vec[0] - bezt[0][1][0], vec[1] - bezt[0][1][1], vec[2] - bezt[0][1][2]];
                let nlen = len3(vec);
                if nlen > f32::EPSILON {
                    let vec = vec.map(|x| x * (hlen / nlen));
                    bezt[0][2] = [vec[0] + bezt[0][1][0], vec[1] + bezt[0][1][1], vec[2] + bezt[0][1][2]];
                    bezt[0][0] = [bezt[0][1][0] - vec[0], bezt[0][1][1] - vec[1], bezt[0][1][2] - vec[2]];
                }
            }
            let a = n - 1;
            if m.handles[a] == Handle::Auto {
                let hlen = len3([bezt[a][1][0] - bezt[a][0][0], bezt[a][1][1] - bezt[a][0][1], 0.0]);
                let mut vec = bezt[a - 1][2];
                vec[0] = vec[0].min(bezt[a][1][0]);
                vec = [vec[0] - bezt[a][1][0], vec[1] - bezt[a][1][1], vec[2] - bezt[a][1][2]];
                let nlen = len3(vec);
                if nlen > f32::EPSILON {
                    let vec = vec.map(|x| x * (hlen / nlen));
                    bezt[a][0] = [vec[0] + bezt[a][1][0], vec[1] + bezt[a][1][1], vec[2] + bezt[a][1][2]];
                    bezt[a][2] = [bezt[a][1][0] - vec[0], bezt[a][1][1] - vec[1], bezt[a][1][2] - vec[2]];
                }
            }
        }
        let mut all: Vec<[f32; 2]> = vec![];
        for a in 0..n - 1 {
            let (left, right) = bezt.split_at_mut(a + 1);
            let (start, end) = (&mut left[a], &mut right[0]);
            let (key0, key3) = (start[1], end[1]);
            let (mut h0, mut h1) = (start[2], end[0]);
            correct_bezpart(key0, &mut h0, &mut h1, key3);
            start[2] = h0;
            end[0] = h1;
            let xs = forward_diff(start[1][0], start[2][0], end[0][0], end[1][0], RESOLUTION - 1);
            let ys = forward_diff(start[1][1], start[2][1], end[0][1], end[1][1], RESOLUTION - 1);
            all.extend(xs.into_iter().zip(ys).map(|(x, y)| [x, y]));
        }
        let unit = |d: [f32; 2]| {
            let range = (d[0] * d[0] + d[1] * d[1]).sqrt();
            [d[0] / range, d[1] / range]
        };
        let ext_in = unit([bezt[0][0][0] - bezt[0][1][0], bezt[0][0][1] - bezt[0][1][1]]);
        let ext_out = unit([bezt[n - 1][1][0] - bezt[n - 1][2][0], bezt[n - 1][1][1] - bezt[n - 1][2][1]]);
        let range = (1.0f32 / 256.0) * table_range;
        let mut table = Vec::with_capacity(TABLE + 1);
        let (first, last) = (0, all.len() - 1);
        let mut at = 0;
        let mut me = Table { table: vec![], min, inverse_range: 1.0 / range, ext_in, ext_out, extrapolate: m.extrapolate, clip: m.clip.then(|| [m.clip_rect[2], m.clip_rect[3]]) };
        for a in 0..=TABLE {
            let cur_x = min + range * a as f32;
            while cur_x >= all[at][0] && at != last {
                at += 1;
            }
            let y = if at == first || (at == last && cur_x >= all[at][0]) {
                if (cur_x - all[at][0]).abs() <= 1e-6 { all[at][1] } else { me.extend(cur_x, all[first], all[last]) }
            } else {
                let fac1 = all[at][0] - all[at - 1][0];
                let fac1 = if fac1 > f32::EPSILON { (all[at][0] - cur_x) / fac1 } else { 0.0 };
                fac1 * all[at - 1][1] + (1.0 - fac1) * all[at][1]
            };
            table.push([cur_x, y]);
        }
        me.table = table;
        Ok(me)
    }

    /// `curvemap_calc_extend`.
    fn extend(&self, x: f32, first: [f32; 2], last: [f32; 2]) -> f32 {
        if x <= first[0] {
            if !self.extrapolate {
                return first[1];
            }
            if self.ext_in[0] == 0.0 {
                return first[1] + self.ext_in[1] * 10000.0;
            }
            return first[1] + self.ext_in[1] * (x - first[0]) / self.ext_in[0];
        }
        if x >= last[0] {
            if !self.extrapolate {
                return last[1];
            }
            if self.ext_out[0] == 0.0 {
                return last[1] - self.ext_out[1] * 10000.0;
            }
            return last[1] + self.ext_out[1] * (x - last[0]) / self.ext_out[0];
        }
        0.0
    }

    /// `BKE_curvemapping_evaluateF`.
    pub fn eval(&self, value: f32) -> f32 {
        let mut fi = (value - self.min) * self.inverse_range;
        let i = fi as i32;
        let y = if fi < 0.0 || fi > TABLE as f32 {
            self.extend(value, self.table[0], self.table[TABLE])
        } else if i < 0 {
            self.table[0][1]
        } else if i as usize >= TABLE {
            self.table[TABLE][1]
        } else {
            fi -= i as f32;
            (1.0 - fi) * self.table[i as usize][1] + fi * self.table[i as usize + 1][1]
        };
        match self.clip {
            Some([lo, hi]) => y.clamp(lo, hi),
            None => y,
        }
    }
}

fn handle_of(name: &str) -> R<Handle> {
    match name {
        "AUTO" => Ok(Handle::Auto),
        "AUTO_CLAMPED" => Ok(Handle::AutoClamped),
        "VECTOR" => Ok(Handle::Vector),
        other => unsupported(format!("ShaderNodeFloatCurve handle type {other}")),
    }
}

/// The mapping a node's attrs describe (procfunc's `special_case_float_curve`): `mapping` points (sorted by x, as `mapping.update()` leaves
/// them), `handle_type` for all of them or `handle_types` for each, `use_clip`, `extend`, `clip_min` and `clip_max`.
pub fn mapping(node: &Node) -> R<Mapping> {
    let get = |name: &str| match node.attr(name) {
        Some(In::Value(c)) if !matches!(c, Const::None) => Some(c.clone()),
        _ => None,
    };
    let numbers = |c: &Const| -> R<Vec<f64>> {
        match c {
            Const::Vector(v) => Ok(v.clone()),
            Const::List(items) => items.iter().map(|x| match x {
                Const::Float(x) => Ok(*x),
                Const::Int(i) => Ok(*i as f64),
                _ => unsupported("ShaderNodeFloatCurve settings are numbers"),
            }).collect(),
            _ => unsupported("ShaderNodeFloatCurve settings are numbers"),
        }
    };
    let text = |c: &Const| match c {
        Const::Text(s) => Some(s.clone()),
        _ => None,
    };
    let Some(points) = get("mapping") else { return unsupported("ShaderNodeFloatCurve without a mapping") };
    let mut rows: Vec<[f32; 2]> = numbers(&points)?.chunks_exact(2).map(|p| [p[0] as f32, p[1] as f32]).collect();
    let kind = get("handle_type").and_then(|v| text(&v)).unwrap_or_else(|| "AUTO".into());
    let mut handles = match get("handle_types") {
        Some(Const::List(items)) => items.iter().map(|h| text(h).map_or_else(|| unsupported("ShaderNodeFloatCurve handle types are text"), |t| handle_of(&t))).collect::<R<Vec<_>>>()?,
        Some(_) => return unsupported("ShaderNodeFloatCurve handle types are a list"),
        None => vec![handle_of(&kind)?; rows.len()],
    };
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|a, b| rows[*a][0].total_cmp(&rows[*b][0]));
    rows = order.iter().map(|&i| rows[i]).collect();
    if handles.len() == order.len() {
        handles = order.iter().map(|&i| handles[i]).collect();
    }
    let mut clip_rect = [0.0, 1.0, 0.0, 1.0];
    if let Some(v) = get("clip_min") {
        let c = numbers(&v)?;
        (clip_rect[0], clip_rect[2]) = (c[0] as f32, c[1] as f32);
    }
    if let Some(v) = get("clip_max") {
        let c = numbers(&v)?;
        (clip_rect[1], clip_rect[3]) = (c[0] as f32, c[1] as f32);
    }
    let clip = super::truthy(node.attr("use_clip"), true)?;
    let extrapolate = get("extend").and_then(|v| text(&v)).is_none_or(|e| e == "EXTRAPOLATED");
    Ok(Mapping { points: rows, handles, clip, clip_rect, extrapolate })
}
